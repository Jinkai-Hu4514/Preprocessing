"""沿用 XRF55 主实验设置，将匹配组合的 Bandpass 采样率改为 200 Hz。"""

import argparse
import csv
import json
import multiprocessing as mp
import sys
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory


TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TEST_DIR.parents[1]))

from test_xrf55.full_test import full_test_xrf55 as baseline

import numpy as np
import torch


USERS = (3, 4, 13)
MODELS = ("resnet1d", "THAT")
SEEDS = baseline.SEEDS
FS_HZ = 200.0
EPOCHS = 25
OUTPUT = TEST_DIR / "results" / "xrf55_bandpass_200hz_accuracy.csv"
MATCHED_COMBO = "bandpass_0.5-50+iqr+z-score+cubic15"
PIPELINE = dict(baseline.build_experiments())[MATCHED_COMBO]
PIPELINE["denoise"]["fs"] = FS_HZ
PREPROCESS_STEPS = {key: value for key, value in PIPELINE.items() if key != "normalize"}


def load_protocol() -> tuple[list[Path], np.ndarray, np.ndarray, dict[int, str]]:
    manifest = json.loads((baseline.SPLIT_ROOT / "samples.json").read_text(encoding="utf-8"))
    if manifest["dataset"] != baseline.DATASET_NAME:
        raise ValueError("Expected the XRF55 sample manifest")

    files, actions, repetitions, sample_keys = [], [], [], []
    for row in manifest["samples"]:
        relative, record = row["id"].rsplit("#", 1)
        path = baseline.DATA_PATH / relative
        user, action, repetition = map(int, path.stem.split("_"))
        if (record != "0" or (action, repetition) != (row["label"], row["group"])
                or path.stat().st_size != row["size"]):
            raise ValueError(f"Sample does not match the main experiment manifest: {path}")
        files.append(path)
        actions.append(action)
        repetitions.append(repetition)
        sample_keys.append((user, action, repetition))

    expected = {(user, action, repetition)
                for user in USERS for action in range(1, 56) for repetition in range(1, 21)}
    if len(sample_keys) != len(expected) or set(sample_keys) != expected:
        raise ValueError("Expected the complete XRF55 sample grid for users 03/04/13")

    labels = np.asarray(actions) - 1
    groups = np.asarray(repetitions)
    indices = baseline._create_xrf55_repetition_split(np.arange(len(files)), labels, groups)[:3]
    sample_digest = baseline.digest(manifest)
    split_digests = {}
    for seed in SEEDS:
        stored = json.loads((baseline.SPLIT_ROOT / f"split{seed}.json").read_text(encoding="utf-8"))
        expected_split = dict(zip(("train", "validation", "test"), (part.tolist() for part in indices)))
        expected_split.update(seed=seed, sample_digest=sample_digest)
        if stored != expected_split:
            raise ValueError(f"Main experiment split differs for seed {seed}")
        split_digests[seed] = baseline.digest(stored)
    return files, labels, groups, split_digests


def preprocess_sample(
    item: tuple[int, Path], padding_length: int, steps: dict = PREPROCESS_STEPS
) -> np.ndarray:
    index, path = item
    arrays, _, excluded = baseline.read_raw_file(path)
    if len(arrays) != 1 or excluded:
        raise ValueError(f"Expected one valid XRF55 recording in {path}")
    return baseline.process_sample(
        (index, arrays[0]), steps, padding_length=padding_length
    )


def preprocess(
    files: list[Path], padding_length: int, cache: Path, workers: int, pipeline: dict = PIPELINE
) -> np.memmap:
    steps = {key: value for key, value in pipeline.items() if key != "normalize"}
    worker = partial(preprocess_sample, padding_length=padding_length, steps=steps)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn"),
        initializer=baseline.initialize_worker,
    ) as executor:
        samples = baseline.ordered_parallel_map(executor, worker, enumerate(files))
        first = next(samples)
        data = np.lib.format.open_memmap(
            cache, mode="w+", dtype=first.dtype, shape=(len(files), *first.shape)
        )
        try:
            data[0] = first
            for index, sample in enumerate(samples, start=1):
                if sample.shape != first.shape or sample.dtype != first.dtype:
                    raise ValueError(f"Inconsistent sample shape or dtype: {files[index]}")
                data[index] = sample
                if (index + 1) % 100 == 0 or index + 1 == len(files):
                    print(f"预处理 {index + 1}/{len(files)}", flush=True)
            data.flush()
            return data
        except BaseException:
            del data
            raise


def write_accuracy(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        columns = ("seed", "model", "fs_hz", "test_acc", "split_digest")
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run_accuracy_rows(
    protocol: tuple[list[Path], np.ndarray, np.ndarray, dict[int, str]],
    pipeline: dict,
    workers: int,
    device: torch.device,
) -> Iterator[dict]:
    files, labels, groups, split_digests = protocol
    params = baseline.load_params(baseline.DATASET_NAME)
    params["num_epochs"] = EPOCHS
    with TemporaryDirectory(prefix="xrf55_bandpass_200hz_") as temporary:
        work = Path(temporary)
        data = preprocess(files, params["padding_length"], work / "preprocessed.npy", workers, pipeline)
        try:
            split = baseline._create_xrf55_repetition_split(data, labels, groups, pipeline_steps=pipeline)
        finally:
            del data

        for seed in SEEDS:
            for model_name in MODELS:
                print(f"训练 {model_name}，seed={seed}", flush=True)
                baseline.set_seed(seed)
                loaders = baseline.build_loaders(split, pipeline, params["batch"], seed)
                input_shape = tuple(loaders[0].dataset.data_list.shape[1:])
                model = baseline.create_model(model_name, num_classes=55, input_shape=input_shape).to(device)
                checkpoint, _ = baseline.train_registered_model(model, device, loaders, params, work)
                _, test_acc, _ = baseline.evaluate_checkpoint(model, device, loaders[2], checkpoint, 55)
                del model, loaders
                print(f"{model_name} seed={seed}，测试准确率 {test_acc:.2%}")
                yield dict(
                    seed=seed, model=model_name, fs_hz=FS_HZ, test_acc=test_acc,
                    split_digest=split_digests[seed],
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--check", action="store_true", help="只检查样本和划分")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")

    protocol = load_protocol()
    params = baseline.load_params(baseline.DATASET_NAME)
    params["num_epochs"] = EPOCHS
    print(f"XRF55 {len(protocol[0])} 样本 | 用户 03/04/13 | {MODELS} | seeds={SEEDS}")
    print(f"参数 {params} | pipeline={PIPELINE} | device={args.device}")
    if args.check:
        return

    device = torch.device(args.device)
    if device.type == "cuda" and (not torch.cuda.is_available()
            or (device.index is not None and device.index >= torch.cuda.device_count())):
        parser.error(f"CUDA device unavailable: {args.device}")

    rows = []
    for row in run_accuracy_rows(protocol, PIPELINE, args.workers, device):
        rows.append(row)
        write_accuracy(OUTPUT, rows)
    print(OUTPUT)


if __name__ == "__main__":
    main()
