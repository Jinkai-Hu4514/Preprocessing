"""Gait 和 Widar 的 B 组消融：cubic15 插值后做 Min-max，再输入幅相通道。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import multiprocessing as mp
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory, gettempdir

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
RESULTS = SCRIPT_DIR / "results" / "ablation_minmax.csv"
DATASETS = {
    "gait": ("test_gait", "full_test_gait", ("mlpmodel", "WiFlexFormer")),
    "widar": ("test_widar3.0", "full_test_widar", ("mlpmodel", "ResNet1D")),
}
MATCHED_COMBO = "wavelet+iqr+linear+min-max+cubic15"
COMBO_NAME = "wavelet+iqr+linear+cubic15+min-max"
CSV_FIELDS = (
    "dataset", "condition", "combo_name", "model", "seed",
    "best_val_acc", "test_acc", "macro_f1", "training_seconds",
    "split_digest", "config_digest",
)


@dataclass
class Protocol:
    records: list[dict]
    labels: np.ndarray
    num_classes: int
    indices: dict[int, tuple[np.ndarray, ...]]
    split_digests: dict[int, str]


def load_baseline(dataset):
    folder, module, _ = DATASETS[dataset]
    directory = str(ROOT / folder / "full_test")
    if directory not in sys.path:
        sys.path.insert(0, directory)
    return importlib.import_module(module)


def load_protocol(baseline):
    manifest_path = baseline.SPLIT_ROOT / "samples.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest["samples"]
    if manifest["dataset"] != baseline.DATASET_NAME or not records:
        raise ValueError(f"样本清单无效：{manifest_path}")
    for record in records:
        relative, _ = record["id"].rsplit("#", 1)
        path = baseline.DATA_PATH / relative
        if path.stat().st_size != record["size"]:
            raise ValueError(f"文件大小与主实验清单不一致：{path}")

    classes, labels = np.unique([record["label"] for record in records], return_inverse=True)
    groups = np.asarray([record["group"] for record in records])
    sample_digest = baseline.digest(manifest)
    indices, split_digests = {}, {}
    for seed in baseline.SEEDS:
        path = baseline.SPLIT_ROOT / f"split{seed}.json"
        split = json.loads(path.read_text(encoding="utf-8"))
        if split["seed"] != seed or split["sample_digest"] != sample_digest:
            raise ValueError(f"划分与样本清单或种子不一致：{path}")
        parts = tuple(np.asarray(split[name], dtype=np.int64)
                      for name in ("train", "validation", "test"))
        if any(not len(part) for part in parts) or not np.array_equal(
            np.sort(np.concatenate(parts)), np.arange(len(records))
        ):
            raise ValueError(f"划分必须覆盖所有样本且互不重叠：{path}")
        group_counts = sum(len(np.unique(groups[part])) for part in parts)
        if group_counts != len(np.unique(groups)):
            raise ValueError(f"训练、验证或测试集之间存在重复分组：{path}")
        indices[seed] = parts
        split_digests[seed] = baseline.digest(split)
    return Protocol(records, labels, len(classes), indices, split_digests)


def preprocess_record(record, *, dataset, steps, padding_length):
    baseline = load_baseline(dataset)
    relative, _ = record["id"].rsplit("#", 1)
    arrays, observed, _ = baseline.read_raw_file(baseline.DATA_PATH / relative)
    for csi, meta in zip(arrays, observed):
        if meta["id"] == record["id"]:
            if any(meta[key] != record[key] for key in ("label", "group", "size")):
                raise ValueError(f"样本元数据与主实验不一致：{record['id']}")
            break
    else:
        raise ValueError(f"读取器未返回主实验样本：{record['id']}")

    interpolated = baseline.process_sample((record["id"], csi), steps)
    channels = baseline.normalize_amplitude(
        interpolated, method="min-max", return_phase_channels=True
    )
    padded = baseline.resize_csi_to_fixed_length([channels], target_length=padding_length)[0]
    result = padded.astype(np.float32, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"归一化输出包含非有限值：{record['id']}")
    return result


def preprocess(protocol, baseline, steps, padding_length, workers, cache_path):
    worker = partial(preprocess_record, dataset=baseline.DATASET_NAME,
                     steps=steps, padding_length=padding_length)
    # 每个数据集只预处理一次，在两个模型和三个种子之间复用。
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=baseline.initialize_worker) as executor:
        with closing(baseline.ordered_parallel_map(executor, worker, protocol.records)) as samples:
            first = next(samples)
            data = np.lib.format.open_memmap(
                cache_path, mode="w+", dtype=first.dtype,
                shape=(len(protocol.records), *first.shape),
            )
            data[0] = first
            for index, sample in enumerate(samples, start=1):
                if sample.shape != first.shape:
                    raise ValueError(f"预处理形状不一致：{protocol.records[index]['id']}")
                data[index] = sample
                if (index + 1) % 500 == 0 or index + 1 == len(protocol.records):
                    print(f"{baseline.DATASET_NAME} 预处理 {index + 1}/{len(protocol.records)}", flush=True)
            data.flush()
            return data


def train_run(data, protocol, baseline, model_name, seed, params, device, work):
    import torch
    from torch.utils.data import DataLoader, Subset, TensorDataset

    baseline.set_seed(seed)
    # 数据已拆成实数幅相通道，直接交给模型，保留相位正负号。
    inputs = TensorDataset(torch.from_numpy(data), torch.from_numpy(protocol.labels).long())
    loaders = tuple(
        DataLoader(Subset(inputs, indices.tolist()), batch_size=params["batch"],
                   shuffle=part == 0, num_workers=0, generator=torch.Generator().manual_seed(seed))
        for part, indices in enumerate(protocol.indices[seed])
    )
    model = baseline.create_model(
        model_name, num_classes=protocol.num_classes, input_shape=tuple(data.shape[1:])
    ).to(device)
    checkpoint, elapsed = baseline.train_registered_model(model, device, loaders, params, work)
    val_acc, test_acc, macro_f1 = baseline.evaluate_checkpoint(
        model, device, loaders[2], checkpoint, protocol.num_classes
    )
    return dict(best_val_acc=val_acc, test_acc=test_acc, macro_f1=macro_f1, training_seconds=elapsed)


def read_results():
    rows = {}
    if RESULTS.exists():
        with RESULTS.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != list(CSV_FIELDS):
                raise ValueError(f"结果表列名不一致：{RESULTS}")
            for row in reader:
                key = (row["dataset"], int(row["seed"]), row["model"])
                if key in rows or row["condition"] != "B" or row["combo_name"] != COMBO_NAME:
                    raise ValueError(f"结果表含重复记录或不同实验配置：{RESULTS}")
                rows[key] = row
    return rows


def save_results(rows):
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="",
                                dir=RESULTS.parent, suffix=".tmp", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows[key] for key in sorted(rows))
        temporary.replace(RESULTS)
    finally:
        temporary.unlink(missing_ok=True)


def run_dataset(baseline, protocol, models, rows, workers, device, work_dir):
    dataset = baseline.DATASET_NAME
    params = baseline.load_params(dataset)
    steps = dict(baseline.build_experiments())[MATCHED_COMBO]
    normalization = steps.pop("normalize")
    config_digest = baseline.digest({
        "pipeline": [*steps.items(), ("normalize", normalization)],
        "params": params,
        "representation": "amplitude_phase",
    })
    pending = []
    for seed in baseline.SEEDS:
        for model in models:
            key = (dataset, seed, model)
            if key not in rows:
                pending.append(key)
            elif (rows[key]["split_digest"] != protocol.split_digests[seed]
                  or rows[key]["config_digest"] != config_digest):
                raise ValueError(f"已有结果与本次配置或划分不一致：{key}")
    if not pending:
        return

    with TemporaryDirectory(prefix=f".minmax-{dataset}-", dir=work_dir) as work:
        data = None
        try:
            data = preprocess(protocol, baseline, steps, params["padding_length"],
                              workers, Path(work) / "features.npy")
            for key in pending:
                _, seed, model = key
                print(f"{dataset} | B | {model} | seed={seed}", flush=True)
                with TemporaryDirectory(dir=work, prefix="train-") as output:
                    metrics = train_run(data, protocol, baseline, model, seed, params, device, Path(output))
                rows[key] = dict(dataset=dataset, condition="B", combo_name=COMBO_NAME,
                                 model=model, seed=seed, split_digest=protocol.split_digests[seed],
                                 config_digest=config_digest, **metrics)
                save_results(rows)
        except BaseException as exc:
            # 释放异常调用栈中的 mmap 引用，以便 Windows 清理临时文件。
            traceback.clear_frames(exc.__traceback__)
            raise
        finally:
            del data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, help="预处理进程数")
    parser.add_argument("--device", help="训练设备，默认自动选择 cuda:0 或 cpu")
    parser.add_argument("--work-dir", type=Path, default=SCRIPT_DIR, help="预处理临时文件目录")
    parser.add_argument("--check", action="store_true", help="只检查样本文件和划分，不训练")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers 必须大于等于 1")

    baselines = {dataset: load_baseline(dataset) for dataset in DATASETS}
    protocols = {dataset: load_protocol(baseline) for dataset, baseline in baselines.items()}
    for dataset, baseline in baselines.items():
        print(f"{dataset} | {len(protocols[dataset].records)} 个样本 | "
              f"模型={DATASETS[dataset][2]} | 种子={baseline.SEEDS}")
    if args.check:
        return

    import torch
    from filelock import FileLock

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and (not torch.cuda.is_available()
            or (device.index is not None and device.index >= torch.cuda.device_count())):
        parser.error(f"CUDA 设备不可用：{device}")
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # 避免两次启动同时更新同一份 CSV。
    result_id = hashlib.sha256(str(RESULTS.resolve()).encode("utf-8")).hexdigest()
    lock_path = Path(gettempdir()) / f"sdp-ablation-minmax-{result_id}.lock"
    with FileLock(str(lock_path), timeout=0):
        rows = read_results()
        for dataset, baseline in baselines.items():
            run_dataset(baseline, protocols[dataset], DATASETS[dataset][2], rows,
                        args.workers, device, args.work_dir)
    print(RESULTS)


if __name__ == "__main__":
    main()
