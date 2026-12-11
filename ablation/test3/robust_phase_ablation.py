"""Run seven phase conditions on the saved Widar/Gait main-experiment splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import multiprocessing as mp
import statistics
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory, gettempdir

import numpy as np
from scipy.stats import kendalltau

TEST_DIR = Path(__file__).resolve().parent
ROOT = TEST_DIR.parents[1]
sys.path.insert(0, str(ROOT))

RESULTS = TEST_DIR / "results" / "robust_phase_accuracy.csv"

INDEPENDENT_FULL_SEQUENCE = "independent_detrend_full_sequence"
SHARED_FULL_SEQUENCE = "shared_detrend_full_sequence"
CONDITIONS = (
    "no_calibration",
    "linear_calibration",
    "independent_detrend_first50",
    "original_robust",
    "shared_detrend_first50",
    INDEPENDENT_FULL_SEQUENCE,
    SHARED_FULL_SEQUENCE,
)
FIT_WINDOW = 50
SLOPE_TOLERANCE = 1e-10  # radians per frame
DATASETS = {
    "widar": ("test_widar3.0", "widar3.0", "full_test_widar", ("mlpmodel", "ResNet1D")),
    "gait": ("test_gait", "gait", "full_test_gait", ("mlpmodel", "WiFlexFormer")),
}
SEEDS = (42, 727, 914)
SPLIT_NAMES = ("train", "validation", "test")
PREFIX = {
    "denoise": {"method": "savgol", "window_length": 7, "polyorder": 3},
    "outliers": {"method": "iqr", "factor": 1.5},
}
INTERPOLATION = {"interpolate": {"method": "nearest", "target_K": 15}}
NORMALIZATION = {"normalize": {"method": "z-score"}}
CALIBRATION = {
    "linear_calibration": {"calibrate": {"method": "linear"}},
    "original_robust": {"calibrate": {"method": "robust"}},
}
ROW_KEYS = tuple((condition, dataset, model) for condition in CONDITIONS
                 for dataset, spec in DATASETS.items() for model in spec[3])
SEED_COLUMNS = {seed: f"accuracy_seed_{seed}_pct" for seed in SEEDS}
CSV_COLUMNS = ("condition", "dataset", "model", *SEED_COLUMNS.values(), "n_seeds",
               "mean_accuracy_pct", "sd_accuracy_pp", "protocol_digest")


@dataclass
class Protocol:
    records: list[dict]
    labels: np.ndarray
    classes: list[int]
    indices: dict[int, tuple[np.ndarray, ...]]
    split_digests: dict[int, str]


def digest(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_protocol(dataset):
    folder, data_folder, _, _ = DATASETS[dataset]
    split_root = ROOT / folder / "splits"
    data_root = ROOT / "datasets" / data_folder
    manifest = read_json(split_root / "samples.json")
    records = manifest["samples"]
    if manifest["dataset"] != dataset or not records:
        raise ValueError(f"Invalid sample manifest: {split_root / 'samples.json'}")

    if len({record["id"] for record in records}) != len(records):
        raise ValueError(f"Duplicate samples in {dataset} manifest")
    for record in records:
        path = data_root / record["id"].rsplit("#", 1)[0]
        if path.stat().st_size != record["size"]:
            raise ValueError(f"Sample size differs from the saved manifest: {path}")

    classes, labels = np.unique([record["label"] for record in records], return_inverse=True)
    groups = np.asarray([record["group"] for record in records])
    sample_digest = digest(manifest)
    all_indices, split_digests = {}, {}
    for seed in SEEDS:
        path = split_root / f"split{seed}.json"
        split = read_json(path)
        if split["sample_digest"] != sample_digest or split["seed"] != seed:
            raise ValueError(f"Split does not match its sample manifest or seed: {path}")
        indices = tuple(np.asarray(split[name], dtype=np.int64) for name in SPLIT_NAMES)
        if any(len(part) == 0 for part in indices) or not np.array_equal(
            np.sort(np.concatenate(indices)), np.arange(len(records))
        ):
            raise ValueError(f"Split must partition every sample exactly once: {path}")
        group_sets = (set(groups[part]) for part in indices)
        if any(left & right for left, right in combinations(group_sets, 2)):
            raise ValueError(f"Train, validation and test groups overlap: {path}")
        all_indices[seed] = indices
        split_digests[seed] = digest(split)
    return Protocol(records, labels, classes.tolist(), all_indices, split_digests)


def baseline_module(dataset):
    folder, _, module, _ = DATASETS[dataset]
    # The Widar experiment directory contains a literal dot in its name.
    directory = str(ROOT / folder / "full_test")
    if directory not in sys.path:
        sys.path.insert(0, directory)
    return importlib.import_module(module)


def first_window_slopes(phase):
    left, right = np.triu_indices(min(len(phase), FIT_WINDOW), k=1)
    return np.median((phase[right] - phase[left]) / (right - left)[:, None, None], axis=0)


def count_slopes_below(times, phase, slope, pairs):
    # A pair slope is below the candidate iff its residual decreases with time.
    # Recover the number of inversions from Kendall's tau-b, including residual ties.
    residual = phase - times * slope
    _, counts = np.unique(residual, return_counts=True)
    ties = int(np.sum(counts * (counts - 1) // 2, dtype=np.int64))
    if ties == pairs:
        return 0, ties
    tau = kendalltau(times, residual, method="asymptotic").statistic
    concordant_minus_discordant = round(tau * math.sqrt(pairs * (pairs - ties)))
    return (pairs - ties - concordant_minus_discordant) // 2, ties


def full_sequence_slope(times, phase):
    """Find the median of all pair slopes to SLOPE_TOLERANCE using linear space."""
    # Every pair slope is an average of consecutive slopes, so these bound the search.
    adjacent = np.diff(phase)
    low, high = float(adjacent.min()), float(adjacent.max())
    pairs = len(times) * (len(times) - 1) // 2
    lower_rank, upper_rank = (pairs - 1) // 2, pairs // 2

    # Both middle order statistics usually share most of the search interval.
    while high - low > SLOPE_TOLERANCE:
        middle = (low + high) / 2
        if middle == low or middle == high:
            break
        below, ties = count_slopes_below(times, phase, middle, pairs)
        if upper_rank < below:
            high = middle
        elif lower_rank >= below + ties:
            low = middle
        else:
            lower = middle
            upper = middle
            if lower_rank < below:
                lower = select_slope(times, phase, pairs, lower_rank, low, middle)
            if upper_rank >= below + ties:
                upper = select_slope(times, phase, pairs, upper_rank, middle, high)
            return (lower + upper) / 2
    return (low + high) / 2


def select_slope(times, phase, pairs, rank, low, high):
    while high - low > SLOPE_TOLERANCE:
        middle = (low + high) / 2
        if middle == low or middle == high:
            break
        below, ties = count_slopes_below(times, phase, middle, pairs)
        if rank < below:
            high = middle
        elif rank >= below + ties:
            low = middle
        else:
            return middle
    return (low + high) / 2


def apply_detrend(csi, condition):
    phase = np.unwrap(np.angle(csi), axis=0).astype(np.float64, copy=False)
    shared = condition in {"shared_detrend_first50", SHARED_FULL_SEQUENCE}
    full_sequence = condition in {INDEPENDENT_FULL_SEQUENCE, SHARED_FULL_SEQUENCE}
    if shared:
        phase -= np.median(phase, axis=1, keepdims=True)

    if len(csi) >= 3:
        times = np.arange(len(csi), dtype=np.float64)
        if full_sequence and len(csi) > FIT_WINDOW:
            columns = phase.reshape(len(csi), -1).T
            slopes = np.array([full_sequence_slope(times, column) for column in columns])
            slopes = slopes.reshape(phase.shape[1:])
        else:
            slopes = first_window_slopes(phase)
        if shared:
            slopes = np.median(slopes, axis=0, keepdims=True)
        phase -= times[:, None, None] * slopes

    return (np.abs(csi) * np.exp(1j * phase)).astype(csi.dtype, copy=False)


def preprocess_record(record, *, dataset, condition, padding_length):
    baseline = baseline_module(dataset)
    relative, _ = record["id"].rsplit("#", 1)
    path = baseline.DATA_PATH / relative
    arrays, observed_records, _ = baseline.read_raw_file(path)
    for csi, observed in zip(arrays, observed_records):
        if observed["id"] == record["id"]:
            if any(observed[key] != record[key] for key in ("label", "group", "size")):
                raise ValueError(f"Sample metadata differs from the manifest: {record['id']}")
            break
    else:
        raise ValueError(f"Saved sample was not returned by the reader: {record['id']}")

    csi = baseline.execute_pipeline(csi, PREFIX, dataset=dataset)
    if condition in CALIBRATION:
        csi = baseline.execute_pipeline(csi, CALIBRATION[condition], dataset=dataset)
    elif condition != "no_calibration":
        csi = apply_detrend(csi, condition)
    csi = baseline.execute_pipeline(csi, INTERPOLATION, dataset=dataset)
    data = baseline.normalize_amplitude(csi, method="z-score", return_phase_channels=True)
    data = baseline.resize_csi_to_fixed_length([data], target_length=padding_length)[0]
    data = data.astype(np.float32, copy=False)
    if not np.isfinite(data).all():
        raise ValueError(f"Nonfinite preprocessed input for {condition}: {record['id']}")
    return data


def preprocess(protocol, baseline, condition, padding_length, work, workers):
    worker = partial(preprocess_record, dataset=baseline.DATASET_NAME,
                     condition=condition, padding_length=padding_length)

    def store(samples):
        first = next(samples)
        data = np.lib.format.open_memmap(work / "preprocessed.npy", mode="w+",
                                        dtype=first.dtype, shape=(len(protocol.records), *first.shape))
        data[0] = first
        for index, sample in enumerate(samples, start=1):
            if sample.shape != first.shape:
                raise ValueError(f"Preprocessed shape differs: {protocol.records[index]['id']}")
            data[index] = sample
            if (index + 1) % 500 == 0 or index + 1 == len(protocol.records):
                print(f"Preprocessed {index + 1}/{len(protocol.records)}", flush=True)
        data.flush()
        return data

    if workers == 1:
        return store(map(worker, protocol.records))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=baseline.initialize_worker) as executor:
        return store(baseline.ordered_parallel_map(executor, worker, protocol.records))


def load_results(path, protocol_digest, previous_layouts=()):
    results = {key: {} for key in ROW_KEYS}
    if not path.exists():
        return results
    layouts = {protocol_digest: set(ROW_KEYS)}
    for previous_digest, previous_rows in previous_layouts:
        layouts[previous_digest] = set(previous_rows)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(CSV_COLUMNS):
            raise ValueError(f"Unexpected results columns: {path}")
        rows = list(reader)
    saved_digests = {row["protocol_digest"] for row in rows}
    if len(saved_digests) != 1 or not saved_digests.issubset(layouts):
        raise ValueError(f"CSV does not match this experiment protocol: {path}")
    saved_digest, = saved_digests
    records = {(row["condition"], row["dataset"], row["model"]): row for row in rows}
    if len(records) != len(rows) or records.keys() != layouts[saved_digest]:
        raise ValueError(f"CSV experiment rows do not match its protocol: {path}")
    # A matching previous layout can resume the conditions common to both experiments.
    for key in results.keys() & records.keys():
        row = records[key]
        for seed, column in SEED_COLUMNS.items():
            if row[column]:
                accuracy = float(row[column])
                if not math.isfinite(accuracy) or not 0 <= accuracy <= 100:
                    raise ValueError(f"Invalid accuracy for {key}, seed={seed}: {accuracy}")
                results[key][seed] = accuracy
    return results


def write_results(path, results, protocol_digest):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", suffix=".tmp",
                                dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            writer = csv.writer(stream)
            writer.writerow(CSV_COLUMNS)
            for condition, dataset, model in ROW_KEYS:
                scores = results[(condition, dataset, model)]
                complete = len(scores) == len(SEEDS)
                writer.writerow((condition, dataset, model, *(scores.get(seed) for seed in SEEDS),
                                 len(scores), statistics.mean(scores.values()) if complete else None,
                                 statistics.stdev(scores.values()) if complete else None,
                                 protocol_digest))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def train_run(data, protocol, baseline, model_name, seed, params, device, work):
    import torch
    from torch.utils.data import DataLoader, Subset

    baseline.set_seed(seed)
    inputs = baseline.CSIDataset(data, protocol.labels, dataset_name=baseline.DATASET_NAME,
                                 pipeline_steps=NORMALIZATION)
    loaders = tuple(
        DataLoader(Subset(inputs, indices), batch_size=params["batch"], shuffle=part == 0,
                   generator=torch.Generator().manual_seed(seed), num_workers=0)
        for part, indices in enumerate(protocol.indices[seed])
    )
    classes = len(protocol.classes)
    model = baseline.create_model(model_name, num_classes=classes, input_shape=data.shape[1:]).to(device)
    checkpoint, _ = baseline.train_registered_model(model, device, loaders, params, work)
    _, accuracy, _ = baseline.evaluate_checkpoint(model, device, loaders[2], checkpoint, classes)
    return float(accuracy) * 100


def run(protocols, workers, device, work_dir):
    baselines = {dataset: baseline_module(dataset) for dataset in DATASETS}
    params = {dataset: baseline.load_params(dataset) for dataset, baseline in baselines.items()}
    protocol_config = {
        "version": 1,
        "rows": ROW_KEYS,
        "splits": {name: protocol.split_digests for name, protocol in protocols.items()},
        "params": params,
        "prefix": PREFIX,
        "interpolation": INTERPOLATION,
        "normalization": NORMALIZATION,
        "fit_window": FIT_WINDOW,
        "slope_tolerance": SLOPE_TOLERANCE,
    }
    protocol_digest = digest(protocol_config)
    previous_layouts = []
    for added_condition in (SHARED_FULL_SEQUENCE, INDEPENDENT_FULL_SEQUENCE):
        previous_rows = tuple(key for key in ROW_KEYS if key[0] != added_condition)
        previous_digest = digest({**protocol_config, "rows": previous_rows})
        previous_layouts.append((previous_digest, previous_rows))
    results = load_results(RESULTS, protocol_digest, previous_layouts)
    work_dir.mkdir(parents=True, exist_ok=True)
    for dataset, (_, _, _, models) in DATASETS.items():
        baseline = baselines[dataset]
        protocol = protocols[dataset]
        for condition in CONDITIONS:
            pending = [(model, seed) for model in models for seed in SEEDS
                       if seed not in results[(condition, dataset, model)]]
            if not pending:
                continue
            print(f"{dataset} | {condition} | {len(pending)} training runs left", flush=True)
            with TemporaryDirectory(prefix=".robust-phase-", dir=work_dir) as temporary:
                work = Path(temporary)
                data = None
                try:
                    data = preprocess(protocol, baseline, condition, params[dataset]["padding_length"], work, workers)
                    for model, seed in pending:
                        print(f"{dataset} | {condition} | {model} | seed={seed}", flush=True)
                        accuracy = train_run(data, protocol, baseline, model, seed, params[dataset], device, work)
                        results[(condition, dataset, model)][seed] = accuracy
                        write_results(RESULTS, results, protocol_digest)
                except BaseException as error:
                    # Release arrays held by failed call frames before Windows removes the mmap file.
                    traceback.clear_frames(error.__traceback__)
                    raise
                finally:
                    del data
    print(RESULTS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate saved splits and local file sizes")
    parser.add_argument("--workers", type=int, default=16, help="Number of preprocessing workers")
    parser.add_argument("--device", help="Training device (default: cuda:0 if available, otherwise cpu)")
    parser.add_argument("--work-dir", type=Path, default=Path(gettempdir()),
                        help="Temporary preprocessing storage (default: system temp directory)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")

    protocols = {dataset: load_protocol(dataset) for dataset in DATASETS}
    if args.check:
        for dataset, protocol in protocols.items():
            print(f"{dataset} | {len(protocol.records)} samples | {DATASETS[dataset][3]}")
            for seed, indices in protocol.indices.items():
                print(f"  seed={seed} | train/validation/test={tuple(map(len, indices))}")
        print(f"{len(ROW_KEYS)} groups | {len(ROW_KEYS) * len(SEEDS)} training runs")
        return

    import torch
    from filelock import FileLock

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and (not torch.cuda.is_available()
            or (device.index is not None and device.index >= torch.cuda.device_count())):
        parser.error(f"CUDA device unavailable: {device}")
    lock_path = Path(gettempdir()) / f"robust-phase-{digest(str(RESULTS.resolve()))}.lock"
    with FileLock(str(lock_path), timeout=0):
        run(protocols, args.workers, device, args.work_dir)


if __name__ == "__main__":
    main()
