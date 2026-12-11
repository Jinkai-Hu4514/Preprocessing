"""Run only the fixed-duration ElderAL Hampel condition on the existing splits."""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

if __package__:
    from . import elder_hampel_confusion_ablation as baseline
else:
    import elder_hampel_confusion_ablation as baseline


RESULTS_DIR = baseline.SCRIPT_DIR / "results" / "elder_hampel_fixed"
REFERENCE_FRAMES = 11
SECONDS_PER_MICROSECOND = 1e-6
PROTOCOL_VERSION = 1


def matched_window_microseconds(samples, train_indices, half_window):
    """Take the median of the per-record median spans of the original frame windows."""
    sample_spans = []
    for index in train_indices:
        _, timestamps = samples[index]
        centers = np.arange(len(timestamps))
        first = np.maximum(0, centers - half_window)
        last = np.minimum(len(timestamps) - 1, centers + half_window)
        sample_spans.append(np.median(timestamps[last] - timestamps[first]))
    duration = float(np.median(sample_spans))
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("The training split has no positive median reference-window span")
    return duration


def fixed_time_hampel(csi, timestamps, duration_us, n_sigma):
    """Filter CSI channels using sorted timestamps and a duration in microseconds."""
    radius = duration_us / 2
    first = np.searchsorted(timestamps, timestamps - radius, side="left")
    stop = np.searchsorted(timestamps, timestamps + radius, side="right")
    filtered = csi.copy()
    for index, (start, end) in enumerate(zip(first, stop)):
        if end - start < 3:
            continue
        window = csi[start:end]
        median = np.median(window, axis=0)
        mad = np.median(np.abs(window - median), axis=0)
        flagged = np.abs(csi[index] - median) > n_sigma * 1.4826 * mad
        filtered[index] = np.where(flagged, median, csi[index])
    return filtered


def preprocess_sample(sample, duration_us, n_sigma, steps, padding_length):
    csi, timestamps = sample
    filtered = fixed_time_hampel(csi, timestamps, duration_us, n_sigma)
    return baseline.preprocess(filtered, steps, padding_length)


def save_results(directory, results, windows_seconds):
    with TemporaryDirectory(dir=directory) as temp:
        by_seed = Path(temp) / "fixed_time_accuracy_by_seed.csv"
        summary = Path(temp) / "fixed_time_accuracy_summary.csv"
        with by_seed.open("w", encoding="utf-8", newline="") as run_file, summary.open(
            "w", encoding="utf-8", newline="",
        ) as summary_file:
            runs = csv.writer(run_file)
            summaries = csv.writer(summary_file)
            runs.writerow([
                "model", "seed", "window_seconds", "test_accuracy", "best_val_accuracy", "best_epoch",
            ])
            summaries.writerow(["model", "seed_count", "mean_test_accuracy", "sd_test_accuracy"])
            for model, _ in baseline.MODELS:
                accuracies = []
                for seed in baseline.SEEDS:
                    result = results[model, seed]
                    accuracy = float(np.mean(result.truth == result.predicted))
                    accuracies.append(accuracy)
                    runs.writerow([
                        model, seed, windows_seconds[seed], accuracy,
                        result.best_val_accuracy, result.best_epoch,
                    ])
                summaries.writerow([
                    model, len(accuracies), np.mean(accuracies), np.std(accuracies, ddof=1),
                ])
        by_seed.replace(directory / by_seed.name)
        summary.replace(directory / summary.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=baseline.DATA_DIR, help="ElderAL raw CSV directory")
    parser.add_argument("--split-dir", type=Path, default=baseline.SPLIT_DIR, help="Directory with the existing splits")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR, help="Fixed-duration results directory")
    parser.add_argument("--device", default="cuda:0", help="Training device, for example cuda:0 or cpu")
    parser.add_argument("--workers", type=int, default=4, help="Worker processes for reading and preprocessing")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and (
        not torch.cuda.is_available()
        or (device.index is not None and device.index >= torch.cuda.device_count())
    ):
        parser.error(f"CUDA device unavailable: {device}")

    data_dir = args.data_dir.expanduser().resolve()
    if not data_dir.is_dir():
        parser.error(f"ElderAL data directory does not exist: {data_dir}")
    directory = args.output_dir.expanduser().resolve()
    samples, labels, splits, split_digests = baseline.load_splits(args.split_dir.expanduser())
    params = baseline.load_params(baseline.DATASET)
    steps = baseline.pipeline_for(0)
    reference = baseline.pipeline_for(REFERENCE_FRAMES)["denoise"]
    results = {}
    windows_seconds = {}
    directory.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        print(f"Reading {len(samples)} ElderAL samples with timestamps", flush=True)
        read = partial(baseline.read_sample, data_dir=data_dir, with_timestamps=True)
        raw = list(pool.map(read, samples, chunksize=8))
        for seed in baseline.SEEDS:
            indices = splits[seed]
            duration_us = matched_window_microseconds(raw, indices[0], reference["window_size"])
            windows_seconds[seed] = duration_us * SECONDS_PER_MICROSECOND
            print(f"Seed {seed}: fixed Hampel window = {windows_seconds[seed]:.6f} s", flush=True)
            pending = []
            for model, _ in baseline.MODELS:
                run_dir = directory / "runs" / model / "fixed_time" / f"seed_{seed}"
                signature = baseline.digest({
                    "protocol": PROTOCOL_VERSION, "training_protocol": baseline.PROTOCOL_VERSION,
                    "model": model, "seed": seed, "data_dir": str(data_dir),
                    "duration_us": duration_us, "reference": reference, "steps": steps,
                    "params": params, "split": split_digests[seed],
                })
                test = indices[2]
                saved = baseline.completed_prediction(run_dir, signature, test, labels[test])
                if saved is None:
                    pending.append((model, run_dir, signature))
                else:
                    results[model, seed] = saved
            if not pending:
                continue

            process = partial(
                preprocess_sample, duration_us=duration_us, n_sigma=reference["n_sigma"],
                steps=steps, padding_length=params["padding_length"],
            )
            processed = np.stack(list(pool.map(process, raw, chunksize=4)))
            dataset = baseline.CSIDataset(processed, labels, dataset_name=baseline.DATASET, pipeline_steps=steps)
            del processed
            for model, run_dir, signature in pending:
                results[model, seed] = baseline.run_condition(
                    model, seed, dataset, indices, params, device, run_dir, signature, samples, labels,
                )
            del dataset

    save_results(directory, results, windows_seconds)
    print(f"Results written to {directory}", flush=True)


if __name__ == "__main__":
    main()
