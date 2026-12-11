"""Measure adjacent-subcarrier phase distortion and save Widar/Gait plots and CSV statistics."""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np


TEST_DIR = Path(__file__).resolve().parent
ROOT = TEST_DIR.parents[1]
SOURCE = ROOT / "SDP-Sensing-Data-Protocol-for-Scalable-Wireless-Sensing-main" / "src"
OUTPUT = TEST_DIR / "results" / "phase_diff"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SOURCE))

from ablation.test3.robust_phase_ablation import INDEPENDENT_FULL_SEQUENCE, SHARED_FULL_SEQUENCE, apply_detrend
from wsdp import readers
from wsdp.algorithms.phase import robust_phase_sanitization


DATASETS = {
    "Widar": ("widar", ROOT / "datasets" / "widar3.0", ROOT / "test_widar3.0" / "splits" / "samples.json"),
    "Gait": ("gait", ROOT / "datasets" / "gait", ROOT / "test_gait" / "splits" / "samples.json"),
}
CONDITIONS = {
    "common_only": "Common phase\nonly",
    "detrend_first50_only": "Independent\nFirst 50 frames",
    "robust_first50": "Original\nRobust",
    "robust_shared_first50": "Shared slope\nFirst 50 frames",
    INDEPENDENT_FULL_SEQUENCE: "Independent\nFull sequence",
    SHARED_FULL_SEQUENCE: "Shared slope\nFull sequence",
}
SEED = 42
DRAW_SIZE = 180
DIAGNOSTIC_SIZE = 64
BOOTSTRAP_REPEATS = 10_000


def select_records(manifest_path, dataset):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["dataset"] != dataset:
        raise ValueError(f"Expected a {dataset} sample manifest: {manifest_path}")

    buckets = defaultdict(list)
    for record in manifest["samples"]:
        buckets[record["label"]].append(record)
    rng = np.random.default_rng(SEED)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    selected = []
    labels = sorted(buckets, key=str)
    while len(selected) < DRAW_SIZE:
        available = [label for label in labels if buckets[label]]
        if not available:
            raise ValueError(f"Fewer than {DRAW_SIZE} samples in {manifest_path}")
        for label in available[:DRAW_SIZE - len(selected)]:
            selected.append(buckets[label].pop())
    return selected[:DIAGNOSTIC_SIZE]


def read_csi(record, dataset, data_dir):
    relative, sample_number = record["id"].rsplit("#", 1)
    path = data_dir / relative
    if path.stat().st_size != record["size"]:
        raise ValueError(f"Sample size differs from the manifest: {path}")
    reader = readers.get_reader_class(dataset)()
    if not reader.sniff(str(path)):
        raise ValueError(f"Unexpected CSI format: {path}")
    loaded = reader.read_file(str(path))
    samples = loaded if isinstance(loaded, list) else [loaded]
    sample = samples[int(sample_number)]
    frames = sorted(sample.frames, key=lambda frame: frame.timestamp)
    if len(frames) < 2:
        raise ValueError(f"Sample has fewer than two frames: {record['id']}")
    csi = np.stack([frame.csi_array for frame in frames])
    if csi.ndim == 2:
        csi = csi[..., None]
    if csi.ndim != 3 or csi.shape[1] < 2 or not np.iscomplexobj(csi) or not np.isfinite(csi).all():
        raise ValueError(f"Expected finite complex CSI with adjacent subcarriers: {record['id']}")
    return csi


def first_window_slopes(phase):
    left, right = np.triu_indices(min(len(phase), 50), k=1)
    slopes = (phase[right] - phase[left]) / (right - left)[:, None, None]
    return np.median(slopes, axis=0)


def adjacent_phase(csi):
    return np.angle(csi[:, 1:, :] * np.conj(csi[:, :-1, :]))


def diagnose(csi):
    """Measure wrapped phase differences and rotations in the final quarter of each sample."""
    phase = np.unwrap(np.angle(csi), axis=0).astype(np.float64, copy=False)
    centered = phase - np.median(phase, axis=1, keepdims=True)
    independent = first_window_slopes(phase)
    shared = np.median(first_window_slopes(centered), axis=0, keepdims=True)

    start = len(csi) - max(1, len(csi) // 4)
    times = np.arange(start, len(csi), dtype=np.float64)[:, None, None]
    amplitude = np.abs(csi[start:])

    def reconstruct(late_phase):
        return (amplitude * np.exp(1j * late_phase)).astype(csi.dtype, copy=False)

    conditions = {
        "common_only": reconstruct(centered[start:]),
        "detrend_first50_only": reconstruct(phase[start:] - times * independent),
        "robust_first50": robust_phase_sanitization(csi)[start:],
        "robust_shared_first50": reconstruct(centered[start:] - times * shared),
        INDEPENDENT_FULL_SEQUENCE: apply_detrend(csi, INDEPENDENT_FULL_SEQUENCE)[start:],
        SHARED_FULL_SEQUENCE: apply_detrend(csi, SHARED_FULL_SEQUENCE)[start:],
    }
    reference = adjacent_phase(conditions["common_only"])
    metrics = []
    for name in CONDITIONS:
        adjacent = adjacent_phase(conditions[name])
        rotation = np.abs(np.angle(np.exp(1j * (adjacent - reference))))
        mean_abs_phase_diff = np.mean(np.abs(adjacent))
        rotation_fraction = np.mean(rotation > np.pi / 2)
        metrics.append((mean_abs_phase_diff, rotation_fraction))
    return np.asarray(metrics, dtype=np.float64)


def diagnose_record(record, dataset, data_dir):
    return diagnose(read_csi(record, dataset, data_dir))


def measure_datasets(workers):
    measurements = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        for name, (dataset, data_dir, manifest) in DATASETS.items():
            records = select_records(manifest, dataset)
            worker = partial(diagnose_record, dataset=dataset, data_dir=data_dir)
            print(f"{name} | {data_dir} | {len(records)} diagnostic samples", flush=True)
            values = []
            for index, metrics in enumerate(pool.map(worker, records), 1):
                values.append(metrics)
                if index % 16 == 0 or index == len(records):
                    print(f"  {name}: {index}/{len(records)} diagnosed", flush=True)
            measurements[name] = np.stack(values)
    return measurements


def summarize(measurements):
    """Use an equal-weight sample mean and percentile bootstrap confidence interval."""
    summary = {name: np.empty((len(CONDITIONS), 2, 3)) for name in measurements}
    # Preserve the bootstrap draws used before adding the full-sequence conditions.
    first_full_sequence = tuple(CONDITIONS).index(INDEPENDENT_FULL_SEQUENCE)
    order = [(name, condition) for name in measurements for condition in range(first_full_sequence)]
    order.extend((name, condition) for condition in range(first_full_sequence, len(CONDITIONS))
                 for name in measurements)
    seed = SEED
    for name, condition in order:
        for metric in range(2):
            values = measurements[name][:, condition, metric]
            rng = np.random.default_rng(seed)
            boot_means = rng.choice(values, (BOOTSTRAP_REPEATS, len(values))).mean(axis=1)
            low, high = np.quantile(boot_means, (0.025, 0.975))
            summary[name][condition, metric] = values.mean(), low, high
            seed += 1
    return summary


def write_summary_csv(summary, sample_counts):
    path = OUTPUT.with_suffix(".csv")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "dataset",
            "condition",
            "n_samples",
            "mean_abs_adjacent_phase_diff_rad",
            "mean_abs_adjacent_phase_diff_ci95_low_rad",
            "mean_abs_adjacent_phase_diff_ci95_high_rad",
            "additional_rotation_gt_90_deg_pct",
            "additional_rotation_gt_90_deg_ci95_low_pct",
            "additional_rotation_gt_90_deg_ci95_high_pct",
        ])
        for name, estimates in summary.items():
            for condition, (phase_diff, rotation) in zip(CONDITIONS, estimates):
                writer.writerow([name, condition, sample_counts[name], *phase_diff, *(100 * rotation)])
    print(path)


def axis_ranges(estimates, lower, upper, padding):
    """Break the axis only in a gap between complete confidence intervals."""
    intervals = estimates.reshape(-1, 3)
    low = intervals.min(axis=1)
    high = intervals.max(axis=1)
    order = np.argsort(low)
    lower_edges = np.maximum.accumulate(high[order])[:-1]
    upper_edges = low[order][1:]
    split = np.argmax(upper_edges - lower_edges)
    end, start = lower_edges[split], upper_edges[split]
    floor = min(lower[0], low.min() - padding)
    ceiling = max(upper[1], high.max() + padding)
    if start - end <= 2 * padding:
        return ((floor, ceiling),)

    lower_top = max(lower[1], end + padding)
    upper_bottom = min(upper[0], start - padding)
    if lower_top >= upper_bottom:
        lower_top, upper_bottom = end + padding, start - padding
    return (floor, lower_top), (upper_bottom, ceiling)


def style_axes(ax, limits, tick_step):
    from matplotlib.ticker import MultipleLocator

    ax.set_ylim(limits)
    ax.yaxis.set_major_locator(MultipleLocator(tick_step))
    ax.grid(axis="y", color="#A6A6A6", linewidth=0.75, linestyle="--")
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=3.5, width=0.75, color="#555555")
    for spine in ax.spines.values():
        spine.set_color("#555555")
        spine.set_linewidth(0.8)


def draw_intervals(ax, estimates, positions, color):
    from matplotlib.patches import Rectangle

    width = 0.28
    for x, (mean, low, high) in zip(positions, estimates):
        ax.add_patch(Rectangle((x - width / 2, low), width, high - low,
                               facecolor=color, edgecolor="#505050", linewidth=0.85, zorder=3))
        ax.hlines(mean, x - width / 2, x + width / 2, color="#505050", linewidth=0.75, zorder=4)
    ax.plot(positions, estimates[:, 0], "o", color="#C73236", markeredgecolor="white",
            markersize=3.5, markeredgewidth=0.6, linestyle="none", zorder=5)


def render(summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colors = {"Widar": "#D9D9D9", "Gait": "#9DDDEF"}
    offsets = {"Widar": -0.17, "Gait": 0.17}
    panels = (
        ("(b)", r"Mean $|\mathrm{wrap}(\Delta\phi_{\mathrm{adj}})|$ (rad)", 1,
         (0.73, 0.92), (1.27, 1.66), 0.2, 0.035),
        ("(c)", r"Additional rotation $>90^\circ$ (%)", 100,
         (-2.3, 5), (33, 53), 10, 1.4),
    )
    positions = np.arange(len(CONDITIONS))
    styles = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 11,
              "pdf.fonttype": 42, "axes.unicode_minus": False}
    with plt.rc_context(styles):
        fig = plt.figure(figsize=(13.8, 3.1))
        grid = fig.add_gridspec(2, 2, height_ratios=(2.15, 1), hspace=0.17, wspace=0.34,
                               left=0.09, right=0.985, bottom=0.29, top=0.85)
        for metric, (letter, ylabel, scale, lower, upper, tick_step, padding) in enumerate(panels):
            estimates = scale * np.stack([values[:, metric, :] for values in summary.values()])
            ranges = axis_ranges(estimates, lower, upper, padding)
            if len(ranges) == 2:
                top = fig.add_subplot(grid[0, metric])
                bottom = fig.add_subplot(grid[1, metric], sharex=top)
                axes = (top, bottom)
                top.spines["bottom"].set_visible(False)
                bottom.spines["top"].set_visible(False)
                top.tick_params(axis="x", bottom=False, labelbottom=False)
                slash = dict(marker=[(-1, -0.25), (1, 0.25)], markersize=7, markeredgewidth=0.8,
                             markeredgecolor="#555555", linestyle="none", clip_on=False)
                top.plot([0, 1], [0, 0], transform=top.transAxes, **slash)
                bottom.plot([0, 1], [1, 1], transform=bottom.transAxes, **slash)
            else:
                bottom = fig.add_subplot(grid[:, metric])
                axes = (bottom,)

            for ax, limits in zip(axes, reversed(ranges)):
                style_axes(ax, limits, tick_step)
            bottom.set_xlim(-0.55, len(CONDITIONS) - 0.45)
            bottom.set_xticks(positions, list(CONDITIONS.values()), fontsize=10)
            bottom.tick_params(axis="x", pad=5)

            for name, values in summary.items():
                for ax in axes:
                    draw_intervals(ax, scale * values[:, metric, :], positions + offsets[name], colors[name])

            anchor = axes[0].get_position()
            mid_y = (anchor.y1 + bottom.get_position().y0) / 2
            fig.text(anchor.x0 - 0.041, mid_y, ylabel, rotation=90, ha="center", va="center", fontsize=11.5)
            fig.text(anchor.x0 - 0.080, anchor.y1 - 0.009, letter, ha="left", va="top",
                     fontsize=14, fontweight="bold")

        legend = [Patch(facecolor=color, edgecolor="#505050", label=name) for name, color in colors.items()]
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.54, 0.985), ncol=2,
                   frameon=False, handlelength=1.4, columnspacing=1.5)
        fig.text(0.54, 0.044, f"Dots show means and boxes show 95% bootstrap CIs  ·  "
                 f"Final quarter  ·  {DIAGNOSTIC_SIZE} samples per dataset",
                 ha="center", color="#555555", fontsize=10)

        for suffix in (".png", ".pdf"):
            path = OUTPUT.with_suffix(suffix)
            fig.savefig(path, dpi=400, facecolor="white")
            print(path)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, help="Number of CSI reader processes")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")

    measurements = measure_datasets(args.workers)
    summary = summarize(measurements)
    for name, estimates in summary.items():
        for condition, values in zip(CONDITIONS, estimates):
            jump, rotation = values[:, 0]
            print(f"{name} | {condition} | {jump:.4f} rad | {rotation:.2%} above 90°", flush=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    write_summary_csv(summary, {name: len(values) for name, values in measurements.items()})
    render(summary)


if __name__ == "__main__":
    main()
