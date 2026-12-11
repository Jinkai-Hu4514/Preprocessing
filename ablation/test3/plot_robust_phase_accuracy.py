"""Plot grouped test accuracies for the seven phase calibration conditions in test3."""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


RESULTS = Path(__file__).resolve().parent / "results" / "robust_phase_accuracy.csv"
CONDITIONS = (
    ("no_calibration", "No\ncalibration"),
    ("linear_calibration", "Linear\ncalibration"),
    ("independent_detrend_first50", "Independent\nFirst 50 frames"),
    ("independent_detrend_full_sequence", "Independent\nFull sequence"),
    ("original_robust", "Original\nrobust"),
    ("shared_detrend_first50", "Shared\nFirst 50 frames"),
    ("shared_detrend_full_sequence", "Shared\nFull sequence"),
)
SERIES = (
    ("widar", "mlpmodel", "Widar 3.0 / MLP", "#DCDCDC"),
    ("widar", "ResNet1D", "Widar 3.0 / ResNet1D", "#E9A9A2"),
    ("gait", "mlpmodel", "Gait / MLP", "#9EDCF0"),
    ("gait", "WiFlexFormer", "Gait / WiFlexFormer", "#F3C6C1"),
)
N_SEEDS = 3
INK = "#333333"


def read_results(path):
    expected = {
        (condition, dataset, model)
        for condition, _ in CONDITIONS
        for dataset, model, _, _ in SERIES
    }
    results = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["condition"], row["dataset"], row["model"]
            if key not in expected or key in results:
                raise ValueError(f"Unexpected or duplicate result for {key} in {path}")
            if int(row["n_seeds"]) != N_SEEDS:
                raise ValueError(f"Expected {N_SEEDS} seeds for {key} in {path}")

            mean = float(row["mean_accuracy_pct"])
            sd = float(row["sd_accuracy_pp"])
            if not 0 <= mean <= 100 or not math.isfinite(sd) or sd < 0:
                raise ValueError(f"Invalid mean or standard deviation for {key} in {path}")
            results[key] = mean, sd

    missing = expected - results.keys()
    if missing:
        raise ValueError(f"Missing results in {path}: {sorted(missing)}")
    return results


def main():
    results = read_results(RESULTS)
    conditions, labels = zip(*CONDITIONS)
    positions = range(len(conditions))
    bar_width = 0.16
    bar_spacing = 0.20
    upper_limit = max(108, max(mean + sd for mean, sd in results.values()) + 8)

    with plt.rc_context({"font.family": "STIXGeneral", "font.size": 11, "pdf.fonttype": 42}):
        figure, axis = plt.subplots(figsize=(13.4, 4.4))
        figure.subplots_adjust(left=0.062, right=0.985, top=0.87, bottom=0.19)

        for index, (dataset, model, label, color) in enumerate(SERIES):
            offset = (index - (len(SERIES) - 1) / 2) * bar_spacing
            bar_positions = [position + offset for position in positions]
            means, deviations = zip(*(results[condition, dataset, model] for condition in conditions))
            axis.bar(
                bar_positions, means, width=bar_width, color=color, label=label,
                edgecolor="#555555", linewidth=0.8, yerr=deviations,
                error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 2.4},
            )
            for x, mean, sd in zip(bar_positions, means, deviations):
                axis.annotate(
                    f"{mean:.2f}", (x, mean + sd), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, fontweight="bold", color=INK,
                )

        axis.set_ylabel("Test accuracy (%)", fontsize=12, color=INK)
        axis.set_xlim(-0.55, len(conditions) - 0.45)
        axis.set_ylim(0, upper_limit)
        axis.set_xticks(positions, labels, fontsize=11)
        axis.set_yticks(range(0, 101, 20))
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#B7B7B7", linewidth=0.6, linestyle="--")
        axis.tick_params(axis="both", length=3, width=0.7, color="#555555", labelcolor=INK)
        for spine in axis.spines.values():
            spine.set(color="#555555", linewidth=0.75)
        axis.legend(
            loc="lower center", bbox_to_anchor=(0.5, 1.035), ncols=len(SERIES),
            frameon=False, handlelength=1.45, columnspacing=1.9, labelcolor=INK,
        )

        figure.text(
            0.524, 0.045, f"Bars show means across {N_SEEDS} seeds. Error bars show sample SD.",
            ha="center", color="#555555", fontsize=10,
        )
        for suffix in (".png", ".pdf"):
            path = RESULTS.with_suffix(suffix)
            figure.savefig(path, dpi=400, facecolor="white")
            print(path)
        plt.close(figure)


if __name__ == "__main__":
    main()
