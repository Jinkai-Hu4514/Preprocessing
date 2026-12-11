"""Plot the XRF55 bandpass sampling-rate correction and 50 Hz low-pass results."""

import csv
from pathlib import Path
from statistics import fmean, stdev, variance

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42

import matplotlib.pyplot as plt


TEST_DIR = Path(__file__).resolve().parent
RESULTS_DIR = TEST_DIR / "results"
OUTPUT = RESULTS_DIR / "xrf55_bandpass_vs_lowpass_200hz.png"
FULL_TEST_DIR = TEST_DIR.parents[1] / "test_xrf55"
FULL_TEST_COMBO = "bandpass_0.5-50+iqr+z-score+cubic15"
FULL_TEST_RUNS = {"resnet1d": "full_test", "that": "full_test_that"}
MODELS = {"resnet1d": "ResNet1D", "that": "THAT"}
SEEDS = (42, 727, 914)
CONDITIONS = (
    ("1000 Hz bandpass", "#F2C6A5"),
    ("200 Hz bandpass", "#DCDDDF"),
    ("200 Hz + 50 Hz low-pass", "#ADE8FB"),
)
INK = "#34383A"


def read_results(path: Path) -> dict[tuple[str, int], tuple[float, str]]:
    results = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["model"].casefold(), int(row["seed"])
            accuracy = float(row["test_acc"])
            split = row["split_digest"]
            if key in results or float(row["fs_hz"]) != 200 or not 0 <= accuracy <= 1 or not split:
                raise ValueError(f"Invalid or duplicate result for {key} in {path}")
            results[key] = 100 * accuracy, split
    if results.keys() != {(model, seed) for model in MODELS for seed in SEEDS}:
        raise ValueError(f"Expected both models and seeds {SEEDS} in {path}")
    return results


def read_full_test_bandpass() -> dict[tuple[str, int], tuple[float, str]]:
    results = {}
    for model, directory in FULL_TEST_RUNS.items():
        for seed in SEEDS:
            path = FULL_TEST_DIR / directory / f"result{seed}" / "xrf55_full_summary.csv"
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = [
                    row for row in csv.DictReader(stream)
                    if row["combo_name"] == FULL_TEST_COMBO
                    and row["model"].casefold() == model
                    and int(row["seed"]) == seed
                    and row["status"] == "ok"
                ]
            if len(rows) != 1:
                raise ValueError(f"Expected one successful {FULL_TEST_COMBO} result in {path}")
            accuracy = float(rows[0]["test_acc"])
            split = rows[0]["split_digest"]
            if not 0 <= accuracy <= 1 or not split:
                raise ValueError(f"Invalid full-test result in {path}")
            results[model, seed] = 100 * accuracy, split
    return results


def main() -> None:
    baseline = read_full_test_bandpass()
    bandpass = read_results(RESULTS_DIR / "xrf55_bandpass_200hz_accuracy.csv")
    lowpass = read_results(RESULTS_DIR / "xrf55_lowpass_200hz_accuracy.csv")
    if any(
        split != table[key][1]
        for key, (_, split) in baseline.items()
        for table in (bandpass, lowpass)
    ):
        raise ValueError("All three conditions must use the same split for each model and seed")

    figure, axis = plt.subplots(figsize=(8.6, 4.4))
    figure.subplots_adjust(left=0.11, right=0.97, top=0.83, bottom=0.19)
    figure.text(0.11, 0.92, "XRF55", color=INK, fontsize=15, fontweight="bold", va="center")

    offsets = (-0.245, 0, 0.245)
    highest_bracket = 0.0
    for index, model in enumerate(MODELS):
        means = []
        tops = []
        positions = [index + offset for offset in offsets]
        for table, (condition, color), x in zip((baseline, bandpass, lowpass), CONDITIONS, positions):
            values = [table[model, seed][0] for seed in SEEDS]
            mean, sd, sample_variance = fmean(values), stdev(values), variance(values)
            axis.bar(
                x, mean, width=0.215, color=color, edgecolor=INK, linewidth=0.9,
                yerr=sd, error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3},
                label=condition if index == 0 else None, zorder=3,
            )
            axis.annotate(
                f"{mean:.2f}%", (x, mean + sd), xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", color=INK, fontsize=10.5, fontweight="bold",
            )
            axis.text(
                x, 7, rf"$s^2 = {sample_variance:.3f}$",
                ha="center", va="center", color=INK, fontsize=9, zorder=4,
            )
            means.append(mean)
            tops.append(mean + sd)

        for pair_index, (left, right) in enumerate(zip(positions, positions[1:])):
            top = max(tops[pair_index:pair_index + 2]) + 12
            axis.plot(
                [left, left, right, right], [top - 2, top, top, top - 2],
                color=INK, linewidth=0.9, zorder=4,
            )
            change = means[pair_index + 1] - means[pair_index]
            change_label = "0.00" if abs(change) < 0.005 else f"{change:+.2f}"
            axis.annotate(
                f"{change_label} pp", ((left + right) / 2, top), xytext=(0, 3),
                textcoords="offset points", ha="center", va="bottom",
                color=INK, fontsize=11, fontweight="bold",
            )
            highest_bracket = max(highest_bracket, top)

    axis.set_xlim(-0.48, len(MODELS) - 0.52)
    axis.set_ylim(0, max(108, highest_bracket + 8))
    axis.set_yticks(range(0, 101, 20))
    axis.set_xticks(range(len(MODELS)), MODELS.values(), fontsize=11, fontweight="bold")
    axis.set_ylabel("Test accuracy (%)", fontsize=11, color=INK)
    axis.grid(axis="y", color="#E8EAEC", linewidth=0.8, zorder=0)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#74797B")
    axis.tick_params(axis="both", length=0, colors=INK, pad=7)
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="center right", bbox_to_anchor=(0.97, 0.92),
        ncols=3, frameon=False, fontsize=9.5, handlelength=1.35, borderaxespad=0,
    )
    figure.text(
        0.11, 0.055,
        r"IQR + z-score + cubic15. Error bars show sample SD ($n=3$). $s^2$ is sample variance (pp$^2$).",
        fontsize=8.8, color=INK,
    )
    for suffix in (".png", ".pdf"):
        path = OUTPUT.with_suffix(suffix)
        figure.savefig(path, dpi=300, facecolor="white")
        print(path)
    plt.close(figure)


if __name__ == "__main__":
    main()
