"""Plot full-test accuracy pooled over preprocessing combinations and seeds."""

import csv
from itertools import product
from pathlib import Path
from statistics import fmean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


PLOT_DIR = Path(__file__).resolve().parent
SEEDS = (42, 727, 914)
MODEL_STYLES = (
    {"color": "#0072B2", "marker": "o", "linestyle": "-"},
    {"color": "#A74219", "marker": "s", "linestyle": "--"},
)
AMPLITUDE_STAGES = (
    ("Denoising", (
        ("wavelet", "Wavelet"),
        ("butterworth_o5_c0.3", "Butterworth"),
        ("savgol_w7_p3", "Savitzky-Golay"),
        ("bandpass_0.5-50", "Bandpass"),
        ("hampel_w5_s3", "Hampel"),
    )),
    ("Outlier handling", (("iqr", "IQR"), ("outlier_z-score", "Z-score"))),
    ("Normalization", (("z-score", "Z-score"), ("min-max", "Min-max"))),
)
PHASE_CALIBRATION_STAGE = (
    "Phase calibration",
    (("linear", "Linear"), ("polynomial_d3", "Polynomial"), ("stc", "STC"), ("robust", "Robust")),
)
DATASETS = {
    "elder": {
        "subcarriers": 64,
        "model_directories": {"CSITime": "full_test", "ResNet2D": "full_test_resnet2d"},
    },
    "widar": {
        "subcarriers": 15,
        "model_directories": {"mlpmodel": "full_test", "ResNet1D": "full_test_resnet1d"},
        "data_folder": "widar3.0",
        "phase_calibration": True,
    },
    "xrf55": {
        "subcarriers": 15,
        "model_directories": {"ResNet1D": "full_test", "THAT": "full_test_that"},
    },
    "gait": {
        "subcarriers": 15,
        "model_directories": {"mlpmodel": "full_test", "WiFlexFormer": "full_test_wiflexformer"},
        "phase_calibration": True,
    },
}


def read_scores(paths, model, seed, expected_combinations):
    scores = {}
    split = None
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                if row["model"].casefold() != model.casefold() or row["status"] != "ok":
                    continue
                combination = tuple(row["combo_name"].split("+"))
                if int(row["seed"]) != seed or combination in scores:
                    raise ValueError(f"Unexpected seed or duplicate result for {row['combo_name']} in {path}")
                accuracy = float(row["test_acc"])
                if not 0 <= accuracy <= 1:
                    raise ValueError(f"Invalid test accuracy for {row['combo_name']} in {path}: {accuracy}")

                row_split = row["split_digest"]
                if not row_split or (split is not None and row_split != split):
                    raise ValueError(f"Missing or inconsistent split for {row['combo_name']} in {path}")
                split = row_split
                scores[combination] = 100 * accuracy

    if scores.keys() != expected_combinations:
        missing = sorted(expected_combinations - scores.keys())
        extra = sorted(scores.keys() - expected_combinations)
        raise ValueError(f"Unexpected combination coverage for {model}, seed {seed}: missing={missing}, extra={extra}")
    return scores, split


def load_runs(dataset, model_directories, stages):
    data_dir = PLOT_DIR.parent / f"test_{dataset}"
    expected_combinations = set(product(*([key for key, _ in methods] for _, methods in stages)))
    runs_by_model = {model: [] for model in model_directories}
    for seed in SEEDS:
        shared_split = None
        for model, directory in model_directories.items():
            result_dir = data_dir / directory / f"result{seed}"
            combined = result_dir / f"{dataset}_full_summary.csv"
            paths = [combined] if combined.is_file() else sorted(result_dir.glob(f"{dataset}_full_*_summary.csv"))
            if not paths:
                raise FileNotFoundError(f"No full-test summaries in {result_dir}")
            scores, split = read_scores(paths, model, seed, expected_combinations)
            if shared_split is not None and shared_split != split:
                raise ValueError(f"Models use different data splits for seed {seed}: {result_dir}")
            shared_split = split
            runs_by_model[model].extend(scores.items())
    return runs_by_model


def summarize_stage(runs, stage_index, methods):
    summary = []
    for method, _ in methods:
        accuracies = [accuracy for combination, accuracy in runs if combination[stage_index] == method]
        # Pool all runs so SD captures variation across both backgrounds and seeds.
        summary.append((fmean(accuracies), stdev(accuracies)))
    return summary


def draw_accuracy_series(axes, stages, runs_by_model, model_styles, **errorbar_options):
    lower_bounds, upper_bounds = [], []
    summaries = []
    for stage_index, (axis, (_, methods)) in enumerate(zip(axes, stages, strict=True)):
        positions = range(len(methods))
        stage_summaries = []
        for series_index, (model, runs) in enumerate(runs_by_model.items()):
            offset = (series_index - 0.5) * 0.09
            summary = summarize_stage(runs, stage_index, methods)
            stage_summaries.append(summary)
            means, deviations = zip(*summary)
            lower_bounds.extend(mean - sd for mean, sd in zip(means, deviations))
            upper_bounds.extend(mean + sd for mean, sd in zip(means, deviations))
            lower_errors = [min(sd, mean) for mean, sd in summary]
            upper_errors = [min(sd, 100 - mean) for mean, sd in summary]

            axis.errorbar(
                [x + offset for x in positions], means, yerr=(lower_errors, upper_errors), label=model,
                zorder=3, **model_styles[series_index], **errorbar_options,
            )
        summaries.append(stage_summaries)
        axis.set_xticks(positions, [label for _, label in methods])
        axis.set_xlim(-0.45, len(methods) - 0.55)

    axes[0].yaxis.set_major_locator(MultipleLocator(10))
    lower, upper = min(lower_bounds), max(upper_bounds)
    axes[0].set_ylim(max(0, lower - 3), min(100, upper + 3))
    return summaries, lower, upper


def plot_accuracy(dataset_label, stages, runs_by_model):
    first_model, second_model = runs_by_model
    width_ratios = [len(methods) for _, methods in stages]
    figure_width = 1.5 + 0.9 * sum(width_ratios)
    figure, axes = plt.subplots(1, len(stages), figsize=(figure_width, 3.7), sharey=True, width_ratios=width_ratios)
    figure.subplots_adjust(left=0.057, right=0.985, bottom=0.27, top=0.73, wspace=0.13)
    figure.text(0.057, 0.967, f"{dataset_label} full-test accuracy", fontsize=17, weight="bold", va="top")
    figure.text(
        0.057, 0.888, "Mean ± sample SD across all other algorithm combinations and seeds 42, 727, and 914",
        fontsize=9, color="#475569", va="top",
    )
    figure.supylabel("Test accuracy (%)", x=0.016, y=0.50, fontsize=10)

    summaries, lower, upper = draw_accuracy_series(
        axes, stages, runs_by_model, MODEL_STYLES,
        linewidth=1.7, markersize=5.5, elinewidth=1.05, capsize=3,
    )
    for stage_index, (axis, (title, methods), stage_summaries) in enumerate(zip(axes, stages, summaries)):
        for series_index, summary in enumerate(stage_summaries):
            for x, (mean, sd) in enumerate(summary):
                axis.text(
                    x, -0.20 - series_index * 0.115, f"{mean:.2f} ± {sd:.2f}",
                    transform=axis.get_xaxis_transform(), ha="center", va="center",
                    color=MODEL_STYLES[series_index]["color"], fontsize=7.8,
                )

        runs_per_method = len(runs_by_model[first_model]) // len(methods)
        axis.set_title(f"({chr(ord('a') + stage_index)}) {title}", loc="left", fontsize=10, weight="bold", pad=17)
        axis.text(
            0, 1.032, f"{runs_per_method} runs per method / model", transform=axis.transAxes,
            fontsize=7.8, color="#475569", va="bottom",
        )
        axis.tick_params(axis="x", length=0, labelsize=8.4, pad=5)
        axis.tick_params(axis="y", length=0, labelsize=8.4, pad=5)
        axis.grid(axis="y", color="#e1e8ed", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#9aabb7")

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="upper right", bbox_to_anchor=(0.985, 0.946),
        ncols=2, frameon=False, borderaxespad=0, fontsize=9.5,
    )
    footer = f"Values below each method show {first_model} on the first row and {second_model} on the second."
    if lower < 0 or upper > 100:
        footer += " Error bars are capped at 0% and 100%."
    figure.text(0.057, 0.063, footer, fontsize=8.7, color="#475569")
    return figure


def load_full_test(dataset, subcarriers, model_directories, *, data_folder=None, phase_calibration=False):
    interpolation = tuple(
        (f"{method}{subcarriers}", method.title())
        for method in ("linear", "cubic", "nearest", "decimate")
    )
    stages = AMPLITUDE_STAGES
    if phase_calibration:
        stages = (*stages[:2], PHASE_CALIBRATION_STAGE, stages[2])
    stages = (*stages, ("Subcarrier interpolation", interpolation))
    runs_by_model = {
        "MLP" if model == "mlpmodel" else model: runs
        for model, runs in load_runs(data_folder or dataset, model_directories, stages).items()
    }
    return stages, runs_by_model


def plot_full_test(dataset, dataset_label, subcarriers, model_directories, *, data_folder=None, phase_calibration=False):
    stages, runs_by_model = load_full_test(
        dataset, subcarriers, model_directories, data_folder=data_folder, phase_calibration=phase_calibration,
    )
    result_dir = PLOT_DIR / "results" / f"{dataset}_result"
    result_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        figure = plot_accuracy(dataset_label, stages, runs_by_model)
        for suffix in ("png", "pdf"):
            path = result_dir / f"{dataset}_full.{suffix}"
            figure.savefig(path, dpi=220)
            print(path)
        plt.close(figure)
