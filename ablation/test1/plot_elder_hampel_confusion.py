"""Plot the ElderAL Hampel ablation from the saved confusion and accuracy tables."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np


RESULTS_DIR = Path(__file__).resolve().parent / "results" / "elder_hampel_ablation"
MODELS = (("csitime", "CSI-Time"), ("resnet2d", "ResNet2D"))
WINDOWS = (0, 3, 5, 7, 11)
GREY = "#d9d9d9"
BLUE = "#9edcf0"
EDGE = "#303030"
CMAP = LinearSegmentedColormap.from_list(
    "hampel_blue", ["#f7fbff", "#d7eaf4", BLUE, "#4a91c2", "#174a83"],
)
PLOT_STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9, "axes.edgecolor": EDGE, "pdf.fonttype": 42,
}


def draw_model_axes(
    figure, grid, data, windows, classes, norm, *, show_class_axis_labels=True, annotation_size=8,
):
    matrices, means, deviations = data
    for index, (window, matrix) in enumerate(zip(windows, matrices, strict=True)):
        row, column = divmod(index, 3)
        axis = figure.add_subplot(grid[row, column])
        image = axis.imshow(matrix, cmap=CMAP, norm=norm, interpolation="nearest")
        condition = "No Hampel" if window == 0 else f"{window}-frame Hampel"
        axis.set_title(f"({chr(97 + index)}) {condition}")
        axis.set_xticks(range(len(classes)), classes, rotation=38, ha="right")
        axis.set_yticks(range(len(classes)), classes)
        if row == 1 and show_class_axis_labels:
            axis.set_xlabel("Predicted class")
        if column == 0 and show_class_axis_labels:
            axis.set_ylabel("True class")
        for (true_class, predicted_class), value in np.ndenumerate(matrix):
            if value >= 0.005:
                axis.text(
                    predicted_class, true_class, f"{value:.2f}", ha="center", va="center",
                    color="white" if value >= 0.55 else "#202020", fontsize=annotation_size,
                )

    accuracy = figure.add_subplot(grid[1, 2])
    accuracy.set_box_aspect(1)
    positions = np.arange(len(windows))
    means, deviations = means * 100, deviations * 100
    accuracy.bar(
        positions, means, yerr=deviations, color=[GREY] + [BLUE] * (len(windows) - 1),
        edgecolor=EDGE, linewidth=0.8, capsize=3, width=0.64,
        error_kw={"elinewidth": 0.9, "capthick": 0.9},
    )
    accuracy.set(
        title="(f) Test accuracy (mean ± SD)", xlabel="Hampel window (frames)",
        ylabel="Accuracy (%)", ylim=(0, max(100, float((means + deviations).max()) + 8)),
    )
    accuracy.set_xticks(positions, ["Off", *map(str, windows[1:])])
    accuracy.set_axisbelow(True)
    accuracy.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.3)
    for position, mean, deviation in zip(positions, means, deviations, strict=True):
        accuracy.text(
            position, mean + deviation + 2, f"{mean:.1f}%", ha="center", fontsize=annotation_size,
        )
    return image


def add_colorbar(figure, image, axis):
    figure.colorbar(image, cax=axis, ticks=np.linspace(0, 1, 6)).set_label(
        "Mean row-normalized proportion",
    )


def save_figure(figure, directory, name):
    for suffix in ("png", "pdf"):
        figure.savefig(directory / f"{name}.{suffix}", dpi=300, facecolor="white")
    plt.close(figure)


def plot_model(model, label, data, classes, directory):
    with plt.rc_context(PLOT_STYLE):
        figure = plt.figure(figsize=(13.7, 9.25), layout="constrained")
        grid = figure.add_gridspec(2, 4, width_ratios=(1, 1, 1, 0.045))
        figure.suptitle(label)
        image = draw_model_axes(figure, grid, data, WINDOWS, classes, Normalize(0, 1))
        add_colorbar(figure, image, figure.add_subplot(grid[:, 3]))
        save_figure(figure, directory, f"elder_hampel_confusion_{model}")


def load_results(directory):
    with np.load(directory / "confusion_matrices.npz", allow_pickle=False) as saved:
        windows = tuple(saved["window_frames"])
        classes = tuple(saved["class_names"])
        matrices = dict(zip(saved["models"], saved["mean_normalized"], strict=True))
    with (directory / "accuracy_summary.csv").open(encoding="utf-8-sig", newline="") as handle:
        accuracies = {
            (row["model"], int(row["full_window_frames"])):
                (float(row["mean_test_accuracy"]), float(row["sd_test_accuracy"]))
            for row in csv.DictReader(handle)
        }
    data = {}
    for model, _ in MODELS:
        means, deviations = np.asarray([accuracies[model, window] for window in windows]).T
        data[model] = matrices[model], means, deviations
    return data, windows, classes


def draw_combined(data, windows, classes):
    figure = plt.figure(figsize=(13.7, 18.5), layout="constrained")
    grid = figure.add_gridspec(len(MODELS), 2, width_ratios=(1, 0.012), hspace=0.03)
    norm = Normalize(0, 1)
    for index, (model, label) in enumerate(MODELS):
        panel = figure.add_subfigure(grid[index, 0])
        panel.suptitle(label, fontweight="bold")
        image = draw_model_axes(
            panel, panel.add_gridspec(2, 3), data[model], windows, classes, norm,
            show_class_axis_labels=False, annotation_size="medium",
        )
    add_colorbar(figure, image, figure.add_subplot(grid[:, 1]))
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR, help="Directory with the ablation results")
    directory = parser.parse_args().output_dir
    combined_style = {
        **PLOT_STYLE,
        "font.size": 15, "font.weight": "normal",
        "axes.titlesize": "medium", "axes.titleweight": "normal",
        "axes.labelsize": "medium", "axes.labelweight": "normal",
        "xtick.labelsize": "medium", "ytick.labelsize": "medium",
        "figure.titlesize": "medium",
    }
    with plt.rc_context(combined_style):
        figure = draw_combined(*load_results(directory))
        save_figure(figure, directory, "elder_hampel_confusion_combined")
    print(directory / "elder_hampel_confusion_combined.png")
    print(directory / "elder_hampel_confusion_combined.pdf")


if __name__ == "__main__":
    main()
