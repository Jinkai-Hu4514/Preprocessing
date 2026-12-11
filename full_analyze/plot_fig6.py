"""Plot individual and combined Fig. 6 comparisons from 02_algorithm_effects.csv.

Run with `python full_analyze/plot_fig6.py`. Arial is required.
"""

import csv
from math import floor
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

from matplotlib import font_manager, pyplot as plt
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator


RESULT_DIR = Path(__file__).resolve().parent / "results" / "analyze"
SOURCE = RESULT_DIR / "02_algorithm_effects.csv"
PANEL_SIZE = (114 / 25.4, 3.05)

BLUE = "#426B86"
CLAY = "#9B614C"
GREEN = "#567761"
PURPLE = "#846781"
INK = "#303337"
NONE_STYLE = (0, (4, 2))
OVERALL_STYLE = (0, (1, 2))
ACCURACY_FIELDS = (
    "mean_accuracy_pct",
    "raw_mean_accuracy_pct",
    "category_mean_accuracy_pct",
)

ALGORITHMS = {
    "Denoising": ("Wavelet", "Butterworth", "Savitzky-Golay", "Bandpass", "Hampel"),
    "Phase calibration": ("Linear", "Polynomial", "STC", "Robust"),
}

FIGURES = (
    (
        "fig6_elder",
        "Elder",
        "Denoising",
        (("CSITime", BLUE, "o"), ("ResNet2D", CLAY, "s")),
    ),
    (
        "fig6_xrf55",
        "XRF55",
        "Denoising",
        (("ResNet1D", GREEN, "^"), ("THAT", PURPLE, "D")),
    ),
    (
        "fig6_gait",
        "Gait",
        "Phase calibration",
        (("MLP", BLUE, "o"), ("WiFlexFormer", CLAY, "s")),
    ),
    (
        "fig6_widar",
        "Widar 3.0",
        "Phase calibration",
        (("MLP", PURPLE, "D"), ("ResNet1D", GREEN, "^")),
    ),
)


class HandlerPairedLines(HandlerBase):
    """Draw both model reference lines in a single legend entry."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height,
                       fontsize, trans):
        center = (height - ydescent) / 2
        gap = height * 0.30
        x = [-xdescent, width - xdescent]
        artists = []
        for source, y in zip(orig_handle, (center + gap, center - gap)):
            line = Line2D(x, [y, y])
            self.update_prop(line, source, legend)
            line.set_transform(trans)
            artists.append(line)
        return artists


def read_results():
    with SOURCE.open(encoding="utf-8-sig", newline="") as handle:
        return {
            (row["dataset"], row["model"], row["preprocessing"], row["algorithm"]):
            tuple(float(row[field]) for field in ACCURACY_FIELDS)
            for row in csv.DictReader(handle)
        }


def draw_comparison(fig, results, y_min, dataset, stage, models):
    ax = fig.subplots()
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.17, top=0.815)
    algorithms = ALGORITHMS[stage]
    positions = range(len(algorithms))
    name = "ElderAL" if dataset == "Elder" else dataset
    model_handles = []
    none_handles = []
    overall_handles = []

    for index, (model, color, marker) in enumerate(models):
        marginal, none, overall = zip(*(
            results[dataset, model, stage, algorithm] for algorithm in algorithms
        ))
        if len(set(none)) != 1 or len(set(overall)) != 1:
            raise ValueError(f"Inconsistent baselines for {dataset} / {model}")

        ax.axhspan(none[0], overall[0], color=color, alpha=0.045, linewidth=0, zorder=0)
        none_handles.append(ax.axhline(
            none[0], color=color, linestyle=NONE_STYLE, linewidth=0.95, zorder=2,
        ))
        overall_handles.append(ax.axhline(
            overall[0], color=color, linestyle=OVERALL_STYLE, linewidth=1.0,
            dash_capstyle="round", zorder=2,
        ))

        # Keep markers distinguishable when models have nearly equal scores.
        offset = 0.10 * (index - (len(models) - 1) / 2)
        line, = ax.plot(
            [position + offset for position in positions], marginal,
            color=color, marker=marker, markersize=4.7, linewidth=1.45,
            markeredgecolor="white", markeredgewidth=0.45, zorder=3,
            label=f"{name} / {model}",
        )
        model_handles.append(line)

    ax.set_xticks(positions, algorithms)
    ax.set_xlim(-0.35, len(algorithms) - 0.65)
    ax.set_ylim(y_min, 100)
    ax.set_xlabel(f"{stage} algorithm", labelpad=6)
    ax.set_ylabel("Test accuracy (%)", labelpad=6)
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E8EAEC", linewidth=0.55)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3, width=0.65, color=INK)

    metric_handles = (
        Line2D([], [], color=INK, marker="o", markersize=3.7, linewidth=1.45),
        tuple(none_handles),
        tuple(overall_handles),
    )
    legend_style = dict(
        loc="upper center", frameon=False, handlelength=2.5,
        handletextpad=0.55, columnspacing=1.25, borderaxespad=0,
    )
    fig.legend(handles=model_handles, ncols=len(model_handles),
               bbox_to_anchor=(0.56, 0.985), **legend_style)
    fig.legend(
        handles=metric_handles, labels=("Marginal mean", "None baseline", "Overall mean"),
        handler_map={tuple: HandlerPairedLines()}, ncols=len(metric_handles),
        bbox_to_anchor=(0.56, 0.915), **legend_style,
    )


def save_figure(fig, filename):
    for extension in ("pdf", "png"):
        output = RESULT_DIR / f"{filename}.{extension}"
        fig.savefig(output, dpi=600)
        print(output)
    plt.close(fig)


def plot_combined(results, y_min):
    width, height = PANEL_SIZE
    fig = plt.figure(figsize=(2 * width, 2 * height))
    panels = fig.subfigures(2, 2, wspace=0.04, hspace=0.04)
    for panel, letter, (_, *comparison) in zip(panels.flat, "ABCD", FIGURES, strict=True):
        draw_comparison(panel, results, y_min, *comparison)
        panel.text(0.035, 0.97, letter, fontweight="bold", va="top")
    save_figure(fig, "fig6_combined")


def main():
    font_manager.findfont("Arial", fallback_to_default=False)
    results = read_results()
    min_accuracy = min(min(values) for values in results.values())
    y_min = max(0, 10 * floor((min_accuracy - 2) / 10))
    with mpl.rc_context({
        "font.family": "Arial",
        "font.size": 8,
        "pdf.fonttype": 42,
        "pdf.use14corefonts": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.65,
        "xtick.color": INK,
        "ytick.color": INK,
    }):
        for filename, *comparison in FIGURES:
            fig = plt.figure(figsize=PANEL_SIZE)
            draw_comparison(fig, results, y_min, *comparison)
            save_figure(fig, filename)
        plot_combined(results, y_min)


if __name__ == "__main__":
    main()
