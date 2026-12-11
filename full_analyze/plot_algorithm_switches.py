"""Plot paired algorithm-switch effects from results/analyze/03_algorithm_switches.csv."""

import csv
from collections import defaultdict
from math import ceil
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")

from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm


RESULT_DIR = Path(__file__).resolve().parent / "results" / "analyze"
SOURCE = RESULT_DIR / "03_algorithm_switches.csv"
OUTPUT = RESULT_DIR / "algorithm_switch_heatmap"
FONT_SIZE = 15
INK = "#202224"
COLORS = ("#3D489E", "#9CB8DC", "#F1F0EE", "#EFAD8B", "#B52032")
MODEL_LABELS = {"MLP": "MLPModel"}
GROUPS = (
    (
        "Denoising",
        (
            ("Elder", "ElderAL", ("CSITime", "ResNet2D")),
            ("XRF55", "XRF55", ("ResNet1D", "THAT")),
        ),
    ),
    (
        "Phase calibration",
        (
            ("Widar 3.0", "Widar 3.0", ("MLP", "ResNet1D")),
            ("Gait", "Gait", ("MLP", "WiFlexFormer")),
        ),
    ),
)


def load_switches():
    scores = defaultdict(dict)
    with SOURCE.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            group = row["dataset"], row["preprocessing"], row["model"]
            pair = row["from_algorithm"], row["to_algorithm"]
            if pair in scores[group]:
                raise ValueError(f"Duplicate switch for {group}: {pair}")
            scores[group][pair] = float(row["mean_paired_difference_pp"])
    return dict(scores)


def prepare_group(scores, stage, panels):
    first_dataset, _, first_models = panels[0]
    pair_order = tuple(scores[first_dataset, stage, first_models[0]])
    expected_pairs = set(pair_order)
    data = []
    for dataset, title, models in panels:
        columns = [scores[dataset, stage, model] for model in models]
        if any(column.keys() != expected_pairs for column in columns):
            raise ValueError(f"Switches do not match the shared row labels for {dataset} / {stage}")
        values = np.array([[column[pair] for column in columns] for pair in pair_order])
        model_labels = [MODEL_LABELS.get(model, model) for model in models]
        data.append((title, model_labels, values))
    return pair_order, data


def is_dark(rgb):
    linear = [
        value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
        for value in rgb
    ]
    luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    return luminance < 0.20


def draw_panel(ax, title, models, values, cmap, norm):
    mesh = ax.pcolormesh(
        values, cmap=cmap, norm=norm, shading="flat", edgecolors="white", linewidth=0.55,
    )
    ax.set_ylim(len(values), 0)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(len(models)) + 0.5, models, fontweight="bold")
    ax.tick_params(axis="x", length=0, pad=4)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.set_title(title, fontsize=FONT_SIZE, fontweight="bold", pad=22)

    for (row, column), value in np.ndenumerate(values):
        dark = is_dark(cmap(norm(value))[:3])
        text = f"{value:+.2f}".replace("-", "−")
        ax.text(
            column + 0.5, row + 0.5, text,
            ha="center", va="center", color="white" if dark else INK,
        )
    return mesh


def main():
    font_manager.findfont("Arial", fallback_to_default=False)
    scores = load_switches()
    groups = [prepare_group(scores, stage, panels) for stage, panels in GROUPS]
    max_effect = max(np.abs(values).max() for _, panels in groups for _, _, values in panels)
    limit = max(10, 10 * ceil(max_effect / 10))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    cmap = LinearSegmentedColormap.from_list("switch_effect", COLORS)

    with mpl.rc_context({
        "font.family": "Arial",
        "font.size": FONT_SIZE,
        "font.weight": "normal",
        "axes.labelsize": FONT_SIZE,
        "axes.labelweight": "normal",
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.labelcolor": INK,
    }):
        fig = plt.figure(figsize=(10.4, 6.9))
        grid = fig.add_gridspec(
            2, 2, left=0.295, right=0.884, bottom=0.045, top=0.885,
            wspace=0.075, hspace=0.34, height_ratios=[len(pairs) for pairs, _ in groups],
        )
        for row, (pairs, panels) in enumerate(groups):
            left = fig.add_subplot(grid[row, 0])
            right = fig.add_subplot(grid[row, 1], sharey=left)
            for ax, (title, models, values) in zip((left, right), panels, strict=True):
                mesh = draw_panel(ax, title, models, values, cmap, norm)
            left.set_yticks(
                np.arange(len(pairs)) + 0.5,
                [f"{source} → {target}" for source, target in pairs],
            )
            right.tick_params(axis="y", labelleft=False)

        color_axis = fig.add_axes((0.907, 0.22, 0.015, 0.52))
        colorbar = fig.colorbar(mesh, cax=color_axis, ticks=np.linspace(-limit, limit, 7))
        colorbar.set_label("Mean paired change (pp)", labelpad=7)
        colorbar.ax.tick_params(length=2.5, width=0.55, pad=3)
        colorbar.outline.set_visible(False)
        if colorbar.solids is not None:
            colorbar.solids.set_edgecolor("face")
            colorbar.solids.set_rasterized(False)

        for extension in (".pdf", ".png"):
            path = OUTPUT.with_suffix(extension)
            fig.savefig(path, dpi=600)
            print(path)
        plt.close(fig)


if __name__ == "__main__":
    main()
