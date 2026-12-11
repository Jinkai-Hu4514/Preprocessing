"""Render the four preset heatmaps as one figure with a shared accuracy scale."""

from pathlib import Path
from runpy import run_path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

from test_elder.plot.preset import plot_elder_preset_heatmap as elder
from test_gait.plot.preset import plot_gait_preset_heatmap as gait
from test_xrf55.plot.preset import plot_xrf55_preset_heatmap as xrf55


ROOT = Path(__file__).resolve().parent
PNG_PATH = ROOT / "combined_preset.png"
PDF_PATH = ROOT / "combined_preset.pdf"
HEATMAP_FONT_SIZE = 15
EXCLUDED_BOTTOM_MODELS = {
    "efficientnetcsi", "mambacsi", "graphneuralcsi", "visiontransformercsi",
}


def select_models(accuracy: np.ndarray, source_models: tuple, models: tuple) -> np.ndarray:
    return accuracy[[source_models.index(model) for model in models]]


def build_combined_figure() -> Figure:
    # The Widar dataset directory contains a dot, so load its script by path.
    widar = run_path(str(ROOT / "test_widar3.0/plot/preset/plot_widar_preset_heatmap.py"))
    top_models = elder.MODELS
    bottom_models = tuple(model for model in widar["MODELS"] if model not in EXCLUDED_BOTTOM_MODELS)

    elder_accuracy = elder.load_mean_accuracy(elder.RESULTS_DIR)
    xrf55_accuracy = xrf55.mean_test_accuracy(xrf55.RESULT_DIR)
    widar_accuracy = widar["mean_test_accuracy"](widar["RESULT_DIR"])
    gait_accuracy = gait.load_mean_accuracy(gait.RESULTS_DIR)
    panels = (
        ("(a) ElderAL", elder.RANDOM_BASELINE, elder_accuracy),
        ("(b) XRF55", xrf55.RANDOM_BASELINE,
         select_models(xrf55_accuracy, tuple(xrf55.MODEL_LABELS), top_models)),
        ("(c) Widar3.0", widar["RANDOM_BASELINE"],
         select_models(widar_accuracy, widar["MODELS"], bottom_models)),
        ("(d) Gait", gait.RANDOM_BASELINE,
         select_models(gait_accuracy, gait.MODELS, bottom_models)),
    )

    fig = plt.figure(figsize=(18.5, 12.5))
    grid = fig.add_gridspec(
        2, 3, width_ratios=(1, 1, 0.035), height_ratios=(len(top_models), len(bottom_models)),
        left=0.13, right=0.953, bottom=0.055, top=0.963, wspace=0.06, hspace=0.105,
    )
    norm = Normalize(vmin=0, vmax=100)
    for index, (title, baseline, accuracy) in enumerate(panels):
        row, column = divmod(index, 2)
        models = (top_models, bottom_models)[row]
        ax = fig.add_subplot(grid[row, column])
        mesh = elder.draw_heatmap(ax, accuracy, norm)
        plt.setp(ax.texts, fontsize=HEATMAP_FONT_SIZE)
        ax.set_title(
            f"{title}   Random baseline = {baseline:.2f}%",
            loc="left", fontsize=15, fontweight="bold", pad=11,
        )
        ax.set_xticks(np.arange(len(elder.PRESETS)) + 0.5, list(elder.PRESETS.values()))
        ax.set_yticks(np.arange(len(models)) + 0.5, models)
        ax.tick_params(
            axis="x", length=0, pad=6, labelsize=HEATMAP_FONT_SIZE, labelbottom=row == 1,
        )
        ax.tick_params(
            axis="y", length=0, pad=6, labelsize=HEATMAP_FONT_SIZE, labelleft=column == 0,
        )

    colorbar = fig.colorbar(mesh, cax=fig.add_subplot(grid[:, 2]), ticks=range(0, 101, 20))
    colorbar.set_label("Mean test accuracy (%)", labelpad=8, fontsize=HEATMAP_FONT_SIZE)
    colorbar.ax.tick_params(labelsize=9, length=3)
    colorbar.outline.set_linewidth(0.5)
    return fig


def save_combined_figure(*output_paths: Path) -> None:
    with plt.rc_context({"pdf.fonttype": 42, "hatch.linewidth": 0.65}):
        fig = build_combined_figure()
        try:
            for output_path in output_paths:
                fig.savefig(output_path, dpi=300, facecolor="white")
        finally:
            plt.close(fig)


def combine_preset(output_path: Path = PNG_PATH) -> None:
    save_combined_figure(output_path)


def combine_pdf(output_path: Path = PDF_PATH) -> None:
    save_combined_figure(output_path)


if __name__ == "__main__":
    save_combined_figure(PNG_PATH, PDF_PATH)
