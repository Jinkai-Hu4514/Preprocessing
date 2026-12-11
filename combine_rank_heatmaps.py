"""Render rank changes and Kendall agreement side by side."""

from pathlib import Path

import pandas as pd

from preset_rankings import analyze_preset_rankings as rankings

import matplotlib.pyplot as plt


OUTPUT_PATH = rankings.ANALYSIS_DIR / "results" / "combined_rank_heatmaps.png"
FONT_SIZE = 15
PRESET_CODES = {
    "high_quality": "HQ",
    "fast": "F",
    "robust": "R",
    "gesture_recognition": "GR",
    "activity_detection": "AD",
    "localization": "L",
}


def combine_rank_heatmaps(output_path: Path = OUTPUT_PATH) -> None:
    changes = []
    matrices = {}
    for dataset in rankings.DATASETS:
        _, dataset_changes, _, _, matrix = rankings.analyze_dataset(dataset, "test_acc")
        changes.append(dataset_changes)
        matrices[dataset] = matrix

    style = {**rankings.HEATMAP_STYLE, "font.family": "Arial", "axes.titlepad": 3}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(15.8, 7.4), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.035, h_pad=0.025, hspace=0.02, rect=(0, 0.047, 1, 0.953))
        grid = fig.add_gridspec(1, 3, width_ratios=(1.22, 1, 0.025), wspace=0.02)
        row_heights = (max(map(len, changes[:2])), max(map(len, changes[2:])))
        rank_axes = grid[0].subgridspec(2, 2, height_ratios=row_heights).subplots(sharex=True)
        kendall_axes = grid[1].subgridspec(2, 2, height_ratios=row_heights).subplots(sharex=True, sharey=True)

        _, limit = rankings.draw_model_rank_panels(rank_axes, pd.concat(changes, ignore_index=True))
        kendall_image = rankings.draw_kendall_panels(kendall_axes, matrices, aspect="auto")
        codes = [PRESET_CODES[preset] for preset in rankings.PRESETS]
        for axes in (rank_axes, kendall_axes):
            axes[1, 0].set_xticks(range(len(codes)), codes)
        kendall_axes[1, 0].set_yticks(range(len(codes)), codes)
        for ax in (*rank_axes.flat, *kendall_axes.flat):
            ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=FONT_SIZE, fontweight="bold")
            ax.tick_params(labelsize=FONT_SIZE, pad=2)
            plt.setp(ax.texts, fontsize=FONT_SIZE, fontweight="normal")
        for label, ax in (("(a)", rank_axes[0, 0]), ("(b)", kendall_axes[0, 0])):
            ax.set_title(f"{label}  {ax.get_title(loc='left')}", loc="left", fontsize=FONT_SIZE, fontweight="bold")
        preset_key = "    ".join(
            f"{PRESET_CODES[preset]} = {' '.join(label.splitlines())}"
            for preset, label in rankings.PRESET_LABELS.items()
        )
        fig.text(0.5, 0.008, preset_key, ha="center", va="bottom", fontsize=FONT_SIZE)

        # Both heatmaps use the same colors at equal fractions of their symmetric ranges.
        colorbar = fig.colorbar(kendall_image, cax=fig.add_subplot(grid[2]), ticks=[-1, -0.5, 0, 0.5, 1])
        colorbar.set_label("Kendall τ-b", fontsize=FONT_SIZE, labelpad=2)
        colorbar.ax.tick_params(labelsize=FONT_SIZE, length=3, pad=2)
        colorbar.outline.set_linewidth(0.5)
        rank_scale = colorbar.ax.secondary_yaxis(
            "left", functions=(lambda tau: tau * limit, lambda gain: gain / limit),
        )
        rank_scale.set_yticks([-limit, 0, limit], [f"−{limit}", "0", f"+{limit}"])
        rank_scale.set_ylabel("Rank gain", fontsize=FONT_SIZE, labelpad=2)
        rank_scale.tick_params(labelsize=FONT_SIZE, length=3, pad=2)
        rank_scale.spines[:].set_visible(False)

        rankings.save_heatmap(fig, output_path)


if __name__ == "__main__":
    combine_rank_heatmaps()
