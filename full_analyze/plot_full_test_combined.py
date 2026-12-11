"""Run python full_analyze/plot_full_test_combined.py to export the stacked full-test figure."""

if __package__:
    from .full_test_plot import DATASETS, PLOT_DIR, draw_accuracy_series, load_full_test
else:
    from full_test_plot import DATASETS, PLOT_DIR, draw_accuracy_series, load_full_test

import matplotlib.pyplot as plt


PANELS = (("elder", "ElderAL"), ("widar", "Widar3.0"), ("xrf55", "XRF55"), ("gait", "Gait"))
FONT_SIZE = 35
SERIES_STYLES = (
    {"color": "#332288", "linestyle": "-", "marker": "o"},
    {"color": "#CC6677", "linestyle": "--", "marker": "s", "markerfacecolor": "white"},
)


def draw_dataset(panel, label, stages, runs_by_model):
    # Allow extra width for panels with long neighboring method names.
    width_scales = {"Denoising": 1.65, "Phase calibration": 1.045, "Subcarrier interpolation": 1.07}
    widths = [len(methods) * width_scales.get(title, 1) for title, methods in stages]
    grid = panel.add_gridspec(
        1, len(stages), width_ratios=widths,
        left=0.045, right=0.983, bottom=0.103, top=0.785, wspace=0.075,
    )
    axes = grid.subplots(sharey=True)
    draw_accuracy_series(
        axes, stages, runs_by_model, SERIES_STYLES,
        linewidth=1.5, markersize=5, elinewidth=0.8, capsize=2.5, capthick=0.8,
    )

    for axis, (title, methods) in zip(axes, stages, strict=True):
        if len(methods) == 2:
            axis.set_xlim(-0.35, 1.41)
        else:
            axis.set_xlim(-0.23, len(methods) - 0.68)
        axis.set_title(title, loc="left", fontsize=FONT_SIZE, weight="normal", pad=5)
        axis.tick_params(axis="both", length=0, labelsize=FONT_SIZE, pad=4)
        axis.grid(axis="y", color="#E8E8E8", linewidth=0.55)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#666666")
    axes[0].spines["left"].set_color("#666666")
    axes[0].spines["left"].set_visible(True)

    panel.text(0.045, 0.965, label, fontsize=FONT_SIZE, weight="bold", va="top")
    panel.supylabel("Test accuracy (%)", x=0.009, y=0.444, fontsize=FONT_SIZE, weight="normal")
    handles, labels = axes[0].get_legend_handles_labels()
    panel.legend(
        [handle.lines[0] for handle in handles], labels, ncols=2, frameon=False,
        loc="upper right", bbox_to_anchor=(0.985, 0.97), borderaxespad=0, borderpad=0, fontsize=FONT_SIZE,
    )


def main():
    result_dir = PLOT_DIR / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.weight": "normal", "axes.linewidth": 0.65, "pdf.fonttype": 42,
    }):
        figure = plt.figure(figsize=(43, 23), facecolor="white")
        panels = figure.subfigures(len(PANELS), 1, hspace=0.045)
        for panel, (dataset, label) in zip(panels, PANELS, strict=True):
            stages, runs_by_model = load_full_test(dataset, **DATASETS[dataset])
            draw_dataset(panel, label, stages, runs_by_model)
        for extension in ("png", "pdf"):
            output = result_dir / f"full_test_combined.{extension}"
            figure.savefig(output, dpi=300)
            print(output)
        plt.close(figure)


if __name__ == "__main__":
    main()
