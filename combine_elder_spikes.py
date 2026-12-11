"""Redraw the three ElderAL spike analyses as one figure."""

from math import ceil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter

from ablation.test1.plot_hampel_replacements import INPUT_CSV, calculate_rates, draw_replacements
from ablation_hampel_noize.plot_results import ACTION_NAMES, draw_macro_f1, draw_synchrony, read_rows, save


# Flat fills sampled from the bar interiors of the reference image.
BAR_COLORS = ("#456F8C", "#DAA168", "#9ABBCF")
GRAY = "#D4D4D6"


def build_figure():
    scores = read_rows("classification_results.csv")
    by_action = {int(row["action_id"]): row for row in read_rows("spikes_by_action.csv")}
    actions = [by_action[action_id] for action_id in ACTION_NAMES]
    frame_rates, run_rates = calculate_rates(INPUT_CSV)

    fig = plt.figure(figsize=(17.2, 6), facecolor="white")
    grid = fig.add_gridspec(
        2, 2, left=0.065, right=0.987, bottom=0.085, top=0.88,
        width_ratios=(0.86, 1.14), height_ratios=(1.08, 1), wspace=0.17, hspace=0.54,
    )
    macro_f1 = fig.add_subplot(grid[0, 0])
    replacements = fig.add_subplot(grid[0, 1])
    synchrony = fig.add_subplot(grid[1, :])

    draw_macro_f1(macro_f1, scores, BAR_COLORS)
    draw_replacements(
        replacements, frame_rates, run_rates, frame_color=GRAY, run_colors=BAR_COLORS,
        label_colors=("white", "#1C1917", "#262626"),
    )
    draw_synchrony(synchrony, actions, BAR_COLORS)
    tick_step = 0.05
    synchrony.set_ylim(0, tick_step * ceil(synchrony.get_ylim()[1] / tick_step))
    synchrony.yaxis.set_major_locator(MultipleLocator(tick_step))
    synchrony.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))

    for axis, columns, legend_height in (
        (macro_f1, 3, 1.095), (replacements, 4, 1.095), (synchrony, 3, 1.045),
    ):
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(length=3.5, pad=4)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#D2D2D2", linewidth=0.75, linestyle="--")
        axis.legend(
            loc="lower center", bbox_to_anchor=(0.5, legend_height), ncols=columns,
            frameon=False, borderaxespad=0, handletextpad=0.65, columnspacing=1.7,
        )
    return fig


def main():
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42}):
        save(build_figure(), "fig_elder_spikes_combined")


if __name__ == "__main__":
    main()
