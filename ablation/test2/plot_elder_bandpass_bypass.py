"""Plot the share of ElderAL samples bypassed by Bandpass."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


RESULTS_DIR = Path(__file__).resolve().parent / "results"
SUMMARY = RESULTS_DIR / "elder_bandpass_bypass.json"
OUTPUT = RESULTS_DIR / "elder_bandpass_bypass.png"
GRAY = "#DCDDDF"
BLUE = "#ADE8FB"
INK = "#34383A"


def main() -> None:
    summary = json.loads(SUMMARY.read_text(encoding="utf-8-sig"))
    total = summary["valid_samples"]
    bypassed = summary["bypass_samples"]
    minimum_frames = summary["minimum_frames"]
    if total <= 0 or not 0 <= bypassed <= total:
        raise ValueError(f"Invalid ElderAL sample counts in {SUMMARY}")

    filtered = total - bypassed
    bypass_share = bypassed / total
    filtered_share = filtered / total
    bar_center = 0.45
    bar_height = 0.29
    with plt.rc_context({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "pdf.fonttype": 42,
    }):
        figure, axis = plt.subplots(figsize=(5.8, 3.65))
        figure.subplots_adjust(left=0.08, right=0.96, bottom=0.20, top=0.93)
        axis.barh(bar_center, bypass_share, height=bar_height, color=GRAY, edgecolor=INK, linewidth=1)
        axis.barh(
            bar_center, filtered_share, left=bypass_share, height=bar_height,
            color=BLUE, edgecolor=INK, linewidth=1,
        )
        axis.text(
            bypass_share / 2, bar_center, f"Bypassed\n{bypassed:,} / {total:,}\n{bypass_share:.2%}",
            ha="center", va="center", fontsize=12, fontweight="bold", color=INK,
        )
        axis.text(
            bypass_share + filtered_share / 2, bar_center,
            f"Filtered\n{filtered:,}\n{filtered_share:.2%}",
            ha="center", va="center", fontsize=12, fontweight="bold", color=INK,
        )
        axis.text(
            0.51, 0.72, f"Bandpass requires at least {minimum_frames} frames",
            ha="center", va="center", fontsize=12, color=INK,
        )
        axis.annotate(
            "", (bypass_share, bar_center + bar_height / 2), xytext=(0.67, 0.66),
            arrowprops={"arrowstyle": "-|>", "color": INK, "linewidth": 1},
        )

        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_xticks([index / 5 for index in range(6)])
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.set_yticks([])
        axis.set_xlabel("Share of ElderAL samples", fontsize=12, color=INK, labelpad=8)
        axis.tick_params(axis="x", direction="in", length=5, labelsize=11, colors=INK, pad=5)
        for spine in axis.spines.values():
            spine.set_color("#666666")
            spine.set_linewidth(0.9)
        for suffix in (".png", ".pdf"):
            path = OUTPUT.with_suffix(suffix)
            figure.savefig(path, dpi=300, facecolor="white")
            print(path)
        plt.close(figure)


if __name__ == "__main__":
    main()
