#!/usr/bin/env python3
"""Plot multi-pass vs single-pass success by difficulty (steering & stopping).

Side-by-side panels: steering (blue) on the left, stopping (orange) on the
right. Single-column native width (~3.5"); font sizes match the other three
result figures so all four share consistent type.
"""

from __future__ import annotations

import sys
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
except ModuleNotFoundError as exc:
    raise SystemExit(
        "matplotlib is required for this script. Install it in the active environment "
        "and rerun: python vlmrl/utils/plot_multipass_vs_singlepass_by_difficulty.py"
    ) from exc

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Nimbus Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"

# === NEW: shared stats module ============================================
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from plot_stats import (
    ERROR_BAR_NOTE,
    compute_mean_and_sd,
    compute_pooled_run_values,
    load_runs,
    print_debug_summary,
)


RESULTS_PATH = Path("results_final.json")
OUTPUT_DIR = Path("job_scripts_vlm/final_evals_0430_result_sd_fixed")
OUTPUT_PATH = OUTPUT_DIR / "multipass_vs_singlepass_by_difficulty.pdf"

DIFFICULTIES = ["easy", "moderate", "hard"]
# Short tick labels — full names won't fit in 1.6"-wide side-by-side panels.
DIFFICULTY_LABELS = {"easy": "Easy", "moderate": "Mod.", "hard": "Hard"}

SETUPS = ["baseline", "one_pass"]
SETUP_LABELS = {"baseline": "Multi-Pass", "one_pass": "Single-Pass"}
# Color encodes metric (blue = steering, orange = stopping); shade encodes
# method (dark = Multi-Pass, light = Single-Pass).
COLORS_STEERING = {"baseline": "#2f6db3", "one_pass": "#88b4db"}
# Vivid / light orange to match plot_freq_20_vs_50 and plot_stopping_success.
COLORS_STOPPING = {"baseline": "#ed7d2e", "one_pass": "#f8c389"}

FIG_WIDTH_IN = 3.5
FIG_HEIGHT_IN = 2.4
DPI = 300
VALUE_LABEL_SIZE = 5
AXIS_LABEL_SIZE = 9
TICK_LABEL_SIZE = 8
LEGEND_LABEL_SIZE = 8
TITLE_SIZE = 9
LABEL_STAGGER_PT = 0
AXIS_LINEWIDTH = 0.9
BAR_EDGE_COLOR = "#3A3A3A"


# === NEW: per-run pooled stats ===========================================
def get_value(
    runs: list[dict],
    difficulty: str,
    setup: str,
    metric: str,
) -> tuple[float, float, list[float]]:
    pooled_metric = "steering" if metric == "s1" else "stopping"
    run_values = compute_pooled_run_values(
        runs,
        difficulty=difficulty,
        metric=pooled_metric,
        include_run=lambda run: run["setup"] == setup,
        label=f"{DIFFICULTY_LABELS[difficulty]} {SETUP_LABELS[setup]} {pooled_metric}",
    )
    mean, sd = compute_mean_and_sd(run_values)
    return mean, sd, run_values


def draw_panel(ax, runs, metric: str, title: str, show_ylabel: bool, colors,
               debug_rows: list[dict]):
    centers = list(range(len(DIFFICULTIES)))
    width = 0.36

    for idx, setup in enumerate(SETUPS):
        offset = (idx - (len(SETUPS) - 1) / 2) * width
        xs = [c + offset for c in centers]
        values, errors = [], []
        for difficulty in DIFFICULTIES:
            mean, std, run_values = get_value(runs, difficulty, setup, metric)
            values.append(mean)
            errors.append(std)
            debug_rows.append(
                {
                    "bar_label": f"{DIFFICULTY_LABELS[difficulty]} - {SETUP_LABELS[setup]} - "
                                 f"{'Steering' if metric == 's1' else 'Stopping'}",
                    "mean": mean,
                    "sd": std,
                    "min": min(run_values),
                    "max": max(run_values),
                    "n_runs": len(run_values),
                }
            )

        ax.bar(
            xs, values, width=width, yerr=errors,
            capsize=2.5,
            color=colors[setup],
            edgecolor=BAR_EDGE_COLOR,
            error_kw={"elinewidth": 0.9, "capthick": 0.9},
            linewidth=0.6,
        )
        label_yoffset = 2 + idx * LABEL_STAGGER_PT
        for x_pos, value, error in zip(xs, values, errors, strict=True):
            ax.annotate(
                f"{value:.1f}",
                xy=(x_pos, min(value + error, 100.5)),
                xytext=(0, label_yoffset),
                textcoords="offset points",
                ha="center", va="bottom",
                fontsize=VALUE_LABEL_SIZE, fontweight="bold",
            )

    # "Steering" / "Stopping" go on the bottom — they label what category
    # the Easy / Mod. / Hard ticks belong to, not the panel itself.
    ax.set_xlabel(title, fontsize=AXIS_LABEL_SIZE)
    if show_ylabel:
        ax.set_ylabel("Success (%)", fontsize=AXIS_LABEL_SIZE)
    ax.set_xticks(centers)
    ax.set_xticklabels(
        [DIFFICULTY_LABELS[d] for d in DIFFICULTIES],
        fontsize=TICK_LABEL_SIZE,
    )
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE, width=AXIS_LINEWIDTH)
    ax.set_ylim(0, 110)
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.5)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(AXIS_LINEWIDTH)

    # Per-panel inset legend at the bottom-left of the plot area.
    inset_handles = [
        Patch(facecolor=colors[SETUPS[0]], edgecolor=BAR_EDGE_COLOR,
              label=SETUP_LABELS[SETUPS[0]]),
        Patch(facecolor=colors[SETUPS[1]], edgecolor=BAR_EDGE_COLOR,
              label=SETUP_LABELS[SETUPS[1]]),
    ]
    ax.legend(
        handles=inset_handles,
        loc="lower left",
        bbox_to_anchor=(0.02, 0.02),
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="#888888",
        framealpha=0.95,
        fontsize=LEGEND_LABEL_SIZE - 2,
        borderpad=0.3,
        labelspacing=0.25,
        handlelength=1.2,
        handletextpad=0.4,
    )


def plot_multipass_vs_singlepass(runs: list[dict]) -> Path:
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN),
        sharey=True, gridspec_kw={"wspace": 0.10},
    )
    # === NEW: debug rows collected and passed into both panels ===========
    debug_rows: list[dict] = []

    draw_panel(ax_l, runs, metric="s1", title="Steering",
               show_ylabel=True, colors=COLORS_STEERING, debug_rows=debug_rows)
    draw_panel(ax_r, runs, metric="s2", title="Stopping",
               show_ylabel=False, colors=COLORS_STOPPING, debug_rows=debug_rows)

    fig.suptitle("Multi-Pass vs. Single-Pass Inference",
                 fontsize=TITLE_SIZE, y=0.96)
    fig.subplots_adjust(top=0.88, bottom=0.20, left=0.10, right=0.97, wspace=0.10)

    fig.savefig(OUTPUT_PATH, dpi=DPI, bbox_inches="tight")
    png_path = OUTPUT_PATH.with_suffix(".png")
    fig.savefig(png_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print_debug_summary("Multi-pass vs single-pass", debug_rows)
    return OUTPUT_PATH


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = plot_multipass_vs_singlepass(load_runs(RESULTS_PATH))
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()
