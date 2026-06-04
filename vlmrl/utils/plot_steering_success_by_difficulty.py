#!/usr/bin/env python3
"""Plot steering success by difficulty for continuous and discrete prompts."""

from __future__ import annotations

import sys
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
except ModuleNotFoundError as exc:
    raise SystemExit(
        "matplotlib is required for this script. Install it in the active environment "
        "and rerun: python vlmrl/utils/plot_steering_success_by_difficulty.py"
    ) from exc

# === FONT (kept from cluster version) ====================================
# Match the paper's body font. matplotlib falls back left-to-right;
# Nimbus Roman is a free Times-equivalent installed on the cluster.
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
# === NEW: output dir matches new local scripts ===========================
OUTPUT_DIR = Path("job_scripts_vlm/final_evals_0430_result_sd_fixed")
OUTPUT_PATH = OUTPUT_DIR / "steering_success_by_difficulty_continuous_discrete.pdf"

DIFFICULTIES = ["easy", "moderate", "hard"]
DIFFICULTY_LABELS = {"easy": "Easy", "moderate": "Moderate", "hard": "Hard"}
SETUP_LABELS = {
    "baseline": "Continuous",
    "discrete": "Discrete",
}
SETUPS = ["baseline", "discrete"]
# Steering palette: dark / light blue — matches the steering panel of
# plot_multipass_vs_singlepass and plot_freq_20_vs_50.
SETUP_COLORS = ["#2f6db3", "#88b4db"]

# === STYLING (kept from cluster version) =================================
FIG_WIDTH_IN = 3.5
FIG_HEIGHT_IN = 2.4
DPI = 300
VALUE_LABEL_SIZE = 6
TITLE_SIZE = 9
LABEL_STAGGER_PT = 4
AXIS_LABEL_SIZE = 10
TICK_LABEL_SIZE = 9
LEGEND_LABEL_SIZE = 9
FONT_WEIGHT = "normal"
AXIS_LINEWIDTH = 0.9
BAR_EDGE_COLOR = "#3A3A3A"


# === NEW: per-run pooled stats ===========================================
def get_steering_value(
    runs: list[dict],
    difficulty: str,
    setup: str,
) -> tuple[float, float, list[float]]:
    run_values = compute_pooled_run_values(
        runs,
        difficulty=difficulty,
        metric="steering",
        include_run=lambda run: run["setup"] == setup,
        label=f"{DIFFICULTY_LABELS[difficulty]} {SETUP_LABELS[setup]} steering",
    )
    mean, sd = compute_mean_and_sd(run_values)
    return mean, sd, run_values


def plot_steering_success(runs: list[dict]) -> Path:
    centers = list(range(len(DIFFICULTIES)))
    width = 0.32
    fig, ax = plt.subplots(1, 1, figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN))
    # === NEW: debug rows collected for print_debug_summary ===============
    debug_rows = []

    for idx, setup in enumerate(SETUPS):
        offset = (idx - (len(SETUPS) - 1) / 2) * width
        xs = [center + offset for center in centers]
        values = []
        errors = []
        for difficulty in DIFFICULTIES:
            # === NEW: per-run SD via plot_stats ==========================
            mean, std, run_values = get_steering_value(runs, difficulty, setup)
            values.append(mean)
            errors.append(std)
            debug_rows.append(
                {
                    "bar_label": f"{DIFFICULTY_LABELS[difficulty]} - {SETUP_LABELS[setup]}",
                    "mean": mean,
                    "sd": std,
                    "min": min(run_values),
                    "max": max(run_values),
                    "n_runs": len(run_values),
                }
            )

        ax.bar(
            xs,
            values,
            width=width,
            yerr=errors,
            capsize=3,
            color=SETUP_COLORS[idx],
            edgecolor=BAR_EDGE_COLOR,
            error_kw={"elinewidth": 1.2, "capthick": 1.2},
            linewidth=0.8,
            label=SETUP_LABELS[setup],
        )
        # Stagger labels vertically per setup so near-equal bar heights
        # don't produce labels that visually collide.
        label_yoffset = 2 + idx * LABEL_STAGGER_PT
        for x_pos, value, error in zip(xs, values, errors, strict=True):
            ax.annotate(
                f"{value:.1f}",
                xy=(x_pos, min(value + error, 100.5)),
                xytext=(0, label_yoffset),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=VALUE_LABEL_SIZE,
                fontweight="bold",
            )

    ax.set_ylabel("Steering Success (%)", fontsize=AXIS_LABEL_SIZE, fontweight=FONT_WEIGHT)
    ax.set_xticks(centers)
    ax.set_xticklabels(
        [DIFFICULTY_LABELS[difficulty] for difficulty in DIFFICULTIES],
        fontsize=TICK_LABEL_SIZE,
        fontweight=FONT_WEIGHT,
    )
    ax.set_xlabel("Scenario Difficulty", fontsize=AXIS_LABEL_SIZE, fontweight=FONT_WEIGHT)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE, width=AXIS_LINEWIDTH)
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(AXIS_LINEWIDTH)

    # Inset legend in the upper-right of the plot area where bars don't
    # reach — avoids covering the short bars some readers want to inspect.
    ax.legend(
        handles=[
            Patch(facecolor=SETUP_COLORS[idx], edgecolor=BAR_EDGE_COLOR, label=SETUP_LABELS[setup])
            for idx, setup in enumerate(SETUPS)
        ],
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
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
    fig.suptitle("Continuous vs. Discrete Steering",
                 fontsize=TITLE_SIZE, y=0.96)
    # Explicit margins (no tight_layout) so single-panel and two-panel figs
    # have an identical suptitle-to-plot gap.
    fig.subplots_adjust(top=0.88, bottom=0.20, left=0.16, right=0.96)

    fig.savefig(OUTPUT_PATH, dpi=DPI, bbox_inches="tight")
    png_path = OUTPUT_PATH.with_suffix(".png")
    fig.savefig(png_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    # === NEW: print numeric summary to stdout ============================
    print_debug_summary("Steering success by difficulty", debug_rows)
    return OUTPUT_PATH


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # === NEW: load runs list instead of build_lookup =====================
    output_path = plot_steering_success(load_runs(RESULTS_PATH))
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()
