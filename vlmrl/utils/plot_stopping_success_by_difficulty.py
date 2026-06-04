#!/usr/bin/env python3
"""Plot stopping success by difficulty for bounding box and direct stop prompts."""

from __future__ import annotations

import sys
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
except ModuleNotFoundError as exc:
    raise SystemExit(
        "matplotlib is required for this script. Install it in the active environment "
        "and rerun: python vlmrl/utils/plot_stopping_success_by_difficulty.py"
    ) from exc

# Match the paper's body font.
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
OUTPUT_PATH = OUTPUT_DIR / "stopping_success_by_difficulty_bbox_direct_stop.pdf"

DIFFICULTIES = ["easy", "moderate", "hard"]
DIFFICULTY_LABELS = {"easy": "Easy", "moderate": "Moderate", "hard": "Hard"}
SETUP_LABELS = {
    "bounding box stop": "Bounding Box",
    "direct stop": "Direct Stop",
}
STOPPING_VARIANTS = ["bounding box stop", "direct stop"]
# Stopping palette: vivid / light orange — matches plot_freq_20_vs_50 and the
# stopping panel of plot_multipass_vs_singlepass for cross-figure consistency.
STOPPING_COLORS = ["#ed7d2e", "#f8c389"]

# Single-column IEEE width.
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
def get_stopping_value(
    runs: list[dict],
    difficulty: str,
    stopping_variant: str,
) -> tuple[float, float, list[float]]:
    run_values = compute_pooled_run_values(
        runs,
        difficulty=difficulty,
        metric="stopping",
        include_run=lambda run: run["setup"] != "one_pass"
        and str(run["stopping_variant"]) == stopping_variant,
        label=f"{DIFFICULTY_LABELS[difficulty]} {SETUP_LABELS[stopping_variant]} stopping",
    )
    mean, sd = compute_mean_and_sd(run_values)
    return mean, sd, run_values


def plot_stopping_success(runs: list[dict]) -> Path:
    centers = list(range(len(DIFFICULTIES)))
    width = 0.32
    fig, ax = plt.subplots(1, 1, figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN))
    debug_rows = []

    for idx, stopping_variant in enumerate(STOPPING_VARIANTS):
        offset = (idx - (len(STOPPING_VARIANTS) - 1) / 2) * width
        xs = [center + offset for center in centers]
        values = []
        errors = []
        for difficulty in DIFFICULTIES:
            mean, std, run_values = get_stopping_value(runs, difficulty, stopping_variant)
            values.append(mean)
            errors.append(std)
            debug_rows.append(
                {
                    "bar_label": f"{DIFFICULTY_LABELS[difficulty]} - {SETUP_LABELS[stopping_variant]}",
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
            color=STOPPING_COLORS[idx],
            edgecolor=BAR_EDGE_COLOR,
            error_kw={"elinewidth": 1.2, "capthick": 1.2},
            linewidth=0.8,
            label=SETUP_LABELS[stopping_variant],
        )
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

    ax.set_ylabel("Stopping Success (%)", fontsize=AXIS_LABEL_SIZE, fontweight=FONT_WEIGHT)
    ax.set_xticks(centers)
    ax.set_xticklabels(
        [DIFFICULTY_LABELS[difficulty] for difficulty in DIFFICULTIES],
        fontsize=TICK_LABEL_SIZE,
        fontweight=FONT_WEIGHT,
    )
    ax.set_xlabel("Scenario Difficulty", fontsize=AXIS_LABEL_SIZE, fontweight=FONT_WEIGHT)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE, width=AXIS_LINEWIDTH)
    ax.set_ylim(0, 120)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(AXIS_LINEWIDTH)

    # Inset legend in the upper-right headroom band (y_max=115) so it sits
    # cleanly above the tallest bar labels without overlapping "83.1" Hard.
    ax.legend(
        handles=[
            Patch(
                facecolor=STOPPING_COLORS[idx],
                edgecolor=BAR_EDGE_COLOR,
                label=SETUP_LABELS[stopping_variant],
            )
            for idx, stopping_variant in enumerate(STOPPING_VARIANTS)
        ],
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="#888888",
        framealpha=0.95,
        fontsize=LEGEND_LABEL_SIZE - 2,
        borderpad=0.3,
        labelspacing=0.25,
        handlelength=1.2,
        handleheight=0.9,
        handletextpad=0.35,
    )
    fig.suptitle("Bounding-Box vs. Direct Stop",
                 fontsize=TITLE_SIZE, y=0.96)
    fig.subplots_adjust(top=0.88, bottom=0.20, left=0.16, right=0.96)

    fig.savefig(OUTPUT_PATH, dpi=DPI, bbox_inches="tight")
    png_path = OUTPUT_PATH.with_suffix(".png")
    fig.savefig(png_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print_debug_summary("Stopping success by difficulty", debug_rows)
    return OUTPUT_PATH


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = plot_stopping_success(load_runs(RESULTS_PATH))
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()
