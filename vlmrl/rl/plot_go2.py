"""Plot what verify_go2 --csv saved: the speed and heading asked for, and what the Go2 did.

python -m vlmrl.rl.plot_go2 --csv traces.csv --out tracking.png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_panel(ax, trace, commanded, achieved, color, eval_window):
    last = trace.step.max()
    ax.axvspan(last - eval_window, last, color="0.9", label="eval window")
    ax.plot(trace.step, trace[commanded], "--", color="tab:red", lw=2, label="commanded")
    ax.plot(trace.step, trace[achieved], color=color, lw=1.3, label="achieved")
    ax.set_xlabel("step")
    ax.grid(alpha=0.3)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--eval_window", type=int, default=300, help="steps to shade at the end")
    args = parser.parse_args()

    traces = pd.read_csv(args.csv)
    traces[["cmd_heading", "heading"]] = np.degrees(traces[["cmd_heading", "heading"]])
    walks = list(traces.groupby("command", sort=False))
    fig, axes = plt.subplots(len(walks), 2, figsize=(12, 3 * len(walks)), squeeze=False)
    for (name, trace), (left, right) in zip(walks, axes, strict=True):
        plot_panel(left, trace, "cmd_vx", "body_vx", "tab:blue", args.eval_window)
        left.set(title=f"{name}: velocity", ylabel="forward vel (m/s)")
        plot_panel(right, trace, "cmd_heading", "heading", "tab:green", args.eval_window)
        right.set(title=f"{name}: heading", ylabel="heading (deg)")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    axes[0, 1].legend(loc="best", fontsize=8)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
