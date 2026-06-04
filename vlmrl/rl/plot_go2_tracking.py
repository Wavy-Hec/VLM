"""
Plot Go2 tracking traces produced by verify_go2_tracking.py --csv.

Renders, per command, achieved-vs-commanded forward velocity and heading over
the rollout, with the steady-state eval window shaded. Purely a visualization
of an already-completed run (no simulation), so it is fine to run anywhere.

    python plot_go2_tracking.py --csv /tmp/go2_traces_march.csv \
        --out /home/hectorlugo02/VLM/outputs/go2_verify/tracking.png --eval_window 300
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--eval_window", type=int, default=300)
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    commands = list(dict.fromkeys(df["command"]))  # preserve order of appearance
    n = len(commands)

    fig, axes = plt.subplots(n, 2, figsize=(12, 3 * n), squeeze=False)
    for i, cmd in enumerate(commands):
        d = df[df["command"] == cmd].sort_values("step")
        steps = d["step"].to_numpy()
        win_start = steps.max() - args.eval_window

        # ---- forward velocity ----
        ax = axes[i][0]
        ax.axvspan(win_start, steps.max(), color="0.9", label="eval window")
        ax.plot(steps, d["cmd_vx"], "--", color="tab:red", lw=2, label="commanded vx")
        ax.plot(steps, d["body_vx"], "-", color="tab:blue", lw=1.3, label="achieved vx (body)")
        ax.set_ylabel("forward vel (m/s)")
        ax.set_title(f"{cmd}  —  velocity")
        if i == 0:
            ax.legend(loc="lower right", fontsize=8)

        # ---- heading ----
        ax = axes[i][1]
        ax.axvspan(win_start, steps.max(), color="0.9")
        ax.plot(steps, np.degrees(d["cmd_heading"]), "--", color="tab:red", lw=2, label="commanded heading")
        ax.plot(steps, np.degrees(d["heading"]), "-", color="tab:green", lw=1.3, label="achieved heading")
        ax.set_ylabel("heading (deg)")
        ax.set_title(f"{cmd}  —  heading")
        if i == 0:
            ax.legend(loc="best", fontsize=8)

        for ax in axes[i]:
            ax.set_xlabel("step")
            ax.grid(alpha=0.3)

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
