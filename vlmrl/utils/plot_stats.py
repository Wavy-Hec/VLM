"""Shared plotting statistics for VLM evaluation figures."""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Literal

import numpy as np

Metric = Literal["steering", "stopping"]

EXPECTED_RUNS = 10
ERROR_BAR_NOTE = "Error bars show ±1 standard deviation across 10 evaluation runs."


def load_runs(results_path: Path) -> list[dict]:
    with results_path.open() as f:
        return list(json.load(f)["runs"])


def compute_pooled_run_values(
    runs: Iterable[dict],
    *,
    difficulty: str,
    metric: Metric,
    include_run: Callable[[dict], bool],
    label: str,
    expected_runs: int = EXPECTED_RUNS,
) -> list[float]:
    """Compute one pooled success rate per evaluation run.

    Steering uses total steering successes / total scenarios. Stopping is
    conditional and uses total stopping successes / total steering successes.
    Precomputed aggregate rates and *_std fields are intentionally ignored.
    """
    pooled_counts: dict[int, dict[str, int]] = {}
    for run in runs:
        if not include_run(run):
            continue

        run_id = int(run["run_id"])
        counts = pooled_counts.setdefault(
            run_id,
            {"scenarios": 0, "steering_success": 0, "stopping_success": 0},
        )
        for scenario in run["scenario_summaries"]:
            if scenario["difficulty"] != difficulty:
                continue
            counts["scenarios"] += 1
            if bool(scenario["steering_success"]):
                counts["steering_success"] += 1
            if bool(scenario["stopping_success"]):
                counts["stopping_success"] += 1

    if len(pooled_counts) != expected_runs:
        raise ValueError(
            f"{label}: expected {expected_runs} run-level values, got {len(pooled_counts)} "
            f"from run_ids={sorted(pooled_counts)}"
        )

    run_values: list[float] = []
    for run_id in sorted(pooled_counts):
        counts = pooled_counts[run_id]
        if metric == "steering":
            numerator = counts["steering_success"]
            denominator = counts["scenarios"]
        elif metric == "stopping":
            numerator = counts["stopping_success"]
            denominator = counts["steering_success"]
            if numerator > denominator:
                raise ValueError(
                    f"{label}: stopping successes exceed steering successes for run_id={run_id}; "
                    "stopping success must be conditional on steering success"
                )
        else:
            raise ValueError(f"{label}: unsupported metric {metric!r}")

        if denominator == 0:
            message = f"{label}: denominator is zero for run_id={run_id}"
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            raise ValueError(message)

        run_values.append(numerator / denominator * 100.0)

    if len(run_values) != expected_runs:
        raise ValueError(f"{label}: expected {expected_runs} pooled values, got {len(run_values)}")
    return run_values


def compute_mean_and_sd(run_values: Iterable[float]) -> tuple[float, float]:
    values = np.array(list(run_values), dtype=float)
    if len(values) != EXPECTED_RUNS:
        raise ValueError(f"expected {EXPECTED_RUNS} run-level values, got {len(values)}")
    return float(np.mean(values)), float(np.std(values, ddof=1))


def print_debug_summary(figure_name: str, rows: list[dict[str, float | int | str]]) -> None:
    print(f"\n{figure_name} debug summary")
    print(ERROR_BAR_NOTE)
    print(f"{'bar label':<44} {'mean':>8} {'SD':>8} {'min':>8} {'max':>8} {'n_runs':>7}")
    for row in rows:
        print(
            f"{str(row['bar_label']):<44} "
            f"{float(row['mean']):>8.2f} "
            f"{float(row['sd']):>8.2f} "
            f"{float(row['min']):>8.2f} "
            f"{float(row['max']):>8.2f} "
            f"{int(row['n_runs']):>7}"
        )
