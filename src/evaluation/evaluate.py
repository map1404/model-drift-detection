"""
Evaluation harness — proposal Section 4, "Performance Metrics".

Runs controlled synthetic-drift experiments (sudden / gradual /
intermittent) against the full Sentinel -> Investigator -> Synthesizer
pipeline and scores:

  - RCA Accuracy: did the Investigator's #1-ranked slice match the
    ground-truth injected slice_col/slice_value?
  - Time-to-Insight: wall-clock seconds from drift injection to a
    completed diagnostic report.

Results are written to outputs/evaluation_results.csv.
"""

from __future__ import annotations
import sys
import time
import random
import pandas as pd

sys.path.insert(0, ".")
sys.path.insert(0, "agents")
from data.load_m5 import build_demand_price_panel
from drift.inject_drift import inject_sudden_drift, inject_gradual_drift, inject_intermittent_drift
from pipeline import DriftDetectionPipeline


def run_single_trial(
    panel: pd.DataFrame,
    drift_type: str,
    pipeline: DriftDetectionPipeline,
    seed: int = 0,
) -> dict:
    rng = random.Random(seed)
    mid_date = str(panel["date"].quantile(0.6).date())
    max_date = str(panel["date"].max().date())
    ref_window = (str(panel["date"].min().date()), mid_date)
    cur_window = (mid_date, max_date)

    slice_col = rng.choice(["cat_id", "state_id"])
    slice_values = panel[slice_col].dropna().unique().tolist()
    slice_value = rng.choice(slice_values)

    t0 = time.perf_counter()

    if drift_type == "sudden":
        drifted, log = inject_sudden_drift(
            panel, start_date=mid_date, slice_col=slice_col, slice_value=slice_value,
            magnitude=rng.uniform(0.4, 0.8), target_col="sell_price",
        )
    elif drift_type == "gradual":
        drifted, log = inject_gradual_drift(
            panel, start_date=mid_date, end_date=max_date, slice_col=slice_col,
            slice_value=slice_value, total_magnitude=rng.uniform(0.4, 0.8), target_col="sales",
        )
    elif drift_type == "intermittent":
        drifted, log = inject_intermittent_drift(
            panel, slice_col="item_id", target_col="sales",
            magnitude=-0.9, n_spikes=6, seed=seed,
        )
    else:
        raise ValueError(drift_type)

    reports = pipeline.run(drifted, ref_window, cur_window)

    t1 = time.perf_counter()
    time_to_insight = t1 - t0

    # Score RCA accuracy: did any generated report's top slice match
    # ground truth column+value on the ground-truth target feature?
    detected = False
    rca_correct = False
    for r in reports:
        if r.feature == log.get("target_col"):
            detected = True
            if drift_type == "intermittent":
                # intermittent injects on item_id specifically
                if r.top_slice_col == log["slice_col"] and r.top_slice_value == log["slice_value"]:
                    rca_correct = True
            else:
                if r.top_slice_col == log["slice_col"] and r.top_slice_value == log["slice_value"]:
                    rca_correct = True

    return {
        "drift_type": drift_type,
        "ground_truth_slice_col": log.get("slice_col"),
        "ground_truth_slice_value": log.get("slice_value"),
        "target_col": log.get("target_col"),
        "detected": detected,
        "rca_correct": rca_correct,
        "time_to_insight_sec": round(time_to_insight, 4),
        "n_reports_generated": len(reports),
    }


def run_evaluation(n_trials_per_type: int = 5) -> pd.DataFrame:
    panel = build_demand_price_panel("../data/raw")
    pipeline = DriftDetectionPipeline(js_threshold=0.015, l_inf_threshold=0.06)

    rows = []
    for drift_type in ["sudden", "gradual", "intermittent"]:
        for trial in range(n_trials_per_type):
            result = run_single_trial(panel, drift_type, pipeline, seed=trial)
            result["trial"] = trial
            rows.append(result)
            print(f"[{drift_type}] trial {trial}: detected={result['detected']} "
                  f"rca_correct={result['rca_correct']} "
                  f"time_to_insight={result['time_to_insight_sec']}s")

    results_df = pd.DataFrame(rows)
    return results_df


def summarize(results_df: pd.DataFrame) -> pd.DataFrame:
    summary = results_df.groupby("drift_type").agg(
        detection_rate=("detected", "mean"),
        rca_accuracy=("rca_correct", "mean"),
        mean_time_to_insight_sec=("time_to_insight_sec", "mean"),
        n_trials=("trial", "count"),
    ).reset_index()
    summary["detection_rate"] = (summary["detection_rate"] * 100).round(1)
    summary["rca_accuracy"] = (summary["rca_accuracy"] * 100).round(1)
    return summary


if __name__ == "__main__":
    results_df = run_evaluation(n_trials_per_type=5)
    summary = summarize(results_df)

    print("\n=== Summary ===")
    print(summary.to_string(index=False))

    results_df.to_csv("../outputs/evaluation_results.csv", index=False)
    summary.to_csv("../outputs/evaluation_summary.csv", index=False)
    print("\nSaved -> outputs/evaluation_results.csv")
    print("Saved -> outputs/evaluation_summary.csv")
