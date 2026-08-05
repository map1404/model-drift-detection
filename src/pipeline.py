"""
Pipeline orchestrator — wires The Sentinel, The Investigator, and
The Synthesizer into a single callable multi-agent system, matching
the architecture in proposal Section 4.

Usage:
    from pipeline import DriftDetectionPipeline
    pipeline = DriftDetectionPipeline()
    reports = pipeline.run(df, reference_window, current_window)
"""

from __future__ import annotations
import sys
import json
from dataclasses import asdict
import pandas as pd

sys.path.insert(0, "agents")
sys.path.insert(0, ".")
from agents.sentinel import Sentinel, DriftAlert
from agents.investigator import Investigator
from agents.synthesizer import Synthesizer, DriftReport


class DriftDetectionPipeline:
    def __init__(
        self,
        js_threshold: float = 0.015,
        l_inf_threshold: float = 0.06,
        investigator_metric: str = "js",
        top_k_slices: int = 5,
    ):
        self.sentinel = Sentinel(js_threshold=js_threshold, l_inf_threshold=l_inf_threshold)
        self.investigator = Investigator(metric=investigator_metric)
        self.synthesizer = Synthesizer()
        self.top_k_slices = top_k_slices

    def run(
        self,
        df: pd.DataFrame,
        reference_window: tuple[str, str],
        current_window: tuple[str, str],
        only_numeric_slicing: bool = True,
    ) -> list[DriftReport]:
        """
        Full pass: detect drift across monitored features, then for
        every feature that IS drifting, run root-cause localization
        and generate an explanation report.
        """
        alerts = self.sentinel.scan(df, reference_window, current_window)
        drifted_alerts = [a for a in alerts if a.is_drift]

        reports = []
        for alert in drifted_alerts:
            # Investigator's slicing logic operates on numeric target columns
            if only_numeric_slicing and alert.feature not in self.investigator.__class__.__dict__.get(
                "NUMERIC_OK", ["sales", "sell_price", "revenue"]
            ):
                pass  # fall through -- numeric features are exactly what Sentinel flags for these 3

            top_slices = self.investigator.investigate(
                df, alert, reference_window, current_window, top_k=self.top_k_slices
            )
            report = self.synthesizer.generate_report(df, alert, top_slices, current_window)
            reports.append(report)

        return reports

    @staticmethod
    def reports_to_json(reports: list[DriftReport]) -> str:
        return json.dumps([asdict(r) for r in reports], indent=2, default=str)


if __name__ == "__main__":
    from data.load_m5 import build_demand_price_panel
    from drift.inject_drift import inject_sudden_drift, inject_gradual_drift

    panel = build_demand_price_panel("../data/raw")
    mid_date = str(panel["date"].quantile(0.6).date())

    drifted, log1 = inject_sudden_drift(
        panel, start_date=mid_date, slice_col="cat_id", slice_value="HOBBIES", magnitude=0.7
    )
    drifted, log2 = inject_gradual_drift(
        drifted, start_date=mid_date, end_date=str(panel["date"].max().date()),
        slice_col="state_id", slice_value="TX", total_magnitude=0.5, target_col="sales"
    )
    print("Injected:", log1)
    print("Injected:", log2)

    ref_window = (str(panel["date"].min().date()), mid_date)
    cur_window = (mid_date, str(panel["date"].max().date()))

    pipeline = DriftDetectionPipeline(js_threshold=0.02, l_inf_threshold=0.1)
    reports = pipeline.run(drifted, ref_window, cur_window)

    print(f"\n{len(reports)} drift report(s) generated.\n")
    for r in reports:
        print("=" * 70)
        print(f"FEATURE: {r.feature}")
        print(r.narrative)
        print("Recommended actions:")
        for a in r.recommended_actions:
            print(" -", a)
        print()

    with open("../outputs/sample_report.json", "w") as f:
        f.write(pipeline.reports_to_json(reports))
    print("Saved -> outputs/sample_report.json")
