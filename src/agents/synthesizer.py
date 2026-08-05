"""
The Synthesizer (Explanation Agent) — proposal Section 4.

Takes the Sentinel's alert + the Investigator's ranked candidate
slices, cross-references calendar/event context (promotions, SNAP
days) that overlaps the drift window, and produces:
  1. a natural-language narrative explaining WHAT drifted and WHERE
  2. a plausible cause hypothesis (calendar event vs. no known event
     -> recommend checking pipeline/data quality)
  3. concrete recommended actions

Template/rule-based by design (no LLM call) per current build
priority -- this module's `generate_report` is the natural place to
later swap in an LLM call for richer narrative generation, without
changing its interface.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
import pandas as pd

from sentinel import DriftAlert
from investigator import SliceResult


@dataclass
class DriftReport:
    feature: str
    window_start: str
    window_end: str
    js_divergence: float
    l_inf_distance: float
    top_slice_col: str | None
    top_slice_value: object
    top_slice_score: float | None
    calendar_context: list[str]
    narrative: str
    recommended_actions: list[str]


class Synthesizer:

    def _get_calendar_context(
        self, df: pd.DataFrame, current_window: tuple[str, str]
    ) -> list[str]:
        """Look for events / SNAP days overlapping the drift window."""
        mask = (df["date"] >= current_window[0]) & (df["date"] <= current_window[1])
        window_df = df.loc[mask]

        context = []
        if "event_name_1" in window_df.columns:
            events = window_df["event_name_1"].dropna().unique().tolist()
            for e in events:
                context.append(f"calendar event '{e}' occurred within the drift window")

        for snap_col in ("snap_CA", "snap_TX", "snap_WI"):
            if snap_col in window_df.columns and window_df[snap_col].sum() > 0:
                pct = 100 * window_df[snap_col].mean()
                if pct > 50:
                    context.append(f"{snap_col} was active on {pct:.0f}% of days in this window")

        return context

    def _build_narrative(
        self,
        alert: DriftAlert,
        top_slices: list[SliceResult],
        calendar_context: list[str],
    ) -> tuple[str, list[str]]:
        feature = alert.feature
        lines = []

        lines.append(
            f"Drift detected in '{feature}' between {alert.window_start} and "
            f"{alert.window_end} (JS divergence={alert.js_divergence}, "
            f"L-inf distance={alert.l_inf_distance})."
        )

        if top_slices:
            top = top_slices[0]
            lines.append(
                f"Root-cause analysis localizes the drift primarily to "
                f"{top.slice_col} = '{top.slice_value}' "
                f"({top.pct_of_current_window}% of the current window, "
                f"contribution score {top.score})."
            )
            if len(top_slices) > 1 and top_slices[1].score > 0.4 * top.score:
                second = top_slices[1]
                lines.append(
                    f"A secondary contributor is {second.slice_col} = "
                    f"'{second.slice_value}' (score {second.score})."
                )
        else:
            lines.append(
                "No single slice explains the drift strongly -- the shift "
                "appears diffuse/global rather than localized."
            )

        recommendations = []
        if calendar_context:
            lines.append("This window coincides with: " + "; ".join(calendar_context) + ".")
            recommendations.append(
                "Likely a demand/pricing effect tied to the identified calendar "
                "event(s) rather than a data quality issue -- verify against "
                "marketing/promo calendar before retraining."
            )
        else:
            lines.append(
                "No known calendar event or SNAP anomaly overlaps this window."
            )
            recommendations.append(
                "No obvious business explanation found -- recommend checking "
                "upstream data pipeline logs and ingestion jobs for the "
                "affected slice for possible data quality issues."
            )

        if top_slices:
            top = top_slices[0]
            recommendations.append(
                f"Prioritize investigation/monitoring on {top.slice_col} = "
                f"'{top.slice_value}'; consider a localized model recalibration "
                f"or feature-weight adjustment scoped to this slice rather than "
                f"a full model retrain."
            )

        return " ".join(lines), recommendations

    def generate_report(
        self,
        df: pd.DataFrame,
        alert: DriftAlert,
        top_slices: list[SliceResult],
        current_window: tuple[str, str],
    ) -> DriftReport:
        calendar_context = self._get_calendar_context(df, current_window)
        narrative, recommendations = self._build_narrative(alert, top_slices, calendar_context)

        top = top_slices[0] if top_slices else None
        return DriftReport(
            feature=alert.feature,
            window_start=alert.window_start,
            window_end=alert.window_end,
            js_divergence=alert.js_divergence,
            l_inf_distance=alert.l_inf_distance,
            top_slice_col=top.slice_col if top else None,
            top_slice_value=top.slice_value if top else None,
            top_slice_score=top.score if top else None,
            calendar_context=calendar_context,
            narrative=narrative,
            recommended_actions=recommendations,
        )


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from data.load_m5 import build_demand_price_panel
    from drift.inject_drift import inject_sudden_drift
    from sentinel import Sentinel
    from investigator import Investigator

    panel = build_demand_price_panel("../../data/raw")
    mid_date = str(panel["date"].quantile(0.6).date())
    drifted, log = inject_sudden_drift(
        panel, start_date=mid_date, slice_col="cat_id", slice_value="HOBBIES", magnitude=0.7
    )

    ref_window = (str(panel["date"].min().date()), mid_date)
    cur_window = (mid_date, str(panel["date"].max().date()))

    sentinel = Sentinel(js_threshold=0.02, l_inf_threshold=0.1)
    alerts = sentinel.scan(drifted, ref_window, cur_window)
    price_alert = next(a for a in alerts if a.feature == "sell_price")

    investigator = Investigator(metric="js")
    top_slices = investigator.investigate(drifted, price_alert, ref_window, cur_window, top_k=5)

    synthesizer = Synthesizer()
    report = synthesizer.generate_report(drifted, price_alert, top_slices, cur_window)

    print("\n--- Synthesizer Report ---")
    print("Narrative:\n", report.narrative)
    print("\nRecommended actions:")
    for r in report.recommended_actions:
        print(" -", r)
