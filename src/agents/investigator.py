"""
The Investigator (Root-Cause Analysis Agent) — proposal Section 4.

Given a Sentinel DriftAlert on some numeric feature (e.g. sell_price
drifted), automatically slices the data along candidate dimensions
(cat_id, dept_id, state_id, store_id, item_id) to localize WHICH
segment is responsible -- e.g. "drift is concentrated in FOODS /
CA_1", rather than a diffuse global signal.

Method: "divergence removal" slice scoring.
  baseline = divergence(reference[feature], current[feature])
  for each candidate slice s:
      current_without_s = current[ NOT in slice s ]
      score(s) = baseline - divergence(reference[feature], current_without_s[feature])

  A high positive score means removing that slice substantially
  reduces the measured drift -- i.e. that slice is a major driver.
  This is a simple, fast, model-free localization method (no
  external ML/LLM calls), matching the "statistical core first"
  build priority.
"""

from __future__ import annotations
from dataclasses import dataclass
import pandas as pd

from sentinel import compute_js_divergence_numeric, compute_l_inf_distance, DriftAlert


@dataclass
class SliceResult:
    slice_col: str
    slice_value: object
    score: float
    baseline_divergence: float
    divergence_without_slice: float
    n_rows_in_slice: int
    pct_of_current_window: float


class Investigator:
    CANDIDATE_SLICE_COLS = ["cat_id", "dept_id", "state_id", "store_id", "item_id"]

    def __init__(self, metric: str = "js"):
        assert metric in ("js", "l_inf")
        self.metric = metric

    def _divergence(self, ref: pd.Series, cur: pd.Series) -> float:
        if self.metric == "js":
            return compute_js_divergence_numeric(ref, cur)
        return compute_l_inf_distance(ref, cur)

    def investigate(
        self,
        df: pd.DataFrame,
        alert: DriftAlert,
        reference_window: tuple[str, str],
        current_window: tuple[str, str],
        top_k: int = 5,
        min_slice_size: int = 5,
    ) -> list[SliceResult]:
        target_col = alert.feature
        ref = df[(df["date"] >= reference_window[0]) & (df["date"] <= reference_window[1])]
        cur = df[(df["date"] >= current_window[0]) & (df["date"] <= current_window[1])]

        baseline = self._divergence(ref[target_col], cur[target_col])
        n_cur = len(cur)

        results: list[SliceResult] = []
        for slice_col in self.CANDIDATE_SLICE_COLS:
            if slice_col not in df.columns:
                continue
            for slice_value in cur[slice_col].dropna().unique():
                slice_mask = cur[slice_col] == slice_value
                n_slice = int(slice_mask.sum())
                if n_slice < min_slice_size:
                    continue

                cur_without = cur.loc[~slice_mask, target_col]
                div_without = self._divergence(ref[target_col], cur_without)
                score = baseline - div_without

                results.append(SliceResult(
                    slice_col=slice_col,
                    slice_value=slice_value,
                    score=round(float(score), 5),
                    baseline_divergence=round(float(baseline), 5),
                    divergence_without_slice=round(float(div_without), 5),
                    n_rows_in_slice=n_slice,
                    pct_of_current_window=round(100 * n_slice / max(n_cur, 1), 2),
                ))

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from data.load_m5 import build_demand_price_panel
    from drift.inject_drift import inject_sudden_drift
    from sentinel import Sentinel

    panel = build_demand_price_panel("../../data/raw")
    mid_date = str(panel["date"].quantile(0.6).date())
    drifted, log = inject_sudden_drift(
        panel, start_date=mid_date, slice_col="cat_id", slice_value="HOBBIES", magnitude=0.7
    )
    print("Injected (ground truth):", log)

    ref_window = (str(panel["date"].min().date()), mid_date)
    cur_window = (mid_date, str(panel["date"].max().date()))

    sentinel = Sentinel(js_threshold=0.02, l_inf_threshold=0.1)
    alerts = sentinel.scan(drifted, ref_window, cur_window)
    price_alert = next(a for a in alerts if a.feature == "sell_price")
    print(f"\nSentinel alert: sell_price drift={price_alert.is_drift}, JS={price_alert.js_divergence}")

    investigator = Investigator(metric="js")
    results = investigator.investigate(drifted, price_alert, ref_window, cur_window, top_k=5)

    print("\n--- Investigator: Top candidate root-cause slices ---")
    for r in results:
        print(f"{r.slice_col}={r.slice_value!r}  score={r.score}  "
              f"(n={r.n_rows_in_slice}, {r.pct_of_current_window}% of window)")
