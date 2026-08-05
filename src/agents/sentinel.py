"""
The Sentinel (Monitoring Agent) — proposal Section 4.

Continuously compares a reference window ("training"/baseline period)
against a current window using distributional divergence metrics:
  - Jensen-Shannon divergence (numeric + categorical features)
  - L-infinity distance (max deviation between empirical CDFs / histograms)

Purely statistical -- no LLM calls, per current build priority.

Output: a DriftAlert per monitored feature/day-window, which the
Investigator agent will consume for root-cause slicing.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon


@dataclass
class DriftAlert:
    feature: str
    window_start: str
    window_end: str
    js_divergence: float
    l_inf_distance: float
    is_drift: bool
    threshold: float


def _to_probability_vector(values: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """Histogram a numeric array into a normalized probability vector over shared bins."""
    counts, _ = np.histogram(values, bins=bins)
    probs = counts.astype(float)
    probs = probs + 1e-9  # avoid zero-probability issues in JS divergence
    return probs / probs.sum()


def _categorical_probability_vector(values: pd.Series, categories: list) -> np.ndarray:
    counts = values.value_counts().reindex(categories, fill_value=0).astype(float)
    counts = counts + 1e-9
    return (counts / counts.sum()).values


def compute_js_divergence_numeric(ref: pd.Series, cur: pd.Series, n_bins: int = 30) -> float:
    combined = pd.concat([ref, cur]).dropna()
    if combined.empty:
        return 0.0
    bins = np.histogram_bin_edges(combined, bins=n_bins)
    p = _to_probability_vector(ref.dropna().values, bins)
    q = _to_probability_vector(cur.dropna().values, bins)
    dist = jensenshannon(p, q, base=2)
    dist = 0.0 if np.isnan(dist) else dist
    return float(dist ** 2)  # squared JS distance = JS divergence


def compute_js_divergence_categorical(ref: pd.Series, cur: pd.Series) -> float:
    categories = sorted(set(ref.dropna().unique()) | set(cur.dropna().unique()))
    if not categories:
        return 0.0
    p = _categorical_probability_vector(ref, categories)
    q = _categorical_probability_vector(cur, categories)
    dist = jensenshannon(p, q, base=2)
    dist = 0.0 if np.isnan(dist) else dist
    return float(dist ** 2)


def compute_l_inf_distance(ref: pd.Series, cur: pd.Series, n_points: int = 200) -> float:
    """Max absolute difference between empirical CDFs of ref and cur."""
    ref, cur = ref.dropna().values, cur.dropna().values
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    grid = np.linspace(
        min(ref.min(), cur.min()), max(ref.max(), cur.max()), n_points
    )
    cdf_ref = np.searchsorted(np.sort(ref), grid, side="right") / len(ref)
    cdf_cur = np.searchsorted(np.sort(cur), grid, side="right") / len(cur)
    return float(np.max(np.abs(cdf_ref - cdf_cur)))


class Sentinel:
    """
    Sliding-window monitor. Splits the panel into a reference window
    and a current window, computes divergence per feature, and raises
    DriftAlerts for features exceeding threshold.
    """

    NUMERIC_FEATURES = ["sales", "sell_price", "revenue"]
    CATEGORICAL_FEATURES = ["cat_id", "state_id"]

    def __init__(self, js_threshold: float = 0.05, l_inf_threshold: float = 0.15):
        self.js_threshold = js_threshold
        self.l_inf_threshold = l_inf_threshold

    def scan(
        self,
        df: pd.DataFrame,
        reference_window: tuple[str, str],
        current_window: tuple[str, str],
    ) -> list[DriftAlert]:
        ref = df[(df["date"] >= reference_window[0]) & (df["date"] <= reference_window[1])]
        cur = df[(df["date"] >= current_window[0]) & (df["date"] <= current_window[1])]

        alerts = []

        for feat in self.NUMERIC_FEATURES:
            if feat not in df.columns:
                continue
            js = compute_js_divergence_numeric(ref[feat], cur[feat])
            l_inf = compute_l_inf_distance(ref[feat], cur[feat])
            is_drift = (js > self.js_threshold) or (l_inf > self.l_inf_threshold)
            alerts.append(DriftAlert(
                feature=feat,
                window_start=current_window[0],
                window_end=current_window[1],
                js_divergence=round(js, 4),
                l_inf_distance=round(l_inf, 4),
                is_drift=is_drift,
                threshold=self.js_threshold,
            ))

        for feat in self.CATEGORICAL_FEATURES:
            if feat not in df.columns:
                continue
            js = compute_js_divergence_categorical(ref[feat], cur[feat])
            is_drift = js > self.js_threshold
            alerts.append(DriftAlert(
                feature=feat,
                window_start=current_window[0],
                window_end=current_window[1],
                js_divergence=round(js, 4),
                l_inf_distance=float("nan"),
                is_drift=is_drift,
                threshold=self.js_threshold,
            ))

        return alerts

    def scan_rolling(
        self, df: pd.DataFrame, reference_window: tuple[str, str],
        step_days: int = 7, window_days: int = 7,
    ) -> pd.DataFrame:
        """Roll a current-window across the full date range, returning a
        long table of alerts over time -- useful for plotting drift onset."""
        start = pd.Timestamp(reference_window[1]) + pd.Timedelta(days=1)
        end = df["date"].max()
        rows = []
        cur_start = start
        while cur_start <= end:
            cur_end = min(cur_start + pd.Timedelta(days=window_days - 1), end)
            alerts = self.scan(
                df, reference_window,
                (str(cur_start.date()), str(cur_end.date()))
            )
            for a in alerts:
                rows.append(a.__dict__)
            cur_start += pd.Timedelta(days=step_days)
        return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from data.load_m5 import build_demand_price_panel
    from drift.inject_drift import inject_sudden_drift

    panel = build_demand_price_panel("../../data/raw")
    mid_date = str(panel["date"].quantile(0.6).date())
    drifted, log = inject_sudden_drift(panel, start_date=mid_date, slice_col="cat_id", magnitude=0.6)
    print("Injected:", log)

    sentinel = Sentinel(js_threshold=0.02, l_inf_threshold=0.1)
    ref_window = (str(panel["date"].min().date()), mid_date)
    cur_window = (mid_date, str(panel["date"].max().date()))

    alerts = sentinel.scan(drifted, ref_window, cur_window)
    print("\n--- Sentinel Alerts ---")
    for a in alerts:
        flag = "DRIFT" if a.is_drift else "ok"
        print(f"[{flag}] {a.feature}: JS={a.js_divergence}, L_inf={a.l_inf_distance}")
