"""
Synthetic drift injection, matching the three drift types described
in the proposal's Methodology (Section 4):

  1. Sudden drift      - abrupt price shock on a slice of items
  2. Gradual drift      - slow shift in a demographic/behavioral feature
  3. Intermittent drift - temporary spikes (e.g. out-of-stock flag)

Each injector returns:
  - the modified panel
  - a ground-truth "drift log" (what changed, when, where) used later
    to score RCA Accuracy against what the agents actually find.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def inject_sudden_drift(
    df: pd.DataFrame,
    start_date: str,
    magnitude: float = 0.5,
    slice_col: str = "cat_id",
    slice_value: str | None = None,
    target_col: str = "sell_price",
) -> tuple[pd.DataFrame, dict]:
    """
    Abrupt shift: from `start_date` onward, `target_col` jumps by
    `magnitude` (relative, e.g. 0.5 = +50%) for rows matching
    slice_col == slice_value (or all rows if slice_value is None).
    """
    df = df.copy()
    df[target_col] = df[target_col].astype(float)
    if slice_value is None:
        slice_value = df[slice_col].dropna().unique()[0]

    mask = (df["date"] >= pd.Timestamp(start_date)) & (df[slice_col] == slice_value)
    df.loc[mask, target_col] = df.loc[mask, target_col] * (1 + magnitude)

    log = {
        "drift_type": "sudden",
        "start_date": start_date,
        "end_date": None,
        "slice_col": slice_col,
        "slice_value": slice_value,
        "target_col": target_col,
        "magnitude": magnitude,
        "n_rows_affected": int(mask.sum()),
    }
    return df, log


def inject_gradual_drift(
    df: pd.DataFrame,
    start_date: str,
    end_date: str,
    total_magnitude: float = 0.4,
    slice_col: str = "state_id",
    slice_value: str | None = None,
    target_col: str = "sales",
) -> tuple[pd.DataFrame, dict]:
    """
    Slow linear ramp: target_col drifts smoothly from 0 to
    total_magnitude (relative) between start_date and end_date,
    for the given slice. Simulates e.g. a demographic shift.
    """
    df = df.copy()
    df[target_col] = df[target_col].astype(float)
    if slice_value is None:
        slice_value = df[slice_col].dropna().unique()[0]

    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    mask = (df["date"] >= start) & (df["date"] <= end) & (df[slice_col] == slice_value)

    span_days = max((end - start).days, 1)
    progress = (df.loc[mask, "date"] - start).dt.days / span_days
    ramp = 1 + total_magnitude * progress

    df.loc[mask, target_col] = df.loc[mask, target_col] * ramp

    # also continue the shift at full magnitude after end_date (permanent shift)
    mask_after = (df["date"] > end) & (df[slice_col] == slice_value)
    df.loc[mask_after, target_col] = df.loc[mask_after, target_col] * (1 + total_magnitude)

    log = {
        "drift_type": "gradual",
        "start_date": start_date,
        "end_date": end_date,
        "slice_col": slice_col,
        "slice_value": slice_value,
        "target_col": target_col,
        "magnitude": total_magnitude,
        "n_rows_affected": int(mask.sum() + mask_after.sum()),
    }
    return df, log


def inject_intermittent_drift(
    df: pd.DataFrame,
    n_spikes: int = 5,
    spike_len_days: int = 2,
    magnitude: float = -0.9,
    slice_col: str = "item_id",
    slice_value: str | None = None,
    target_col: str = "sales",
    seed: int = 0,
) -> tuple[pd.DataFrame, dict]:
    """
    Temporary spikes: e.g. an out-of-stock event that tanks sales
    for a short window, several times, then recovers. magnitude is
    relative (e.g. -0.9 = sales drop to 10% of normal during spike).
    """
    df = df.copy()
    df[target_col] = df[target_col].astype(float)
    rng = np.random.default_rng(seed)
    if slice_value is None:
        slice_value = df[slice_col].dropna().unique()[0]

    slice_mask = df[slice_col] == slice_value
    dates = np.sort(df.loc[slice_mask, "date"].unique())
    if len(dates) <= spike_len_days:
        raise ValueError("Not enough dates in slice to inject intermittent drift.")

    spike_starts = rng.choice(len(dates) - spike_len_days, size=min(n_spikes, len(dates) - spike_len_days), replace=False)
    spike_windows = []
    total_affected = 0
    for s in spike_starts:
        window_dates = dates[s: s + spike_len_days]
        spike_windows.append((str(window_dates[0]), str(window_dates[-1])))
        mask = slice_mask & df["date"].isin(window_dates)
        df.loc[mask, target_col] = df.loc[mask, target_col] * (1 + magnitude)
        total_affected += int(mask.sum())

    log = {
        "drift_type": "intermittent",
        "spike_windows": spike_windows,
        "slice_col": slice_col,
        "slice_value": slice_value,
        "target_col": target_col,
        "magnitude": magnitude,
        "n_rows_affected": total_affected,
    }
    return df, log


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from data.load_m5 import build_demand_price_panel

    panel = build_demand_price_panel("../../data/raw")
    mid_date = panel["date"].quantile(0.6)

    drifted, log = inject_sudden_drift(panel, start_date=str(mid_date.date()), slice_col="cat_id")
    print("Sudden drift log:", log)

    drifted2, log2 = inject_gradual_drift(
        panel, start_date=str(mid_date.date()),
        end_date=str(panel["date"].max().date()), slice_col="state_id"
    )
    print("Gradual drift log:", log2)

    drifted3, log3 = inject_intermittent_drift(panel, slice_col="item_id")
    print("Intermittent drift log:", log3)
