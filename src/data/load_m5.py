"""
M5 Forecasting - Accuracy dataset loader.

Expects the three official Kaggle files in `data_dir`:
    - calendar.csv
    - sell_prices.csv
    - sales_train_validation.csv   (or sales_train_evaluation.csv)

Reshapes the wide day-level sales table into a long
(item_id, store_id, date, sales) panel and joins calendar +
price context, matching the "demand & pricing" framing used
in the research proposal (Section 3).
"""

from pathlib import Path
import pandas as pd
import numpy as np


REQUIRED_FILES = ["calendar.csv", "sell_prices.csv"]
SALES_FILE_CANDIDATES = ["sales_train_validation.csv", "sales_train_evaluation.csv"]


def _find_sales_file(data_dir: Path) -> Path:
    for name in SALES_FILE_CANDIDATES:
        p = data_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(
        f"No sales file found in {data_dir}. Expected one of {SALES_FILE_CANDIDATES}"
    )


def load_raw_m5(data_dir: str | Path):
    """Load the three raw M5 tables. Raises a clear error listing what's missing."""
    data_dir = Path(data_dir)
    missing = [f for f in REQUIRED_FILES if not (data_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing M5 files in {data_dir}: {missing}. "
            f"Download from Kaggle (M5 Forecasting - Accuracy) and place them here."
        )

    calendar = pd.read_csv(data_dir / "calendar.csv", parse_dates=["date"])
    prices = pd.read_csv(data_dir / "sell_prices.csv")
    sales_path = _find_sales_file(data_dir)
    sales = pd.read_csv(sales_path)

    return calendar, prices, sales


def melt_sales(sales: pd.DataFrame, n_last_days: int | None = None) -> pd.DataFrame:
    """Wide (one column per day 'd_1'...'d_1913') -> long panel."""
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    day_cols = [c for c in sales.columns if c.startswith("d_")]

    if n_last_days is not None:
        day_cols = day_cols[-n_last_days:]

    long_df = sales.melt(
        id_vars=id_cols, value_vars=day_cols, var_name="d", value_name="sales"
    )
    return long_df


def build_demand_price_panel(data_dir: str | Path, n_last_days: int | None = 400) -> pd.DataFrame:
    """
    Full pipeline: raw M5 files -> long panel with date, price, sales,
    calendar/event context. This is the table the drift-detection agents
    will operate on. Mirrors the "e-commerce demand & pricing" scenario
    described in the proposal (Section 3).

    n_last_days: keep only the most recent N days (M5 has ~1,913 days;
    trimming keeps things fast for prototyping). Set to None for full history.
    """
    calendar, prices, sales = load_raw_m5(data_dir)

    long_df = melt_sales(sales, n_last_days=n_last_days)

    # attach date + week/event context
    long_df = long_df.merge(
        calendar[["d", "date", "wm_yr_wk", "event_name_1", "event_type_1",
                  "snap_CA", "snap_TX", "snap_WI"]],
        on="d", how="left"
    )

    # attach price (keyed by store_id, item_id, wm_yr_wk)
    long_df = long_df.merge(
        prices, on=["store_id", "item_id", "wm_yr_wk"], how="left"
    )

    long_df = long_df.sort_values(["item_id", "store_id", "date"]).reset_index(drop=True)
    long_df["revenue"] = long_df["sales"] * long_df["sell_price"]

    return long_df


if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "../../data/raw"
    df = build_demand_price_panel(data_dir)
    print(df.head())
    print(df.shape)
