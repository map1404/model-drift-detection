"""
Generates a small synthetic dataset that matches the M5 file schema
EXACTLY (same column names/types as calendar.csv, sell_prices.csv,
sales_train_validation.csv). Used only for developing/testing the
pipeline before the real Kaggle files are available. Swap in the
real files later -- no code changes needed elsewhere.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def make_synthetic_m5(out_dir: str | Path, n_items=40, n_stores=3, n_days=400, seed=42):
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cats = ["FOODS", "HOBBIES", "HOUSEHOLD"]
    states = ["CA", "TX", "WI"]
    stores = [f"{states[i % 3]}_{i+1}" for i in range(n_stores)]

    items = []
    for i in range(n_items):
        cat = cats[i % len(cats)]
        dept = f"{cat}_{(i % 3) + 1}"
        items.append({
            "item_id": f"{dept}_{i:03d}",
            "dept_id": dept,
            "cat_id": cat,
        })
    items_df = pd.DataFrame(items)

    # --- calendar.csv ---
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    calendar = pd.DataFrame({
        "date": dates,
        "wm_yr_wk": [11101 + (d.isocalendar().week) for d in dates],
        "weekday": dates.strftime("%A"),
        "wday": dates.weekday + 1,
        "month": dates.month,
        "year": dates.year,
        "d": [f"d_{i+1}" for i in range(n_days)],
        "event_name_1": [None] * n_days,
        "event_type_1": [None] * n_days,
        "snap_CA": rng.integers(0, 2, n_days),
        "snap_TX": rng.integers(0, 2, n_days),
        "snap_WI": rng.integers(0, 2, n_days),
    })
    # sprinkle a couple of events (e.g. Black Friday-style spikes)
    for idx in rng.choice(n_days, size=4, replace=False):
        calendar.loc[idx, "event_name_1"] = "PromoEvent"
        calendar.loc[idx, "event_type_1"] = "Cultural"

    # --- sell_prices.csv ---
    price_rows = []
    for _, item in items_df.iterrows():
        base_price = rng.uniform(3, 80)
        for store in stores:
            for wk in calendar["wm_yr_wk"].unique():
                jitter = rng.normal(0, 0.03)
                price_rows.append({
                    "store_id": store,
                    "item_id": item["item_id"],
                    "wm_yr_wk": wk,
                    "sell_price": round(max(0.5, base_price * (1 + jitter)), 2),
                })
    prices = pd.DataFrame(price_rows)

    # --- sales_train_validation.csv (wide format) ---
    day_cols = [f"d_{i+1}" for i in range(n_days)]
    sales_rows = []
    t = np.arange(n_days)
    for _, item in items_df.iterrows():
        base_level = rng.uniform(5, 40)
        seasonality = 5 * np.sin(2 * np.pi * t / 7)  # weekly seasonality
        for store in stores:
            noise = rng.normal(0, 3, n_days)
            demand = np.clip(base_level + seasonality + noise, 0, None)
            row = {
                "id": f"{item['item_id']}_{store}_validation",
                "item_id": item["item_id"],
                "dept_id": item["dept_id"],
                "cat_id": item["cat_id"],
                "store_id": store,
                "state_id": store.split("_")[0],
            }
            row.update({d: int(v) for d, v in zip(day_cols, demand)})
            sales_rows.append(row)
    sales = pd.DataFrame(sales_rows)

    calendar.to_csv(out_dir / "calendar.csv", index=False)
    prices.to_csv(out_dir / "sell_prices.csv", index=False)
    sales.to_csv(out_dir / "sales_train_validation.csv", index=False)

    print(f"Synthetic M5-schema data written to {out_dir}")
    print(f"  calendar.csv: {calendar.shape}")
    print(f"  sell_prices.csv: {prices.shape}")
    print(f"  sales_train_validation.csv: {sales.shape}")


if __name__ == "__main__":
    make_synthetic_m5("../../data/raw")
