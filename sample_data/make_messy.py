 # make_messy.py - creates a deliberately messy dataset plus a clean "truth" copy.
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(21)
n = 300

clean = pd.DataFrame({
    "order_id": range(1001, 1001 + n),
    "order_date": (pd.Timestamp("2025-01-01")
                   + pd.to_timedelta(rng.integers(0, 365, n), unit="D")).strftime("%Y-%m-%d"),
    "customer": [f"Customer_{i:02d}" for i in rng.integers(1, 21, n)],
    "region": rng.choice(["North", "South", "East", "West"], n),
    "amount": np.round(rng.uniform(20, 2000, n), 2),
    "status": rng.choice(["completed", "cancelled", "refunded"], n, p=[0.8, 0.12, 0.08]),
    "quantity": rng.integers(1, 11, n),
})
clean.loc[rng.choice(n, 8, replace=False), "amount"] = np.nan   # 8 genuinely missing amounts

# ---------- make a messy copy ----------
messy = clean.copy()

# 1. mixed date formats (all unambiguous)
fmts = ["%Y-%m-%d", "%d %b %Y", "%b %d, %Y"]
dates = pd.to_datetime(messy["order_date"])
messy["order_date"] = [d.strftime(fmts[k]) for d, k in zip(dates, rng.integers(0, 3, n))]

# 2. inconsistent capitalization and stray spaces
def vary(s):
    return [s, s.lower(), s.upper(), f"  {s} "][rng.integers(0, 4)]

messy["region"] = [vary(s) for s in messy["region"]]
messy["status"] = [vary(s) for s in messy["status"]]

# 3. money stored as text, sometimes with $ and commas
def money(x):
    if pd.isna(x):
        return ""
    return f"${x:,.2f}" if rng.random() < 0.6 else f"{x:.2f}"

messy["amount"] = [money(x) for x in messy["amount"]]

# 4. 12 duplicated rows, then shuffle
messy = pd.concat([messy, messy.sample(12, random_state=3)])
messy = messy.sample(frac=1, random_state=5).reset_index(drop=True)

messy.to_csv("sample_data/messy_orders.csv", index=False)
Path("sample_data/_truth").mkdir(exist_ok=True)
clean.to_csv("sample_data/_truth/messy_orders_clean.csv", index=False)
print("Created messy_orders.csv with", len(messy), "rows (300 unique orders)")