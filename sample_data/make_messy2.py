# make_messy2.py - a second, different messy dataset for UNSEEN testing.
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(99)
n = 250

clean = pd.DataFrame({
    "txn_id": range(5001, 5001 + n),
    "sold_on": (pd.Timestamp("2025-01-01")
                + pd.to_timedelta(rng.integers(0, 365, n), unit="D")).strftime("%Y-%m-%d"),
    "shop": rng.choice(["Karachi", "Lahore", "Islamabad", "Peshawar"], n),
    "item": rng.choice(["Rice", "Flour", "Oil", "Sugar", "Tea"], n),
    "price": rng.integers(50, 5000, n),
    "qty": rng.integers(1, 21, n).astype(float),
    "discount_pct": rng.choice([0, 5, 10, 15], n),
})
clean.loc[rng.choice(n, 6, replace=False), "qty"] = np.nan   # 6 missing quantities

messy = clean.copy()

# mixed date formats
fmts = ["%Y-%m-%d", "%d %b %Y", "%B %d, %Y"]
dates = pd.to_datetime(messy["sold_on"])
messy["sold_on"] = [d.strftime(fmts[k]) for d, k in zip(dates, rng.integers(0, 3, n))]

# inconsistent capitalization and spaces
def vary(s):
    return [s, s.lower(), s.upper(), f" {s}  "][rng.integers(0, 4)]

messy["shop"] = [vary(s) for s in messy["shop"]]

# prices as text with a Rs prefix and thousands separators
def rs(x):
    k = rng.integers(0, 3)
    return [f"Rs {x:,}", f"Rs. {x:,}", f"{x}"][k]

messy["price"] = [rs(int(x)) for x in messy["price"]]

# quantities: missing values written as N/A, n/a or blank
messy["qty"] = [
    (["N/A", "n/a", ""][rng.integers(0, 3)] if pd.isna(x) else str(int(x)))
    for x in messy["qty"]
]

# discounts as percent strings
messy["discount_pct"] = [f"{int(x)}%" for x in messy["discount_pct"]]

# 10 duplicate rows, then shuffle
messy = pd.concat([messy, messy.sample(10, random_state=4)])
messy = messy.sample(frac=1, random_state=8).reset_index(drop=True)

messy.to_csv("sample_data/sales_log.csv", index=False)
Path("sample_data/_truth").mkdir(exist_ok=True)
clean.to_csv("sample_data/_truth/sales_log_clean.csv", index=False)
print("Created sales_log.csv with", len(messy), "rows (250 unique transactions)")