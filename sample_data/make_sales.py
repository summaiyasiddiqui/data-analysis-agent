# make_sales.py - creates a small fake sales dataset for testing.
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)  # fixed seed: same data every time
n = 200

prices = {"Laptop": 900, "Phone": 600, "Tablet": 350, "Headphones": 80}
product = rng.choice(list(prices), n)
units = rng.integers(1, 10, n)

df = pd.DataFrame({
    "order_id": range(1, n + 1),
    "date": pd.date_range("2025-01-01", periods=n, freq="D"),
    "region": rng.choice(["North", "South", "East", "West"], n),
    "product": product,
    "units": units,
    "revenue": [u * prices[p] for u, p in zip(units, product)],
})

# Add a few missing values on purpose, so we can test how the agent handles them.
df.loc[rng.choice(n, 5, replace=False), "region"] = None

df.to_csv("sample_data/sales.csv", index=False)
print("Created sample_data/sales.csv with", len(df), "rows")