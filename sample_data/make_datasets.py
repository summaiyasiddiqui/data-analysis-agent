# make_datasets.py - creates two more fake datasets for the evaluation set.
import numpy as np
import pandas as pd

# ---------- employees.csv ----------
rng = np.random.default_rng(7)
n = 150
dept = rng.choice(["Engineering", "Sales", "Marketing", "HR", "Finance"], n,
                  p=[0.35, 0.25, 0.15, 0.10, 0.15])
base = {"Engineering": 90000, "Sales": 65000, "Marketing": 60000, "HR": 55000, "Finance": 70000}
age = rng.integers(22, 60, n)
salary = [int(base[d] + (a - 22) * 600 + rng.normal(0, 5000)) for d, a in zip(dept, age)]
hired = pd.Timestamp("2015-01-01") + pd.to_timedelta(rng.integers(0, 3650, n), unit="D")

pd.DataFrame({
    "employee_id": range(1, n + 1),
    "department": dept,
    "age": age,
    "salary": salary,
    "hire_date": hired.strftime("%Y-%m-%d"),
    "rating": np.round(rng.uniform(2.5, 5, n), 1),
    "remote": rng.choice(["yes", "no"], n),
}).to_csv("sample_data/employees.csv", index=False)

# ---------- website.csv ----------
rng = np.random.default_rng(11)
rows = []
for d in pd.date_range("2025-01-01", "2025-12-31"):
    for ch in ["Search", "Social", "Email"]:
        visits = int(rng.integers(200, 2000))
        rows.append({
            "date": d.strftime("%Y-%m-%d"),
            "channel": ch,
            "visits": visits,
            "signups": int(visits * rng.uniform(0.02, 0.08)),
            "ad_spend": round(visits * rng.uniform(0.1, 0.5), 2),
        })
pd.DataFrame(rows).to_csv("sample_data/website.csv", index=False)

print("Created sample_data/employees.csv and sample_data/website.csv")