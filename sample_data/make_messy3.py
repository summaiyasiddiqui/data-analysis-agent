# make_messy3.py - a third messy dataset (expense report) for the final FRESH test.
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(2026)
n = 220

clean = pd.DataFrame({
    "expense_id": [f"EXP-{i}" for i in range(3001, 3001 + n)],
    "date_incurred": (pd.Timestamp("2025-01-01")
                      + pd.to_timedelta(rng.integers(0, 365, n), unit="D")).strftime("%Y-%m-%d"),
    "employee": rng.choice(["Ayesha", "Bilal", "Chen", "Dana", "Elif", "Farhan"], n),
    "category": rng.choice(["Travel", "Meals", "Software", "Office", "Training"], n),
    "amount": np.round(rng.uniform(15, 900, n), 2),
    "reimbursed": rng.choice(["yes", "no"], n, p=[0.7, 0.3]),
})
refunds = rng.choice(n, 11, replace=False)                 # 11 refunds = negative amounts
clean.loc[refunds, "amount"] = -clean.loc[refunds, "amount"]

# ---------- messy copy ----------
messy = clean.copy()

fmts = ["%Y-%m-%d", "%d-%b-%Y", "%B %d %Y"]
dates = pd.to_datetime(messy["date_incurred"])
messy["date_incurred"] = [d.strftime(fmts[k]) for d, k in zip(dates, rng.integers(0, 3, n))]


def vary(s):
    return [s, s.lower(), s.upper(), f" {s} "][rng.integers(0, 4)]


messy["employee"] = [vary(s) for s in messy["employee"]]
messy["category"] = [vary(s) for s in messy["category"]]


def money(x):
    v, s = abs(x), f"{abs(x):,.2f}"
    txt = [f"USD {s}", f"${s}", f"{v:.2f}"][rng.integers(0, 3)]
    return f"({txt})" if x < 0 else txt          # refunds written in parentheses


messy["amount"] = [money(x) for x in messy["amount"]]
yes_no = {"yes": ["Yes", "yes", "Y"], "no": ["No", "no", "N"]}
messy["reimbursed"] = [yes_no[v][rng.integers(0, 3)] for v in messy["reimbursed"]]

messy.columns = ["Expense ID", "Date Incurred", "Employee", "Category", "Amount (USD)", "Reimbursed"]

messy = pd.concat([messy, messy.sample(8, random_state=6)])      # 8 duplicate rows
messy = messy.sample(frac=1, random_state=9).reset_index(drop=True)

footer = {c: "" for c in messy.columns}                          # a TOTAL row at the bottom
footer["Expense ID"] = "TOTAL"
footer["Amount (USD)"] = f"{clean['amount'].sum():,.2f}"
messy = pd.concat([messy, pd.DataFrame([footer])], ignore_index=True)

messy.to_csv("sample_data/expense_report.csv", index=False)
Path("sample_data/_truth").mkdir(exist_ok=True)
clean.to_csv("sample_data/_truth/expense_report_clean.csv", index=False)
print("Created expense_report.csv with", len(messy), "rows (220 real expenses + 8 duplicates + 1 TOTAL row)")