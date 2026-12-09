# context.py - builds the text summary of a DataFrame that we send to the LLM.
# The LLM never sees the full dataset, only this summary.
import re
import sys
import warnings

import pandas as pd

NUM = r"-?\d[\d,]*(?:\.\d+)?"
# ONE number with at most a short non-numeric prefix/suffix, such as 'Rs. 1,200', '10%' or '(USD 45.00)'.
NUMBER_LIKE = r"\s*[^\d\-\s]{0,4}\s*" + NUM + r"\s*[^\d\s]{0,4}\s*"
FLAG_WORDS = {"y", "yes", "n", "no", "true", "false", "t", "f"}
SUMMARY_ROW = r"(?:grand |sub)?totals?|sum"


def data_quality_notes(df: pd.DataFrame) -> list:
    """Measured facts about messy data, so the model doesn't have to guess. (Heuristics.)"""
    notes = []

    dups = int(df.duplicated().sum())
    if dups:
        notes.append(f"{dups} fully duplicated rows. Use df.drop_duplicates() "
                     "when asked for unique values or to count something once.")

    # summary/footer rows such as a TOTAL line at the bottom of a spreadsheet export
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]):
            hit = df[col].astype(str).str.strip().str.lower().str.fullmatch(SUMMARY_ROW)
            if hit.any():
                notes.append(f"{int(hit.sum())} row(s) have a total/summary label in column '{col}'. "
                             "They look like footer rows, not real records. Remove them "
                             f"(df = df[~df['{col}'].astype(str).str.strip().str.lower()"
                             ".str.fullmatch('(?:grand |sub)?totals?|sum')]) before counting or summing.")

    for col in df.columns:
        s = df[col]
        if not pd.api.types.is_string_dtype(s):
            continue
        raw = s.dropna().astype(str)
        vals = raw.str.strip()
        vals = vals[vals != ""]
        if vals.empty:
            continue
        sample = vals.sample(min(len(vals), 300), random_state=0)   # keeps this fast on big files

        # 1. numbers stored as text (currency prefixes, %, commas, parentheses for negatives, ...)
        if sample.str.fullmatch(NUMBER_LIKE).mean() >= 0.9:
            plain_fail = pd.to_numeric(sample, errors="coerce").isna().mean()
            if plain_fail > 0.05:
                examples = ", ".join(repr(x) for x in sample.drop_duplicates().head(3))
                msg = (f"Column '{col}' is numbers stored as text with extra characters "
                       f"(examples: {examples}). {plain_fail:.0%} of values fail a plain pd.to_numeric. "
                       f"Convert with s.str.extract(r'({NUM})', expand=False)"
                       ".str.replace(',', '', regex=False), then pd.to_numeric. "
                       "Do NOT strip characters with a pattern like [^0-9.]: "
                       "it turns 'Rs. 1,200' into 0.12.")
                n_paren = int(vals.str.fullmatch(r"\(.*\)").sum())
                if n_paren:
                    msg += (f" {n_paren} values are wrapped in parentheses: accounting style for NEGATIVE "
                            "numbers (refunds). After extracting the number, multiply it by -1 where "
                            "s.str.strip().str.match(r'^\\(.*\\)$') is True, and keep the sign.")
                notes.append(msg)
            continue

        # 2. yes/no flags written in several ways (Y, yes, No, n, ...)
        tidy_vals = set(raw.str.strip().str.lower())
        if tidy_vals and tidy_vals <= FLAG_WORDS and len(tidy_vals) > 2:
            notes.append(f"Column '{col}' is a yes/no flag written in several ways "
                         f"({sorted(tidy_vals)}). Map all variants to one form before counting, e.g. "
                         "s.str.strip().str.lower().map({'y':'yes','yes':'yes','true':'yes','t':'yes',"
                         "'n':'no','no':'no','false':'no','f':'no'}).")
            continue

        # 3. dates stored as text
        if sample.str.len().median() >= 6:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mixed_ok = pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean()
                default_fail = pd.to_datetime(sample, errors="coerce").isna().mean()
            if mixed_ok >= 0.9:
                msg = f"Column '{col}' holds dates stored as text. "
                if default_fail > 0.05:
                    msg += (f"Formats are mixed: a plain pd.to_datetime() would turn "
                            f"{default_fail:.0%} of values into NaT. ")
                msg += "Use pd.to_datetime(col, format='mixed')."
                notes.append(msg)
                continue

        # 4. the same category written in different ways
        if raw.nunique() <= 60:
            tidy = raw.str.strip().str.lower()
            if tidy.nunique() < raw.nunique():
                notes.append(f"Column '{col}' has inconsistent capitalization or spaces: "
                             f"{raw.nunique()} distinct values collapse to {tidy.nunique()} "
                             "after strip+lower. Normalize with .str.strip().str.lower() "
                             "before grouping or filtering.")
    return notes


def build_data_context(df: pd.DataFrame, n_sample_rows: int = 5) -> str:
    lines = [f"Rows: {len(df)}, Columns: {len(df.columns)}", ""]

    lines.append("Columns (name: dtype, missing values):")
    for col in df.columns:
        lines.append(f"- {col}: {df[col].dtype}, {df[col].isna().sum()} missing")

    notes = data_quality_notes(df)
    if notes:
        lines += ["", "Data quality notes (measured, act on these):"]
        lines += [f"- {n}" for n in notes]

    lines += ["", f"First {n_sample_rows} rows:"]
    lines.append(df.head(n_sample_rows).to_string(index=False))

    numeric = df.select_dtypes(include="number")
    if not numeric.empty:
        lines += ["", "Summary statistics (numeric columns):"]
        lines.append(numeric.describe().round(2).to_string())

    return "\n".join(lines)


# Test on any file: python agent/context.py sample_data/expense_report.csv
if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "sample_data/sales.csv"
    print(build_data_context(pd.read_csv(path)))