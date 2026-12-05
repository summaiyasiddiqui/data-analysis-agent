# context.py - builds the text summary of a DataFrame that we send to the LLM.
# The LLM never sees the full dataset, only this summary.
import pandas as pd


def build_data_context(df: pd.DataFrame, n_sample_rows: int = 5) -> str:
    lines = [f"Rows: {len(df)}, Columns: {len(df.columns)}", ""]

    lines.append("Columns (name: dtype, missing values):")
    for col in df.columns:
        lines.append(f"- {col}: {df[col].dtype}, {df[col].isna().sum()} missing")

    lines += ["", f"First {n_sample_rows} rows:"]
    lines.append(df.head(n_sample_rows).to_string(index=False))

    numeric = df.select_dtypes(include="number")
    if not numeric.empty:
        lines += ["", "Summary statistics (numeric columns):"]
        lines.append(numeric.describe().round(2).to_string())

    return "\n".join(lines)


# Lets us test this file on its own: python agent/context.py
if __name__ == "__main__":
    df = pd.read_csv("sample_data/sales.csv")
    print(build_data_context(df))