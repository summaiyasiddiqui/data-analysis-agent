# run_cli.py - the whole Phase 1 loop in the terminal:
# question -> LLM writes code -> sandbox runs it -> we print the result.
import sys
import webbrowser
from pathlib import Path

import pandas as pd
import plotly.io as pio

from agent.context import build_data_context
from agent.executor import run_code
from agent.llm import ask_for_code


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "sample_data/sales.csv"
    df = pd.read_csv(path)
    context = build_data_context(df)   # built once, reused for every question
    print(f"Loaded {path}: {len(df)} rows. Type 'quit' to exit.")

    while True:
        question = input("\nQuestion> ").strip()
        if question.lower() in ("quit", "exit"):
            break
        if not question:
            continue

        try:
            reply = ask_for_code(question, context)
        except Exception as e:
            print("LLM error:", e)
            continue

        if reply["code"] is None:
            print("\nAnswer:", reply["text"])
            continue

        print("\n--- Generated code ---")
        print(reply["code"])

        result = run_code(df, reply["code"])
        if not result["ok"]:
            print("\n--- Error ---")
            print(result["error"])   # in Phase 3 we send this back to the LLM to retry
            continue

        print("\n--- Result ---")
        print(result["output"] or "(no printed output)")

        if result["fig_json"]:
            fig = pio.from_json(result["fig_json"])
            fig.write_html("chart.html")
            webbrowser.open(Path("chart.html").resolve().as_uri())
            print("Chart opened in your browser (saved as chart.html).")

        print("Tokens (in, out):", reply["tokens"])


if __name__ == "__main__":
    main()