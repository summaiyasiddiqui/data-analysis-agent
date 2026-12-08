# rescore.py - re-scores the 'refuse' questions of a saved run with the current REFUSAL pattern.
import glob
import json
import sys

from eval.run_eval import REFUSAL

path = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("eval/results/v1-baseline-b_*.json"))[-1]
d = json.load(open(path, encoding="utf-8"))
for r in d["records"]:
    if r["kind"] == "refuse":
        print(r["id"], "PASS" if REFUSAL.search(r["answer"]) else "FAIL", "| was:", r["correct"])