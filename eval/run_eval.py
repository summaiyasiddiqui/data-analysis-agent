# run_eval.py - runs every question through the real pipeline, scores the answers
# against ground truth computed with pandas, and saves the results.
#   python -m eval.run_eval --truths                      print ground truths only (no API calls)
#   python -m eval.run_eval --limit 6                     quick smoke test
#   python -m eval.run_eval --label v1-baseline           full run
#   python -m eval.run_eval --split holdout               only the held-out questions
#   python -m eval.run_eval --dataset messy_orders.csv    only questions for one dataset
import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from agent.context import build_data_context
from agent.llm import MODEL, EmptyReplyError, LLMError
from agent.pipeline import answer_question

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_DIR = ROOT / "tests"
DATA_DIR = ROOT / "sample_data"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# PAID-tier prices for gemini-3.5-flash-lite, USD per 1 million tokens (Standard, not Batch).
# Source: https://aistudio.google.com/docs/pricing ("Gemini 3.5 Flash-Lite", Standard tab),
# read 2026-12-08:
#   Input price:  "$0.30 (text / image / video / audio)"
#   Output price (including thinking tokens): "$2.50"
# The free tier is "Free of charge", so the real cost on the free tier is $0. This estimates
# what the same usage would cost on the paid tier. Update if GEMINI_MODEL or the page changes.
PRICE_IN_PER_M = 0.30
PRICE_OUT_PER_M = 2.50

REFUSAL = re.compile(
    r"cannot|can't|can not|unable|not available|missing|no column|no such|"
    r"no information|no data|there is no|not contain|not include|"
    r"not (?:in|part of|present|found)|does not|doesn't|isn't|don't have|do not have",
    re.I,
)

_frames = {}


def get_df(name):
    if name not in _frames:
        _frames[name] = pd.read_csv(DATA_DIR / name)
    return _frames[name]


def load_questions():
    questions = []
    for f in sorted(QUESTIONS_DIR.glob("eval_questions*.json")):   # reads both question files
        questions += json.loads(f.read_text(encoding="utf-8"))
    for i, q in enumerate(questions):
        q["split"] = "holdout" if i % 4 == 3 else "dev"   # every 4th question is held out
    return questions


def ground_truth(q):
    """Computed by OUR code on the real data. Never comes from the model."""
    if q["kind"] not in ("number", "text"):
        return None
    truth_df = get_df(q.get("truth_dataset", q["dataset"]))   # clean copy, if there is one
    value = eval(q["truth"], {"df": truth_df, "pd": pd, "np": np})
    return float(value) if q["kind"] == "number" else str(value)


def numbers_in(text):
    found = []
    for m in re.findall(r"-?\d[\d,]*\.?\d*", text):
        try:
            found.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return found


def answer_text(result):
    return " ".join(filter(None, [result.get("text"), result.get("insight"), result.get("output")]))


def is_correct(q, result, truth):
    if result["error"]:
        return False
    full = answer_text(result)
    kind = q["kind"]
    if kind == "number":   # any number in the answer within 1% (or 0.01) of the truth
        tol = max(0.01 * abs(truth), 0.01)
        return any(abs(v - truth) <= tol for v in numbers_in(full))
    if kind == "text":     # judge the user-facing sentence, not the raw table
        primary = result.get("insight") or result.get("text") or result.get("output") or ""
        return truth.lower() in primary.lower()
    if kind == "chart":
        return bool(result.get("fig_json"))
    if kind == "refuse":   # the model must say it can't answer, not invent something
        return bool(REFUSAL.search(full)) and not result.get("fig_json")
    return False


def mean(values, digits=2):
    values = list(values)
    return round(sum(values) / len(values), digits) if values else None


def summarize(records):
    ok = [r for r in records if r["status"] == "ok"]
    # An empty/blocked reply is the model's answer, so it counts as a wrong answer.
    # Other LLM errors (outage, rate limit, missing key) say nothing about the model: excluded.
    empty = [r for r in records if r["status"] == "empty_reply"]
    scored = [r for r in ok + empty if r["correct"] is not None]
    coded = [r for r in ok if r["has_code"]]

    priced = bool(PRICE_IN_PER_M or PRICE_OUT_PER_M)
    costs = [
        (r["tokens_in"] * PRICE_IN_PER_M + r["tokens_out"] * PRICE_OUT_PER_M) / 1e6
        for r in ok
    ]

    summary = {
        "model": MODEL,
        "questions": len(records),
        "scored_automatically": len(scored),
        "needs_manual_review": sum(r["kind"] == "manual" for r in records),
        "empty_replies_counted_as_failed": sum(r["correct"] is False for r in empty),
        "llm_errors_excluded": sum(r["status"] == "llm_error" for r in records),
        "accuracy_pct": round(100 * sum(r["correct"] for r in scored) / len(scored), 1) if scored else None,
        "first_try_success_pct": round(
            100 * sum(1 for r in coded if r["attempts"] == 1 and not r["error"]) / len(coded), 1
        ) if coded else None,
        "avg_retries": mean(r["attempts"] - 1 for r in coded),
        "avg_seconds": mean(r["seconds"] for r in ok),
        "avg_tokens_in": mean(r["tokens_in"] for r in ok),
        "avg_tokens_out": mean(r["tokens_out"] for r in ok),
        "est_cost_per_query_usd": mean(costs, digits=6) if priced
                                  else "set PRICE_* constants to estimate",
    }

    by_cat = {}
    for r in scored:
        by_cat.setdefault(r["category"], []).append(r["correct"])
    summary["accuracy_by_category"] = {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()}
    return summary


def run_question(q):
    """Ask one question through the real pipeline and score it. Returns one record."""
    df = get_df(q["dataset"])
    context = build_data_context(df)
    truth = ground_truth(q)
    rec = {"id": q["id"], "dataset": q["dataset"], "category": q["category"],
           "kind": q["kind"], "split": q["split"], "question": q["question"], "truth": truth}
    start = time.perf_counter()
    waited = 0.0
    result = None
    for retry in range(3):
        try:
            result = answer_question(q["question"], df, context, [])   # no history: each question stands alone
            break
        except EmptyReplyError as e:
            # The model replied with nothing usable: a wrong answer, not an outage.
            rec["status"] = "empty_reply"
            rec["error"] = str(e)
            rec["answer"] = ""
            rec["correct"] = None if q["kind"] == "manual" else False
            break
        except LLMError as e:
            if "usage limit" in str(e) and retry < 2:
                print("   rate limit hit, waiting 65s before retrying...")
                time.sleep(65)
                waited += 65
                continue
            rec["status"] = "llm_error"
            rec["error"] = str(e)
            rec["correct"] = None
            break
    if result is not None:
        rec["status"] = "ok"
        rec["has_code"] = result["code"] is not None
        rec["attempts"] = result["attempts"]
        rec["error"] = result["error"]
        rec["tokens_in"], rec["tokens_out"] = result["tokens"]
        rec["code"] = result["code"]
        rec["answer"] = answer_text(result)[:600]
        rec["correct"] = None if q["kind"] == "manual" else is_correct(q, result, truth)
    # Time spent waiting on the rate limit is not model latency, so we subtract it.
    rec["seconds"] = round(time.perf_counter() - start - waited, 2)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run", help="name of this run, e.g. v1-baseline")
    ap.add_argument("--delay", type=float, default=3.0, help="seconds between questions (free-tier limits)")
    ap.add_argument("--limit", type=int, default=None, help="run only about N questions, spread across datasets")
    ap.add_argument("--split", choices=["all", "dev", "holdout"], default="all")
    ap.add_argument("--dataset", default=None, help="only questions for this dataset file")
    ap.add_argument("--truths", action="store_true", help="print ground truths and exit")
    args = ap.parse_args()

    questions = load_questions()
    if args.split != "all":
        questions = [q for q in questions if q["split"] == args.split]
    if args.dataset:
        questions = [q for q in questions if q["dataset"] == args.dataset]
    if args.limit:
        step = max(1, len(questions) // args.limit)
        questions = questions[::step][: args.limit]

    if args.truths:
        for q in questions:
            print(f"{q['id']} [{q['kind']}] {q['question']}\n      truth = {ground_truth(q)}")
        return

    records = []
    for i, q in enumerate(questions, 1):
        rec = run_question(q)
        records.append(rec)

        mark = {True: "PASS", False: "FAIL", None: "----"}[rec["correct"]]
        print(f"[{i}/{len(questions)}] {mark} {q['id']}  {q['question']}")
        time.sleep(args.delay)

    summary = summarize(records)

    print("\n===== SUMMARY =====")
    for k, v in summary.items():
        print(f"{k}: {v}")

    for r in records:
        if r["correct"] is False:
            print(f"\nFAIL {r['id']}: {r['question']}\n  truth : {r['truth']}"
                  f"\n  answer: {r['answer'][:200]!r}\n  error : {r['error']}")
    for r in records:
        if r["kind"] == "manual" and r["status"] == "ok":
            print(f"\nREVIEW BY HAND {r['id']}: {r['question']}\n  answer: {r['answer'][:300]!r}")

    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{args.label}_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps({"label": args.label, "summary": summary, "records": records},
                               indent=2, default=str), encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()