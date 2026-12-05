# pipeline.py - one full turn: ask the LLM, run the code, retry if it fails,
# then write a short plain-English insight.
from agent.executor import run_code
from agent.llm import ask_for_code, summarize_result


def _insight(question, output):
    if not output.strip():
        return None, (0, 0)
    try:
        s = summarize_result(question, output)
        return s["text"], s["tokens"]
    except Exception:
        # The insight is a bonus. Never lose a correct answer because of it.
        return None, (0, 0)


def answer_question(question, df, context, history, max_retries=2):
    failures = []          # code + error from earlier attempts on this question
    tokens_in = tokens_out = 0

    for attempt in range(1, max_retries + 2):   # 1 first try + max_retries retries
        reply = ask_for_code(question, context, history, failures)
        tokens_in += reply["tokens"][0] or 0
        tokens_out += reply["tokens"][1] or 0

        if reply["code"] is None:   # the model answered in plain text
            return {"code": None, "text": reply["text"], "insight": None, "output": "",
                    "fig_json": None, "error": None, "attempts": attempt,
                    "tokens": (tokens_in, tokens_out)}

        result = run_code(df, reply["code"])
        if result["ok"]:
            insight, (ti, to) = _insight(question, result["output"])
            return {"code": reply["code"], "text": None, "insight": insight,
                    "output": result["output"], "fig_json": result["fig_json"],
                    "error": None, "attempts": attempt,
                    "tokens": (tokens_in + (ti or 0), tokens_out + (to or 0))}

        failures.append({"code": reply["code"], "error": result["error"]})

    # Out of retries: report the last error.
    return {"code": failures[-1]["code"], "text": None, "insight": None, "output": "",
            "fig_json": None, "error": failures[-1]["error"], "attempts": len(failures),
            "tokens": (tokens_in, tokens_out)}