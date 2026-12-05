# pipeline.py - one full turn: ask the LLM, run the code, and retry if it fails.
from agent.executor import run_code
from agent.llm import ask_for_code


def answer_question(question, df, context, history, max_retries=2):
    failures = []          # code + error from earlier attempts on this question
    tokens_in = tokens_out = 0

    for attempt in range(1, max_retries + 2):   # 1 first try + max_retries retries
        reply = ask_for_code(question, context, history, failures)
        tokens_in += reply["tokens"][0] or 0
        tokens_out += reply["tokens"][1] or 0
        tokens = (tokens_in, tokens_out)

        if reply["code"] is None:   # the model answered in plain text
            return {"code": None, "text": reply["text"], "output": "", "fig_json": None,
                    "error": None, "attempts": attempt, "tokens": tokens}

        result = run_code(df, reply["code"])
        if result["ok"]:
            return {"code": reply["code"], "text": None, "output": result["output"],
                    "fig_json": result["fig_json"], "error": None,
                    "attempts": attempt, "tokens": tokens}

        failures.append({"code": reply["code"], "error": result["error"]})

    # Out of retries: report the last error.
    return {"code": failures[-1]["code"], "text": None, "output": "", "fig_json": None,
            "error": failures[-1]["error"], "attempts": len(failures), "tokens": tokens}