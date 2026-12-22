# executor.py - runs LLM-generated code in a separate, locked-down process.
import json
import os
import subprocess
import sys
import tempfile

RUNNER = os.path.join(os.path.dirname(__file__), "sandbox_runner.py")


def _clean_env():
    # Pass only what Python needs. GEMINI_API_KEY is NOT passed to the child.
    keep = ["SYSTEMROOT", "PATH", "TEMP", "TMP"]
    return {k: os.environ[k] for k in keep if k in os.environ}


def run_code(df, code: str, timeout: int = 15) -> dict:
    """Returns {"ok", "output", "error", "fig_json"}."""
    with tempfile.TemporaryDirectory() as tmp:
        df_path = os.path.join(tmp, "df.pkl")
        df.to_pickle(df_path)
        payload = json.dumps({"df_path": df_path, "code": code})
        try:
            proc = subprocess.run(
                [sys.executable, "-I", RUNNER],   # -I = isolated mode
                input=payload, capture_output=True, text=True,
                timeout=timeout, env=_clean_env(), cwd=tmp,  # cwd = throwaway folder
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "output": "", "fig_json": None,
                    "error": f"Timed out after {timeout} seconds."}

    marker = "__RESULT__"
    if marker not in proc.stdout:
        return {"ok": False, "output": "", "fig_json": None,
                "error": "Sandbox crashed: " + proc.stderr[-500:]}
    return json.loads(proc.stdout.split(marker)[-1])