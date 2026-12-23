# executor.py - runs LLM-generated code in a separate, locked-down process.
import json
import os
import subprocess
import sys
import tempfile
import time

from agent.sandbox_runner import BASELINE_MARKER, memory_error_message, parse_rss_mb

RUNNER = os.path.join(os.path.dirname(__file__), "sandbox_runner.py")
# The child is stopped when the RAM it really uses (VmRSS) goes above this. It includes
# Python, pandas, numpy and plotly themselves (roughly 150-250 MB) plus the data.
MEMORY_LIMIT_MB = 1024
POLL_SECONDS = 0.05


def _clean_env():
    # Pass only what Python needs. GEMINI_API_KEY is NOT passed to the child.
    keep = ["SYSTEMROOT", "PATH", "TEMP", "TMP"]
    return {k: os.environ[k] for k in keep if k in os.environ}


def _read_status(pid: int) -> str:
    with open(f"/proc/{pid}/status") as f:
        return f.read()


def rss_mb(pid: int) -> int | None:
    """RAM in use by a process, in MB, from /proc (Linux only). None on Windows and macOS,
    or once the process has exited: the watchdog then simply doesn't check memory."""
    try:
        return parse_rss_mb(_read_status(pid))
    except (OSError, ValueError, IndexError):
        return None


def _split_baseline(stderr: str) -> tuple[int | None, str]:
    """Take the child's baseline line out of stderr. Returns (baseline MB or None, rest)."""
    baseline, rest = None, []
    for line in stderr.splitlines(keepends=True):
        if line.startswith(BASELINE_MARKER):
            try:
                baseline = int(line[len(BASELINE_MARKER):])
            except ValueError:
                pass
        else:
            rest.append(line)
    return baseline, "".join(rest)


def _watch(proc, payload: str, timeout: float, limit_mb: int):
    """Wait for the child, checking its memory every POLL_SECONDS.
    Returns (stdout, stderr, problem, peak_mb); problem is None, "memory" or "timeout".
    Polling can miss a spike shorter than one poll: this is a guard, not a hard kernel limit."""
    deadline = time.monotonic() + timeout
    send, peak = payload, None
    while True:
        try:
            out, err = proc.communicate(input=send, timeout=POLL_SECONDS)
            return out, err, None, peak
        except subprocess.TimeoutExpired:
            send = None            # the input is only sent once; communicate keeps the rest
        rss = rss_mb(proc.pid)
        if rss is not None:
            peak = max(peak or 0, rss)
        problem = ("memory" if rss is not None and rss > limit_mb
                   else "timeout" if time.monotonic() >= deadline else None)
        if problem:
            proc.kill()
            out, err = proc.communicate()
            return out, err, problem, peak


def run_code(df, code: str, timeout: int = 15, memory_limit_mb: int = MEMORY_LIMIT_MB) -> dict:
    """Returns {"ok", "output", "error", "fig_json"}."""
    with tempfile.TemporaryDirectory() as tmp:
        df_path = os.path.join(tmp, "df.pkl")
        df.to_pickle(df_path)
        payload = json.dumps({"df_path": df_path, "code": code,
                              "memory_limit_mb": memory_limit_mb})
        proc = subprocess.Popen(
            [sys.executable, "-I", RUNNER],   # -I = isolated mode
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, env=_clean_env(), cwd=tmp,  # cwd = throwaway folder
        )
        stdout, stderr, problem, peak = _watch(proc, payload, timeout, memory_limit_mb)

    baseline, stderr = _split_baseline(stderr)
    if problem == "memory":
        return {"ok": False, "output": "", "fig_json": None,
                "error": memory_error_message(memory_limit_mb, baseline, peak)}
    if problem == "timeout":
        return {"ok": False, "output": "", "fig_json": None,
                "error": f"Timed out after {timeout} seconds."}

    marker = "__RESULT__"
    if marker not in stdout:
        return {"ok": False, "output": "", "fig_json": None,
                "error": "Sandbox crashed: " + stderr[-500:]}
    return json.loads(stdout.split(marker)[-1])
