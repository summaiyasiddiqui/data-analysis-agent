# sandbox_runner.py - runs in a separate process. Reads {df_path, code} from stdin,
# checks the code, runs it, and prints one JSON result line.
import ast
import builtins
import contextlib
import io
import json
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

ALLOWED_IMPORTS = {"pandas", "numpy", "plotly"}
BLOCKED_NAMES = {"open", "eval", "exec", "compile", "__import__", "input", "globals",
                 "locals", "getattr", "setattr", "delattr", "vars", "breakpoint",
                 "os", "sys", "subprocess", "socket"}
BLOCKED_ATTR_PREFIXES = ("__", "read_", "write_")   # file/dunder access
BLOCKED_ATTRS = {"to_csv", "to_excel", "to_pickle", "to_parquet", "to_sql",
                 "to_feather", "to_hdf", "to_clipboard", "to_stata", "show",
                 # numpy functions that read or write files given a path
                 "loadtxt", "genfromtxt", "fromfile", "fromregex", "load", "memmap",
                 "save", "savez", "savez_compressed", "savetxt", "tofile", "DataSource"}
# Methods that return text when called without a path, but write a file when given one.
# Their first positional parameter is always the path/buffer.
PATH_WRITERS = {"to_json", "to_html", "to_xml", "to_latex", "to_markdown", "to_string"}
PATH_KEYWORDS = {"buf", "path", "path_or_buf", "path_or_buffer"}
MAX_OUTPUT = 5000
# Memory is limited by a watchdog in the PARENT (executor.py), which stops this process when
# the RAM it really uses (VmRSS) is too high. An address-space cap (RLIMIT_AS) was used before,
# but it also counts address space that is reserved and never used (thread stacks, allocator
# arenas), and on Streamlit Cloud every question, even a simple sum, hit it.
DEFAULT_MEMORY_LIMIT_MB = 1024
BASELINE_MARKER = "__BASELINE_MB__"


def parse_rss_mb(status_text: str) -> int | None:
    """VmRSS from the text of /proc/<pid>/status, in MB (the file reports kB)."""
    for line in status_text.splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) // 1024
    return None


def own_rss_mb() -> int | None:
    """This process's RAM in use, in MB (Linux only), else None."""
    try:
        with open("/proc/self/status") as f:
            return parse_rss_mb(f.read())
    except (OSError, ValueError, IndexError):
        return None


def memory_error_message(limit_mb: int, baseline_mb: int | None = None,
                         stopped_at_mb: int | None = None, kind: str = "MemoryError") -> str:
    """Friendly and useful for diagnosis. Holds only numbers and an exception class name."""
    details = [f"sandbox limit {limit_mb} MB"]
    if baseline_mb is not None:
        details.append(f"about {baseline_mb} MB was already in use by Python, the libraries "
                       "and the data before the code ran")
    if stopped_at_mb is not None:
        details.append(f"stopped at about {stopped_at_mb} MB")
    name = "MemoryError" if kind == "MemoryError" else f"MemoryError ({kind})"
    return (f"{name}: the code needed more memory than the sandbox allows "
            f"({'; '.join(details)}). Work on fewer rows or columns at a time.")


def is_blocked_attr(name: str) -> bool:
    return name.startswith(BLOCKED_ATTR_PREFIXES) or name in BLOCKED_ATTRS


def _safe_path_writer_calls(tree) -> set:
    """ids of PATH_WRITERS attributes that are called directly with no path:
    no positional argument, no path keyword and no **kwargs."""
    safe = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in PATH_WRITERS and not node.args
                and all(k.arg is not None and k.arg not in PATH_KEYWORDS for k in node.keywords)):
            safe.add(id(node.func))
    return safe


def check_code(tree):
    """Static check: reject the code BEFORE running it.

    This is a blocklist, not true isolation: it stops the known file and system routes.
    """
    safe_writers = _safe_path_writer_calls(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    raise ValueError(f"Import not allowed: {a.name}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                raise ValueError(f"Import not allowed: {node.module}")
            for a in node.names:
                # 'from numpy import loadtxt' would bring a blocked function in as a
                # plain name, and '*' could bring in any of them, so check names too.
                if a.name == "*" or is_blocked_attr(a.name):
                    raise ValueError(f"Import not allowed: {a.name} from {node.module}")
        elif isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            raise ValueError(f"Name not allowed: {node.id}")
        elif isinstance(node, ast.Attribute):
            if is_blocked_attr(node.attr):
                raise ValueError(f"Attribute not allowed: {node.attr}")
            # df.to_json() is fine; df.to_json('x.json'), f = df.to_json, and
            # df.to_json(**opts) are refused, because they can write a file.
            if node.attr in PATH_WRITERS and id(node) not in safe_writers:
                raise ValueError(f"{node.attr}() is only allowed without a file path")


def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] not in ALLOWED_IMPORTS:
        raise ImportError(f"Import not allowed: {name}")
    return builtins.__import__(name, globals, locals, fromlist, level)


SAFE_BUILTIN_NAMES = ["print", "len", "range", "sum", "min", "max", "abs", "round",
                      "sorted", "enumerate", "zip", "list", "dict", "set", "tuple",
                      "str", "int", "float", "bool", "isinstance", "map", "filter",
                      "any", "all", "reversed", "Exception", "ValueError",
                      "KeyError", "TypeError"]


def main():
    payload = json.loads(sys.stdin.read())
    limit_mb = payload.get("memory_limit_mb", DEFAULT_MEMORY_LIMIT_MB)
    baseline = None
    result = {"ok": True, "output": "", "error": None, "fig_json": None}
    try:
        df = pd.read_pickle(payload["df_path"])   # we wrote this file ourselves
        tree = ast.parse(payload["code"])
        check_code(tree)
        # Tell the parent how much RAM was in use before the generated code runs (Linux),
        # so a memory error can say how much of the limit the start-up already took.
        baseline = own_rss_mb()
        if baseline is not None:
            sys.stderr.write(f"{BASELINE_MARKER}{baseline}\n")
            sys.stderr.flush()

        safe_builtins = {n: getattr(builtins, n) for n in SAFE_BUILTIN_NAMES}
        safe_builtins["__import__"] = safe_import
        env = {"df": df, "pd": pd, "np": np, "px": px, "go": go,
               "__builtins__": safe_builtins}

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exec(compile(tree, "<generated>", "exec"), env)
        result["output"] = buffer.getvalue()[:MAX_OUTPUT]

        fig = env.get("fig")
        if fig is not None and hasattr(fig, "to_json"):
            result["fig_json"] = fig.to_json()
    except MemoryError as e:   # also pyarrow's ArrowMemoryError, a MemoryError subclass
        result["ok"] = False
        result["error"] = memory_error_message(limit_mb, baseline, kind=type(e).__name__)
    except Exception as e:
        result["ok"] = False
        result["error"] = f"{type(e).__name__}: {e}"

    sys.stdout.write("\n__RESULT__" + json.dumps(result))


if __name__ == "__main__":
    main()