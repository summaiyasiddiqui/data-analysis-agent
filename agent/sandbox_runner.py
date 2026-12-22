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
EXTRA_MEMORY_MB = 1024   # how much MORE memory generated code may use (Linux only)


def _virtual_memory_bytes():
    """This process's current virtual memory size, from /proc (Linux only), else None."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmSize:"):
                    return int(line.split()[1]) * 1024   # reported in kB
    except (OSError, ValueError, IndexError):
        pass
    return None


def limit_memory(extra_mb: int = EXTRA_MEMORY_MB) -> bool:
    """Cap this process's memory at its current size plus extra_mb. Returns True if set.

    Only where the OS supports it: needs the 'resource' module (not on Windows) and
    /proc (Linux). Elsewhere nothing is set, and the executor's timeout is the only limit.
    The cap is relative to the current size because numpy and pandas already reserve a lot
    of virtual memory at import; a fixed total could be below that and break everything.
    """
    try:
        import resource
    except ImportError:
        return False
    current = _virtual_memory_bytes()
    if current is None:
        return False
    limit = current + extra_mb * 1024 * 1024
    try:
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ValueError, OSError):
        return False
    return True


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
    result = {"ok": True, "output": "", "error": None, "fig_json": None}
    try:
        df = pd.read_pickle(payload["df_path"])   # we wrote this file ourselves
        tree = ast.parse(payload["code"])
        check_code(tree)
        limit_memory()   # after the data is loaded, before the generated code runs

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
    except MemoryError:
        result["ok"] = False
        result["error"] = (f"MemoryError: the code needed more memory than the sandbox allows "
                           f"(about {EXTRA_MEMORY_MB} MB). Work on fewer rows or columns at a time.")
    except Exception as e:
        result["ok"] = False
        result["error"] = f"{type(e).__name__}: {e}"

    sys.stdout.write("\n__RESULT__" + json.dumps(result))


if __name__ == "__main__":
    main()