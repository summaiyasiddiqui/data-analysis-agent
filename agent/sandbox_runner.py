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
MAX_OUTPUT = 5000


def is_blocked_attr(name: str) -> bool:
    return name.startswith(BLOCKED_ATTR_PREFIXES) or name in BLOCKED_ATTRS


def check_code(tree):
    """Static check: reject the code BEFORE running it.

    This is a blocklist, not true isolation: it stops the known file and system routes.
    """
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
    except Exception as e:
        result["ok"] = False
        result["error"] = f"{type(e).__name__}: {e}"

    sys.stdout.write("\n__RESULT__" + json.dumps(result))


if __name__ == "__main__":
    main()