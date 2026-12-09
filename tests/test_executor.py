import pandas as pd
from agent.executor import run_code

df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "x"]})


def test_simple_sum():
    r = run_code(df, "print(df['a'].sum())")
    assert r["ok"] and "6" in r["output"]

def test_chart_returned():
    r = run_code(df, "fig = px.bar(df, x='b', y='a')")
    assert r["ok"] and r["fig_json"]

def test_error_is_reported():
    r = run_code(df, "print(df['nope'])")
    assert not r["ok"] and "KeyError" in r["error"]

def test_blocks_os_import():
    assert not run_code(df, "import os\nprint(os.listdir('.'))")["ok"]

def test_blocks_open():
    assert not run_code(df, "open('x.txt', 'w').write('hi')")["ok"]

def test_blocks_file_writes():
    assert not run_code(df, "df.to_csv('leak.csv')")["ok"]

def test_blocks_dunder_escape():
    assert not run_code(df, "print(().__class__.__bases__)")["ok"]

def test_timeout():
    r = run_code(df, "while True: pass", timeout=3)
    assert not r["ok"] and "Timed out" in r["error"]
def test_blocks_socket_import():
    assert not run_code(df, "import socket")["ok"]

def test_blocks_eval():
    assert not run_code(df, "print(eval('1+1'))")["ok"]

def test_output_is_capped():
    r = run_code(df, "print('x' * 100000)")
    assert r["ok"] and len(r["output"]) <= 5000

def test_changes_do_not_leak_between_runs():
    run_code(df, "df['a'] = 0")
    assert df["a"].tolist() == [1, 2, 3]   # the caller's df is untouched

# ---------- file-access routes (Plan Step 3) ----------
import pytest  # noqa: E402

READ_ROUTES = {
    "loadtxt":        "print(np.loadtxt(r'{p}', dtype=str))",
    "genfromtxt":     "print(np.genfromtxt(r'{p}', dtype=str))",
    "fromfile":       "print(np.fromfile(r'{p}', dtype=np.uint8))",
    "fromregex":      "print(np.fromregex(r'{p}', '(.+)', [('w', 'U40')]))",
    "load":           "print(np.load(r'{p}'))",
    "memmap":         "print(np.memmap(r'{p}', dtype=np.uint8, mode='r'))",
    "DataSource":     "print(np.lib.npyio.DataSource(None).open(r'{p}').read())",
    "from-import":    "from numpy import loadtxt\nprint(loadtxt(r'{p}', dtype=str))",
    "star-import":    "from numpy import *\nprint(loadtxt(r'{p}', dtype=str))",
    "pandas read_":   "from pandas import read_csv\nprint(read_csv(r'{p}'))",
}

WRITE_ROUTES = {
    "save":             "np.save(r'{p}', np.array([1]))",
    "savez":            "np.savez(r'{p}', a=np.array([1]))",
    "savez_compressed": "np.savez_compressed(r'{p}', a=np.array([1]))",
    "savetxt":          "np.savetxt(r'{p}', np.array([1]))",
    "tofile":           "np.array([1]).tofile(r'{p}')",
}


@pytest.fixture
def secret(tmp_path):
    path = tmp_path / "secret.txt"
    path.write_text("TOPSECRET\n")
    return path


@pytest.mark.parametrize("route", READ_ROUTES)
def test_blocks_file_read(route, secret):
    r = run_code(df, READ_ROUTES[route].format(p=secret))
    assert not r["ok"] and "not allowed" in r["error"]
    assert "TOPSECRET" not in r["output"]


@pytest.mark.parametrize("route", WRITE_ROUTES)
def test_blocks_numpy_file_write(route, tmp_path):
    target = tmp_path / "out"
    r = run_code(df, WRITE_ROUTES[route].format(p=target))
    assert not r["ok"] and "not allowed" in r["error"]
    assert list(tmp_path.iterdir()) == []   # nothing was written


def test_normal_numpy_still_works():
    r = run_code(df, "print(np.where(df['a'] > 1, 'big', 'small').tolist(), np.mean(df['a']))")
    assert r["ok"] and "['small', 'big', 'big'] 2.0" in r["output"]


def test_allowed_from_import_still_works():
    r = run_code(df, "from numpy import mean\nprint(mean(df['a']))")
    assert r["ok"] and "2.0" in r["output"]


# ---------- to_* methods: allowed without a path, blocked with one ----------
import ast  # noqa: E402

from agent.sandbox_runner import check_code  # noqa: E402

PATH_WRITE_CODE = [
    "df.to_json(r'{p}')",
    "df.to_json(path_or_buf=r'{p}')",
    "df.to_html(r'{p}')",
    "df.to_html(buf=r'{p}')",
    "df.to_latex(r'{p}')",
    "df.to_string(r'{p}')",
    "df.to_string(buf=r'{p}', index=False)",
    "df.to_xml(r'{p}')",
    "df.to_xml(path_or_buffer=r'{p}')",
    "df.to_markdown(r'{p}')",
    "df['a'].to_json(r'{p}')",                 # Series too
    "f = df.to_json\nf(r'{p}')",               # stored reference
    "opts = {{'path_or_buf': r'{p}'}}\ndf.to_json(**opts)",   # hidden keyword
    "list(map(df.to_html, [r'{p}']))",         # passed as a function
]


@pytest.mark.parametrize("code", PATH_WRITE_CODE)
def test_blocks_to_methods_with_a_path(code, tmp_path):
    r = run_code(df, code.format(p=tmp_path / "out"))
    assert not r["ok"] and "without a file path" in r["error"]
    assert list(tmp_path.iterdir()) == []   # nothing was written


@pytest.mark.parametrize("code, expected", [
    ("print(df.to_string())", "a"),
    ("print(df.to_string(index=False))", "a"),                 # as used in saved eval code
    ("print(df['a'].to_string())", "1"),
    ("print(df.to_json(orient='records'))", '[{"a":1'),
    ("print(df.to_html(index=False))", "<table"),
    ("print(df.to_latex(index=False))", "tabular"),
])
def test_to_methods_without_a_path_still_work(code, expected):
    r = run_code(df, code)
    assert r["ok"] and expected in r["output"]


@pytest.mark.parametrize("code", ["print(df.to_markdown())", "print(df.to_markdown(index=False))",
                                  "print(df.to_xml())"])
def test_checker_allows_markdown_and_xml_without_a_path(code):
    # Checked statically: running them needs the optional 'tabulate' / 'lxml' packages,
    # which are not installed here. What matters is that the sandbox doesn't refuse them.
    check_code(ast.parse(code))   # raises ValueError if refused


# ---------- memory limit (Linux only) ----------
import sys  # noqa: E402
import types  # noqa: E402

from agent import sandbox_runner  # noqa: E402


def fake_resource(calls):
    mod = types.ModuleType("resource")
    mod.RLIMIT_AS = 9
    mod.setrlimit = lambda kind, limits: calls.append((kind, limits))
    return mod


def test_memory_limit_skipped_without_resource_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "resource", None)   # makes 'import resource' fail, as on Windows
    assert sandbox_runner.limit_memory() is False


def test_memory_limit_skipped_without_proc(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "resource", fake_resource(calls))
    monkeypatch.setattr(sandbox_runner, "_virtual_memory_bytes", lambda: None)   # e.g. macOS
    assert sandbox_runner.limit_memory() is False and calls == []


def test_memory_limit_is_current_size_plus_extra(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "resource", fake_resource(calls))
    monkeypatch.setattr(sandbox_runner, "_virtual_memory_bytes", lambda: 500 * 2**20)
    assert sandbox_runner.limit_memory(extra_mb=1024) is True
    assert calls == [(9, ((500 + 1024) * 2**20, (500 + 1024) * 2**20))]


@pytest.mark.skipif(sys.platform != "linux", reason="memory limit only exists on Linux")
def test_large_allocation_fails_cleanly_on_linux():
    r = run_code(df, "x = np.ones(400_000_000)\nprint(x.sum())")   # about 3.2 GB
    assert not r["ok"] and "MemoryError" in r["error"]
