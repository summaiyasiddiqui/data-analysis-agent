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
