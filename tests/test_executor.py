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