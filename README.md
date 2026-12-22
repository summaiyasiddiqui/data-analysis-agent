# Data Analysis Agent

Upload a CSV and ask questions about it in plain English. A Gemini model writes pandas code,
the code runs in a restricted sandbox process, and the app shows the result, an optional chart
and a short plain-English summary.

## Sandbox: what it protects against, and what it doesn't

Code written by the model runs in `agent/sandbox_runner.py`, in a separate Python process:

- isolated mode (`python -I`), a minimal environment (the Gemini API key is **not** passed in),
  a throwaway working folder, and a 15-second timeout;
- a static check before running: only `pandas`, `numpy` and `plotly` can be imported; names such
  as `open`, `eval`, `exec` and `getattr` are refused; known file routes are refused (pandas
  `read_*` and `to_csv`-style writers, numpy `loadtxt`/`load`/`save*`/`memmap`/`DataSource` and
  similar, and `to_json`/`to_html`/`to_xml`/`to_latex`/`to_markdown`/`to_string` when given a
  path).

**Limitations**

- **This is a blocklist, not true isolation.** It stops the file and system routes we know
  about. A route we haven't found could still read or write files. Treat it as one layer of
  defence, not as a security boundary.
- **The memory limit only works on Linux.** There, the sandbox caps memory at its size after
  start-up plus 1 GB, so one huge allocation fails with a clear `MemoryError`. Windows and
  macOS have no such cap: only the 15-second timeout stops runaway code, and a single large
  allocation can use all available memory. The Linux limit hasn't been verified on a Linux
  machine yet: its end-to-end test
  (`tests/test_executor.py::test_large_allocation_fails_cleanly_on_linux`) only runs on Linux.
