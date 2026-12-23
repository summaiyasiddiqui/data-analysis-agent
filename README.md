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
- **The memory limit only works on Linux, and it is not a hard limit.** The app measures
  the sandbox's RAM use (VmRSS from `/proc`) by polling it from the parent process every
  0.05 seconds, and stops the sandbox above 1 GB with a clear `MemoryError`. Because it
  polls, a very fast allocation can overshoot the limit before it is stopped. If that
  exhausts the container's memory, the app restarts, and the in-memory daily request
  counter resets with it. On Windows and macOS memory is not checked at all: only the
  15-second timeout stops runaway code.
