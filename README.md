# PLE Engineering Harness

> **▶ Interactive 4D BIM Demo:** https://kaggle-llm.github.io/kaggle-pl-tasks/model_simulation.html

An open WebSocket agent loop that directs an LLM inside a real
physical-engineering task container. Built on `taskbridge.py`, `serve.py`
implements the full agent loop with engineering-focused prompting and
robustness fixes.

## Model

`submission.yaml` targets `openai-compatible/gpt-6-luna` (the only model in
our tests that produced graded deliverables across all 12 checks tasks, mean
score **0.0502**, 5 non-zero tasks, best 0.3024).

## How it works

`solve(session)` in `serve.py` implements the agent loop:

1. Sends an engineering system prompt (explore → plan → ship a first draft
   early → iterate with Python → verify), the task instruction, and tools.
2. Executes each tool call inside the task container (see Tools below).
3. Returns clipped output plus remaining time to the model each turn.

## Tools

Beyond the basic `bash` / `read_file` / `write_file`, the harness exposes
engineer-friendly tools so the model spends less time on CLI mechanics and
more on the actual engineering. All tools run inside the task container and
degrade gracefully (`NO_<LIB>`) when an optional library is absent.

| Tool | Purpose |
|------|---------|
| `bash` | Run a shell command (120 s limit). |
| `read_file` / `write_file` | Read/write a text file. |
| `list_files` | One-call file tree with sizes. |
| `search_files` | `grep` content search → `file:line` snippets. |
| `read_pdf` | Extract text from PDF drawings/specs (`pypdf`). |
| `read_excel` | Read Excel/CSV as JSON rows (`openpyxl`). |
| `run_python` | Run a Python snippet, return stdout/stderr/traceback. |
| `read_ifc` | Parse IFC model: schema, element counts, storeys (`ifcopenshell`). |
| `read_dxf` | Parse DXF/CAD: layers, entity counts, extents (`ezdxf`). |
| `view_image` | View a PNG/JPG drawing (PIL-downscaled); `DISABLE_VIEW_IMAGE=1` to drop. |
| MCP tools | Dynamic mail/calendar/docs tools from the task's MCP servers. |

## Key features

- **Early-deliverable forcing** + anti-exploration nudge (turn 10).
- **`view_image`** with PIL downscaling; `DISABLE_VIEW_IMAGE=1` to drop it.
- **`MAX_TURNS`** forced wrap-up so a perfectionist model still finishes.
- **Anti-hallucination** deliverable verification via workdir `snapshot()`.
- **`.harness_progress.log`** periodic telemetry; dynamic MCP tool loading.

## Working configuration

```yaml
model_api: openai-compatible/gpt-6-luna
serve: DISABLE_VIEW_IMAGE=1 MAX_TURNS=40 python serve.py
```

## Layout

- `serve.py` — agent loop and tools.
- `taskbridge.py` — evaluator WebSocket client / container bridge.
- `requirements.txt` — runtime dependencies.
- `submission.yaml` — harness configuration.
- `artifacts/` — outputs from the 12 checks dev tasks.
- `LICENSE` — Apache-2.0.