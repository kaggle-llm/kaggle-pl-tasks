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
2. Executes each tool call inside the task container (`bash`, `read_file`,
   `write_file`, `list_files`, optional `view_image`, dynamic MCP tools).
3. Returns clipped output plus remaining time to the model each turn.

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