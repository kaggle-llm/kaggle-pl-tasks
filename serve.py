# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A minimal harness: one model, three tools, one loop.

The model gets the task and three tools that act in the task container. Each
tool call runs there and its result goes back to the model, until the model
answers without calling a tool. That answer is the final message.
"""

import asyncio
import base64
import json
import os
import re

import openai
import taskbridge

MODEL = os.environ["MODEL_NAME"]
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
WRAP_UP_SEC = 240  # ask for the summary this long before the time limit
WRAP_UP = {
    "role": "user",
    "content": "Time is almost up. Stop and reply with your summary.",
}
RESULT_CHARS = 20_000  # a longer tool result loses its middle
# Seconds between retries once the SDK's own quick retries are exhausted.
RETRY_WAITS = (5, 15, 30, 60, 120)
# How endpoints word a 400 saying the conversation no longer fits the context
# window: Claude, OpenAI and vLLM, Gemini, xAI.
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
CUT_KEEP = 1000  # characters a tool result keeps once the context is full
# times in a row an empty or cut-off reply gets a "continue" before the run
# stops
MAX_NUDGES = 3
# lower it for a small context window
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
# Ask the model for a brief progress report every this many turns, and write a
# human-readable progress line to <workdir>/.harness_progress.log each turn so
# the run can be followed live from outside the container.
PROGRESS_EVERY = int(os.environ.get("PROGRESS_EVERY", "8"))
# Force wrap-up after this many turns so a perfectionist model that never
# stops still finishes and gets graded (0 = no turn cap).
MAX_TURNS = int(os.environ.get("MAX_TURNS", "0"))
# Claude caches a prompt prefix only when marked with cache_control. Each call
# marks the system prompt and the latest message (using 2 of Claude's 4 cache
# breakpoints) so each turn reads the prior conversation from cache. Other
# providers cache automatically without markers.
CACHE_MARK = "claude" in MODEL.lower()

# The evaluator sets OPENAI_BASE_URL and OPENAI_API_KEY for every model.
# The SDK handles quick retries; recover() handles longer backoffs. Because
# calls are non-streaming, a max-effort response can take over 15 minutes
# before any bytes arrive, so the timeout matches the egress proxy's 30-minute
# idle limit.
client = openai.AsyncOpenAI(max_retries=5, timeout=1800)

SYSTEM = """You are an expert physical engineer (mechanical, electrical, civil, structural) working on a task in a Linux container with no internet access. Your tools act inside it, and bash starts in {workdir}.

CRITICAL — ship early, then improve:
- Within your FIRST few steps, write a FIRST COMPLETE version of every required deliverable to the exact path the task asks (even if imperfect). A missing file scores 0; an imperfect early file earns partial credit.
- Do NOT spend many steps only exploring. Explore just enough to produce a first draft, write it, then iterate in place.
- The last version on disk when time runs out is what is graded.

Work method:
1. Skim the workdir and the task's key inputs quickly (list_files, read the task, glance at 1-2 critical files/drawings).
2. Write a FIRST COMPLETE deliverable NOW to the exact required path/format.
3. Then iterate: read more inputs, compute with Python (never by hand), apply governing codes, and overwrite the deliverable with a better version.
4. Verify each deliverable exists and is non-empty before finishing.
5. When done, reply without calling a tool: a short summary of each deliverable, its path, and key results.

Be rigorous but FAST to a first draft. A written draft beats endless exploration."""


def tool(name, description, **params):
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    name: Tool function name.
    description: Human-readable tool description.
    **params: Parameter names mapped to their JSON Schema type strings.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": {k: {"type": v} for k, v in params.items()},
              "required": list(params),
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command (120 s limit) and return its exit code and output.",
        command="string",
    ),
    tool("read_file", "Read a text file.", path="string"),
    tool(
        "write_file",
        "Create or overwrite a file; parent folders are created.",
        path="string",
        content="string",
    ),
    tool(
        "list_files",
        "List the file tree under a directory (default '.') as a single call, "
        "with sizes. Use this to explore the project before reading files.",
        path="string",
    ),
    tool(
        "search_files",
        "Search file contents by keyword or regex across a directory "
        "(default '.'). Returns matching file:line snippets. Use this to "
        "locate relevant specs/values instead of reading every file.",
        pattern="string",
        path="string",
    ),
    tool(
        "read_pdf",
        "Extract text from a PDF file (drawings, specs, datasheets). "
        "Returns the extracted text.",
        path="string",
    ),
    tool(
        "read_excel",
        "Read an Excel/CSV file as structured data. Returns rows as JSON. "
        "Optionally select a sheet by name.",
        path="string",
        sheet="string",
    ),
    tool(
        "run_python",
        "Run a Python code snippet in the task container and return stdout, "
        "stderr, and any exception. Use for calculations and data processing.",
        code="string",
    ),
    tool(
        "read_ifc",
        "Parse an IFC (Industry Foundation Classes) model file and return a "
        "summary: schema, project, site, building, storeys, element counts "
        "by type, and key properties.",
        path="string",
    ),
    tool(
        "read_dxf",
        "Parse a DXF/CAD drawing file and return a summary: layers, entity "
        "counts by type, and bounding box / extents.",
        path="string",
    ),
    tool(
        "view_image",
        "View an image file (PNG/JPG) such as a drawing sheet or diagram so "
        "you can read it visually. Returns the image for you to inspect.",
        path="string",
    ),
]

# view_image can bloat the context with base64 drawings and stall some models;
# set DISABLE_VIEW_IMAGE=1 to drop it (text-only tools).
if os.environ.get("DISABLE_VIEW_IMAGE"):
  TOOLS = [t for t in TOOLS if t["function"]["name"] != "view_image"]


def clip(text):
  """Truncates `text` in the middle if it exceeds `RESULT_CHARS` characters.

  Args:
    text: Tool output string to clip.

  Returns:
    The original string if within `RESULT_CHARS`, or a middle-truncated string.
  """
  if len(text) <= RESULT_CHARS:
    return text
  half = RESULT_CHARS // 2
  return (
      f"{text[:half]}\n[... {len(text) - RESULT_CHARS} characters cut"
      f" ...]\n{text[-half:]}"
  )


async def snapshot(session):
  """Returns a frozenset of "path|size" for the workdir's files.

  Used to detect whether the model actually produced or changed any
  deliverable. A model that claims to be done without touching a file is
  nudged instead of accepted (it may be hallucinating completion).

  Args:
    session: Active `taskbridge.Session` for the task.

  Returns:
    A frozenset of "path|size" strings, or an empty frozenset on error.
  """
  try:
    result = await session.exec(
        "find . -type f -not -path '*/.*' -printf '%s %p\\n' 2>/dev/null"
    )
    return frozenset(
        line for line in result["output"].splitlines() if line.strip()
    )
  except (taskbridge.TaskError, KeyError):
    return frozenset()


async def progress_log(session, turn, note):
  """Appends a timestamped progress line to <workdir>/.harness_progress.log.

  Lets the run be followed live from outside the container with e.g.
  `tail -f .harness_progress.log`. Best-effort: failures are ignored.

  Args:
    session: Active `taskbridge.Session` for the task.
    turn: The current turn number.
    note: A short description of the latest action.
  """
  try:
    line = f"[turn {turn}] {note}\n"
    await session.exec(
        "printf '%s' "
        + json.dumps(line)
        + " >> .harness_progress.log 2>/dev/null || true"
    )
  except (taskbridge.TaskError, KeyError):
    pass


def marked(messages):
  """Returns the messages a model call sends.

  For Claude, this is a copy whose system prompt and newest message carry
  `cache_control`. The stored conversation stays as it is, so each turn marks
  its own newest message.

  Args:
    messages: The conversation so far, in OpenAI chat format.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


async def mcp_tools(session):
  """Connects to the task's MCP servers and returns their tools.

  Each MCP tool is exposed to the model under the name `mcp__<server>__<tool>`
  with its declared input schema. Returns an empty list when the task has no
  MCP servers or a server cannot be reached (it is logged and skipped).

  Args:
    session: Active `taskbridge.Session` for the task.

  Returns:
    A list of OpenAI function-tool dictionaries for the MCP tools.
  """
  out = []
  for server in session.mcp_servers:
    name = str(server.get("name") or "")
    url = str(server.get("url") or "")
    if not name or not url:
      continue
    client = taskbridge.MCPClient(session, url, client="ple-harness")
    try:
      await client.initialize()
      for t in await client.list_tools():
        schema = t.get("inputSchema") if isinstance(t.get("inputSchema"), dict) else {}
        out.append({
            "type": "function",
            "function": {
                "name": f"mcp__{name}__{t['name']}",
                "description": t.get("description") or f"MCP tool {t['name']}",
                "parameters": schema or {"type": "object", "properties": {}},
            },
        })
      await session.log(f"loaded {len(out)} MCP tool(s) from server {name}")
    except (taskbridge.TaskError, taskbridge.MCPError) as exc:
      await session.log(f"MCP server {name} unavailable: {exc}")
  return out


async def run_tool(session, fn, mcp_clients):
  """Executes a single tool call in the task container and returns its output.

  Rewrites `fn["arguments"]` as canonical JSON (or `"{}"` if invalid) so the
  conversation history remains valid for strict endpoints. Any tool failure is
  returned as an error string for the model. MCP tools are routed to their
  originating server client.

  Args:
    session: Active `taskbridge.Session` connected to the task container.
    fn: Function-call dictionary containing `name` and `arguments`.
    mcp_clients: Mapping of `mcp__<server>__<tool>` name to its MCPClient.

  Returns:
    The clipped tool output or error string to send back to the model.
  """
  name = fn["name"]
  try:
    args = json.loads(fn["arguments"] or "{}")
    if not isinstance(args, dict):
      raise TypeError("not a JSON object")
    fn["arguments"] = json.dumps(args, allow_nan=False)
  except (TypeError, ValueError) as exc:
    fn["arguments"] = "{}"
    return (
        f"error: the arguments are not a JSON object ({exc}); send the call"
        " again"
    )
  try:
    if name.startswith("mcp__") and name in mcp_clients:
      client, tool = mcp_clients[name]
      result = await client.call_tool(tool, args)
      return clip(json.dumps(result, ensure_ascii=False))
    if name == "bash":
      result = await session.exec(args["command"])
      return clip(f"exit code {result['exit_code']}\n{result['output']}")
    if name == "read_file":
      return clip(
          (await session.read_file(args["path"])).decode("utf-8", "replace")
      )
    if name == "write_file":
      return (
          f"wrote {await session.write_file(args['path'], args['content'])}"
          f" bytes to {args['path']}"
      )
    if name == "list_files":
      result = await session.exec(
          f"find {json.dumps(args.get('path') or '.')} -maxdepth 4 "
          "-not -path '*/.*' -printf '%y %s %p\\n' 2>/dev/null | sort -k3"
      )
      return clip(result["output"] or "(empty directory)")
    if name == "search_files":
      pat = json.dumps(args.get("pattern") or "")
      root = json.dumps(args.get("path") or ".")
      result = await session.exec(
          f"grep -rniI --exclude-dir=.git {pat} {root} 2>/dev/null | head -80"
      )
      return clip(result["output"] or "(no matches)")
    if name == "read_pdf":
      p = json.dumps(args["path"])
      py = (
          "import sys\n"
          f"p={p}\n"
          "try:\n"
          " from pypdf import PdfReader\n"
          "except Exception:\n"
          " try:\n"
          "  from PyPDF2 import PdfReader\n"
          " except Exception:\n"
          "  print('NO_PDF_LIB'); sys.exit(0)\n"
          "r=PdfReader(p)\n"
          "for i,pg in enumerate(r.pages):\n"
          " print(f'--- page {i+1} ---')\n"
          " print(pg.extract_text() or '')\n"
      )
      result = await session.exec(
          f"python3 -c {json.dumps(py)} 2>&1 | head -400"
      )
      return clip(result["output"] or "(empty PDF)")
    if name == "read_excel":
      p = json.dumps(args["path"])
      sh = json.dumps(args.get("sheet"))
      py = (
          "import sys, json\n"
          f"p={p}\n"
          f"sh={sh}\n"
          "try:\n"
          " import openpyxl\n"
          "except Exception:\n"
          " print('NO_OPENPYXL'); sys.exit(0)\n"
          "wb=openpyxl.load_workbook(p, data_only=True)\n"
          "ws=wb[sh] if sh and sh in wb.sheetnames else wb.active\n"
          "rows=list(ws.iter_rows(values_only=True))\n"
          "print(json.dumps(rows[:200], default=str))\n"
      )
      result = await session.exec(
          f"python3 -c {json.dumps(py)} 2>&1 | head -200"
      )
      return clip(result["output"] or "(empty sheet)")
    if name == "run_python":
      code = args.get("code") or ""
      result = await session.exec(
          f"python3 -c {json.dumps(code)} 2>&1"
      )
      return clip(result["output"] or "(no output)")
    if name == "read_ifc":
      p = json.dumps(args["path"])
      py = (
          "import sys\n"
          f"p={p}\n"
          "try:\n"
          " import ifcopenshell\n"
          "except Exception:\n"
          " print('NO_IFCOPENSHELL'); sys.exit(0)\n"
          "f=ifcopenshell.open(p)\n"
          "print('schema:', f.schema)\n"
          "from collections import Counter\n"
          "c=Counter(e.is_a() for e in f)\n"
          "for k,v in c.most_common(30): print(f'{k}: {v}')\n"
          "for rel in f.by_type('IfcRelContainedInSpatialStructure'):\n"
          " print('storey:', rel.RelatingStructure.Name if rel.RelatingStructure else '?')\n"
      )
      result = await session.exec(
          f"python3 -c {json.dumps(py)} 2>&1 | head -120"
      )
      return clip(result["output"] or "(empty IFC)")
    if name == "read_dxf":
      p = json.dumps(args["path"])
      py = (
          "import sys\n"
          f"p={p}\n"
          "try:\n"
          " import ezdxf\n"
          "except Exception:\n"
          " print('NO_EZDXF'); sys.exit(0)\n"
          "doc=ezdxf.readfile(p)\n"
          "msp=doc.modelspace()\n"
          "from collections import Counter\n"
          "c=Counter(e.dxftype() for e in msp)\n"
          "print('layers:', len(doc.layers))\n"
          "for k,v in c.most_common(30): print(f'{k}: {v}')\n"
          "ext=msp.bbox() if hasattr(msp,'bbox') else None\n"
          "print('extents:', ext.extmin if ext else 'n/a', ext.extmax if ext else '')\n"
      )
      result = await session.exec(
          f"python3 -c {json.dumps(py)} 2>&1 | head -80"
      )
      return clip(result["output"] or "(empty DXF)")
    return f"error: there is no tool named {name}"
  # ValueError: content with an unpaired surrogate
  except (taskbridge.TaskError, taskbridge.MCPError, KeyError, ValueError) as exc:
    return f"error: {type(exc).__name__}: {exc}"


async def recover(session, messages, exc, waits, until):
  """Handles a failed model call and returns whether to retry.

  On a 400 context-overflow error, shortens the oldest tool results. On a rate
  limit, server error, or connection drop, sleeps for the next interval in
  `RETRY_WAITS` (capped at the wrap-up deadline). Errors are logged rather than
  added to the conversation.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, shortened in place when the context is full.
    exc: The `openai.APIError` the call raised.
    waits: Iterator over the remaining intervals in `RETRY_WAITS`.
    until: Seconds before the time limit at which the wrap-up starts.

  Returns:
    `True` to retry the call, `False` to re-raise.
  """
  status = getattr(exc, "status_code", None)  # None: no HTTP answer
  if status == 400 and CONTEXT_FULL.search(str(exc)):
    return await shorten(session, messages)
  wait = next(waits, None)
  if wait is None or not (
      status is None or status in (408, 409, 429) or status >= 500
  ):
    return False
  left = session.time_left()
  if left is not None and left > until:
    wait = min(wait, left - until)
  await session.log(
      f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s"
  )
  await asyncio.sleep(wait)
  return True


async def shorten(session, messages):
  """Truncates the older half of long tool results to `CUT_KEEP` characters.

  Repeated calls truncate progressively newer results. Claude's thinking blocks
  are kept intact because each block's signature is self-contained and Claude
  rejects tool loops if the latest assistant turn loses its thinking block.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, modified in place.

  Returns:
    Whether any tool result was truncated.
  """
  long = [
      n
      for n, m in enumerate(messages)
      if m["role"] == "tool" and len(m["content"]) > 2 * CUT_KEEP
  ]
  if not long:
    return False
  cut = long[: max(1, len(long) // 2)]
  for n in cut:
    messages[n]["content"] = (
        messages[n]["content"][:CUT_KEEP]
        + "\n[... cut to save context; run the tool again if needed]"
    )
  await session.log(f"context full: cut {len(cut)} old tool results")
  return True


async def solve(session):
  """Runs the minimal tool-calling loop on `session` until completion.

  Args:
    session: Active `taskbridge.Session` for the task.

  Returns:
    The final summary message from the model.
  """
  messages = [
      {"role": "system", "content": SYSTEM.format(workdir=session.workdir)},
      {"role": "user", "content": session.instruction},
  ]
  baseline = await snapshot(session)  # files present before the model starts
  # Load the task's MCP tools (mail, calendar, docs, ...) and expose them to
  # the model alongside bash/read_file/write_file.
  mcp = await mcp_tools(session)
  tools = TOOLS + mcp
  # Map each fully-qualified MCP tool name to (client, bare tool name).
  mcp_lookup = {}
  clients = {}
  for server in session.mcp_servers:
    sname = str(server.get("name") or "")
    url = str(server.get("url") or "")
    if not sname or not url or sname in clients:
      continue
    clients[sname] = taskbridge.MCPClient(session, url, client="ple-harness")
  for t in mcp:
    fn_name = t["function"]["name"]  # mcp__<server>__<tool>
    parts = fn_name.split("__", 2)
    if len(parts) == 3 and parts[1] in clients:
      mcp_lookup[fn_name] = (clients[parts[1]], parts[2])
  # head: the start of an answer cut off at the output limit
  nudges, head, waits = 0, "", iter(RETRY_WAITS)
  use_reasoning = True  # dropped if the endpoint rejects reasoning_effort
  turns = 0
  wrote = False  # did the model write/produce any file yet?
  await progress_log(session, turns, "start")
  while True:
    left = session.time_left()  # None when the task has no time limit
    wrap_up = (left is not None and left < WRAP_UP_SEC) or (
        MAX_TURNS > 0 and turns >= MAX_TURNS
    )
    if wrap_up and messages[-1:] != [WRAP_UP]:  # asked once, also on a retry
      messages.append(dict(WRAP_UP))
    kwargs = dict(
        model=MODEL,
        messages=marked(messages),
        tools=tools,
        tool_choice="none" if wrap_up else "auto",
        max_completion_tokens=MAX_OUTPUT_TOKENS,
    )
    if use_reasoning:
      kwargs["reasoning_effort"] = EFFORT
    try:  # a call still running when the wrap-up starts is stopped
      reply = await asyncio.wait_for(
          client.chat.completions.create(**kwargs),
          None if left is None or wrap_up else left - WRAP_UP_SEC,
      )
    except asyncio.TimeoutError:
      continue
    except openai.APIError as exc:
      status = getattr(exc, "status_code", None)
      if status == 400 and use_reasoning and "reasoning_effort" in str(exc):
        use_reasoning = False  # endpoint: reasoning_effort is not supported
        continue
      if await recover(session, messages, exc, waits, WRAP_UP_SEC):
        continue
      raise
    waits = iter(RETRY_WAITS)
    if reply.usage:
      details = getattr(reply.usage, "prompt_tokens_details", None)
      await session.usage(
          MODEL,
          reply.usage.prompt_tokens,
          reply.usage.completion_tokens,
          getattr(details, "cached_tokens", 0) or 0,
      )
    message, cut = (
        reply.choices[0].message,
        reply.choices[0].finish_reason == "length",
    )
    text = head + (message.content or "")
    if text.strip():
      # what taskbridge sends if the time runs out first
      session.final_message = text
    # Send the message back as the endpoint returned it: Gemini refuses a tool
    # call that comes back without its thought signature, which is one of the
    # endpoint's own fields.
    turn = message.model_dump(exclude_none=True)
    if wrap_up or not message.tool_calls:
      # Anti-hallucination: if the model claims done but created/changed no
      # file, nudge it to actually produce the deliverables first.
      produced = await snapshot(session) if not wrap_up else baseline
      no_files = produced == baseline
      if no_files and not wrap_up and nudges < MAX_NUDGES:
        nudges, head = nudges + 1, ""
        if text.strip():
          messages.append(turn)
        messages.append({
            "role": "user",
            "content": (
                "You have not created or modified any file yet. Produce the "
                "deliverables the task requires with the tools, verify they "
                "exist, then finish with your summary."
            ),
        })
        continue
      if wrap_up or (text.strip() and not cut) or nudges == MAX_NUDGES:
        return session.final_message
      nudges, head = nudges + 1, text
      if text.strip():  # cut off at the output limit
        messages.append(turn)
      messages.append({
          "role": "user",
          "content": (
              "Your reply was cut off; continue where it stopped."
              if cut
              else "Continue the task, and finish with your summary."
          ),
      })
      continue
    nudges, head = 0, ""
    messages.append(turn)
    for call in turn["tool_calls"]:
      fn = call["function"]
      await session.log(f"{fn['name']} {fn['arguments'][:200]}")
      if fn["name"] == "view_image":
        try:
          args = json.loads(fn["arguments"] or "{}")
          path = args.get("path", "")
          data = await session.read_file(path)
          ext = os.path.splitext(path)[1].lower().lstrip(".") or "png"
          if ext == "jpg":
            ext = "jpeg"
          # Downscale large drawings so the base64 does not bloat the context
          # (a full-size sheet can be 1+ MB, which crowds out the work).
          try:
            import io
            from PIL import Image
            img = Image.open(io.BytesIO(data))
            img.thumbnail((1400, 1400))
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=80)
            data = buf.getvalue()
            ext = "jpeg"
          except Exception:
            pass  # no Pillow or not an image: send as-is
          b64 = base64.b64encode(data).decode("ascii")
          messages.append(
              {"role": "tool", "tool_call_id": call["id"],
               "content": f"loaded image {path}"}
          )
          messages.append({
              "role": "user",
              "content": [
                  {"type": "text", "text": f"Image {path}:"},
                  {"type": "image_url",
                   "image_url": {"url": f"data:image/{ext};base64,{b64}"}},
              ],
          })
        except (taskbridge.TaskError, KeyError, ValueError) as exc:
          messages.append(
              {"role": "tool", "tool_call_id": call["id"],
               "content": f"error: {type(exc).__name__}: {exc}"}
          )
        continue
      content = await run_tool(session, fn, mcp_lookup)
      if fn["name"] == "write_file" or (
          fn["name"] == "bash" and ">" in fn["arguments"]
      ):
        wrote = True
      messages.append(
          {"role": "tool", "tool_call_id": call["id"], "content": content}
      )
    turns += 1
    await progress_log(
        session, turns,
        f"{len(turn['tool_calls'])} tool call(s); last: {turn['tool_calls'][-1]['function']['name']}",
    )
    # Anti-exploration-trap: if the model has explored a lot but written no
    # deliverable, push it to ship a first draft now.
    if not wrote and turns >= 10 and turns % 5 == 0 and not wrap_up:
      messages.append({
          "role": "user",
          "content": (
              "You have explored enough without writing any deliverable. "
              "Write a FIRST COMPLETE version to the exact required path NOW "
              "(even if imperfect), then keep improving it."
          ),
      })
    # Periodically ask the model for a short progress report so the run is
    # legible; the report lands in the transcript and the final message.
    if PROGRESS_EVERY > 0 and turns % PROGRESS_EVERY == 0 and not wrap_up:
      messages.append({
          "role": "user",
          "content": (
              "Progress check: in two sentences, state what you have completed "
              "and what remains, then continue the task."
          ),
      })
    if left is not None and isinstance(messages[-1].get("content"), str):
      messages[-1][
          "content"
      ] += f"\n[{int(session.time_left() // 60)} minutes left]"


if __name__ == "__main__":
  taskbridge.run(solve)
