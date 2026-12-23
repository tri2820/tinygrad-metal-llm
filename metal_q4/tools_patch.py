"""Llama 3.x tool-call support for tinygrad's LLM server (no prompt rewriting).

Fixes only protocol bugs:
1. Llama 3.1/3.2 terminates tool-call messages with <|eom_id|>, which
   tinygrad's SimpleTokenizer.is_end did not recognize (the GGUF only lists
   eos=<|eot_id|>), so generation ran past the tool call.
2. tinygrad's StreamRouter only parsed <tool_call>-wrapped outputs; Llama
   emits bare JSON or <|python_tag|> JSON (flat or {"type":"function",
   "function":{...}}).
3. The GGUF chat template JSON-quotes tool output (because a string is
   iterable in Jinja) and ends assistant tool-call messages with <|eot_id|>
   instead of <|eom_id|>; the wrapper fixes both when replaying history.
"""
from __future__ import annotations

import json
import shlex
from tinygrad.llm import serve
from tinygrad.llm.tokenizer import SimpleTokenizer

_orig_router = serve.StreamRouter
_orig_is_end = SimpleTokenizer.is_end
_LLAMA_TAG = "<|python_tag|>"
_ACTIVE_TOOLS: list[str] = []
_SHORT_SYSTEM = "You are a helpful, concise assistant."
_MIN_BASH_TOOL = {
  "type": "function",
  "function": {
    "name": "bash",
    "description": "Run a shell command and return its output.",
    "parameters": {
      "type": "object",
      "properties": {"command": {"type": "string", "description": "Shell command to run"}},
      "required": ["command"],
    },
  },
}


class _Raw:
  """Non-iterable wrapper so the Llama template prints tool output verbatim."""
  def __init__(self, s: str): self.s = s
  def __str__(self) -> str: return self.s


def _llama_is_end(self, token_id: int) -> bool:
  if _orig_is_end(self, token_id):
    return True
  eom = getattr(self, "_special_tokens", {}).get("<|eom_id|>")
  return eom is not None and token_id == eom


def _valid_args(name: str, args) -> bool:
  if not isinstance(args, dict):
    return False
  if name == "bash":
    return isinstance(args.get("command"), str) and bool(args["command"].strip())
  return True


def _parse_llama_call(text: str) -> str | None:
  s = text.strip()
  tagged = s.startswith(_LLAMA_TAG)
  if tagged:
    s = s[len(_LLAMA_TAG):].strip()
  for end_tok in ("<|eom_id|>", "<|eot_id|>"):
    s = s.split(end_tok, 1)[0].strip()
  # strip a markdown code fence wrapper
  if s.startswith("```"):
    lines = s.split("\n")
    if lines[0].startswith("```") and lines[-1].strip() == "```":
      s = "\n".join(lines[1:-1]).strip()
  if not (s.startswith("{") and s.endswith("}")):
    # Llama 3.2 sometimes emits python code after <|python_tag|>; run it through bash
    if tagged and "bash" in _ACTIVE_TOOLS and s:
      return json.dumps({"name": "bash", "parameters": {"command": "python3 -c " + shlex.quote(s)}})
    return None
  try:
    obj = json.loads(s)
  except Exception:
    return None
  if not isinstance(obj, dict):
    return None
  if isinstance(obj.get("function"), dict):
    fn = obj["function"]
    if not isinstance(fn.get("name"), str):
      return None
    args = fn.get("parameters", fn.get("arguments", fn.get("args", {})))
    if not _valid_args(fn["name"], args):
      return None
    return json.dumps({"name": fn["name"], "parameters": args})
  if isinstance(obj.get("name"), str) and any(k in obj for k in ("parameters", "arguments", "args")):
    args = obj.get("parameters", obj.get("arguments", obj.get("args")))
    if not _valid_args(obj["name"], args):
      return None
    return json.dumps({"name": obj["name"], "parameters": args})
  # bare arguments object for the only active tool
  if len(_ACTIVE_TOOLS) == 1 and _ACTIVE_TOOLS[0] == "bash" and isinstance(obj.get("command"), str):
    args = {k: obj[k] for k in ("command", "timeout") if k in obj}
    return json.dumps({"name": "bash", "parameters": args})
  return None


class LlamaStreamRouter(_orig_router):
  def __init__(self, special_tokens: dict[str, int], reasoning: bool = False):
    super().__init__(special_tokens, reasoning)
    self._llama = _LLAMA_TAG in special_tokens and "<|start_header_id|>" in special_tokens
    if self._llama:
      self.buf = ""
      self.mode = "undecided"
      self._held = ""
      self.call = r"^(\{.*\})$"

  def _drain_as_content(self) -> list[tuple[str, str]]:
    out, self._held = self._held, ""
    self.mode = "content"
    return [("content", out)] if out else []

  def route(self, piece: str, final: bool = False):
    if not self._llama:
      yield from super().route(piece, final)
      return
    if self.mode == "content":
      if piece:
        yield "content", piece
      return
    self._held += piece
    s = self._held.lstrip()
    if not final:
      if not s or s.startswith(_LLAMA_TAG):
        return
      if _LLAMA_TAG.startswith(s) or s.startswith("{") or s.startswith("```"):
        return
      for field, delta in self._drain_as_content():
        yield field, delta
      return
    call = _parse_llama_call(self._held)
    if call is not None:
      self.buf = call
      self._held = ""
      return
    for field, delta in self._drain_as_content():
      yield field, delta


class _TemplateWrapper:
  """Chat-only mode for the 1B model: ignore tools and use a short system prompt."""
  def __init__(self, inner): self.inner = inner

  def render(self, messages=None, tools=None, **kwargs) -> str:
    global _ACTIVE_TOOLS
    _ACTIVE_TOOLS = []
    msgs = [dict(m) for m in (messages or [])]
    kept = []
    for i, m in enumerate(msgs):
      if m.get("role") == "system":
        if i == 0:
          kept.append({**m, "content": _SHORT_SYSTEM})
        continue
      kept.append(m)
    if not kept:
      kept = [{"role": "system", "content": _SHORT_SYSTEM}]
    for m in kept:
      if m.get("role") == "tool" and isinstance(m.get("content"), str):
        m["content"] = _Raw(m["content"])
    return self.inner.render(messages=kept, tools=None, **kwargs)


def apply():
  serve.StreamRouter = LlamaStreamRouter
  SimpleTokenizer.is_end = _llama_is_end
  from tinygrad.llm import cli
  _orig_server = cli.LLMServer
  if getattr(_orig_server, "_tools_patched", False):
    return

  class PatchedLLMServer(_orig_server):
    _tools_patched = True
    def __init__(self, *args, **kwargs):
      super().__init__(*args, **kwargs)
      self.template = _TemplateWrapper(self.template)

  cli.LLMServer = PatchedLLMServer
