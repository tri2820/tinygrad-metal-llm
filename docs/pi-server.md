# pi server

`run_llm.py` applies the patches and runs tinygrad's OpenAI-compatible LLM server (`tinygrad.llm.cli --serve`), used as a custom provider in pi (`models.json` provider `tinygrad`, model `llama3.2:1b-q4`, `contextWindow: 16384`, `maxTokens: 2048`). On this machine a LaunchAgent (`dev.tinygrad-llm`) keeps it running on `http://127.0.0.1:8000` with `--max_context 16384`.

## What `metal_q4/tools_patch.py` does

Real protocol fixes (keep for any model):

- Treats Llama 3.x `<|eom_id|>` as end-of-message. tinygrad's `SimpleTokenizer.is_end` only knows `eos_id`/`eot_id` from the GGUF; without this, tool-call generation runs past the call and turns into text.
- Parses Llama JSON tool calls: `<|python_tag|>` + JSON, flat `{"name", "parameters"}`, nested `{"type":"function","function":{...}}`, fenced JSON, and bare argument objects for a single active tool.
- Renders tool results raw instead of JSON-quoted (Jinja treats strings as iterable), and ends replayed assistant tool-call messages with `<|eom_id|>`.

Chat-only wrapper for the 1B:

- Ignores incoming tools, replaces the request's system prompt with a one-line prompt, and renders with `tools=None`.
- Reason: Llama 3.2 1B cannot reliably choose between chatting and calling tools. With pi's real prompt (5,742 tokens: ~1,806 system + ~3,106 tool schemas) it ignores tools or rambles; with tools offered it turns chat like "hello" into bash commands or misses "which os is this". Tool calling plumbing was verified working (file creation via bash), but model output was unreliable.
- Keyword gating (`run`/`list`/`file`/...) was tried and removed: it was overfitting the prompt to tests and broke a real session ("which os is this" got no tools and guessed Windows).
- The 1B's own tool template is also off-distribution: the GGUF chat template is Llama 3.1-style JSON calling and injects "To call a function, please respond with JSON for a function call" whenever tools are present, while Meta's Llama 3.2 1B/3B zero-shot function-calling format is pythonic (`[func(arg=value)]` with function list in the system message).

## Speed with the server

- Chat-only prompts are ~40-45 tokens: prefill negligible, replies 0.5-1 s through pi, decode ~110-125 tok/s.
- pi's real prompt without the wrapper is 5,742 tokens: ~64 s prefill at ~90 tok/s, decode drops to ~20 tok/s at that context because tinygrad's prefill uses the generic matmul and attention was generic. The attention kernel now fixes the long-context decode part; prefill is still generic.
- tinygrad's KV prefix cache reuses the last prompt's longest matching prefix (tool roundtrip reused 5,760 tokens in 1.9 s), but only keeps one prefix in memory and resets on server restart.

## Notes

- `jinja2` must be installed, otherwise tinygrad falls back to `FallbackTemplate`, which ignores the `tools` field entirely.
- pi reserves 4,096 context-window tokens for safety; with `contextWindow: 8192` it clamped `max_tokens` to 1 (one-word answers, `finish_reason: length`). 16384 fixes it.
- `--serve` sets `max_context` explicitly; the GGUF's native context is 131,072.
