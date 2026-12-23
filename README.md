# tinygrad-metal-llm

Fast GGUF Q4_K / Q6_K matrix-vector kernels for tinygrad's LLM runner on Apple Metal.

tinygrad's built-in path fuses Q4_K/Q6_K dequantization into a generated matmul, but emits scalar byte loads and huge unrolled code (~25 GB/s effective on an M5). These kernels replace it for single-token decode with hand-built UOps kernels: one 32-lane SIMD group per output row, vectorized loads, `simd_sum` reduction.

## Results (M5, 24 GB, llama3.2:1b-q4 Q4_K_M)

| | decode |
|---|---|
| stock tinygrad | ~30 tok/s (33 ms/token) |
| this patch, short context | ~125-133 tok/s (7.5 ms/token) |
| this patch, 1k context | ~120-125 tok/s (generic attention: ~51 tok/s) |
| this patch, 4k context | ~113-117 tok/s (generic attention: ~22 tok/s at 5.7k) |

Output tokens match tinygrad exactly (verified 512 and 2048-token contexts). Prefill (>1 token) still uses tinygrad's generic path (~100 tok/s, ~19 s for 2k tokens).

## Layout

- `upstream/` — tinygrad checkout, installed editable (`uv pip install -e ./upstream`)
- `metal_q4/kernel.py` — Q4_K and Q6_K GEMV UOp kernel builders
- `metal_q4/attn.py` — split-K Metal decode attention kernels (GQA-fused partial + combine, single token, causal)
- `metal_q4/attn_patch.py` — hooks `tinygrad.llm.ops.flash_attn` for Metal decode; passes the raw flat KV cache buffer with a store dependency (no staging copy)
- `metal_q4/patch.py` — monkeypatch of `tinygrad.llm.model.Linear` (prepares packed buffers, dispatches to the kernels for tokens=1 on METAL)
- `metal_q4/tools_patch.py` — Llama 3.x tool-call protocol fixes for tinygrad's OpenAI server (`<|eom_id|>` end token, Llama JSON tool-call parsing) plus a chat-only wrapper for the 1B model: ignores incoming tools, replaces pi's system prompt with a short one, and renders the request with `tools=None`. The 1B therefore replies in plain text only and is fast (~40-token prompts, ~0.5-1 s replies). Needs `jinja2`.
- `run_llm.py` — runs `tinygrad.llm.cli` with the patches applied
- `test_kernel.py`, `test_q6k.py`, `test_attn.py` — kernel correctness vs tinygrad reference

## Docs

- [docs/kernels.md](docs/kernels.md): Q4_K/Q6_K GEMV and decode attention kernels, layouts, tinygrad pitfalls.
- [docs/performance.md](docs/performance.md): measurements, bandwidth roofline, what is theoretically left.
- [docs/pi-server.md](docs/pi-server.md): OpenAI-compatible Metal server, Llama tool protocol fixes, chat-only wrapper.

## Setup

```sh
cd tinygrad-metal-llm
./setup.sh   # clones tinygrad into upstream/, creates .venv/, installs tinygrad + numpy
```

## Run

```sh
.venv/bin/python run_llm.py -m llama3.2:1b-q4 --warmup --benchmark 0,20
printf 'Explain why the sky is blue.\n' | .venv/bin/python run_llm.py -m llama3.2:1b-q4
```

The model downloads on first run into tinygrad's cache. Tests: `.venv/bin/python test_kernel.py` (Q4_K) and `.venv/bin/python test_q6k.py` (Q6_K).

## Notes

- Q4_K packed buffer is copied once at load into a u32 buffer (`clone().realize()`) so the kernel can do aligned 32-bit loads without per-call staging copies (~400 MB extra for 1B).
- Q6_K reads the original u8 packed buffer directly.
- Only tokens=1 (decode) takes the fast path; multi-token prefill falls back to tinygrad.
- Decode attention is now a custom Metal kernel (`attn.py`): split-K partial + combine, GQA-fused so 4 query heads share each KV load. The hook must pass the flat cache buffer (not the transposed AFTER view) or tinygrad stages a 33 MB KV copy per layer per token.
- GEMV micro-tuning (lane remap, u16 loads, unroll, vectorized load) gave no gain; kernels are at ~100-127 GB/s vs ~153 GB/s peak.
- Next: multi-token quantized prefill GEMM, kernel fusion of small ops, speculative decoding.
