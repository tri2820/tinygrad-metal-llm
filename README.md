# tinygrad-metal-llm

Fast GGUF Q4_K / Q6_K matrix-vector kernels for tinygrad's LLM runner on Apple Metal.

tinygrad's built-in path fuses Q4_K/Q6_K dequantization into a generated matmul, but emits scalar byte loads and huge unrolled code (~25 GB/s effective on an M5). These kernels replace it for single-token decode with hand-built UOps kernels: one 32-lane SIMD group per output row, vectorized loads, `simd_sum` reduction.

## Results (M5, 24 GB, llama3.2:1b-q4 Q4_K_M)

| | decode |
|---|---|
| stock tinygrad | ~30 tok/s (33 ms/token) |
| this patch | ~130 tok/s (7.5 ms/token) |

Output text matches stock tinygrad exactly. Prefill (>1 token) still uses tinygrad's generic path (~116 tok/s, 1.1 s for 128 tokens).

## Layout

- `upstream/` — tinygrad checkout, installed editable (`uv pip install -e ./upstream`)
- `metal_q4/kernel.py` — Q4_K and Q6_K GEMV UOp kernel builders
- `metal_q4/patch.py` — monkeypatch of `tinygrad.llm.model.Linear` (prepares packed buffers, dispatches to the kernels for tokens=1 on METAL)
- `run_llm.py` — runs `tinygrad.llm.cli` with the patch applied
- `test_kernel.py`, `test_q6k.py` — kernel correctness vs tinygrad dequant+matmul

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
- Next: multi-token GEMM kernel for prefill, uint64/uint4 loads for Q4_K, 2 rows per threadgroup.
