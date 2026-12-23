# Kernels

All kernels are Python functions that build tinygrad UOps (`UOp.range` with explicit `AxisType`, loads, arithmetic, `UOp.native` for `simd_sum`) and are compiled by tinygrad's Metal renderer. No hand-written `.metal` files.

Every kernel is launched through `Tensor.custom_kernel` / `UOp.custom_kernel` with `KernelInfo(opts_to_apply=())`, so tinygrad does not run its scheduler on them.

## Q4_K GEMV (`metal_q4/kernel.py`)

GGUF Q4_K block: 144 bytes per 256 values.

- `d`, `dmin`: fp16 at bytes 0..3.
- `scales`: 12 bytes at 4..15. `sc[0..3]` and `mn[0..3]` are low 6 bits of bytes 0..3 and 4..7. `sc[4..7]` and `mn[4..7]` combine low 4 bits of bytes 8..11 with the high 2 bits of bytes 0..3 and 4..7.
- `qs`: 128 bytes at 16..143, four 32-byte chunks. Chunk `c` gives sub-block `2c` in its low nibbles and `2c+1` in its high nibbles.
- Value: `d * sc[g] * q - dmin * mn[g]`.

Mapping (one 32-lane SIMD group per output row):

- `g = lane >> 2` selects sub-block 0..7; `lane & 3` selects an 8-byte group inside the chunk; loads are two contiguous u32 words.
- Nibble shift is `(g & 1) * 4`; scale/min are extracted from the three scale words with `uint32` shifts and selects.
- Accumulates `d*sc*sum(q*x) - dmin*mn*sum(x)` per lane, then one `simd_sum` across the 32 lanes; lane 0 stores the row.
- 8 blocks per row for `in_features=2048`, looped with a `UOp.range`.

## Q6_K GEMV (`metal_q4/kernel.py`)

GGUF Q6_K block: 210 bytes per 256 values.

- `ql`: 128 bytes (low 4 bits), `qh`: 64 bytes (high 2 bits), `scales`: 16 int8 bytes, `d`: fp16 at 208..209.
- Mapping: half `h = lane >> 4`, group `g = (lane >> 2) & 3`, nibble `g >> 1`, 8 bytes per lane for `ql` and `qh`; value is `((ql_nibble) | ((qh >> 2g & 3) << 4)) - 32` times `d * scale`, scale byte at `192 + (lane >> 1)`.
- One 32-lane group per output row, `simd_sum` reduction.

## Decode attention (`metal_q4/attn.py`, `metal_q4/attn_patch.py`)

Single query token, causal, GQA. For Llama 3.2 1B: H=32 query heads, Hkv=8 KV heads, head_dim=64, group G=4.

Split-K design with C=32 key chunks:

1. `flash_decode_partial_kernel`: grid is `(Hkv, C)` threadgroups, 32 lanes each (2 head dims per lane). All 4 query heads sharing a KV head read each K/V entry once and keep separate online softmax state (`m`, `s`, `acc0`, `acc1`) in registers, updated with `UOp.group(...).end(t)`. Writes `part (1, H, C, D)` f32 and `stats (1, H, C, 2)` f32. Empty chunks stay at `m=-1e30, s=0`.
2. `flash_decode_combine_kernel`: one threadgroup per query head, loops over C chunks, merges with `exp(m_chunk - m_max)` weights and normalizes.

`attn_patch.py` hooks `tinygrad.llm.ops.flash_attn`: for METAL, `T == 1`, causal, no sliding window/ring, it runs the two kernels and returns the result before tinygrad's generic path.

## tinygrad pitfalls found

- `t.bitcast(uint32)` (or `contiguous()`) stays a lazy view, so `custom_kernel` stages a copy on every call. Use `.clone().realize()` once to get a real `BUFFER`.
- In the attention hook, passing the transposed AFTER view as the KV arg made tinygrad stage a 33 MB KV cache copy per layer per token (~2 ms/token). Pass the raw flat cache `BUFFER` with `.after(assigned_kv.uop)` as the dependency edge.
- Scalar kernel args must be bound `UOp` variables (e.g. `start_pos`), not plain constants, or the JIT bakes the value.
- `simd_sum` via `UOp.native(..., inline=False)` gets its own temp variable; `inline=True` duplicates the call for each use. It must also run outside the `if (lane == 0)` store branch, e.g. stored into a REG alloc first.
- `<|eom_id|>` (Llama 3.1/3.2 tool-call end token) is not `eos_id` in the GGUF; without patching `SimpleTokenizer.is_end` generation runs past tool calls.

## Tests

- `test_kernel.py`: Q4_K GEMV vs tinygrad dequant+matmul.
- `test_q6k.py`: Q6_K GEMV vs reference.
- `test_attn.py`: split-K decode attention vs reference for sp = 0, 1, 37, 200.
- `bench_kernels.py`: microbench of one Q4_K and one Q6_K kernel via `DEBUG=2` timings.
