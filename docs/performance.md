# Performance

Hardware: Apple M5, 10-core GPU, 24 GB unified memory, ~153 GB/s memory bandwidth.
Model: `llama3.2:1b-q4` GGUF (Q4_K_M), 16 layers, dim 2048, 32 heads, 8 KV heads, head_dim 64, vocab 128256.

## Measured (tokens/s, single stream)

| workload | stock tinygrad | this project |
|---|---|---|
| decode, short context | ~30 | ~125-133 |
| decode, 1k context | ~51 (generic attention) | ~120-125 |
| decode, 4k context | ~22 at 5.7k (generic attention) | ~113-117 |
| prefill (prompt) | ~100 | ~100 (unchanged, generic path) |

Generated tokens are identical to tinygrad's generic path (checked at 512 and 2048-token contexts).

Kernel profile per token at short context (316 kernels, 8.26 ms kernel time):

| kernel | count | time |
|---|---|---|
| `q4k_gemv_8192_2048` | 32 | 2.77 ms |
| `q6k_gemv_128256_2048` (LM head) | 1 | 1.67 ms |
| `q6k_gemv_2048_8192` | 8 | 0.97 ms |
| `q4k_gemv_2048_2048` | 32 | 0.80 ms |
| `q4k_gemv_2048_8192` | 8 | 0.72 ms |
| `q4k_gemv_512_2048` | 24 | 0.22 ms |
| small elementwise/reduce/attention kernels | ~180 | ~1.1 ms |

## Roofline: is it theoretically optimal?

No. Decode is purely memory-bandwidth bound.

- Each decode token streams ~799 MB of weights: ~466 MB Q4_K layers + ~333 MB Q6_K (215.5 MB LM head, 8x attn_v, 8x ffn_down). The KV cache and activations are negligible at short context.
- At ~133 tok/s that is ~106 GB/s.
- M5 peak is ~153 GB/s, so the absolute roofline is `153 / 0.799 ≈ 191 tok/s`; realistic achievable bandwidth (~80-90% of spec) puts the practical ceiling around ~150-175 tok/s.

Current standing: ~70% of theoretical peak, ~75-80% of realistic peak.

Where the remaining gap is:

- Q4_K GEMV kernels run at ~100-110 GB/s while Q6_K kernels reach ~122-127 GB/s. Q6_K is already near achievable peak.
- ~316 kernel launches per token add ~0.5-1 ms (small elementwise, norms, RoPE, SwiGLU, residual adds).
- Decode attention at long context: split-K partial kernel is ~74 us per layer at 1k and ~340 us at 5.7k with C=64, ~1-6 ms per token total; small compared to the weights.

To pass ~191 tok/s, bytes per token must drop:

1. Speculative decoding: verify several draft tokens per weight pass. Not implemented; tinygrad's `--draft` only supports dflash draft models.
2. Lower-bit weights (e.g. Q3/Q2 or smaller LM head), trading quality.
3. Kernel fusion to reduce the remaining ~1 ms of small kernels and launches.

Prefill is the other open gap: multi-token prompts use tinygrad's generic dequant+matmul at ~100 tok/s (2k-token prompt takes ~19 s, 4k ~42 s). A quantized multi-token GEMM kernel that reuses each dequantized weight across tokens would bring this to seconds.

## Dead ends tested

- Q4_K lane remap so each lane loads one u32 (no duplicate loads, both nibble sub-blocks): slightly slower, reverted.
- Q4_K unrolled block loop: slower (25.7 vs 22.6 us on a 2048x2048 weight), reverted.
- Q6_K u16 widened loads: neutral (112.3 vs 113.1 us), reverted.
- Vectorized uint2 load via `SHRINK`: tinygrad still emitted two scalar u32 loads, neutral, reverted.
- Attention without split-K (one group per head): 5.3 ms per layer at 5.7k context, unusable; replaced by split-K.
- Passing the transposed KV cache view to the attention kernel: staged a 33 MB copy per layer per token; fixed by passing the flat buffer.
