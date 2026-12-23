"""Metal decode attention kernels (single query token, causal, GQA) in tinygrad UOps.

Split-K design: partial kernel computes online-softmax partials per (kv head, key chunk)
with all G query heads sharing each KV load; combine kernel merges the chunks.
"""
from __future__ import annotations

import math
from tinygrad import UOp, dtypes
from tinygrad.dtype import AddrSpace
from tinygrad.uop.ops import AxisType, KernelInfo


def _nat(code: str, dtype, *args: UOp, inline: bool = True) -> UOp:
  shape = args[0].shape if args else ()
  return UOp.native(code, shape=shape, dtype=dtype, fmt=True).call(*args, inline=inline)


def _init(v: float) -> UOp:
  r = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  return r.after(r[0].store(UOp.const(v, dtypes.float32)))


def flash_decode_partial_kernel(part: UOp, stats: UOp, q: UOp, kv: UOp, sp: UOp, *, Hkv: int) -> UOp:
  """part: (1, H, C, D) f32 partial weighted-V sums (unnormalized)
     stats: (1, H, C, 2) f32 (max, sum_exp)
     q: (1, H, 1, D) f32, kv: flat (2*Hkv*N*D,) f16 cache storage (k block then v block)
     sp: current token position (scalar)
  """
  _, H, C, D = (int(s) for s in part.shape)
  assert D == 64 and H % Hkv == 0
  G = H // Hkv
  N = int(kv.shape[0]) // (2 * Hkv * D)
  KD = Hkv * N * D
  scale = UOp.const(1.0 / math.sqrt(D), dtypes.float32)

  kvh = UOp.range(Hkv, 0, AxisType.GLOBAL)
  chunk = UOp.range(C, 1, AxisType.GLOBAL)
  lane = UOp.range(32, -1, AxisType.WARP)
  d0 = lane * 2

  n_keys = sp + 1
  chunk_len = (n_keys + C - 1) // C
  start = chunk * chunk_len
  cnt = (n_keys - start).maximum(0).minimum(chunk_len)

  qs = [(q[0, kvh * G + g, 0, d0].load().cast(dtypes.float32),
         q[0, kvh * G + g, 0, d0 + 1].load().cast(dtypes.float32)) for g in range(G)]
  mr = [_init(-1e30) for _ in range(G)]
  sr = [_init(0.0) for _ in range(G)]
  a0r = [_init(0.0) for _ in range(G)]
  a1r = [_init(0.0) for _ in range(G)]

  t = UOp.range(cnt, 5)
  kt = start + t
  k0 = kv[kvh * N * D + kt * D + d0].load().cast(dtypes.float32)
  k1 = kv[kvh * N * D + kt * D + d0 + 1].load().cast(dtypes.float32)
  v0 = kv[KD + kvh * N * D + kt * D + d0].load().cast(dtypes.float32)
  v1 = kv[KD + kvh * N * D + kt * D + d0 + 1].load().cast(dtypes.float32)

  stores = []
  for g in range(G):
    qg0, qg1 = qs[g]
    score = _nat("simd_sum({0})", dtypes.float32, qg0 * k0 + qg1 * k1, inline=False) * scale
    m_cur = mr[g].after(t)[0].load()
    s_cur = sr[g].after(t)[0].load()
    a0_cur = a0r[g].after(t)[0].load()
    a1_cur = a1r[g].after(t)[0].load()
    new_m = m_cur.maximum(score)
    alpha = (m_cur - new_m).exp()
    p = (score - new_m).exp()
    stores += [mr[g][0].store(new_m), sr[g][0].store(s_cur * alpha + p),
               a0r[g][0].store(a0_cur * alpha + p * v0), a1r[g][0].store(a1_cur * alpha + p * v1)]
  upd = UOp.group(*stores).end(t)

  out_st = []
  for g in range(G):
    head = kvh * G + g
    out_st += [part[0, head, chunk, d0].store(a0r[g].after(upd)[0].load()),
               part[0, head, chunk, d0 + 1].store(a1r[g].after(upd)[0].load()),
               stats[0, head, chunk, 0].store(mr[g].after(upd)[0].load()),
               stats[0, head, chunk, 1].store(sr[g].after(upd)[0].load())]
  return UOp.group(*out_st).end(lane, chunk, kvh).sink(
    arg=KernelInfo(name=f"flash_partial_{H}_{Hkv}_{D}_{C}", opts_to_apply=()))


def flash_decode_combine_kernel(out: UOp, part: UOp, stats: UOp) -> UOp:
  """out: (1, H, 1, D) f32; part: (1, H, C, D) f32; stats: (1, H, C, 2) f32."""
  _, H, C, D = (int(s) for s in part.shape)
  head = UOp.range(H, 0, AxisType.GLOBAL)
  lane = UOp.range(32, -1, AxisType.WARP)
  d0 = lane * 2

  mr, sr, a0r, a1r = _init(-1e30), _init(0.0), _init(0.0), _init(0.0)
  c = UOp.range(C, 5)
  mc = stats[0, head, c, 0].load()
  scv = stats[0, head, c, 1].load()
  p0 = part[0, head, c, d0].load()
  p1 = part[0, head, c, d0 + 1].load()
  m_cur = mr.after(c)[0].load()
  s_cur = sr.after(c)[0].load()
  a0_cur = a0r.after(c)[0].load()
  a1_cur = a1r.after(c)[0].load()
  new_m = m_cur.maximum(mc)
  alpha = (m_cur - new_m).exp()
  beta = (mc - new_m).exp()
  upd = UOp.group(
    mr[0].store(new_m),
    sr[0].store(s_cur * alpha + scv * beta),
    a0r[0].store(a0_cur * alpha + p0 * beta),
    a1r[0].store(a1_cur * alpha + p1 * beta),
  ).end(c)
  s_val = sr.after(upd)[0].load()
  st = UOp.group(
    out[0, head, 0, d0].store(a0r.after(upd)[0].load() / s_val),
    out[0, head, 0, d0 + 1].store(a1r.after(upd)[0].load() / s_val),
  )
  return st.end(lane, head).sink(arg=KernelInfo(name=f"flash_combine_{H}_{D}_{C}", opts_to_apply=()))
