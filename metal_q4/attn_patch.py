"""Hook tinygrad's LLM attention to use the Metal decode attention kernels."""
from __future__ import annotations

import functools
from tinygrad import Tensor, UOp, dtypes
from tinygrad.helpers import getenv
from tinygrad.uop.ops import Ops
from tinygrad.llm import ops as lops
from metal_q4.attn import flash_decode_partial_kernel, flash_decode_combine_kernel

_orig_flash_attn = lops.flash_attn
_N_CHUNKS = 32


def _base_buffer(u: UOp) -> UOp:
  while u.op is not Ops.BUFFER:
    assert u.src, f"no buffer under {u.op}"
    u = u.src[0]
  return u


def _metal_flash_attn(q: Tensor, assigned_kv: Tensor, start_pos: tuple[int | UOp, ...], *, sw: int, causal: bool, ring: int) -> Tensor | None:
  res = _orig_flash_attn(q, assigned_kv, start_pos, sw=sw, causal=causal, ring=ring)
  if res is not None:
    return res
  if q.device != "METAL" or not causal or sw or ring or len(start_pos) != 1:
    return None
  B, H, T, D = q.shape
  Bk, two, Hkv, N, Dk = assigned_kv.shape
  if not (isinstance(B, int) and B == 1 and T == 1 and isinstance(D, int) and D == 64 and D == Dk
          and isinstance(Hkv, int) and isinstance(H, int) and H % Hkv == 0 and isinstance(N, int) and two == 2):
    return None
  sp = start_pos[0]
  sp_uop = sp if isinstance(sp, UOp) else UOp.const(sp, dtypes.int32)

  # pass the flat cache buffer directly (no transpose view -> no staging copy), with a dependency on the cache store
  buf = _base_buffer(assigned_kv.uop)
  assert int(buf.shape[0]) == 2 * Hkv * N * D, (buf.shape, assigned_kv.shape)
  kv_uop = buf.after(assigned_kv.uop)

  C = _N_CHUNKS
  part = Tensor.empty(1, H, C, D, dtype=dtypes.float32, device=q.device)
  stats = Tensor.empty(1, H, C, 2, dtype=dtypes.float32, device=q.device)
  part_o, stats_o, *_ = UOp.custom_kernel(part.uop, stats.uop, q.uop, kv_uop, sp_uop,
                                          fxn=functools.partial(flash_decode_partial_kernel, Hkv=Hkv))
  out = Tensor.empty(1, H, 1, D, dtype=dtypes.float32, device=q.device)
  out_o, *_ = UOp.custom_kernel(out.uop, part_o, stats_o, fxn=flash_decode_combine_kernel)
  return Tensor(out_o)


def apply():
  if getenv("NO_ATTN", 0):
    return
  lops.flash_attn = _metal_flash_attn
