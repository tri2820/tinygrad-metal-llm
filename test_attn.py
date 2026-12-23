import functools
import numpy as np
from tinygrad import Tensor, dtypes, Device, Variable, UOp
from tinygrad.uop.ops import Ops
from tinygrad.llm.model import _update_cache
from metal_q4.attn import flash_decode_partial_kernel, flash_decode_combine_kernel

H, Hkv, D, N, C = 32, 8, 64, 256, 16
rng = np.random.default_rng(0)

def base_buffer(u):
  while u.op is not Ops.BUFFER:
    u = u.src[0]
  return u

def test_sp(sp):
  cache = Tensor(rng.standard_normal((2 * Hkv * N * D,)).astype(np.float16)).realize()
  cache5 = cache.reshape(2, 1, Hkv, N, D)
  newkv = Tensor(rng.standard_normal((1, 2, Hkv, 1, D)).astype(np.float16)).realize()
  q = Tensor(rng.standard_normal((1, H, 1, D)).astype(np.float32)).realize()
  assigned = _update_cache(cache5.transpose(0, 1), newkv, (sp,), 3, 0)  # (1,2,Hkv,N,D)
  sp_t = Tensor(Variable("sp", 0, N - 1, dtypes.int32).bind(sp))
  buf = base_buffer(assigned.uop)
  kv_uop = buf.after(assigned.uop)
  part = Tensor.empty(1, H, C, D, dtype=dtypes.float32, device=q.device)
  stats = Tensor.empty(1, H, C, 2, dtype=dtypes.float32, device=q.device)
  part_o, stats_o, *_ = UOp.custom_kernel(part.uop, stats.uop, q.uop, kv_uop, sp_t.uop,
                                          fxn=functools.partial(flash_decode_partial_kernel, Hkv=Hkv))
  out = Tensor.empty(1, H, 1, D, dtype=dtypes.float32, device=q.device)
  out_o, *_ = UOp.custom_kernel(out.uop, part_o, stats_o, fxn=flash_decode_combine_kernel)
  res = Tensor(out_o).realize().numpy()

  assigned_r = assigned.realize()
  k = assigned_r[0, 0, :, :sp + 1, :].unsqueeze(0).float()
  v = assigned_r[0, 1, :, :sp + 1, :].unsqueeze(0).float()
  k = k.repeat_interleave(H // Hkv, dim=1)
  v = v.repeat_interleave(H // Hkv, dim=1)
  ref = ((q @ k.transpose(-2, -1) / np.sqrt(D)).softmax(-1) @ v).numpy()
  diff = np.abs(res - ref)
  print(f"sp={sp}: max abs diff {diff.max():.2e}")
  np.testing.assert_allclose(res, ref, rtol=1e-3, atol=1e-3)

for sp in (0, 1, 37, 200):
  test_sp(sp)
print("OK")
