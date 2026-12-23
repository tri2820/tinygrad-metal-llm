import time
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.llm.gguf import gguf_parse, ggml_data_to_tensor
from tinygrad.helpers import fetch
from tinygrad.llm.cli import models
from metal_q4.kernel import q4k_gemv_kernel, Q4_K

GGUF = fetch(models["llama3.2:1b-q4"])

def load_q4k_weight(name: str):
  kv, entries = gguf_parse(GGUF)
  raw, shape, gt = entries[name]
  assert gt == Q4_K, gt
  out_f, in_f = shape
  packed = raw.flatten().to("METAL").contiguous().realize()
  w = ggml_data_to_tensor(packed, out_f * in_f, gt).reshape(out_f, in_f).realize()
  return w, packed, out_f, in_f

w, packed, out_f, in_f = load_q4k_weight("blk.0.attn_q.weight")
print("weight", w.shape)
rng = np.random.default_rng(0)
xn = rng.standard_normal(in_f).astype(np.float32) * 0.1
x = Tensor(xn).realize()

ref = (x @ w.T).realize().numpy()
print("ref", ref[:5])

raw32 = packed.bitcast(dtypes.uint32)
out = Tensor.empty(1, out_f, dtype=dtypes.float32).custom_kernel(raw32, x, fxn=q4k_gemv_kernel)[0]
res = out.realize().numpy()[0]
print("got", res[:5])

diff = np.abs(res - ref)
print("max abs diff", diff.max(), "max rel", (diff / (np.abs(ref) + 1e-6)).max())
np.testing.assert_allclose(res, ref, rtol=1e-4, atol=1e-4)
print("OK")

# quick timing on this single weight
for _ in range(3): out = Tensor.empty(1, out_f, dtype=dtypes.float32).custom_kernel(raw32, x, fxn=q4k_gemv_kernel)[0].realize()
st = time.perf_counter()
N = 50
for _ in range(N): Tensor.empty(1, out_f, dtype=dtypes.float32).custom_kernel(raw32, x, fxn=q4k_gemv_kernel)[0].realize()
print(f"custom: {(time.perf_counter()-st)/N*1e6:.1f} us")
st = time.perf_counter()
for _ in range(N): (x @ w.T).realize()
print(f"tinygrad ref: {(time.perf_counter()-st)/N*1e6:.1f} us")
