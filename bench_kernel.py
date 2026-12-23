import time
import numpy as np
from tinygrad import Tensor, dtypes, TinyJit, Device
from tinygrad.llm.gguf import gguf_parse, ggml_data_to_tensor
from tinygrad.helpers import fetch
from tinygrad.llm.cli import models
from metal_q4.kernel import q4k_gemv_kernel, Q4_K

GGUF = fetch(models["llama3.2:1b-q4"])
kv, entries = gguf_parse(GGUF)
raw, shape, gt = entries["blk.0.attn_q.weight"]
out_f, in_f = shape
packed = raw.flatten().to("METAL").contiguous().realize()
raw32 = packed.bitcast(dtypes.uint32).clone().realize()
w = ggml_data_to_tensor(packed, out_f * in_f, gt).reshape(out_f, in_f).realize()
x = Tensor(np.random.default_rng(0).standard_normal(in_f).astype(np.float32)).realize()

@TinyJit
def run_custom(x):
  return Tensor.empty(1, out_f, dtype=dtypes.float32).custom_kernel(raw32, x, fxn=q4k_gemv_kernel)[0].realize()

@TinyJit
def run_ref(x):
  return (x @ w.T).realize()

for _ in range(5):
  a = run_custom(x).numpy()
  b = run_ref(x).numpy()
np.testing.assert_allclose(a.reshape(-1), b.reshape(-1), rtol=1e-4, atol=1e-4)
print("correct")

N = 100
for name, fn in [("custom", run_custom), ("ref", run_ref)]:
  fn(x).numpy(); Device["METAL"].synchronize()
  st = time.perf_counter()
  for _ in range(N): fn(x)
  Device["METAL"].synchronize()
  et = time.perf_counter() - st
  print(f"{name}: {et/N*1e6:.1f} us/call, {out_f*in_f*144/256/(et/N)/1e9:.1f} GB/s")
