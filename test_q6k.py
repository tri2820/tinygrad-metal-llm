import time
import numpy as np
from tinygrad import Tensor, dtypes, TinyJit, Device
from tinygrad.llm.gguf import gguf_parse, ggml_data_to_tensor
from tinygrad.helpers import fetch
from tinygrad.llm.cli import models
from metal_q4.kernel import q6k_gemv_kernel, Q6_K

GGUF = fetch(models["llama3.2:1b-q4"])

def load_q6k_weight(name: str):
  kv, entries = gguf_parse(GGUF)
  raw, shape, gt = entries[name]
  assert gt == Q6_K, gt
  out_f, in_f = shape
  packed = raw.flatten().to("METAL").contiguous().realize()
  w = ggml_data_to_tensor(packed, out_f * in_f, gt).reshape(out_f, in_f).realize()
  return w, packed, out_f, in_f

for name in ["blk.0.attn_v.weight", "blk.0.ffn_down.weight"]:
  w, packed, out_f, in_f = load_q6k_weight(name)
  rng = np.random.default_rng(0)
  x = Tensor(rng.standard_normal(in_f).astype(np.float32) * 0.1).realize()
  ref = (x @ w.T).realize().numpy()
  out = Tensor.empty(1, out_f, dtype=dtypes.float32).custom_kernel(packed, x, fxn=q6k_gemv_kernel)[0]
  res = out.realize().numpy()[0]
  diff = np.abs(res - ref)
  print(name, "max abs diff", diff.max())
  np.testing.assert_allclose(res, ref, rtol=1e-4, atol=1e-4)
print("OK")
