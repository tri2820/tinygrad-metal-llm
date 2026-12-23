"""Microbenchmark one Q4_K and one Q6_K GEMV kernel, printing the median kernel time from DEBUG=2 logs."""
import re, statistics, subprocess, sys

CODE = r'''
import numpy as np
from tinygrad import Tensor, dtypes, TinyJit, Device
from tinygrad.helpers import fetch
from tinygrad.llm.gguf import gguf_parse
from tinygrad.llm.cli import models
from metal_q4.kernel import q4k_gemv_kernel, q6k_gemv_kernel, Q4_K, Q6_K

GGUF = fetch(models["llama3.2:1b-q4"])
kv, entries = gguf_parse(GGUF)
def load(name):
  raw, shape, gt = entries[name]
  out_f, in_f = shape
  packed = raw.flatten().to("METAL").contiguous().realize()
  return packed, out_f, in_f
p4, o4, i4 = load("blk.0.attn_q.weight")
p6, o6, i6 = load("blk.0.ffn_down.weight")
r4 = p4.bitcast(dtypes.uint32).clone().realize()
r6 = p6
x4 = Tensor(np.random.default_rng(0).standard_normal(i4).astype(np.float32)).realize()
x6 = Tensor(np.random.default_rng(1).standard_normal(i6).astype(np.float32)).realize()
@TinyJit
def run4(): return Tensor.empty(1, o4, dtype=dtypes.float32).custom_kernel(r4, x4, fxn=q4k_gemv_kernel)[0].realize()
@TinyJit
def run6(): return Tensor.empty(1, o6, dtype=dtypes.float32).custom_kernel(r6, x6, fxn=q6k_gemv_kernel)[0].realize()
for _ in range(5): run4(); run6()
Device["METAL"].synchronize()
for _ in range(30): run4(); run6()
Device["METAL"].synchronize()
'''

p = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, env={**__import__("os").environ, "DEBUG": "2"})
log = re.sub(r"\x1b\[[0-9;]*m", "", p.stdout + p.stderr)
for name in ("q4k_gemv_2048_2048", "q6k_gemv_2048_8192"):
  ts = []
  for line in log.splitlines():
    if name in line:
      m = re.search(r"tm\s+([\d.]+)(\w+)s", line)
      if m: ts.append(float(m.group(1)) * {"u": 1, "m": 1e3}[m.group(2)[0]])
  if ts:
    # report median of all but the first 5
    v = statistics.median(ts[5:])
    print(f"{name}: {v:.1f} us median over {len(ts)-5} runs")
  else:
    print(name, "no timing lines", p.returncode)
    print((p.stdout + p.stderr)[-800:])
