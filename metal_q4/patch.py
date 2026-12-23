"""Monkeypatch tinygrad's LLM Linear to use the Metal Q4_K / Q6_K GEMV kernels."""
from __future__ import annotations

from tinygrad import Tensor, dtypes
from tinygrad.llm import model as llm_model
from metal_q4.kernel import q4k_gemv_kernel, q6k_gemv_kernel, Q4_K, Q6_K, Q4_K_BLOCK_VALS

_orig_forward = llm_model.Linear._forward
_orig_from_gguf = llm_model.Transformer.from_gguf
_orig_from_hf = llm_model.Transformer.from_hf

# layer id -> realized buffer(s) used by the Metal kernels (kept out of the module so nn.state doesn't count them as params)
_bufs: dict[int, tuple] = {}


def _prepare_linear(layer: llm_model.Linear):
  if layer.weight_scale_inv is not None or layer.groups != 1 or layer.bias is not None: return
  if not str(layer.weight.device).startswith("METAL"): return
  layer.set_quantized(layer.weight)
  if layer.ggml_type == Q4_K and layer.packed is not None:
    _bufs[id(layer)] = (Q4_K, layer.packed.bitcast(dtypes.uint32).clone().realize())
  elif layer.ggml_type == Q6_K and layer.packed is not None:
    _bufs[id(layer)] = (Q6_K, layer.packed)


def init_model(model):
  seen = set()
  def walk(obj):
    if id(obj) in seen: return
    seen.add(id(obj))
    if isinstance(obj, llm_model.Linear):
      _prepare_linear(obj); return
    if isinstance(obj, (Tensor,)):
      return
    if isinstance(obj, dict):
      for v in obj.values(): walk(v)
    elif isinstance(obj, (list, tuple, set)):
      for v in obj: walk(v)
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
      for v in vars(obj).values(): walk(v)
  walk(model)
  for b in _bufs.values(): b[1].realize()


def _metal_forward(self, x: Tensor):
  entry = _bufs.get(id(self))
  if entry is not None and isinstance(x.numel(), int) and x.numel() == self.in_features \
     and self.in_features % Q4_K_BLOCK_VALS == 0 and str(x.device).startswith("METAL"):
    qtype, raw = entry
    kern = q4k_gemv_kernel if qtype == Q4_K else q6k_gemv_kernel
    out_f = self.out_features
    out = Tensor.empty(1, out_f, dtype=dtypes.float32, device=x.device).custom_kernel(
      raw, x.reshape(-1).contiguous(), fxn=kern)[0].cast(x.dtype)
    return out.reshape(*x.shape[:-1], out_f)
  return _orig_forward(self, x)


def _from_gguf(*args, **kwargs):
  model, kv = _orig_from_gguf(*args, **kwargs)
  init_model(model)
  return model, kv


def _from_hf(*args, **kwargs):
  model, kv = _orig_from_hf(*args, **kwargs)
  init_model(model)
  return model, kv


def apply():
  llm_model.Linear._forward = _metal_forward
  llm_model.Transformer.from_gguf = staticmethod(_from_gguf)
  llm_model.Transformer.from_hf = staticmethod(_from_hf)
