"""Q4_K / Q6_K GEMV kernels for Metal, built as tinygrad UOps."""
from __future__ import annotations

from tinygrad import Tensor, UOp, dtypes
from tinygrad.dtype import AddrSpace
from tinygrad.uop.ops import AxisType, KernelInfo

Q4_K = 12
Q6_K = 14
Q4_K_BLOCK_BYTES = 144
Q4_K_BLOCK_VALS = 256
Q6_K_BLOCK_BYTES = 210


def _nat(code: str, dtype, *args: UOp, inline: bool = True) -> UOp:
  shape = args[0].shape if args else ()
  return UOp.native(code, shape=shape, dtype=dtype, fmt=True).call(*args, inline=inline)


def _f16_to_f32(u: UOp) -> UOp:
  return u.cast(dtypes.uint16).bitcast(dtypes.float16).float()


def q4k_gemv_kernel(out: UOp, raw: UOp, x: UOp) -> UOp:
  """out: (1, out_features) f32
     raw: (out_features * in_features / 256 * 36,) u32  (packed Q4_K blocks as 36 words)
     x:   (in_features,) f32
  """
  out_features = int(out.shape[1])
  in_features = int(x.shape[0])
  assert in_features % Q4_K_BLOCK_VALS == 0
  n_blocks = in_features // Q4_K_BLOCK_VALS

  row = UOp.range(out_features, 0, AxisType.GLOBAL)
  lane = UOp.range(32, -1, AxisType.WARP)

  g = (lane >> 2)                    # sub-block 0..7
  sub_byte = (lane & 3) * 8          # byte offset inside the 32-byte qs chunk
  w_off = (lane & 3) * 2             # word offset (8 bytes = 2 u32)

  acc = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  acc = acc.after(acc[0].store(acc.const_like(0.0)))
  blk = UOp.range(n_blocks, 5)

  base = (row * n_blocks + blk) * (Q4_K_BLOCK_BYTES // 4)   # word index of block start

  meta = raw[base].load()
  d = _f16_to_f32(meta.cast(dtypes.uint16))
  dmin = _f16_to_f32((meta >> 16).cast(dtypes.uint16))

  s0, s1, s2 = raw[base + 1].load(), raw[base + 2].load(), raw[base + 3].load()
  j = (g & 3).cast(dtypes.uint32)
  sh = j * 8
  g_lo = g < 4
  sc_lo = (s0 >> sh) & 63
  mn_lo = (s1 >> sh) & 63
  sc_hi = ((s2 >> sh) & 15) | (((s0 >> sh) & 0xC0) >> 2)
  mn_hi = ((s2 >> (sh + 4)) & 15) | (((s1 >> sh) & 0xC0) >> 2)
  sc = g_lo.where(sc_lo, sc_hi).cast(dtypes.float32)
  mn = g_lo.where(mn_lo, mn_hi).cast(dtypes.float32)

  # qs words for this lane: chunk = g>>1, nibble = g&1, 8 bytes at (lane&3)*8
  qw = base + 4 + (g >> 1).cast(dtypes.uint32) * 8 + w_off.cast(dtypes.uint32)
  w0, w1 = raw[qw].load(), raw[qw + 1].load()

  nib_shift = (g & 1).cast(dtypes.uint32) * 4
  x_base = blk * 256 + g * 32 + sub_byte

  qx = acc.const_like(0.0)
  sx = acc.const_like(0.0)
  for k in range(8):
    w = w0 if k < 4 else w1
    bit = (k % 4) * 8
    qv = ((w >> (bit + nib_shift)) & 15).cast(dtypes.float32)
    xv = x[x_base + k].load().cast(dtypes.float32)
    qx = qx + qv * xv
    sx = sx + xv

  a, bmin = d * sc, dmin * mn
  new_acc = acc.after(blk)[0].load() + (a * qx - bmin * sx)
  upd = acc[0].store(new_acc).end(blk)

  part = acc.after(upd)[0].load()
  tot = _nat("simd_sum({0})", dtypes.float32, part)
  reg = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  reg = reg.after(reg[0].store(tot))
  return out[0, row].store(reg[0].load()).end(lane, row).sink(
    arg=KernelInfo(name=f"q4k_gemv_{out_features}_{in_features}", opts_to_apply=()))


def q6k_gemv_kernel(out: UOp, raw: UOp, x: UOp) -> UOp:
  """out: (1, out_features) f32
     raw: (out_features * in_features / 256 * 210,) u8  (packed Q6_K blocks)
     x:   (in_features,) f32
  """
  out_features = int(out.shape[1])
  in_features = int(x.shape[0])
  assert in_features % Q4_K_BLOCK_VALS == 0
  n_blocks = in_features // Q4_K_BLOCK_VALS

  row = UOp.range(out_features, 0, AxisType.GLOBAL)
  lane = UOp.range(32, -1, AxisType.WARP)

  h = lane >> 4                      # half of the 256-value block (0/1)
  g = (lane >> 2) & 3                # ql nibble group (0..3) and qh 2-bit field
  nib = (g >> 1).cast(dtypes.uint32) # 0 = low nibble, 1 = high nibble
  ql_base = h * 64 + (g & 1) * 32 + (lane & 3) * 8
  qh_base = 128 + h * 32 + (lane & 3) * 8
  qh_shift = (g * 2).cast(dtypes.uint32)
  x_base_lane = lane * 8

  acc = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  acc = acc.after(acc[0].store(acc.const_like(0.0)))
  blk = UOp.range(n_blocks, 5)
  base = (row * n_blocks + blk) * Q6_K_BLOCK_BYTES

  d_u16 = raw[base + 208].load().cast(dtypes.uint16) | (raw[base + 209].load().cast(dtypes.uint16) << 8)
  d = _f16_to_f32(d_u16)
  sc = raw[base + 192 + (lane >> 1)].load().cast(dtypes.int8).cast(dtypes.float32)

  qx = acc.const_like(0.0)
  for k in range(8):
    ql_b = raw[base + ql_base + k].load().cast(dtypes.uint32)
    qh_b = raw[base + qh_base + k].load().cast(dtypes.uint32)
    qv = ((ql_b >> (nib * 4)) & 15) | (((qh_b >> qh_shift) & 3) << 4)
    qf = qv.cast(dtypes.int8).cast(dtypes.float32) - 32.0
    xv = x[blk * 256 + x_base_lane + k].load().cast(dtypes.float32)
    qx = qx + qf * xv

  new_acc = acc.after(blk)[0].load() + (d * sc) * qx
  upd = acc[0].store(new_acc).end(blk)

  part = acc.after(upd)[0].load()
  tot = _nat("simd_sum({0})", dtypes.float32, part)
  reg = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  reg = reg.after(reg[0].store(tot))
  return out[0, row].store(reg[0].load()).end(lane, row).sink(
    arg=KernelInfo(name=f"q6k_gemv_{out_features}_{in_features}", opts_to_apply=()))
