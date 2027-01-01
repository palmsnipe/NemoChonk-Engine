#!/usr/bin/env python3
"""Build the ~17 MiB PCA-64 Fast MTP Draft LM Head sidecar (`nc_pca64.bin`).

Why this exists:
  NemoChonk-Nano's LM head is [262144, 3072] BF16 = 1.61 GB.
  Running 3-step MTP reads that full LM head 3 times per cycle = 4.83 GB!
  Projecting through a rank-64 FP8 PCA shortlist reduces draft LM-head traffic
  by ~70x (4.83 GB -> 0.07 GB) while target verification remains 100% exact.

Uses streaming randomized SVD over `output.weight` from the safetensors shards
in < 2 GiB RAM (pure NumPy, no PyTorch required).

Supported `output.weight` forms:
  * Raw BF16 matrix `output.weight` [V, D] (also the checkpoint form used when
    the runtime loader quantizes the LM head to MXFP8/BF16).
  * Native FITQ 2.0 packed FQ6 (`output.weight.streams`, `output.weight.s_row`,
    required `HEAD.in.lm_head.signs`).
    FQ6 rows are reconstructed using the engine's exact tile decode, BF16
    rounding points, and WHT-128/sign input unrotation — never as BF16 row-major
    bytes. `output.weight.out_signs` is rejected with a clear error because the
    engine FITQ2 PCA rerank kernel ranks raw rows without output `rot_out`
    rotation and sidecar NCPCA001 has no rotation marker.

The sidecar format (`NCPCA001`) is unchanged.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import struct
from dataclasses import dataclass
from typing import Iterator

import numpy as np


# ---------------------------------------------------------------------------
# Common helpers
# ---------------------------------------------------------------------------

DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1, "I8": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}


def bf16_bytes_to_f32(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint16).reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    arr = np.asarray(u16, dtype=np.uint16)
    return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round float32 to BF16 (RNE), matching __floats2bfloat162_rn / f2bf_bits."""
    a = np.asarray(arr, dtype=np.float32)
    u32 = a.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    # uint32 addition wraps modulo 2^32, matching the usual bit-level RNE trick.
    rounded = u32 + np.uint32(0x7FFF) + lsb
    out = (rounded >> np.uint32(16)).astype(np.uint16)
    nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    if np.any(nan_mask):
        qnan = ((u32 >> np.uint32(16)) | np.uint32(0x40)).astype(np.uint16)
        out = np.where(nan_mask, qnan, out)
    return out.astype(np.uint16)


def f32_to_fp8_e4m3_rows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [V, R] float32 matrix per-row to FP8 E4M3 (stored as uint8) + float32 scale."""
    amax = np.max(np.abs(mat), axis=1, keepdims=True)
    scales = np.maximum(amax / 448.0, 1e-12).astype(np.float32)
    scaled = np.clip(mat / scales, -448.0, 448.0).astype(np.float32)

    # Software IEEE/OCP FP8 E4M3FN encoder (1 sign, 4 exp bias=7, 3 mantissa)
    u32 = scaled.view(np.uint32)
    sign = ((u32 >> 31) & 1).astype(np.uint8) << 7
    exp = ((u32 >> 23) & 0xFF).astype(np.int32) - 127 + 7
    mant = (u32 & 0x7FFFFF).astype(np.uint32)

    out = np.zeros(scaled.shape, dtype=np.uint8)
    # Normal range: 1 <= exp <= 15
    norm_mask = (exp >= 1) & (exp <= 15)
    m_round = (mant[norm_mask] + (1 << 19)) >> 20
    e_norm = exp[norm_mask] + (m_round >> 3)
    m_norm = m_round & 7
    # Clamp max finite E4M3FN = 0x7E (exp=15, mant=6 -> 448.0)
    overflow = (e_norm > 15) | ((e_norm == 15) & (m_norm > 6))
    e_norm = np.where(overflow, 15, e_norm)
    m_norm = np.where(overflow, 6, m_norm)
    out[norm_mask] = sign[norm_mask] | (e_norm.astype(np.uint8) << 3) | m_norm.astype(np.uint8)

    # Subnormal range: -2 <= exp <= 0
    sub_mask = (exp <= 0) & (exp >= -2)
    shift = (1 - exp[sub_mask]).astype(np.uint32)
    full_m = (1 << 23) | mant[sub_mask]
    m_sub = (full_m + (1 << (19 + shift))) >> (20 + shift)
    m_sub = np.minimum(m_sub, 7)
    out[sub_mask] = sign[sub_mask] | m_sub.astype(np.uint8)

    return out, scales.squeeze(1)


# ---------------------------------------------------------------------------
# Safetensors index (supports tensors spread across multiple shards)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TensorMeta:
    path: str
    data_off: int   # absolute byte offset in the shard file
    data_size: int
    dtype: str
    shape: tuple[int, ...]


def scan_safetensors(model_dir: str) -> dict[str, TensorMeta]:
    paths = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not paths:
        raise FileNotFoundError(f"no .safetensors files in {model_dir}")
    tensors: dict[str, TensorMeta] = {}
    for path in paths:
        file_size = os.path.getsize(path)
        with open(path, "rb") as f:
            head = f.read(8)
            if len(head) != 8:
                raise ValueError(f"truncated safetensors header length in {path}")
            hlen = struct.unpack("<Q", head)[0]
            if hlen > file_size - 8:
                raise ValueError(f"truncated safetensors JSON header in {path}")
            hdr_raw = f.read(hlen)
            if len(hdr_raw) != hlen:
                raise ValueError(f"truncated safetensors JSON header in {path}")
        try:
            hdr = json.loads(hdr_raw)
        except Exception as exc:
            raise ValueError(f"invalid safetensors JSON header in {path}: {exc}") from exc
        if not isinstance(hdr, dict):
            raise ValueError(f"invalid safetensors JSON header in {path}: expected object")
        data_start = 8 + hlen
        for name, info in hdr.items():
            if name == "__metadata__" or name.startswith("__fitq_"):
                continue
            if not isinstance(info, dict):
                raise ValueError(f"invalid tensor entry {name} in {path}: expected object")
            if "dtype" not in info or "shape" not in info or "data_offsets" not in info:
                raise ValueError(f"invalid tensor entry {name} in {path}: missing dtype/shape/data_offsets")
            dtype = info["dtype"]
            if not isinstance(dtype, str):
                raise ValueError(f"invalid dtype for {name} in {path}")
            shape_raw = info["shape"]
            if not isinstance(shape_raw, list):
                raise ValueError(f"invalid shape for {name} in {path}")
            shape = tuple(int(x) for x in shape_raw)
            if any(x < 0 for x in shape):
                raise ValueError(f"invalid negative shape dimension for {name} in {path}")
            offs = info["data_offsets"]
            if not isinstance(offs, list) or len(offs) != 2:
                raise ValueError(f"invalid data_offsets for {name} in {path}")
            off0, off1 = int(offs[0]), int(offs[1])
            if off0 < 0 or off1 < off0:
                raise ValueError(f"invalid data_offsets for {name} in {path}")
            if data_start + off1 > file_size:
                raise ValueError(f"data_offsets out of bounds for {name} in {path}")
            if name in tensors:
                raise ValueError(f"duplicate tensor {name} in {path} and {tensors[name].path}")
            tensors[name] = TensorMeta(
                path=path,
                data_off=data_start + off0,
                data_size=off1 - off0,
                dtype=dtype,
                shape=shape,
            )
    return tensors


def read_tensor_bytes(meta: TensorMeta, what: str) -> bytes:
    with open(meta.path, "rb") as f:
        f.seek(meta.data_off)
        raw = f.read(meta.data_size)
    if len(raw) != meta.data_size:
        raise ValueError(f"truncated tensor {what}: got {len(raw)} bytes, expected {meta.data_size}")
    return raw


def _dtype_size(dtype: str, what: str) -> int:
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"unsupported dtype {dtype!r} for {what}")
    return DTYPE_BYTES[dtype]


def _validate_shape_bytes(meta: TensorMeta, expected_bytes: int, what: str) -> None:
    if meta.data_size != expected_bytes:
        raise ValueError(f"{what}: data_size {meta.data_size} != expected {expected_bytes} bytes")
    n_elems = math.prod(meta.shape)
    esz = _dtype_size(meta.dtype, what)
    if n_elems * esz != meta.data_size:
        raise ValueError(
            f"{what}: shape {meta.shape} x {esz} bytes ({n_elems * esz}) != data_size {meta.data_size}"
        )


# ---------------------------------------------------------------------------
# FITQ 2.0 FQ6 decoder / unrotation (matches src/kernels/fitq_kernels.cu exactly)
# ---------------------------------------------------------------------------

FQ6_WORDS = 48
FQ6_UNIT = np.float32(0.03549775481224060)
FQ6_CENTRE = np.float32(120.0)
INV_SQRT_128 = np.float32(0.08838834764831844296)

# Locked c_fitq_k0 / c_fitq_k1 tables from fitq_kernels.cu.
C_FITQ_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
C_FITQ_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)


def _funnel_l_scalar(lo: int, hi: int, shift: int) -> int:
    # CUDA __funnelshift_l(lo, hi, shift) -> high 32 bits of (hi:lo) << shift
    return ((hi << shift) | (lo >> (32 - shift))) & 0xFFFFFFFF


def _swar_scalar(x: int, k: int) -> int:
    a = (x * k) & 0xFFFFFFFF
    t = (a >> 4) & 0x0F0F0F0F
    return (a + t * 0xFFFFFFF1) & 0xFFFFFFFF


def decode_fq6_tile_scalar(words) -> np.ndarray:
    """Independent scalar reference for one 16x16 FQ6 tile (engine formula)."""
    w = [int(x) & 0xFFFFFFFF for x in words]
    out = np.zeros((16, 16), dtype=np.uint8)
    for f in range(16):
        for c in range(4):
            # MSB-first circular bit stream window ending at bit e=(4*f+c+1)*8,
            # 32 bits long, oldest bit most significant.
            e = (4 * f + c + 1) * 8
            x = 0
            for i in range(32):
                bitpos = (e - 32 + i) % 512
                bit = (w[bitpos >> 5] >> (31 - (bitpos & 31))) & 1
                x = ((x << 1) | bit) & 0xFFFFFFFF
            q = (_swar_scalar(x, C_FITQ_K0[c]) + _swar_scalar(x, C_FITQ_K1[c])) & 0xFFFFFFFF
            fw = w[16 + (f << 1) + (c >> 1)]
            fv = (fw >> ((c & 1) << 2)) & 0x0F0F0F0F
            r = (q * 3 + (fv << 2)) & 0xFFFFFFFF
            for v in range(4):
                out[f, (c << 2) + v] = (r >> (8 * v)) & 0xFF
    return out


def decode_fq6_tiles(st: np.ndarray) -> np.ndarray:
    """Decode FQ6 tiles `st[kt, nt, 48]` -> raw uint8 rows [nt*16, kt*16]."""
    kt_n, nt_n, w_words = st.shape
    if w_words != FQ6_WORDS:
        raise ValueError(f"FQ6 tile must have {FQ6_WORDS} words, got {w_words}")
    dec = np.empty((nt_n, 16, kt_n, 16), dtype=np.uint8)

    def swar(x: np.ndarray, k: int) -> np.ndarray:
        a = (x * np.uint64(k)) & np.uint64(0xFFFFFFFF)
        t = (a >> np.uint64(4)) & np.uint64(0x0F0F0F0F)
        return (a + t * np.uint64(0xFFFFFFF1)) & np.uint64(0xFFFFFFFF)

    for g in range(8):
        prev = st[:, :, ((2 * g - 1) & 15)].astype(np.uint64)
        c0 = st[:, :, 2 * g].astype(np.uint64)
        c1 = st[:, :, 2 * g + 1].astype(np.uint64)
        for c in range(4):
            if c == 3:
                x0, x1 = c0, c1
            else:
                sh = (c + 1) * 8
                x0 = ((prev << np.uint64(sh)) | (c0 >> np.uint64(32 - sh))) & np.uint64(0xFFFFFFFF)
                x1 = ((c0 << np.uint64(sh)) | (c1 >> np.uint64(32 - sh))) & np.uint64(0xFFFFFFFF)
            q0 = (swar(x0, C_FITQ_K0[c]) + swar(x0, C_FITQ_K1[c])) & np.uint64(0xFFFFFFFF)
            q1 = (swar(x1, C_FITQ_K0[c]) + swar(x1, C_FITQ_K1[c])) & np.uint64(0xFFFFFFFF)
            first = 16 + (g << 2) + (c >> 1)
            sh_f = (c & 1) << 2
            fw0 = st[:, :, first].astype(np.uint64)
            fw1 = st[:, :, first + 2].astype(np.uint64)
            f0 = (fw0 >> np.uint64(sh_f)) & np.uint64(0x0F0F0F0F)
            f1 = (fw1 >> np.uint64(sh_f)) & np.uint64(0x0F0F0F0F)
            r0 = (q0 * np.uint64(3) + (f0 << np.uint64(2))) & np.uint64(0xFFFFFFFF)
            r1 = (q1 * np.uint64(3) + (f1 << np.uint64(2))) & np.uint64(0xFFFFFFFF)
            for v in range(4):
                dec[:, 2 * g, :, c * 4 + v] = ((r0 >> np.uint64(8 * v)) & np.uint64(0xFF)).astype(np.uint8).T
                dec[:, 2 * g + 1, :, c * 4 + v] = ((r1 >> np.uint64(8 * v)) & np.uint64(0xFF)).astype(np.uint8).T

    return dec.reshape(nt_n * 16, kt_n * 16)


def _fwht128_last_axis(x: np.ndarray) -> np.ndarray:
    """In-place-order WHT-128 along the last axis in float32 (engine wht128_warp order)."""
    y = x.copy(order="C")
    for h in (1, 2, 4, 8, 16, 32, 64):
        z = y.reshape(y.shape[:-1] + (128 // (2 * h), 2, h))
        a = z[..., 0, :]
        b = z[..., 1, :]
        s = (a + b).astype(np.float32, copy=False)
        d = (a - b).astype(np.float32, copy=False)
        z[..., 0, :] = s
        z[..., 1, :] = d
    y = (y * INV_SQRT_128).astype(np.float32, copy=False)
    return y


def sign_words_to_signs(words: np.ndarray, count: int, what: str) -> np.ndarray:
    """Unpack bit-packed signs into float32 +/-1 (bit=1 -> -1), engine LSB-first layout."""
    need_words = (count + 31) // 32
    if words.size < need_words:
        raise ValueError(f"{what}: need {need_words} sign words, got {words.size}")
    idx = np.arange(count, dtype=np.int64)
    bits = np.right_shift(words[idx >> 5].astype(np.uint32), (idx & 31).astype(np.uint32))
    bits = (bits & np.uint32(1)).astype(np.float32)
    return (np.float32(1.0) - np.float32(2.0) * bits).astype(np.float32)


def _extract_fq6_chunk(
    fd: int,
    streams_meta: TensorMeta,
    kt_total: int,
    nt_total: int,
    nt0: int,
    nt_count: int,
    s_row_scaled: np.ndarray,
    sign_in_f32: np.ndarray,
) -> np.ndarray:
    """Decode/reconstruct one 128-row-aligned chunk [nr, D] as float32 (BF16-valued)."""
    nr = nt_count * 16
    dim = kt_total * 16
    st = np.empty((kt_total, nt_count, FQ6_WORDS), dtype=np.uint32)
    tile_bytes = nt_count * FQ6_WORDS * 4
    for kt in range(kt_total):
        off = streams_meta.data_off + (kt * nt_total + nt0) * FQ6_WORDS * 4
        raw = os.pread(fd, tile_bytes, off)
        if len(raw) != tile_bytes:
            raise ValueError(f"output.weight.streams: short read for kt={kt} at byte {off}")
        st[kt] = np.frombuffer(raw, dtype="<u4").reshape(nt_count, FQ6_WORDS)

    # 1. Raw FQ6 decode (engine fitq_decode_optc_raw<3> tile/row/col mapping).
    dec = decode_fq6_tiles(st)
    if dec.shape != (nr, dim):
        raise ValueError(f"internal FQ6 decode shape mismatch: {dec.shape} vs {(nr, dim)}")

    # 2. Per-row scale + centre 120 in FP32, then BF16 round (fitq_dequant_rows_to_bf16_kernel).
    r0 = nt0 * 16
    sr = s_row_scaled[r0:r0 + nr, None].astype(np.float32, copy=False)
    xf = (dec.astype(np.float32) - FQ6_CENTRE) * sr
    xf = bf16_u16_to_f32(f32_to_bf16_u16(xf))
    del dec, st

    # 3. Column unrotation: WHT-128 across K within each 128-column block of every row,
    #    then sign_in, then BF16 (fitq_unrotate_cols_inplace_bf16_kernel: wht128_warp -> apply_signs4).
    xb = xf.reshape(nr, dim // 128, 128)
    xb = _fwht128_last_axis(xb)
    xf = (xb.reshape(nr, dim) * sign_in_f32[None, :]).astype(np.float32, copy=False)
    xf = bf16_u16_to_f32(f32_to_bf16_u16(xf))

    return xf


# ---------------------------------------------------------------------------
# Weight sources
# ---------------------------------------------------------------------------

class RawBF16WeightSource:
    kind = "raw_bf16"

    def __init__(self, tensors: dict[str, TensorMeta]):
        meta = tensors["output.weight"]
        if len(meta.shape) != 2:
            raise ValueError(f"output.weight: expected 2D [V, D], got shape {meta.shape}")
        self.vocab, self.dim = int(meta.shape[0]), int(meta.shape[1])
        if self.vocab <= 0 or self.dim <= 0:
            raise ValueError(f"output.weight: invalid shape {meta.shape}")
        if meta.dtype != "BF16":
            raise ValueError(
                f"output.weight: expected raw BF16 dtype BF16 (got {meta.dtype!r}); "
                "F16 is not decoded as BF16 — convert to BF16 or use FITQ2 streams"
            )
        _validate_shape_bytes(meta, self.vocab * self.dim * 2, "output.weight")
        self.meta = meta
        self.path = meta.path

    def describe(self) -> str:
        return f"raw BF16 output.weight [{self.vocab}, {self.dim}] in {os.path.basename(self.path)}"

    def iter_chunks(self, max_rows: int) -> Iterator[tuple[int, np.ndarray]]:
        if max_rows <= 0:
            raise ValueError("--chunk-rows must be positive")
        with open(self.path, "rb") as f:
            for r0 in range(0, self.vocab, max_rows):
                nr = min(max_rows, self.vocab - r0)
                f.seek(self.meta.data_off + r0 * self.dim * 2)
                raw = f.read(nr * self.dim * 2)
                if len(raw) != nr * self.dim * 2:
                    raise ValueError(f"output.weight: short read at row {r0}")
                yield r0, bf16_bytes_to_f32(raw, (nr, self.dim))


class FQ6WeightSource:
    kind = "fq6"
    SUBCHUNK_MAX_ROWS = 4096

    def __init__(self, tensors: dict[str, TensorMeta]):
        required = [
            "output.weight.streams",
            "output.weight.s_row",
            "HEAD.in.lm_head.signs",
        ]
        missing = [name for name in required if name not in tensors]
        if missing:
            raise ValueError(
                "FITQ2 FQ6 output.weight is missing required tensor(s): " + ", ".join(missing)
            )
        st = tensors["output.weight.streams"]
        if st.dtype not in ("U32", "I32"):
            raise ValueError(f"output.weight.streams: expected 4-byte integer dtype U32/I32, got {st.dtype!r}")
        if len(st.shape) != 3 or st.shape[2] != FQ6_WORDS:
            raise ValueError(
                f"output.weight.streams: expected shape [K/16, N/16, {FQ6_WORDS}], got {st.shape}"
            )
        kt_total, nt_total, _ = st.shape
        if kt_total <= 0 or nt_total <= 0:
            raise ValueError(f"output.weight.streams: invalid shape {st.shape}")
        self.dim = int(kt_total) * 16
        self.vocab = int(nt_total) * 16
        if self.dim % 128 != 0 or self.vocab % 128 != 0:
            raise ValueError(
                f"FQ6 output.weight dims must be multiples of 128 (got V={self.vocab}, D={self.dim})"
            )
        _validate_shape_bytes(
            st, int(kt_total) * int(nt_total) * FQ6_WORDS * 4, "output.weight.streams"
        )
        self.kt_total = int(kt_total)
        self.nt_total = int(nt_total)

        sr = tensors["output.weight.s_row"]
        if sr.dtype != "F32":
            raise ValueError(f"output.weight.s_row: expected dtype F32, got {sr.dtype!r}")
        _validate_shape_bytes(sr, self.vocab * 4, "output.weight.s_row")
        sr_raw = np.frombuffer(read_tensor_bytes(sr, "output.weight.s_row"), dtype="<f4").astype(np.float32)
        if sr_raw.size != self.vocab:
            raise ValueError(f"output.weight.s_row: expected {self.vocab} floats, got {sr_raw.size}")
        self.s_row_scaled = (sr_raw * FQ6_UNIT).astype(np.float32)
        if not np.all(np.isfinite(self.s_row_scaled)):
            raise ValueError("output.weight.s_row: non-finite scale values")

        si = tensors["HEAD.in.lm_head.signs"]
        if si.dtype not in ("U32", "I32"):
            raise ValueError(f"HEAD.in.lm_head.signs: expected 4-byte integer dtype U32/I32, got {si.dtype!r}")
        _validate_shape_bytes(si, (self.dim // 32) * 4, "HEAD.in.lm_head.signs")
        si_words = np.frombuffer(read_tensor_bytes(si, "HEAD.in.lm_head.signs"), dtype="<u4")
        if si_words.size * 32 != self.dim:
            raise ValueError(
                f"HEAD.in.lm_head.signs: expected {self.dim // 32} words for D={self.dim}, got {si_words.size}"
            )
        self.sign_in_f32 = sign_words_to_signs(si_words, self.dim, "HEAD.in.lm_head.signs")

        # Engine FITQ2 PCA rerank computes raw-row dots against h_rot without any
        # output rot_out step, and NCPCA001 has no rot_out marker. Reject checkpoints
        # carrying out_signs instead of silently emitting a sidecar for rotated rows.
        if "output.weight.out_signs" in tensors:
            raise ValueError(
                "output.weight.out_signs is not supported by the FITQ2 PCA sidecar builder: "
                "engine fitq_pca_rerank_fq6/u8 kernels score raw FQ6 rows with no output "
                "rot_out rotation, and sidecar NCPCA001 has no rot_out marker. Remove/omit "
                "out_signs only if the checkpoint truly has none; checkpoints with out_signs "
                "need engine output-rotation + sidecar marker support before building."
            )

        self.streams_meta = st
        self.path = st.path

    def describe(self) -> str:
        return (
            f"FITQ2 FQ6 output.weight [{self.vocab}, {self.dim}] in {os.path.basename(self.path)} "
            f"(streams+s_row+HEAD.in.lm_head.signs; no out_signs, rot_out=1)"
        )

    def iter_chunks(self, max_rows: int) -> Iterator[tuple[int, np.ndarray]]:
        if max_rows <= 0:
            raise ValueError("--chunk-rows must be positive")
        if max_rows < 128:
            raise ValueError("FQ6 --chunk-rows must be >= 128 (tile alignment)")
        sub_rows = min(max_rows, self.SUBCHUNK_MAX_ROWS)
        sub_rows = (sub_rows // 128) * 128
        fd = os.open(self.path, os.O_RDONLY)
        try:
            for r0 in range(0, self.vocab, sub_rows):
                nr = min(sub_rows, self.vocab - r0)
                if nr % 128 != 0:
                    raise ValueError(f"FQ6 chunk row count {nr} is not a multiple of 128")
                nt0 = r0 // 16
                nt_count = nr // 16
                chunk = _extract_fq6_chunk(
                    fd, self.streams_meta, self.kt_total, self.nt_total, nt0, nt_count,
                    self.s_row_scaled, self.sign_in_f32,
                )
                yield r0, chunk
        finally:
            os.close(fd)


def find_output_weight(model_dir: str) -> tuple[str, int, int, int, int]:
    """Legacy raw-BF16 locator retained for callers expecting `output.weight` [V,D]."""
    tensors = scan_safetensors(model_dir)
    if "output.weight.streams" in tensors:
        raise ValueError("output.weight is FITQ2 packed; use load_weight_source()")
    if "output.weight" not in tensors:
        raise FileNotFoundError(f"output.weight not found in {model_dir}/*.safetensors")
    meta = tensors["output.weight"]
    if len(meta.shape) != 2:
        raise ValueError(f"output.weight: expected 2D [V, D], got shape {meta.shape}")
    v, d = int(meta.shape[0]), int(meta.shape[1])
    return meta.path, meta.data_off, meta.data_size, v, d


def load_weight_source(model_dir: str):
    tensors = scan_safetensors(model_dir)
    if "output.weight.streams" in tensors:
        return FQ6WeightSource(tensors)
    if "output.weight" not in tensors:
        raise FileNotFoundError(
            f"output.weight (or output.weight.streams for FITQ2) not found in {model_dir}/*.safetensors"
        )
    return RawBF16WeightSource(tensors)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--oversample", type=int, default=16)
    ap.add_argument("--chunk-rows", type=int, default=32768)
    ap.add_argument("--exact-gram", action="store_true",
                    help="Compute exact FP64 vocabulary-centered Gram eigendecomposition W_c^T W_c (strictly optimal subspace!)")
    ap.add_argument("--cov-traces", default="",
                    help="Optional NCHMTP01 (or raw BF16 [N,D]) hidden-state trace for covariance-weighted oblique-U PCA-256")
    ap.add_argument("--cov-lambda", type=float, default=1.0,
                    help="Isotropic shrinkage weight lambda for Sigma_reg = Sigma_hat + lambda * I (default 1.0)")
    ap.add_argument("--cov-iters", type=int, default=8,
                    help="Subspace iteration count for covariance-weighted generalized eigenproblem")
    ap.add_argument("--cov-oversample", type=int, default=44,
                    help="Oversampling width for covariance-weighted subspace iteration")
    args = ap.parse_args()

    source = load_weight_source(args.model_dir)
    vocab, dim = source.vocab, source.dim
    print(f"[pca] Found {source.describe()}")

    r = args.rank
    if r <= 0 or r > dim:
        raise ValueError(f"--rank must be in [1, {dim}], got {r}")
    if args.chunk_rows <= 0:
        raise ValueError("--chunk-rows must be positive")
    M_proj = None
    if args.cov_traces:
        trace_paths = [p.strip() for p in args.cov_traces.split(",") if p.strip()]
        print(f"[pca-cov] Loading h_mtp traces from {trace_paths} (lambda={args.cov_lambda})...")
        Sg = np.zeros((dim, dim), dtype=np.float64)
        total_rows = 0
        for tp in trace_paths:
            with open(tp, "rb") as tf:
                magic = tf.read(8)
                if len(magic) != 8:
                    raise ValueError(f"truncated trace header in {tp}")
                if magic == b"NCHMTP01":
                    thdr = tf.read(8)
                    if len(thdr) != 8:
                        raise ValueError(f"truncated NCHMTP01 trace header in {tp}")
                    n_rows, t_dim = struct.unpack("<ii", thdr)
                    if n_rows <= 0:
                        raise ValueError(f"trace has no rows in {tp}")
                    if t_dim != dim:
                        raise ValueError(f"trace dim {t_dim} != output.weight dim {dim} in {tp}")
                    raw_off = 16
                else:
                    tf.seek(0, os.SEEK_END)
                    nbytes = tf.tell()
                    if nbytes % (dim * 2) != 0:
                        raise ValueError(
                            f"raw BF16 trace size {nbytes} is not a multiple of dim*2 ({dim * 2}) in {tp}"
                        )
                    n_rows = nbytes // (dim * 2)
                    if n_rows <= 0:
                        raise ValueError(f"trace has no rows in {tp}")
                    raw_off = 0
                Sg_cur = np.zeros((dim, dim), dtype=np.float64)
                tf.seek(raw_off)
                step = 4096
                for r0 in range(0, n_rows, step):
                    nr = min(step, n_rows - r0)
                    raw_trace = tf.read(nr * dim * 2)
                    if len(raw_trace) != nr * dim * 2:
                        raise ValueError(f"truncated trace data at row {r0} in {tp}")
                    h_chunk = bf16_bytes_to_f32(raw_trace, (nr, dim))
                    Sg_cur += (h_chunk.T @ h_chunk).astype(np.float64)
            # Equal-weight per trace file (e.g., d=0, d=1, d=2 multi-depth covariance)
            Sg += Sg_cur / float(n_rows)
            total_rows += n_rows
        Sg = 0.5 * (Sg + Sg.T)
        tr_sg = float(np.trace(Sg))
        if tr_sg <= 0.0:
            raise ValueError("covariance traces have zero energy")
        Sg /= (tr_sg / float(dim))
        print(f"[pca-cov] Accumulated Sigma_hat from {total_rows} rows across {len(trace_paths)} trace file(s) (normalized tr/D = 1.0)")

        print(f"[pca-cov] Computing exact FP64 centered Gram matrix [{dim}, {dim}] (chunk={args.chunk_rows})...")
        col_sum = np.zeros((dim,), dtype=np.float64)
        gram = np.zeros((dim, dim), dtype=np.float64)
        for _, w_chunk in source.iter_chunks(args.chunk_rows):
            col_sum += w_chunk.sum(axis=0, dtype=np.float64)
            gram += (w_chunk.T @ w_chunk).astype(np.float64)
        mu = col_sum / float(vocab)
        gram_c = gram - float(vocab) * np.outer(mu, mu)
        gram_c = 0.5 * (gram_c + gram_c.T)
        tr_gc = float(np.trace(gram_c))
        if tr_gc <= 0.0:
            raise ValueError("centered weight Gram matrix has zero energy")
        gram_c /= tr_gc

        lam = float(args.cov_lambda)

        def apply_s(mat: np.ndarray) -> np.ndarray:
            return Sg @ mat + lam * mat

        k = min(r + args.cov_oversample, dim)
        rng = np.random.default_rng(12345)
        X, _ = np.linalg.qr(rng.standard_normal((dim, k)))
        print(f"[pca-cov] Subspace iteration (k={k}, iters={args.cov_iters})...")
        for it in range(args.cov_iters):
            X, _ = np.linalg.qr(gram_c @ apply_s(X))
        Y = apply_s(X)
        A = Y.T @ gram_c @ Y
        A = 0.5 * (A + A.T)
        B = X.T @ Y
        B = 0.5 * (B + B.T)
        L = np.linalg.cholesky(B)
        Li = np.linalg.inv(L)
        He = Li @ A @ Li.T
        He = 0.5 * (He + He.T)
        eigvals, Q = np.linalg.eigh(He)
        top_idx = np.argsort(eigvals)[::-1][:r]
        tot_e = float(np.trace(gram_c @ (Sg + lam * np.eye(dim))))
        cap_e = float(eigvals[top_idx].sum())
        print(f"[pca-cov] Captured covariance-weighted logit energy: {cap_e / tot_e * 100:.2f}% "
              f"(eig[0]={eigvals[top_idx[0]]:.6f}, eig[{r-1}]={eigvals[top_idx[-1]]:.6f})")
        C = X @ Li.T @ Q[:, top_idx]
        Vo, _ = np.linalg.qr(C)
        Z = apply_s(Vo)
        M_proj = (Z @ np.linalg.inv(Vo.T @ Z)).astype(np.float32)  # [dim, r]
        V_r = Vo.T.astype(np.float32)  # [r, dim]
        V_r_bf16 = f32_to_bf16_u16(V_r)
        mu_f32 = mu.astype(np.float32)
    elif args.exact_gram:
        print(f"[pca] Computing exact FP64 vocabulary-centered Gram matrix [{dim}, {dim}] (chunk={args.chunk_rows})...")
        col_sum = np.zeros((dim,), dtype=np.float64)
        gram = np.zeros((dim, dim), dtype=np.float64)
        for _, w_chunk in source.iter_chunks(args.chunk_rows):
            col_sum += w_chunk.sum(axis=0, dtype=np.float64)
            # Accumulate W^T W in FP64 (using float32 GEMM into float64 accumulator -> fast & accurate)
            gram += (w_chunk.T @ w_chunk).astype(np.float64)
        mu = col_sum / float(vocab)
        # Centered Gram: (W - 1*mu^T)^T (W - 1*mu^T) = W^T W - V * mu mu^T
        # Notice: subtracting row mean mu cancels identically under softmax (w_i - mu)^T h = w_i^T h - mu^T h!
        gram_c = gram - float(vocab) * np.outer(mu, mu)
        tot_raw = float(np.trace(gram))
        tot_c = float(np.trace(gram_c))
        if tot_c <= 0.0:
            raise ValueError("centered weight Gram matrix has zero energy")
        eigvals, eigvecs = np.linalg.eigh(gram_c)
        top_idx = np.argsort(eigvals)[::-1][:r]
        top_energy = float(eigvals[top_idx].sum())
        print(f"[pca] Exact centered Gram energy: mean_share={(tot_raw - tot_c)/tot_raw*100:.2f}%, "
              f"top-{r} centered_energy={top_energy/tot_c*100:.2f}% (eig[0]={eigvals[top_idx[0]]:.1f}, eig[{r-1}]={eigvals[top_idx[-1]]:.1f})")
        V_r = eigvecs[:, top_idx].T.astype(np.float32)  # [r, dim]
        V_r_bf16 = f32_to_bf16_u16(V_r)
        # Project centered rows (W - 1*mu^T) @ V_r^T so shortlist scores rank exact softmax differences!
        mu_f32 = mu.astype(np.float32)
    else:
        k = r + args.oversample
        rng = np.random.default_rng(12345)
        omega = rng.standard_normal((dim, k), dtype=np.float32)

        def matmul_wtw(mat_dk: np.ndarray) -> np.ndarray:
            accum = np.zeros_like(mat_dk, dtype=np.float64)
            for _, w_chunk in source.iter_chunks(args.chunk_rows):
                y = w_chunk @ mat_dk  # [nr, k]
                accum += w_chunk.T @ y  # [dim, k]
            q, _ = np.linalg.qr(accum.astype(np.float32))
            return q

        print(f"[pca] Running streaming randomized SVD (rank={r}, chunk={args.chunk_rows})...")
        Q = matmul_wtw(omega)
        Q = matmul_wtw(Q)

        gram = np.zeros((k, k), dtype=np.float64)
        for _, w_chunk in source.iter_chunks(args.chunk_rows):
            wq = w_chunk @ Q
            gram += wq.T @ wq

        eigvals, eigvecs = np.linalg.eigh(gram)
        top_idx = np.argsort(eigvals)[::-1][:r]
        V_r = (Q @ eigvecs[:, top_idx]).T.astype(np.float32)
        V_r_bf16 = f32_to_bf16_u16(V_r)
        mu_f32 = None

    # Project output.weight onto V_r^T -> U_r ([vocab, r]) and quantize per-row to FP8 E4M3!
    U_fp8 = np.empty((vocab, r), dtype=np.uint8)
    U_scale = np.empty((vocab,), dtype=np.float32)
    Vt = M_proj.copy() if M_proj is not None else V_r.T.copy()
    mu_proj = (mu_f32 @ Vt) if mu_f32 is not None else None

    for r0, w_chunk in source.iter_chunks(args.chunk_rows):
        nr = w_chunk.shape[0]
        u_chunk = w_chunk @ Vt  # [nr, r]
        if mu_proj is not None:
            u_chunk -= mu_proj[None, :]
        q_chunk, s_chunk = f32_to_fp8_e4m3_rows(u_chunk)
        U_fp8[r0 : r0 + nr] = q_chunk
        U_scale[r0 : r0 + nr] = s_chunk

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(b"NCPCA001")
        f.write(struct.pack("<iii", vocab, dim, r))
        f.write(V_r_bf16.tobytes())
        f.write(U_fp8.tobytes())
        f.write(U_scale.tobytes())

    size_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"[pca] Wrote {args.out} ({size_mb:.2f} MiB) — ready for --pca-sidecar!")


if __name__ == "__main__":
    main()
