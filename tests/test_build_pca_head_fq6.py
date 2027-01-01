"""Deterministic synthetic tests for FITQ2 FQ6 PCA-builder support (no GPU/model files)."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
import build_pca_head as bph  # noqa: E402


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    hdr = {}
    off = 0
    blobs = []
    for name, (dtype, shape, raw) in tensors.items():
        hdr[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blobs.append(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


# Independent FQ6/rerank reference (does not call builder decode/WHT helpers).
_IND_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
_IND_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
_IND_UNIT = 0.03549775481224060


def _eng_wht128_scalar(v: np.ndarray) -> np.ndarray:
    """Exact engine wht128_warp operation order, one 128-vector."""
    x = [np.float32(t) for t in v]
    for base in range(0, 128, 4):
        v0, v1, v2, v3 = x[base:base + 4]
        a0 = np.float32(v0 + v1)
        a1 = np.float32(v0 - v1)
        a2 = np.float32(v2 + v3)
        a3 = np.float32(v2 - v3)
        x[base] = np.float32(a0 + a2)
        x[base + 2] = np.float32(a0 - a2)
        x[base + 1] = np.float32(a1 + a3)
        x[base + 3] = np.float32(a1 - a3)
    for mask in (1, 2, 4, 8, 16):
        old = list(x)
        for lane in range(32):
            hi = (lane & mask) != 0
            pl = (lane ^ mask) * 4
            b = lane * 4
            for q in range(4):
                p = old[pl + q]
                s = old[b + q]
                x[b + q] = np.float32(p - s) if hi else np.float32(s + p)
    inv = np.float32(0.08838834764831844296)
    return np.array([np.float32(t * inv) for t in x], dtype=np.float32)


def _ind_swar(x: int, k: int) -> int:
    a = (x * k) & 0xFFFFFFFF
    t = (a >> 4) & 0x0F0F0F0F
    return (a + t * 0xFFFFFFF1) & 0xFFFFFFFF


def _ind_decode_tile(words) -> np.ndarray:
    """Independent bit-window FQ6 tile decode using engine constants."""
    w = [int(x) & 0xFFFFFFFF for x in words]
    out = np.zeros((16, 16), dtype=np.uint8)
    for f in range(16):
        for c in range(4):
            e = (4 * f + c + 1) * 8
            x = 0
            for i in range(32):
                bp = (e - 32 + i) % 512
                bit = (w[bp >> 5] >> (31 - (bp & 31))) & 1
                x = ((x << 1) | bit) & 0xFFFFFFFF
            q = (_ind_swar(x, _IND_K0[c]) + _ind_swar(x, _IND_K1[c])) & 0xFFFFFFFF
            fw = w[16 + (f << 1) + (c >> 1)]
            fv = (fw >> ((c & 1) << 2)) & 0x0F0F0F0F
            r = (q * 3 + (fv << 2)) & 0xFFFFFFFF
            for v in range(4):
                out[f, (c << 2) + v] = (r >> (8 * v)) & 0xFF
    return out


def _ind_decode_matrix(streams: np.ndarray) -> np.ndarray:
    kt, nt, _ = streams.shape
    raw = np.zeros((nt * 16, kt * 16), dtype=np.float64)
    for k in range(kt):
        for n in range(nt):
            raw[n * 16:(n + 1) * 16, k * 16:(k + 1) * 16] = _ind_decode_tile(streams[k, n])
    return raw


def _ind_hadamard128() -> np.ndarray:
    h = np.array([[1.0]])
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(128.0)


_IND_H128 = _ind_hadamard128()


def _ind_engine_rerank_logits(streams, s_row_raw, sign_in_words, h) -> np.ndarray:
    """Engine fitq_pca_rerank_fq6/u8 formula with NO output rot_out rotation:
    (raw_r . h_rot - 120 * sum(h_rot)) * s_row_scaled, h_rot = H128 * sign_in * h.
    """
    raw = _ind_decode_matrix(streams)
    dim = raw.shape[1]
    signs = np.array(
        [1.0 if ((int(sign_in_words[j >> 5]) >> (j & 31)) & 1) == 0 else -1.0
         for j in range(dim)],
        dtype=np.float64,
    )
    h64 = np.asarray(h, dtype=np.float64)
    h_rot = _IND_H128 @ (h64 * signs)
    h_sum = float(np.sum(h_rot))
    s_scaled = np.asarray(s_row_raw, dtype=np.float64) * _IND_UNIT
    return (raw @ h_rot - 120.0 * h_sum) * s_scaled


# Fixed tiny golden rerank values for the deterministic fixture below (direct
# double-precision independent formula above; no builder code used).
_GOLDEN_ROWS = (0, 7, 15, 31, 64, 127)
_GOLDEN_RERANK = np.array([
    -6.603053720984912,
    28.138532810020273,
    -12.887642270822367,
    -7.207227765560165,
    -13.31631504961653,
    -38.518816330603755,
], dtype=np.float64)


def _fixed_h(dim: int = 128) -> np.ndarray:
    return (((np.arange(dim, dtype=np.float32) % 9) - 4.0) * np.float32(0.5)).astype(np.float32)


def _make_golden_fq6_tensors():
    kt = nt = 8
    v = nt * 16
    d = kt * 16
    idx = np.arange(kt * nt * 48, dtype=np.uint64)
    streams = (((idx * 2654435761 + 0x9E3779B9) ^ (idx >> 7)) & 0xFFFFFFFF).astype(np.uint32)
    streams = streams.reshape(kt, nt, 48)
    s_row = (0.5 + ((np.arange(v, dtype=np.uint64) * 37) % 101) / 100.0).astype(np.float32)
    si_raw = np.arange(d // 32, dtype=np.uint64)
    si_words = ((si_raw * 2654435761 + 0x12345678) & 0xFFFFFFFF).astype(np.uint32)
    tensors = {
        "output.weight.streams": ("U32", (kt, nt, 48), streams.tobytes()),
        "output.weight.s_row": ("F32", (v,), s_row.tobytes()),
        "HEAD.in.lm_head.signs": ("I32", (d // 32,), si_words.tobytes()),
    }
    return tensors, streams, s_row, si_words


def _make_fq6_tensors(seed: int = 7, V: int = 128, D: int = 128, out_signs: bool = False):
    rng = np.random.default_rng(seed)
    kt, nt = D // 16, V // 16
    streams = rng.integers(0, 2**32, size=(kt, nt, 48), dtype=np.uint32)
    s_row = (rng.random(V, dtype=np.float32) + 0.25).astype(np.float32)
    sign_in_words = rng.integers(0, 2**32, size=(D // 32,), dtype=np.uint32)
    tensors = {
        "output.weight.streams": ("U32", (kt, nt, 48), streams.tobytes()),
        "output.weight.s_row": ("F32", (V,), s_row.tobytes()),
        "HEAD.in.lm_head.signs": ("I32", (D // 32,), sign_in_words.tobytes()),
    }
    out_words = None
    if out_signs:
        out_words = rng.integers(0, 2**32, size=(V // 32,), dtype=np.uint32)
        tensors["output.weight.out_signs"] = ("U32", (V // 32,), out_words.tobytes())
    return tensors, streams, s_row, sign_in_words, out_words


class Fq6DecodeTest(unittest.TestCase):
    def test_vector_tile_decode_matches_bit_window_scalar(self):
        rng = np.random.default_rng(0)
        for _ in range(4):
            words = rng.integers(0, 2**32, size=48, dtype=np.uint32)
            ref = bph.decode_fq6_tile_scalar(words)
            got = bph.decode_fq6_tiles(words.reshape(1, 1, 48))
            np.testing.assert_array_equal(got, ref)

    def test_multi_tile_layout(self):
        rng = np.random.default_rng(3)
        kt, nt = 2, 3
        st = rng.integers(0, 2**32, size=(kt, nt, 48), dtype=np.uint32)
        got = bph.decode_fq6_tiles(st)
        for n in range(nt):
            for k in range(kt):
                ref = bph.decode_fq6_tile_scalar(st[k, n])
                np.testing.assert_array_equal(got[n * 16:(n + 1) * 16, k * 16:(k + 1) * 16], ref)

    def test_wht_matches_engine_order(self):
        rng = np.random.default_rng(2)
        x = rng.standard_normal((3, 128)).astype(np.float32)
        got = bph._fwht128_last_axis(x)
        for i in range(3):
            ref = _eng_wht128_scalar(x[i])
            np.testing.assert_array_equal(got[i].view(np.uint32), ref.view(np.uint32))

    def test_no_out_signs_matches_engine_rerank_formula_golden(self):
        tensors, streams, s_row, si = _make_golden_fq6_tensors()
        h = _fixed_h(128)
        ref = _ind_engine_rerank_logits(streams, s_row, si, h)
        # Validate the independent formula itself against fixed golden values.
        np.testing.assert_allclose(ref[list(_GOLDEN_ROWS)], _GOLDEN_RERANK, rtol=1e-9, atol=1e-9)
        with tempfile.TemporaryDirectory() as td:
            _write_safetensors(Path(td) / "model.safetensors", tensors)
            src = bph.load_weight_source(td)
            self.assertIsInstance(src, bph.FQ6WeightSource)
            self.assertEqual((src.vocab, src.dim), (128, 128))
            self.assertIn("no out_signs", src.describe())
            chunks = list(src.iter_chunks(1024))
            self.assertEqual(len(chunks), 1)
            r0, got = chunks[0]
            self.assertEqual(r0, 0)
        # Builder reconstructs logical rows; W_logical @ h must match the engine
        # PCA rerank raw-row formula (no output rotation) within BF16 rounding.
        got_dot = got.astype(np.float64) @ h.astype(np.float64)
        rel_l2 = np.linalg.norm(got_dot - ref) / np.linalg.norm(ref)
        self.assertLess(rel_l2, 5e-3)
        np.testing.assert_allclose(
            got_dot[list(_GOLDEN_ROWS)], _GOLDEN_RERANK, rtol=1e-2, atol=0.15
        )

    def test_fq6_source_chunks_match_engine_rerank_formula(self):
        tensors, streams, s_row, si, _ = _make_fq6_tensors(seed=11, V=256, D=128, out_signs=False)
        h = _fixed_h(128)
        with tempfile.TemporaryDirectory() as td:
            _write_safetensors(Path(td) / "model.safetensors", tensors)
            src = bph.load_weight_source(td)
            chunks = list(src.iter_chunks(128))
            self.assertEqual([r0 for r0, _ in chunks], [0, 128])
            got = np.concatenate([c for _, c in chunks], axis=0)
        ref = _ind_engine_rerank_logits(streams, s_row, si, h)
        got_dot = got.astype(np.float64) @ h.astype(np.float64)
        rel_l2 = np.linalg.norm(got_dot - ref) / np.linalg.norm(ref)
        self.assertLess(rel_l2, 6e-3)

    def test_fq6_out_signs_rejected(self):
        tensors, *_ = _make_fq6_tensors(out_signs=True)
        with tempfile.TemporaryDirectory() as td:
            _write_safetensors(Path(td) / "model.safetensors", tensors)
            with self.assertRaises(ValueError) as cm:
                bph.load_weight_source(td)
            msg = str(cm.exception)
            self.assertIn("output.weight.out_signs", msg)
            self.assertIn("rot_out", msg)


class Fq6ValidationTest(unittest.TestCase):
    def _expect_error(self, tensors, needle):
        with tempfile.TemporaryDirectory() as td:
            if tensors is not None:
                _write_safetensors(Path(td) / "model.safetensors", tensors)
            with self.assertRaises((ValueError, FileNotFoundError)) as cm:
                bph.load_weight_source(td)
            self.assertIn(needle, str(cm.exception))

    def test_missing_required_pieces(self):
        base, *_ = _make_fq6_tensors(out_signs=False)
        t = dict(base); t.pop("output.weight.s_row")
        self._expect_error(t, "output.weight.s_row")
        t = dict(base); t.pop("HEAD.in.lm_head.signs")
        self._expect_error(t, "HEAD.in.lm_head.signs")
        self._expect_error(None, "no .safetensors files")

    def test_malformed_tensors(self):
        base, *_ = _make_fq6_tensors(out_signs=False)
        t = dict(base)
        dtype, shape, raw = t["output.weight.streams"]
        t["output.weight.streams"] = (dtype, shape, raw[:-4])
        self._expect_error(t, "output.weight.streams")

        t = dict(base)
        dtype, shape, raw = t["output.weight.streams"]
        t["output.weight.streams"] = ("F32", shape, raw)
        self._expect_error(t, "output.weight.streams")

        t = dict(base)
        t["output.weight.s_row"] = ("F32", (64,), base["output.weight.s_row"][2][: 64 * 4])
        self._expect_error(t, "output.weight.s_row")

        t = dict(base)
        t["HEAD.in.lm_head.signs"] = ("I32", (2,), base["HEAD.in.lm_head.signs"][2][:8])
        self._expect_error(t, "HEAD.in.lm_head.signs")

        t = dict(base)
        t["output.weight.out_signs"] = ("U32", (2,), b"\x00" * 8)
        self._expect_error(t, "output.weight.out_signs")

    def test_malformed_header_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.safetensors"
            hb = json.dumps({
                "output.weight.streams": {
                    "dtype": "U32",
                    "shape": [8, 8, 48],
                    "data_offsets": [0, 8 * 8 * 48 * 4 + 4],
                }
            }).encode("utf-8")
            with open(path, "wb") as f:
                f.write(struct.pack("<Q", len(hb)))
                f.write(hb)
                f.write(b"\x00" * 64)
            with self.assertRaises(ValueError) as cm:
                bph.scan_safetensors(td)
            self.assertIn("out of bounds", str(cm.exception))


class PcaSidecarTest(unittest.TestCase):
    def _run(self, td: str, extra: list[str], out_name: str = "out.bin"):
        out = Path(td) / out_name
        cmd = [sys.executable, str(SCRIPTS / "build_pca_head.py"),
               "--model-dir", td, "--out", str(out), "--rank", "4",
               "--oversample", "2", "--chunk-rows", "128", *extra]
        res = subprocess.run(cmd, capture_output=True, text=True)
        return res, out

    def _check_sidecar(self, out: Path, V: int, D: int, r: int):
        raw = out.read_bytes()
        self.assertTrue(raw.startswith(b"NCPCA001"))
        pv, pd, pr = struct.unpack("<iii", raw[8:20])
        self.assertEqual((pv, pd, pr), (V, D, r))
        exp_size = 8 + 12 + r * D * 2 + V * r + V * 4
        self.assertEqual(len(raw), exp_size)
        return raw

    def test_fq6_exact_gram_sidecar_format(self):
        tensors, *_ = _make_fq6_tensors(out_signs=False)
        with tempfile.TemporaryDirectory() as td:
            _write_safetensors(Path(td) / "model.safetensors", tensors)
            res, out = self._run(td, ["--exact-gram"])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("FITQ2 FQ6", res.stdout)
            self._check_sidecar(out, 128, 128, 4)

    def test_raw_f16_rejected(self):
        V, D = 128, 128
        tensors = {"output.weight": ("F16", (V, D), b"\x00" * (V * D * 2))}
        with tempfile.TemporaryDirectory() as td:
            _write_safetensors(Path(td) / "model.safetensors", tensors)
            with self.assertRaises(ValueError) as cm:
                bph.load_weight_source(td)
            msg = str(cm.exception)
            self.assertIn("F16", msg)
            self.assertIn("BF16", msg)

    def test_raw_bf16_mode_preserved(self):
        rng = np.random.default_rng(4)
        V, D = 128, 128
        w = rng.standard_normal((V, D)).astype(np.float32)
        raw = bph.f32_to_bf16_u16(w).tobytes()
        tensors = {"output.weight": ("BF16", (V, D), raw)}
        with tempfile.TemporaryDirectory() as td:
            _write_safetensors(Path(td) / "model.safetensors", tensors)
            src = bph.load_weight_source(td)
            self.assertIsInstance(src, bph.RawBF16WeightSource)
            res, out = self._run(td, ["--exact-gram"])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("raw BF16", res.stdout)
            self._check_sidecar(out, V, D, 4)

    def test_fq6_covariance_mode_uses_source_and_checks_dim(self):
        tensors, *_ = _make_fq6_tensors(out_signs=False)
        rng = np.random.default_rng(5)
        V, D = 128, 128
        # deterministic raw BF16 trace [8, D]
        tr = rng.standard_normal((8, D)).astype(np.float32)
        tr_raw = bph.f32_to_bf16_u16(tr).tobytes()
        with tempfile.TemporaryDirectory() as td:
            _write_safetensors(Path(td) / "model.safetensors", tensors)
            trace = Path(td) / "trace.bf16"
            trace.write_bytes(tr_raw)
            res, out = self._run(td, ["--cov-traces", str(trace), "--cov-iters", "2",
                                      "--cov-oversample", "8"])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("FITQ2 FQ6", res.stdout)
            self._check_sidecar(out, V, D, 4)

            bad = Path(td) / "bad_trace.bin"
            bad.write_bytes(b"\x00" * (D - 2))
            res2 = subprocess.run(
                [sys.executable, str(SCRIPTS / "build_pca_head.py"),
                 "--model-dir", td, "--out", str(Path(td) / "bad.bin"), "--rank", "4",
                 "--cov-traces", str(bad)],
                capture_output=True, text=True,
            )
            self.assertNotEqual(res2.returncode, 0)
            self.assertIn("trace", (res2.stderr + res2.stdout).lower())

            hdr_bad = Path(td) / "bad_hdr.bin"
            hdr_bad.write_bytes(b"NCHMTP01" + struct.pack("<ii", 4, D - 2) + b"\x00" * 16)
            res3 = subprocess.run(
                [sys.executable, str(SCRIPTS / "build_pca_head.py"),
                 "--model-dir", td, "--out", str(Path(td) / "bad2.bin"), "--rank", "4",
                 "--cov-traces", str(hdr_bad)],
                capture_output=True, text=True,
            )
            self.assertNotEqual(res3.returncode, 0)
            self.assertIn("trace dim", (res3.stderr + res3.stdout).lower())


if __name__ == "__main__":
    unittest.main()
