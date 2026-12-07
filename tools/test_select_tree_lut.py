#!/usr/bin/env python3
"""Bit-exact (0.0 diff) parity tests for tools/select_tree_lut.py (freetpu#43)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import select_tree_lut as st  # noqa: E402


class TestSelectTree(unittest.TestCase):
    def test_exhaustive_all_codebooks(self):
        for name, table in st.CODEBOOKS.items():
            idx = np.arange(16, dtype=np.uint32)
            self.assertTrue(np.array_equal(st.select_tree4(idx, table), table), name)

    def test_large_non_pow2_shape_zero_diff(self):
        rng = np.random.default_rng(1)
        for name in ("iq4_xs", "nf4", "fp4_e2m1"):
            table = st.CODEBOOKS[name]
            idx = rng.integers(0, 16, size=(2304, 2304), dtype=np.uint32)
            diff = float(np.max(np.abs(st.select_tree4(idx, table) - table[idx])))
            self.assertEqual(diff, 0.0, name)

    def test_2_3_bit_composition(self):
        t2 = np.array([-1.5, -0.5, 0.25, 2.0], dtype=np.float32)
        t3 = np.linspace(-3, 3, 8).astype(np.float32)
        self.assertTrue(np.array_equal(st.select_tree(np.arange(4, dtype=np.uint32), t2, 2), t2))
        self.assertTrue(np.array_equal(st.select_tree(np.arange(8, dtype=np.uint32), t3, 3), t3))
        with self.assertRaises(ValueError):
            st.select_tree(np.arange(4, dtype=np.uint32), t2, 5)

    def test_select_counts(self):
        self.assertEqual((st.count_selects(2), st.count_selects(3), st.count_selects(4)), (3, 7, 15))

    def test_iq4xs_dequant_matmul_shapes(self):
        rng = np.random.default_rng(7)
        # Tiled N for Python CI speed; full-shape verification is in the C++ suite.
        for (m, k, n) in [(1, 2304, 512), (8, 3072, 512), (8, 4096, 256), (8, 6144, 128)]:
            raw = bytearray(rng.integers(0, 256, size=n * (k // 256) * 136, dtype=np.uint8).tobytes())
            for off in range(0, len(raw), 136):
                raw[off:off + 2] = np.float16(0.01).tobytes()
            a = (rng.standard_normal((m, k)) * 0.01).astype(np.float32)
            ca = st.iq4xs_dequant_matmul(a, bytes(raw), m, k, n, tree=True)
            cb = st.iq4xs_dequant_matmul(a, bytes(raw), m, k, n, tree=False)
            self.assertEqual(float(np.max(np.abs(ca - cb))), 0.0, (m, k, n))

    def test_iq4xs_short_tails(self):
        rng = np.random.default_rng(19)
        for k in (0, 1, 2, 15, 16, 17, 31, 32, 33, 255, 256, 257):
            nsb = 1 if k == 0 else (k + 255) // 256
            raw = bytearray(rng.integers(0, 256, size=nsb * 136, dtype=np.uint8).tobytes())
            for off in range(0, len(raw), 136):
                raw[off:off + 2] = np.float16(0.03).tobytes()
            ya = st.dequant_iq4_xs_row(bytes(raw), k, tree=True)
            yb = st.dequant_iq4_xs_row(bytes(raw), k, tree=False)
            self.assertEqual(ya.shape, (k,))
            self.assertTrue(np.array_equal(ya, yb), k)
        with self.assertRaises(ValueError):
            st.dequant_iq4_xs_row(b"\x00" * 10, 1, tree=True)
        # k-ascending float32 accumulation regression (non-associative cancellation).
        blk = bytes.fromhex("003c aa aa 11 11 11 11") + bytes([0x88] * 128)
        # uint8 ndarray input must not wrap ls - 32 on NumPy 2.x.
        y_bytes = st.dequant_iq4_xs_row(blk, 256, tree=True)
        y_u8 = st.dequant_iq4_xs_row(np.frombuffer(blk, dtype=np.uint8), 256, tree=True)
        self.assertTrue(np.array_equal(y_bytes, y_u8))
        # Test negative subscale ls < 32 (scales_h=0, scales_l=0 => ls=0 => dl=-32).
        blk_neg = bytes.fromhex("003c 00 00 00 00 00 00") + bytes([0x88] * 128)
        self.assertEqual(float(st.dequant_iq4_xs_row(np.frombuffer(blk_neg, dtype=np.uint8), 1, tree=True)[0]), -32.0)
        # NumPy uint16 width must not wrap k + 255, and fractional widths must be rejected.
        self.assertEqual(len(st.dequant_iq4_xs_row(bytes(256 * 136), np.uint16(65535), tree=True)), 65535)
        with self.assertRaises(TypeError):
            st.iq4xs_dequant_matmul(np.empty((1, 0), dtype=np.float32), b"", 1, -0.5, 1, tree=True)
        a_cancel = np.tile(np.array([2**24, 1, -(2**24), 1], dtype=np.float32), 64)
        c_cancel = st.iq4xs_dequant_matmul(a_cancel, blk, 1, 256, 1, tree=True)
        self.assertEqual(float(c_cancel[0, 0]), 1.0)
        c_empty = st.iq4xs_dequant_matmul(np.empty((1, 0), dtype=np.float32), b"", 1, 0, 2, tree=True)
        self.assertEqual(c_empty.shape, (1, 2))
        self.assertTrue(np.array_equal(c_empty, np.zeros((1, 2), dtype=np.float32)))

    def test_tables(self):
        self.assertEqual(st.KVALUES_IQ4NL[0], np.float32(-127))
        self.assertEqual(st.KVALUES_IQ4NL[15], np.float32(113))
        self.assertEqual(st.NF4[7], np.float32(0.0))
        self.assertEqual(st.FP4_E2M1[7], np.float32(6.0))
        self.assertEqual(st.FP4_E2M1[15], np.float32(-6.0))

    def test_packed_codebook4_and_cliff_bench(self):
        rng = np.random.default_rng(43)
        for name in ("iq4_nl", "nf4", "fp4_e2m1"):
            for k in (0, 1, 17, 32, 257):
                nb = 1 if k == 0 else (k + 31) // 32
                raw = bytearray(rng.integers(0, 256, size=nb * 18, dtype=np.uint8).tobytes())
                for off in range(0, len(raw), 18):
                    raw[off:off + 2] = np.float16(0.025).tobytes()
                ya = st.dequant_packed_codebook4_row(name, bytes(raw), k, tree=True)
                yb = st.dequant_packed_codebook4_row(name, bytes(raw), k, tree=False)
                self.assertEqual(ya.shape, (k,))
                self.assertTrue(np.array_equal(ya, yb), (name, k))
        self.assertTrue(st.classify_v5e_cliff(2304, 2304)["v5e_gather_cliff_zone"])
        self.assertTrue(st.classify_v5e_cliff(2048, 2048)["v5e_gather_cliff_zone"])
        self.assertFalse(st.classify_v5e_cliff(3072, 3072)["v5e_gather_cliff_zone"])
        self.assertFalse(st.classify_v5e_cliff(6144, 6144)["v5e_gather_cliff_zone"])
        script = st.format_jax_tpu_bench_script()
        compile(script, "<jax_tpu_bench>", "exec")
        self.assertIn("promise_in_bounds", script)
        self.assertIn("lax.fori_loop", script)
        self.assertIn("make_canonical_iq4xs_blocks", script)
        self.assertIn("assert max_diff == 0.0", script)
        self.assertIn("optimization_barrier", script)
        self.assertIn("scalar IQ4_XS row0 mismatch", script)
        self.assertIn("compiled.as_text()", script)
        self.assertIn("2304", script)
        self.assertIn("6144", script)


if __name__ == "__main__":
    unittest.main()
