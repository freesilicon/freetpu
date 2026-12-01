#!/usr/bin/env python3
"""Branchless VREG 4-bit select-tree LUT (freesilicon/freetpu#43).

Clean-room NumPy mirror of freetile/select_tree_lut: resolves 4-bit
codebook indices (IQ4_XS/IQ4_NL, NF4, FP4 E2M1) through a 4-level
branchless select tree (8->4->2->1 np.where) instead of a dynamic
gather (`table[idx]`), plus GGUF IQ4_XS block dequant + matmul.
Bit-exact (0.0 max abs diff) vs direct-index reference by construction.

Usage:
  python3 tools/select_tree_lut.py --self-test
  python3 tools/select_tree_lut.py --bench-harness   # prints Cloud TPU bench command
"""
import argparse
import operator
import struct
import sys

import numpy as np

KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)
NF4 = np.array(
    [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
     -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
     0.07958029955618668, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
     0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0],
    dtype=np.float32,
)
FP4_E2M1 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
CODEBOOKS = {"iq4_nl": KVALUES_IQ4NL, "iq4_xs": KVALUES_IQ4NL, "nf4": NF4, "fp4_e2m1": FP4_E2M1}


def select_tree4(idx, table):
    """Branchless 4-bit select tree: 8->4->2->1 selects, zero gather."""
    idx = np.asarray(idx)
    t = [np.full(idx.shape, v, dtype=np.float32) if idx.shape else np.float32(v) for v in table]
    level = t
    for b in range(4):
        bit = ((idx >> b) & 1).astype(bool)
        level = [np.where(bit, level[2 * i + 1], level[2 * i]) for i in range(len(level) // 2)]
    return level[0]


def select_tree(idx, table, bits):
    """Generic 1..4-bit tree; 2/3-bit codebooks truncate the same levels."""
    if not 1 <= bits <= 4:
        raise ValueError("bits must be 1..4")
    idx = np.asarray(idx)
    level = [np.full(idx.shape, float(table[i]), dtype=np.float32) for i in range(1 << bits)]
    for b in range(bits):
        bit = ((idx >> b) & 1).astype(bool)
        level = [np.where(bit, level[2 * i + 1], level[2 * i]) for i in range(len(level) // 2)]
    return level[0]


def _lut(idx, table, tree):
    return select_tree4(idx, table) if tree else table[np.asarray(idx) & 0xF]


def dequant_iq4_xs_row(block_bytes, k, tree=True):
    """Dequantize one IQ4_XS row of width k (136 B per 256 weights).

    Handles non-multiple k tails (partial super-block) so every output is
    written; k may be any value, trailing partial super-block uses the
    same scale decoding and only the first k%256 values are produced.
    """
    k = operator.index(k)
    if k < 0:
        raise ValueError("k must be non-negative")
    out = np.zeros(k, dtype=np.float32)
    if k == 0:
        return out
    nsb = (k + 255) // 256
    need_bytes = nsb * 136
    if len(block_bytes) < need_bytes:
        raise ValueError(f"block_bytes too short: got {len(block_bytes)}, need {need_bytes}")
    for sb in range(nsb):
        blk = bytes(block_bytes[sb * 136:(sb + 1) * 136])
        d = float(np.frombuffer(blk[0:2], dtype="<f2")[0])
        scales_h = struct.unpack_from("<H", blk, 2)[0]
        scales_l = blk[4:8]
        qs = np.frombuffer(blk[8:136], dtype=np.uint8)
        sb_base = sb * 256
        sb_rem = min(256, k - sb_base)
        for ib in range(8):
            base = ib * 32
            if base >= sb_rem:
                break
            want = min(32, sb_rem - base)
            ls = ((int(scales_l[ib // 2]) >> (4 * (ib & 1))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4)
            dl = np.float32(d) * np.float32(ls - 32)
            chunk = qs[ib * 16:(ib + 1) * 16]
            out_base = sb_base + base
            lo = min(16, want)
            out[out_base:out_base + lo] = dl * _lut(chunk[:lo] & 0xF, KVALUES_IQ4NL, tree)
            if want > 16:
                out[out_base + 16:out_base + want] = dl * _lut(chunk[:want - 16] >> 4, KVALUES_IQ4NL, tree)
    return out


def iq4xs_dequant_matmul(a_mk, w_bytes, m, k, n, tree=True):
    """C[MxN] = A[MxK] @ dequant(W)^T, W = N IQ4_XS rows. Unfused k-ascending Float32 accum."""
    m, k, n = operator.index(m), operator.index(k), operator.index(n)
    if m < 0 or k < 0 or n < 0:
        raise ValueError("m, k, n must be non-negative")
    acc = np.zeros((m, n), dtype=np.float32)
    if m == 0 or n == 0 or k == 0:
        return acc
    row_bytes = ((k + 255) // 256) * 136
    if len(w_bytes) < n * row_bytes:
        raise ValueError(f"w_bytes too short: got {len(w_bytes)}, need {n * row_bytes}")
    w = np.empty((n, k), dtype=np.float32)
    for r in range(n):
        w[r] = dequant_iq4_xs_row(w_bytes[r * row_bytes:(r + 1) * row_bytes], k, tree)
    a32 = np.asarray(a_mk, dtype=np.float32).reshape(m, k)
    for ki in range(k):
        acc += a32[:, ki:ki + 1] * w[:, ki:ki + 1].T
    return acc


def count_selects(bits=4):
    if bits < 0 or bits >= 32:
        raise ValueError("bits out of range (0..31 for select count)")
    if bits == 0:
        return 0
    return (1 << bits) - 1


def _self_test():
    rng = np.random.default_rng(43)
    for name, table in CODEBOOKS.items():
        idx = np.arange(16, dtype=np.uint32)
        assert np.array_equal(select_tree4(idx, table), table), name
        big = rng.integers(0, 16, size=(2304, 256), dtype=np.uint32)
        diff = np.max(np.abs(select_tree4(big, table) - table[big]))
        assert diff == 0.0, (name, diff)
    for bits in (2, 3):
        tab = rng.standard_normal(1 << bits).astype(np.float32)
        idx = np.arange(1 << bits, dtype=np.uint32)
        assert np.array_equal(select_tree(idx, tab, bits), tab), bits
    # IQ4_XS dequant + matmul parity on a tiled MoE sub-shape.
    k, n, m = 2304, 256, 8
    raw = bytearray(rng.integers(0, 256, size=n * (k // 256) * 136, dtype=np.uint8).tobytes())
    for off in range(0, len(raw), 136):
        raw[off:off + 2] = np.float16(0.01).tobytes()
    a = rng.standard_normal((m, k)).astype(np.float32) * 0.01
    ca = iq4xs_dequant_matmul(a, bytes(raw), m, k, n, tree=True)
    cb = iq4xs_dequant_matmul(a, bytes(raw), m, k, n, tree=False)
    assert np.max(np.abs(ca - cb)) == 0.0
    print("select_tree_lut self-test PASSED (0.0 max abs diff, 15 selects, 0 gather)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--self-test", action="store_true", help="run host bit-exact parity self-test")
    p.add_argument("--bench-harness", action="store_true",
                   help="print the ready-to-run Cloud TPU v5e/v6e benchmark command")
    args = p.parse_args(argv)
    if args.bench_harness:
        print("On a Cloud TPU v5e/v6e VM (commands below run correctness/help; no timing yet):")
        print("  CLOUDTPU_MOCK=0 ./build-cloudtpu/test_cloudtpu_host")
        print("  python3 tools/colab_tpu_bench.py --help  # existing TPU bench entry point")
        return 0
    return _self_test()


if __name__ == "__main__":
    sys.exit(main())
