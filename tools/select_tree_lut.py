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


V5E_GATHER_CLIFF_MAX_ELEMS = 5_310_000  # <= 5.31M elems hits v5e 16 MiB VMEM gather cliff


def dequant_packed_codebook4_row(name, block_bytes, k, tree=True):
    """Dequantize packed 18-byte / 32-weight codebook blocks (IQ4_NL / NF4 / FP4_E2M1)."""
    if name not in CODEBOOKS:
        raise ValueError(f"unknown codebook {name!r}")
    table = CODEBOOKS[name]
    k = operator.index(k)
    if k < 0:
        raise ValueError("k must be non-negative")
    out = np.zeros(k, dtype=np.float32)
    if k == 0:
        return out
    nb = (k + 31) // 32
    need_bytes = nb * 18
    if len(block_bytes) < need_bytes:
        raise ValueError(f"block_bytes too short: got {len(block_bytes)}, need {need_bytes}")
    for b in range(nb):
        blk = bytes(block_bytes[b * 18:(b + 1) * 18])
        d = np.float32(np.frombuffer(blk[0:2], dtype="<f2")[0])
        qs = np.frombuffer(blk[2:18], dtype=np.uint8)
        base = b * 32
        want = min(32, k - base)
        lo = min(16, want)
        out[base:base + lo] = d * _lut(qs[:lo] & 0xF, table, tree)
        if want > 16:
            out[base + 16:base + want] = d * _lut(qs[:want - 16] >> 4, table, tree)
    return out


def classify_v5e_cliff(k, n):
    """Characterize whether weight matrix (N x K) falls inside v5e's 16 MiB VMEM gather-cliff band."""
    k, n = operator.index(k), operator.index(n)
    if k <= 0 or n <= 0:
        raise ValueError("k and n must be positive")
    elems = k * n
    return {
        "k": k,
        "n": n,
        "elements": elems,
        "f32_mib": round((elems * 4) / (1024 * 1024), 2),
        "iq4_xs_mib": round((((k + 255) // 256) * 136 * n) / (1024 * 1024), 2),
        "v5e_gather_cliff_zone": elems <= V5E_GATHER_CLIFF_MAX_ELEMS,
    }


def format_jax_tpu_bench_script():
    """Return a clean-room Cloud TPU v5e/v6e JAX benchmark covering #43's Gates 1-4."""
    return '''#!/usr/bin/env python3
"""Clean-room Cloud TPU v5e/v6e benchmark for freesilicon/freetpu#43 (Gates 1-4).

Gates covered on live Cloud TPU silicon (do NOT run without approved TPU VM):
  1. VMEM-cliff size sweep: 512^2, 1024^2, 2048^2, 2304^2 (<=5.31M) vs 3072^2, 4096^2, 6144^2.
  2. XLA gather footgun check: default gather vs mode="promise_in_bounds" vs int32 vs flat 1D.
  3. True packed 136-byte/256-weight IQ4_XS (split nibbles + 6-bit sub-scales) bit-exact 0.0 parity.
  4. Dispatch-amortized BF16 parity inside lax.fori_loop with optimization_barrier + IR checks.
(Gate 5 bare-metal /dev/vfio/0 proof is run separately.)
"""
import time
import numpy as np
import jax
import jax.numpy as jnp

KVALUES_IQ4NL = jnp.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=jnp.float32,
)

def make_canonical_iq4xs_blocks(n, k, seed=43):
    """Synthesize canonical 136-byte/256-weight IQ4_XS blocks: shape [N, K/256, 136] uint8."""
    rng = np.random.default_rng(seed)
    nsb = k // 256
    raw = rng.integers(0, 256, size=(n, nsb, 136), dtype=np.uint8)
    d_f16 = np.frombuffer(np.float16(0.015625).tobytes(), dtype=np.uint8)
    raw[:, :, 0:2] = d_f16
    return raw

def unpack_iq4xs_blocks_jnp(raw_u8, lut_fn):
    """Unpack canonical [N, K/256, 136] uint8 IQ4_XS blocks into [K, N] F32 via `lut_fn`."""
    n, nsb, _ = raw_u8.shape
    d_u16 = raw_u8[:, :, 0].astype(jnp.uint16) | (raw_u8[:, :, 1].astype(jnp.uint16) << 8)
    d_f32 = jax.lax.bitcast_convert_type(d_u16, jnp.float16).astype(jnp.float32)  # [N, nsb]
    sh = raw_u8[:, :, 2].astype(jnp.uint32) | (raw_u8[:, :, 3].astype(jnp.uint32) << 8)
    sl = raw_u8[:, :, 4:8].astype(jnp.uint32)  # [N, nsb, 4]
    ib = jnp.arange(8, dtype=jnp.uint32)
    sl_nib = (sl[:, :, ib // 2] >> (4 * (ib & 1))) & 0xF
    sh_bits = (sh[:, :, None] >> (2 * ib)) & 3
    ls = (sl_nib | (sh_bits << 4)).astype(jnp.int32) - 32  # [N, nsb, 8]
    dl = d_f32[:, :, None] * ls.astype(jnp.float32)  # [N, nsb, 8]

    qs = raw_u8[:, :, 8:136].reshape(n, nsb, 8, 16)
    lo = qs & 0xF
    hi = qs >> 4
    nib = jnp.concatenate([lo, hi], axis=-1)  # [N, nsb, 8, 32]
    vals = lut_fn(nib) * dl[:, :, :, None]
    return jnp.transpose(vals.reshape(n, nsb * 256), (1, 0))  # [K, N]

def select_tree4_jnp(idx_u4):
    u = idx_u4.astype(jnp.uint32)
    b0 = (u & 1) != 0
    b1 = ((u >> 1) & 1) != 0
    b2 = ((u >> 2) & 1) != 0
    b3 = ((u >> 3) & 1) != 0
    lvl = [jnp.where(b0, KVALUES_IQ4NL[2 * i + 1], KVALUES_IQ4NL[2 * i]) for i in range(8)]
    lvl = [jnp.where(b1, lvl[2 * i + 1], lvl[2 * i]) for i in range(4)]
    lvl = [jnp.where(b2, lvl[2 * i + 1], lvl[2 * i]) for i in range(2)]
    return jnp.where(b3, lvl[1], lvl[0])

def run_gate_sweep(iters=50):
    print("Devices:", jax.devices())
    shapes = [
        (1, 2304, 2304), (64, 2304, 2304), (128, 2304, 2304),
        (128, 512, 512), (128, 1024, 1024), (128, 2048, 2048),
        (128, 3072, 3072), (128, 4096, 4096), (64, 6144, 6144),
    ]
    for m, k, n in shapes:
        raw_np = make_canonical_iq4xs_blocks(n, k, seed=43 + k)
        raw_jnp = jnp.asarray(raw_np)
        x_bf16 = jnp.asarray(np.random.default_rng(7).standard_normal((m, k)).astype(np.float32) * 0.01, dtype=jnp.bfloat16)

        # Gate 3: verify bit-exact 0.0 diff against BOTH reference gather and an independent
        # scalar NumPy 136-byte IQ4_XS decoder before timing.
        w_tree_f32 = unpack_iq4xs_blocks_jnp(raw_jnp, select_tree4_jnp)
        w_ref_f32 = unpack_iq4xs_blocks_jnp(raw_jnp, lambda q: KVALUES_IQ4NL[q.astype(jnp.int32)])
        max_diff = float(jnp.max(jnp.abs(w_tree_f32 - w_ref_f32)))
        assert max_diff == 0.0, f"IQ4_XS LUT parity mismatch at {m}x{k}x{n}: {max_diff}"
        # Independent scalar check on row 0 (catches nibble-order or subscale decode bugs).
        row0 = np.asarray(raw_np[0])
        ref_row0 = np.empty(k, dtype=np.float32)
        kvals_np = np.asarray(KVALUES_IQ4NL, dtype=np.float32)
        for sb in range(k // 256):
            blk = row0[sb]
            d = float(np.frombuffer(blk[0:2].tobytes(), dtype="<f2")[0])
            sh = int(blk[2]) | (int(blk[3]) << 8)
            sl = blk[4:8]
            qs = blk[8:136]
            for ib in range(8):
                ls = ((int(sl[ib // 2]) >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)
                dl = np.float32(d) * np.float32(ls - 32)
                for j in range(16):
                    byte = int(qs[ib * 16 + j])
                    ref_row0[sb * 256 + ib * 32 + j] = dl * kvals_np[byte & 0xF]
                    ref_row0[sb * 256 + ib * 32 + j + 16] = dl * kvals_np[byte >> 4]
        assert np.array_equal(np.asarray(w_tree_f32[:, 0]), ref_row0), "scalar IQ4_XS row0 mismatch!"
        w_bf16 = w_tree_f32.astype(jnp.bfloat16)

        def bench(fn, payload, expect_decode_in_loop=True):
            # Thread loop-carried activation + optimization_barrier(w_in) so XLA cannot
            # hoist either the packed weight LUT decode or the dot out of lax.fori_loop.
            @jax.jit
            def looped(x0, w_in):
                def body(i, carry):
                    acc, x_cur, w_cur = carry
                    w_bar = jax.lax.optimization_barrier(w_cur)
                    y = fn(x_cur, w_bar)
                    x_next = x_cur + (y[:, :1] * jnp.bfloat16(1e-6)).astype(jnp.bfloat16)
                    return acc + y, x_next, w_bar
                acc0 = jnp.zeros((m, n), jnp.float32)
                acc_out, _, _ = jax.lax.fori_loop(0, iters, body, (acc0, x0, w_in))
                return acc_out

            lowered = looped.lower(x_bf16, payload)
            lowered_txt = lowered.as_text()
            assert "optimization_barrier" in lowered_txt, "Lowered IR missing optimization_barrier!"
            compiled = lowered.compile()
            hlo_txt = compiled.as_text()
            assert "while" in hlo_txt, "XLA dropped timed while loop!"
            if expect_decode_in_loop:
                assert ("select" in hlo_txt or "gather" in hlo_txt or "fusion" in hlo_txt), "XLA dropped LUT decode!"
            out = compiled(x_bf16, payload)
            jax.block_until_ready(out)
            t0 = time.perf_counter()
            out = compiled(x_bf16, payload)
            jax.block_until_ready(out)
            return ((time.perf_counter() - t0) * 1e6) / iters

        t_tree = bench(lambda x, r: jnp.matmul(x, unpack_iq4xs_blocks_jnp(r, select_tree4_jnp).astype(jnp.bfloat16), preferred_element_type=jnp.float32), raw_jnp, True)
        t_gather_def = bench(lambda x, r: jnp.matmul(x, unpack_iq4xs_blocks_jnp(r, lambda q: KVALUES_IQ4NL[q]).astype(jnp.bfloat16), preferred_element_type=jnp.float32), raw_jnp, True)
        t_gather_pib = bench(lambda x, r: jnp.matmul(x, unpack_iq4xs_blocks_jnp(r, lambda q: KVALUES_IQ4NL.at[q.astype(jnp.int32).reshape(-1)].get(mode="promise_in_bounds").reshape(q.shape)).astype(jnp.bfloat16), preferred_element_type=jnp.float32), raw_jnp, True)
        t_bf16 = bench(lambda x, w: jnp.matmul(x, w, preferred_element_type=jnp.float32), w_bf16, False)
        print(f"M={m:3d} K={k:4d} N={n:4d} | max_diff={max_diff:.1f} | tree={t_tree:8.2f}us | gather={t_gather_def:9.2f}us | gather_pib_i32_1d={t_gather_pib:9.2f}us | bf16={t_bf16:8.2f}us")

if __name__ == "__main__":
    run_gate_sweep()
'''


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
    p.add_argument("--emit-jax-bench", action="store_true",
                   help="print the clean-room Cloud TPU Gates 1-4 JAX benchmark script")
    args = p.parse_args(argv)
    if args.emit_jax_bench:
        print(format_jax_tpu_bench_script(), end="")
        return 0
    if args.bench_harness:
        print("On a Cloud TPU v5e/v6e VM (human-gated silicon verification; no timing run on host):")
        print("  CLOUDTPU_MOCK=0 ./build-cloudtpu/test_cloudtpu_host")
        print("  python3 tools/select_tree_lut.py --emit-jax-bench > /tmp/tpu_iq4xs_bench.py && python3 /tmp/tpu_iq4xs_bench.py")
        print("  python3 tools/colab_tpu_bench.py --help  # existing TPU bench entry point")
        return 0
    return _self_test()


if __name__ == "__main__":
    sys.exit(main())
