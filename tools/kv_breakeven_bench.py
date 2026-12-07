#!/usr/bin/env python3
"""Clean-room Recompute vs. KV-Fetch Breakeven Microbenchmark Harness.

Covers:
  1. EdgeTPU (`libfreetpu` / `rango` Tensor G5) JSON import & cross-silicon comparison
  2. Analytical Cloud TPU `v5e-1` / `v6e-1` breakeven tables derived strictly from
     published Google Cloud TPU public specs and `proof/cloud-tpu-v6e8/PROOF.md`
  3. Ready-to-run / Colab-compatible Cloud TPU JAX harness (`--mode jax-tpu`) with
     `$0` spend (requires explicit TPU runtime; `--dry-run` and `--self-test` run
     100% offline)
  4. Exact breakeven prefix length solver (`L*` where KV-fetch beats prefill recompute)
     and `freesilicon.bench-packet.v1` JSON emission.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

DEFAULT_PREFIX_LENGTHS: Tuple[int, ...] = (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)


@dataclass(frozen=True)
class ModelProfile:
    name: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    d_head: int
    d_ff: int
    kv_dtype_bytes: int
    weight_bytes: int

    @property
    def kv_bytes_per_tok(self) -> int:
        return 2 * self.n_layers * self.n_kv_heads * self.d_head * self.kv_dtype_bytes

    @property
    def linear_flops_per_tok(self) -> float:
        q_o = 2 * self.d_model * self.d_model
        k_v = 2 * self.d_model * (self.n_kv_heads * self.d_head)
        ffn = 3 * self.d_model * self.d_ff
        return float(2 * self.n_layers * (q_o + k_v + ffn))

    def attn_flops_per_tok(self, prefix_len: int) -> float:
        # Causal self-attention (Q@K^T + P@V) averages L/2 keys per token -> factor 0.5 * 4 = 2.
        return float(2 * self.n_layers * self.n_heads * self.d_head * prefix_len)


MODEL_PROFILES: Dict[str, ModelProfile] = {
    "qwen2.5-1.5b": ModelProfile(
        name="Qwen2.5-1.5B",
        n_layers=28,
        d_model=1536,
        n_heads=12,
        n_kv_heads=2,
        d_head=128,
        d_ff=8960,
        kv_dtype_bytes=2,
        weight_bytes=int(1.54 * 1e9 * 2),  # BF16 reference footprint (~3.08 GB)
    ),
    "llama-3-8b": ModelProfile(
        name="Llama-3-8B",
        n_layers=32,
        d_model=4096,
        n_heads=32,
        n_kv_heads=8,
        d_head=128,
        d_ff=14336,
        kv_dtype_bytes=2,
        weight_bytes=int(8.03 * 1e9 * 2),  # BF16 reference footprint (~16.06 GB)
    ),
    "qwen3-32b": ModelProfile(
        name="Qwen3-32B",
        n_layers=64,
        d_model=5120,
        n_heads=64,
        n_kv_heads=8,
        d_head=128,
        d_ff=25600,
        kv_dtype_bytes=2,
        weight_bytes=int(32.8 * 1e9 * 2),  # BF16 reference footprint (~65.6 GB)
    ),
}


@dataclass(frozen=True)
class ChipSpec:
    sku: str
    chips: int
    bf16_tflops_per_chip: float
    gemm_mfu: float
    attn_mfu: float
    hbm_gb_s_per_chip: float
    hbm_bytes_per_chip: int
    host_dma_gb_s: float
    host_dma_setup_us: float
    paged_kv_setup_us: float
    ici_gb_s: float
    ici_setup_us: float
    eth_25g_gb_s: float
    eth_25g_setup_us: float
    launch_floor_us: float
    spec_source: str


CLOUD_TPU_SPECS: Dict[str, ChipSpec] = {
    "v5e-1": ChipSpec(
        sku="v5e-1",
        chips=1,
        bf16_tflops_per_chip=197.0,
        gemm_mfu=0.55,
        attn_mfu=0.35,
        hbm_gb_s_per_chip=819.0,
        hbm_bytes_per_chip=16 * (1024**3),
        host_dma_gb_s=16.0,
        host_dma_setup_us=120.0,
        paged_kv_setup_us=45.0,
        ici_gb_s=40.0,
        ici_setup_us=35.0,
        eth_25g_gb_s=2.88,
        eth_25g_setup_us=95.0,
        launch_floor_us=180.0,
        spec_source="Google Cloud TPU v5e public architecture spec (197 TFLOP/s BF16, 819 GB/s HBM, 400 Gbps ICI)",
    ),
    "v6e-1": ChipSpec(
        sku="v6e-1",
        chips=1,
        bf16_tflops_per_chip=918.0,
        gemm_mfu=0.60,
        attn_mfu=0.35,
        hbm_gb_s_per_chip=1335.25,
        hbm_bytes_per_chip=32 * (1024**3),
        host_dma_gb_s=32.0,
        host_dma_setup_us=100.0,
        paged_kv_setup_us=40.0,
        ici_gb_s=100.0,
        ici_setup_us=25.0,
        eth_25g_gb_s=2.88,
        eth_25g_setup_us=95.0,
        launch_floor_us=140.0,
        spec_source="Google Cloud TPU v6e public spec (918 TFLOP/s BF16) + proof/cloud-tpu-v6e8/PROOF.md measured HBM triad 1,335.25 GB/s",
    ),
    "v6e-8": ChipSpec(
        sku="v6e-8",
        chips=8,
        bf16_tflops_per_chip=918.0,
        gemm_mfu=0.58,
        attn_mfu=0.35,
        hbm_gb_s_per_chip=1335.25,
        hbm_bytes_per_chip=32 * (1024**3),
        host_dma_gb_s=32.0,
        host_dma_setup_us=100.0,
        paged_kv_setup_us=40.0,
        ici_gb_s=100.0,
        ici_setup_us=25.0,
        eth_25g_gb_s=2.88,
        eth_25g_setup_us=95.0,
        launch_floor_us=160.0,
        spec_source="Google Cloud TPU v6e-8 public spec + proof/cloud-tpu-v6e8/PROOF.md",
    ),
}


def find_breakeven_prefix(
    lengths: Sequence[int],
    recompute_us: Sequence[float],
    fetch_us: Sequence[float],
) -> Dict[str, Any]:
    """Find prefix length(s) where KV-fetch <= prefill recompute.

    Handles monotonic crossings (`always_fetch`, `crossing`, `never_fetch`) as well
    as non-monotonic U-shaped recompute curves (e.g. weight-bound at short prefixes,
    compute/attention-bound at long prefixes) by reporting all transitions.
    """
    if not lengths or len(lengths) != len(recompute_us) or len(lengths) != len(fetch_us):
        raise ValueError("lengths, recompute_us, and fetch_us must be non-empty and equal length")

    crossings: List[Dict[str, Any]] = []
    for idx in range(1, len(lengths)):
        d0 = fetch_us[idx - 1] - recompute_us[idx - 1]
        d1 = fetch_us[idx] - recompute_us[idx]
        l0 = float(lengths[idx - 1])
        l1 = float(lengths[idx])
        if d0 > 0.0 and d1 <= 0.0:
            frac = d0 / (d0 - d1) if abs(d0 - d1) > 1e-12 else 0.0
            frac = max(0.0, min(1.0, frac))
            crossings.append({
                "direction": "fetch_wins_above",
                "discrete_tokens": int(lengths[idx]),
                "interpolated_tokens": round(l0 + frac * (l1 - l0), 2),
            })
        elif d0 <= 0.0 and d1 > 0.0:
            frac = (-d0) / (d1 - d0) if abs(d1 - d0) > 1e-12 else 0.0
            frac = max(0.0, min(1.0, frac))
            crossings.append({
                "direction": "recompute_wins_above",
                "discrete_tokens": int(lengths[idx]),
                "interpolated_tokens": round(l0 + frac * (l1 - l0), 2),
            })

    fetch_wins_at_start = fetch_us[0] <= recompute_us[0]
    fetch_wins_at_end = fetch_us[-1] <= recompute_us[-1]

    if fetch_wins_at_start and not crossings:
        status = "always_fetch"
        discrete = int(lengths[0])
        interp = float(lengths[0])
    elif not fetch_wins_at_start and not crossings:
        status = "never_fetch"
        discrete = None
        interp = None
    else:
        status = "crossing"
        fetch_cross = [c for c in crossings if c["direction"] == "fetch_wins_above"]
        if fetch_cross:
            chosen = fetch_cross[-1] if not fetch_wins_at_start and fetch_wins_at_end else fetch_cross[0]
            discrete = int(chosen["discrete_tokens"])
            interp = float(chosen["interpolated_tokens"])
        else:
            discrete = int(lengths[0]) if fetch_wins_at_start else None
            interp = float(lengths[0]) if fetch_wins_at_start else None

    return {
        "status": status,
        "discrete_tokens": discrete,
        "interpolated_tokens": interp,
        "fetch_wins_at_start": fetch_wins_at_start,
        "fetch_wins_at_end": fetch_wins_at_end,
        "transitions": crossings,
    }


def compute_analytical_sweep(
    chip: ChipSpec,
    model: ModelProfile,
    lengths: Sequence[int] = DEFAULT_PREFIX_LENGTHS,
) -> Dict[str, Any]:
    """Compute roofline-derived analytical Recompute vs. KV-Fetch table from public specs."""
    gemm_tflops = chip.bf16_tflops_per_chip * chip.gemm_mfu * chip.chips
    attn_tflops = chip.bf16_tflops_per_chip * chip.attn_mfu * chip.chips
    hbm_eff_gb_s = chip.hbm_gb_s_per_chip * 0.85 * chip.chips
    weights_gb = model.weight_bytes / 1e9
    weight_read_us = (weights_gb / hbm_eff_gb_s) * 1e6
    kv_b = model.kv_bytes_per_tok

    points: List[Dict[str, Any]] = []
    for prefix_len in lengths:
        linear_total_us = (model.linear_flops_per_tok * prefix_len) / (gemm_tflops * 1e6)
        attn_total_us = (model.attn_flops_per_tok(prefix_len) * prefix_len) / (attn_tflops * 1e6)
        total_recompute_us = chip.launch_floor_us + max(weight_read_us, linear_total_us) + attn_total_us
        recompute_us_per_tok = total_recompute_us / prefix_len

        local_paged_us_tok = (chip.paged_kv_setup_us / prefix_len) + (kv_b / (hbm_eff_gb_s * 1e3))
        host_dma_us_tok = (chip.host_dma_setup_us / prefix_len) + (kv_b / (chip.host_dma_gb_s * 1e3))
        ici_us_tok = (chip.ici_setup_us / prefix_len) + (kv_b / (chip.ici_gb_s * 1e3))
        eth_25g_us_tok = (chip.eth_25g_setup_us / prefix_len) + (kv_b / (chip.eth_25g_gb_s * 1e3))

        points.append({
            "prefix_len": int(prefix_len),
            "kv_bytes_total": int(prefix_len * kv_b),
            "recompute_us_per_tok": round(recompute_us_per_tok, 3),
            "local_paged_kv_us_per_tok": round(local_paged_us_tok, 3),
            "host_dma_kv_us_per_tok": round(host_dma_us_tok, 3),
            "ici_kv_us_per_tok": round(ici_us_tok, 3),
            "eth_25g_kv_us_per_tok": round(eth_25g_us_tok, 3),
        })

    recomp = [p["recompute_us_per_tok"] for p in points]
    breakevens = {
        arm: find_breakeven_prefix(lengths, recomp, [p[f"{arm}_us_per_tok"] for p in points])
        for arm in ("local_paged_kv", "host_dma_kv", "ici_kv", "eth_25g_kv")
    }

    return {
        "schema": "freetpu.kv_breakeven.analytical.v1",
        "provenance": "analytical_public_spec",
        "chip": asdict(chip),
        "model": {
            "name": model.name,
            "kv_bytes_per_tok": kv_b,
            "weight_bytes": model.weight_bytes,
            "linear_flops_per_tok": model.linear_flops_per_tok,
        },
        "points": points,
        "breakeven": breakevens,
    }


def build_bench_packet_from_edge_report(
    edge_report: Mapping[str, Any],
    commit_sha: str,
    device_label: str = "rango (Pixel 10 Pro Fold, Tensor G5 buenos_a0)",
) -> Dict[str, Any]:
    """Emit a fail-closed T0 freesilicon.bench-packet.v1 JSON from an edge silicon report.

    Microbenchmarks emit tier=0 (`perf_claim_present: false`) because T1/T2
    packets require corpus perplexity (`llama-perplexity`) and full-model sustained
    thermals; same-run silicon engagement (`tiles > 0`, `hw_us > 0`, `fallback_ops == 0`)
    and negative control deltas are preserved for auditability.
    """
    points = edge_report.get("points") or []
    total_hw_us = sum(int(p.get("hw_us", 0)) for p in points)
    total_tiles = sum(int(p.get("tiles_dispatched", 0)) for p in points)
    total_fb = sum(int(p.get("fallback_ops", 0)) for p in points)

    return {
        "schema": "freesilicon.bench-packet.v1",
        "tier": 0,
        "perf_claim_present": False,
        "backend": "freetpu",
        "device": device_label,
        "commit_sha": commit_sha,
        "engagement": {
            "hw_us": total_hw_us,
            "tiles": total_tiles,
            "fallback_ops": total_fb,
            "offload_pct": 100.0 if total_fb == 0 else 0.0,
            "require_hw": not bool(edge_report.get("mock_mode", True)),
        },
        "negative_control": edge_report.get("negative_control", {}),
        "model": edge_report.get("model", {}),
        "repeats": edge_report.get("repeats", 0),
        "breakeven": edge_report.get("breakeven", []),
    }


def run_jax_tpu_sweep(
    model_key: str,
    lengths: Sequence[int],
    repeats: int,
    dry_run: bool,
) -> Dict[str, Any]:
    """Execute or dry-run the live Cloud TPU JAX microbenchmark ($0 spend)."""
    model = MODEL_PROFILES[model_key]
    if dry_run:
        return {
            "schema": "freetpu.kv_breakeven.jax.v1",
            "mode": "dry_run",
            "spend_usd": 0.0,
            "model": model.name,
            "lengths": list(lengths),
            "repeats": repeats,
            "note": "Ready-to-run on Colab TPU / GCP TPU VM via JAX (`platform == 'tpu'`, compilation excluded).",
        }

    try:
        import jax
        import jax.numpy as jnp
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(f"JAX not installed for --mode jax-tpu: {exc}") from exc

    devices = jax.devices()
    if not devices or devices[0].platform != "tpu":
        raise RuntimeError(
            f"Expected TPU device for --mode jax-tpu; got {[d.platform for d in devices]}"
        )

    kv_b = model.kv_bytes_per_tok
    page_tokens = 16
    key = jax.random.PRNGKey(0)
    w_q = jax.random.normal(key, (model.d_model, model.d_model), dtype=jnp.bfloat16)
    w_o = jax.random.normal(key, (model.d_model, model.d_model), dtype=jnp.bfloat16)
    w_ff1 = jax.random.normal(key, (model.d_model, model.d_ff), dtype=jnp.bfloat16)
    w_ff2 = jax.random.normal(key, (model.d_ff, model.d_model), dtype=jnp.bfloat16)
    w_q.block_until_ready()
    w_o.block_until_ready()
    w_ff1.block_until_ready()
    w_ff2.block_until_ready()

    @jax.jit
    def one_layer_prefill(x, wq, wo, wf1, wf2):
        q = jax.lax.dot_general(x, wq, (((1,), (0,)), ((), ())))
        attn_sc = jax.lax.dot_general(q, q, (((1,), (1,)), ((), ())))
        attn_out = jax.lax.dot_general(jax.nn.softmax(attn_sc, axis=-1), q, (((1,), (0,)), ((), ())))
        o = jax.lax.dot_general(attn_out, wo, (((1,), (0,)), ((), ())))
        h = jax.nn.silu(jax.lax.dot_general(o, wf1, (((1,), (0,)), ((), ()))))
        return jax.lax.dot_general(h, wf2, (((1,), (0,)), ((), ())))

    @jax.jit
    def paged_kv_gather(pool, page_idx):
        return jnp.take(pool, page_idx, axis=0)

    points: List[Dict[str, Any]] = []
    for L in lengths:
        # 1. Prefill Recompute (compile excluded)
        x = jax.random.normal(key, (L, model.d_model), dtype=jnp.bfloat16)
        x.block_until_ready()
        one_layer_prefill(x, w_q, w_o, w_ff1, w_ff2).block_until_ready()
        rec_times: List[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            one_layer_prefill(x, w_q, w_o, w_ff1, w_ff2).block_until_ready()
            rec_times.append(((time.perf_counter() - t0) * 1e6 * model.n_layers) / L)

        # 2. Local HBM Paged-KV Read
        n_pages = max(1, (L + page_tokens - 1) // page_tokens)
        pool_pages = max(n_pages, 64)
        kv_pool = jax.random.normal(key, (pool_pages, page_tokens, kv_b // 2), dtype=jnp.bfloat16)
        perm = jnp.array(np.random.default_rng(42).permutation(pool_pages)[:n_pages], dtype=jnp.int32)
        kv_pool.block_until_ready()
        paged_kv_gather(kv_pool, perm).block_until_ready()
        paged_times: List[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            paged_kv_gather(kv_pool, perm).block_until_ready()
            paged_times.append(((time.perf_counter() - t0) * 1e6) / L)

        # 3. Host-DRAM -> Device DMA (jax.device_put)
        host_kv = np.ones((L, kv_b // 2), dtype=np.uint16)
        jax.device_put(host_kv, devices[0]).block_until_ready()
        dma_times: List[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            jax.device_put(host_kv, devices[0]).block_until_ready()
            dma_times.append(((time.perf_counter() - t0) * 1e6) / L)

        points.append({
            "prefix_len": int(L),
            "recompute_us_per_tok": round(float(np.median(rec_times)), 3),
            "local_paged_kv_us_per_tok": round(float(np.median(paged_times)), 3),
            "host_dma_kv_us_per_tok": round(float(np.median(dma_times)), 3),
        })

    recomp = [p["recompute_us_per_tok"] for p in points]
    return {
        "schema": "freetpu.kv_breakeven.jax.v1",
        "device_kind": devices[0].device_kind,
        "chip_count": len(devices),
        "compile_time_excluded": True,
        "points": points,
        "breakeven": {
            "local_paged_kv": find_breakeven_prefix(lengths, recomp, [p["local_paged_kv_us_per_tok"] for p in points]),
            "host_dma_kv": find_breakeven_prefix(lengths, recomp, [p["host_dma_kv_us_per_tok"] for p in points]),
        },
    }


def render_markdown_table(analytical_reports: Sequence[Mapping[str, Any]], edge_report: Optional[Mapping[str, Any]] = None) -> str:
    lines: List[str] = []
    if edge_report is not None:
        m = edge_report.get("model", {})
        lines.append(f"### Measured Edge Silicon (`rango` Tensor G5 `buenos_a0`, {m.get('name', 'Qwen2.5-1.5B')}, `mock=false`, `pm=5`)")
        lines.append("")
        lines.append("| Prefix `L` | Recompute MXU+Attn (`us/tok`) | Local Paged-KV (`us/tok`) | Host-DRAM DMA (`us/tok`) | TCP Loopback (`us/tok`) | Modeled 5G NCM (`us/tok`) | HW `us` | Tiles |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for p in edge_report.get("points", []):
            lines.append(
                f"| {p['prefix_len']} | {p['recompute_us_per_tok']:.2f} | {p['local_paged_kv_us_per_tok']:.2f} | "
                f"{p['host_dma_kv_us_per_tok']:.2f} | {p['net_tcp_kv_us_per_tok']:.2f} | "
                f"{p['modeled_ncm_5g_us_per_tok']:.2f} | {p['hw_us']} | {p['tiles_dispatched']} |"
            )
        lines.append("")

    for rep in analytical_reports:
        chip = rep["chip"]
        mod = rep["model"]
        lines.append(f"### Analytical Public-Spec Baseline (`{chip['sku']}`, `{mod['name']}`, `{mod['kv_bytes_per_tok']:,} B/tok`)")
        lines.append("")
        lines.append("| Prefix `L` | Recompute (`us/tok`) | Local HBM Paged-KV (`us/tok`) | Host-DRAM DMA (`us/tok`) | ICI (`us/tok`) | 25GbE (`us/tok`) |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
        for p in rep["points"]:
            lines.append(
                f"| {p['prefix_len']} | {p['recompute_us_per_tok']:.2f} | {p['local_paged_kv_us_per_tok']:.2f} | "
                f"{p['host_dma_kv_us_per_tok']:.2f} | {p['ici_kv_us_per_tok']:.2f} | {p['eth_25g_kv_us_per_tok']:.2f} |"
            )
        lines.append("")
        for arm, be in rep["breakeven"].items():
            lines.append(f"- Breakeven `{arm}`: `{be['status']}` (discrete={be['discrete_tokens']}, interp={be['interpolated_tokens']})")
        lines.append("")
    return "\n".join(lines)


def run_self_test() -> int:
    # 1. Exact crossing solver checks
    be_cross = find_breakeven_prefix([128, 256, 512, 1024], [10.0, 20.0, 40.0, 80.0], [50.0, 25.0, 12.5, 6.25])
    assert be_cross["status"] == "crossing", be_cross
    assert be_cross["discrete_tokens"] == 512, be_cross
    assert 256.0 < float(be_cross["interpolated_tokens"]) < 512.0, be_cross

    be_always = find_breakeven_prefix([128, 256], [20.0, 40.0], [5.0, 4.0])
    assert be_always["status"] == "always_fetch" and be_always["discrete_tokens"] == 128

    be_never = find_breakeven_prefix([128, 256], [5.0, 10.0], [50.0, 25.0])
    assert be_never["status"] == "never_fetch" and be_never["discrete_tokens"] is None

    # 2. Analytical sweeps for v5e-1 and v6e-1
    v5e = compute_analytical_sweep(CLOUD_TPU_SPECS["v5e-1"], MODEL_PROFILES["llama-3-8b"])
    v6e = compute_analytical_sweep(CLOUD_TPU_SPECS["v6e-1"], MODEL_PROFILES["llama-3-8b"])
    assert len(v5e["points"]) == 9 and len(v6e["points"]) == 9
    assert v6e["points"][0]["local_paged_kv_us_per_tok"] < v6e["points"][0]["host_dma_kv_us_per_tok"]
    assert v6e["points"][-1]["recompute_us_per_tok"] > v6e["points"][2]["recompute_us_per_tok"]

    # 3. Bench packet conversion check
    fake_edge = {
        "mock_mode": False,
        "repeats": 3,
        "model": {"name": "Qwen2.5-1.5B"},
        "negative_control": {"executed": True, "accelerator_disabled_delta_observed": True},
        "points": [{"prefix_len": 128, "hw_us": 15000, "tiles_dispatched": 48, "fallback_ops": 0}],
        "breakeven": [{"arm": "local_paged_kv", "status": "always_fetch", "discrete_tokens": 128}],
    }
    pkt = build_bench_packet_from_edge_report(fake_edge, commit_sha="deadbeef")
    assert pkt["schema"] == "freesilicon.bench-packet.v1"
    assert pkt["tier"] == 0 and pkt["perf_claim_present"] is False
    assert pkt["engagement"]["hw_us"] == 15000 and pkt["engagement"]["tiles"] == 48

    # 4. Dry-run JAX mode check ($0 spend)
    dry = run_jax_tpu_sweep("llama-3-8b", DEFAULT_PREFIX_LENGTHS, repeats=3, dry_run=True)
    assert dry["spend_usd"] == 0.0 and dry["mode"] == "dry_run"

    print("kv_breakeven_bench self-test: PASS")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Clean-room Recompute vs. KV-Fetch Breakeven Harness (Edge + Cloud TPU v5e/v6e)"
    )
    parser.add_argument(
        "--mode",
        choices=("analytical", "edge-import", "jax-tpu"),
        default="analytical",
        help="Execution mode (default: analytical)",
    )
    parser.add_argument(
        "--tpu",
        choices=("v5e-1", "v6e-1", "v6e-8", "all"),
        default="all",
        help="Cloud TPU SKU for analytical tables (default: all)",
    )
    parser.add_argument(
        "--model",
        choices=tuple(MODEL_PROFILES.keys()),
        default="llama-3-8b",
        help="Transformer geometry preset (default: llama-3-8b)",
    )
    parser.add_argument("--edge-json", type=Path, help="EdgeTPU JSON output from freetpu_kv_breakeven")
    parser.add_argument("--bench-packet-out", type=Path, help="Write T0 freesilicon.bench-packet.v1 JSON")
    parser.add_argument("--commit-sha", default="unknown", help="Git commit SHA for bench packet metadata")
    parser.add_argument("--json-out", type=Path, help="Write combined JSON report")
    parser.add_argument("--markdown", action="store_true", help="Print Markdown summary tables")
    parser.add_argument("--dry-run", action="store_true", help="Zero-spend dry run for --mode jax-tpu")
    parser.add_argument("--repeats", type=int, default=3, help="Timed repeats per prefix length")
    parser.add_argument("--self-test", action="store_true", help="Run offline deterministic self-tests")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.mode == "jax-tpu":
        out = run_jax_tpu_sweep(args.model, DEFAULT_PREFIX_LENGTHS, args.repeats, args.dry_run)
        text = json.dumps(out, indent=2)
        if args.json_out:
            args.json_out.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0

    skus = ("v5e-1", "v6e-1") if args.tpu == "all" else (args.tpu,)
    analytical_reports = [
        compute_analytical_sweep(CLOUD_TPU_SPECS[sku], MODEL_PROFILES[args.model])
        for sku in skus
    ]

    edge_report: Optional[Dict[str, Any]] = None
    if args.edge_json:
        edge_report = json.loads(args.edge_json.read_text(encoding="utf-8"))
        if args.bench_packet_out:
            pkt = build_bench_packet_from_edge_report(edge_report, commit_sha=args.commit_sha)
            args.bench_packet_out.write_text(json.dumps(pkt, indent=2) + "\n", encoding="utf-8")

    payload: Dict[str, Any] = {
        "schema": "freetpu.kv_breakeven.suite.v1",
        "analytical": analytical_reports,
    }
    if edge_report is not None:
        payload["edge"] = edge_report

    if args.json_out:
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.markdown:
        print(render_markdown_table(analytical_reports, edge_report=edge_report))
    else:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
