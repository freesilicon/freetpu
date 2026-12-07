#!/usr/bin/env python3
"""Clean-room Recompute vs. KV-Fetch Breakeven Microbenchmark Harness.

Covers:
  1. EdgeTPU (`libfreetpu`) JSON import & cross-silicon comparison
  2. Analytical Cloud TPU `v5e-1` / `v6e-1` / `v6e-8` breakeven tables derived strictly
     from published Google Cloud TPU public specs and `proof/cloud-tpu-v6e8/PROOF.md`
     (HBM-capacity-aware & topology-aware: single-chip slices mark intra-slice ICI N/A)
  3. Ready-to-run / Colab-compatible Cloud TPU JAX harness (`--mode jax-tpu`) with
     `$0` spend (full GQA causal masked attention + separate Q/K/V/O widths + SwiGLU FFN +
     strict HBM budget guard; `--dry-run` and `--self-test` run 100% offline)
  4. Exact breakeven prefix length solver (`L*` where KV-fetch beats prefill recompute)
     and fail-closed `freesilicon.bench-packet.v1` JSON emission.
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
HBM_USABLE_FRACTION = 0.90

KNOWN_TPU_HBM_BYTES: Tuple[Tuple[str, int], ...] = (
    ("v5 lite", 16 * (1024**3)),
    ("v5e", 16 * (1024**3)),
    ("v6 lite", 32 * (1024**3)),
    ("v6e", 32 * (1024**3)),
    ("v5p", 95 * (1024**3)),
)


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
    analytical_only: bool = False

    @property
    def q_dim(self) -> int:
        return self.n_heads * self.d_head

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.d_head

    @property
    def kv_bytes_per_tok(self) -> int:
        return 2 * self.n_layers * self.kv_dim * self.kv_dtype_bytes

    @property
    def linear_flops_per_tok(self) -> float:
        q_o = 2 * self.d_model * self.q_dim
        k_v = 2 * self.d_model * self.kv_dim
        ffn = 3 * self.d_model * self.d_ff
        return float(2 * self.n_layers * (q_o + k_v + ffn))

    def attn_flops_per_tok(self, prefix_len: int) -> float:
        # Causal self-attention (Q@K^T + P@V) averages L/2 keys per token -> factor 0.5 * 4 = 2.
        return float(2 * self.n_layers * self.q_dim * prefix_len)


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
        weight_bytes=int(1.54 * 1e9 * 2),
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
        weight_bytes=int(8.03 * 1e9 * 2),
    ),
    "llama-3-8b-w8a16": ModelProfile(
        name="Llama-3-8B-W8A16",
        n_layers=32,
        d_model=4096,
        n_heads=32,
        n_kv_heads=8,
        d_head=128,
        d_ff=14336,
        kv_dtype_bytes=2,
        weight_bytes=int(8.03 * 1e9),
        analytical_only=True,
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
        weight_bytes=int(32.8 * 1e9 * 2),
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
        spec_source="Google Cloud TPU v5e public architecture spec (197 TFLOP/s BF16, 819 GB/s HBM; 1-chip: intra-slice ICI N/A)",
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
        spec_source="Google Cloud TPU v6e public spec (918 TFLOP/s BF16) + proof/cloud-tpu-v6e8/PROOF.md measured HBM triad 1,335.25 GB/s (1-chip: intra-slice ICI N/A)",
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


def resolve_tpu_hbm_limit_bytes(device: Any) -> int:
    """Resolve TPU HBM capacity fail-closed from memory_stats() or documented device_kind."""
    raw_stats = device.memory_stats()
    if isinstance(raw_stats, Mapping):
        limit = raw_stats.get("bytes_limit")
        if isinstance(limit, (int, float)) and not isinstance(limit, bool) and limit > 0:
            return int(limit)

    kind = str(getattr(device, "device_kind", "")).lower()
    for needle, cap_bytes in KNOWN_TPU_HBM_BYTES:
        if needle in kind:
            return cap_bytes

    raise RuntimeError(
        f"TPU device {kind or '<unknown>'} did not report memory_stats()['bytes_limit'] "
        "and has no known HBM capacity fallback; refusing unguarded dense attention allocation."
    )


def estimate_jax_step_bytes(model: ModelProfile, prefix_len: int) -> int:
    """Estimate single-layer dense JAX prefill + KV pool HBM footprint in bytes."""
    layer_weights = 2 * (
        model.d_model * model.q_dim
        + 2 * model.d_model * model.kv_dim
        + model.q_dim * model.d_model
        + 3 * model.d_model * model.d_ff
    )
    kv_bytes = prefix_len * model.kv_bytes_per_tok
    dense_attn_bytes = (6 * model.n_heads + 1) * prefix_len * prefix_len
    activations_bytes = 2 * prefix_len * (4 * model.q_dim + 2 * model.kv_dim + 3 * model.d_ff + 2 * model.d_model)
    return int(layer_weights + kv_bytes + dense_attn_bytes + activations_bytes)


def find_breakeven_prefix(
    lengths: Sequence[int],
    recompute_us: Sequence[Optional[float]],
    fetch_us: Sequence[Optional[float]],
) -> Dict[str, Any]:
    """Find prefix length(s) where KV-fetch <= prefill recompute across feasible points."""
    if not lengths or len(lengths) != len(recompute_us) or len(lengths) != len(fetch_us):
        raise ValueError("lengths, recompute_us, and fetch_us must be non-empty and equal length")

    feasible = [
        (int(l), float(r), float(f))
        for l, r, f in zip(lengths, recompute_us, fetch_us)
        if r is not None and f is not None
    ]
    infeasible_count = len(lengths) - len(feasible)
    if not feasible:
        return {
            "status": "infeasible",
            "discrete_tokens": None,
            "interpolated_tokens": None,
            "fetch_wins_at_start": False,
            "fetch_wins_at_end": False,
            "transitions": [],
            "infeasible_points": infeasible_count,
        }

    crossings: List[Dict[str, Any]] = []
    for idx in range(1, len(feasible)):
        l0, r0, f0 = feasible[idx - 1]
        l1, r1, f1 = feasible[idx]
        d0 = f0 - r0
        d1 = f1 - r1
        if d0 > 0.0 and d1 <= 0.0:
            frac = d0 / (d0 - d1) if abs(d0 - d1) > 1e-12 else 0.0
            frac = max(0.0, min(1.0, frac))
            crossings.append({
                "direction": "fetch_wins_above",
                "discrete_tokens": l1,
                "interpolated_tokens": round(float(l0) + frac * float(l1 - l0), 2),
            })
        elif d0 <= 0.0 and d1 > 0.0:
            frac = (-d0) / (d1 - d0) if abs(d1 - d0) > 1e-12 else 0.0
            frac = max(0.0, min(1.0, frac))
            crossings.append({
                "direction": "recompute_wins_above",
                "discrete_tokens": l1,
                "interpolated_tokens": round(float(l0) + frac * float(l1 - l0), 2),
            })

    fetch_wins_at_start = feasible[0][2] <= feasible[0][1]
    fetch_wins_at_end = feasible[-1][2] <= feasible[-1][1]

    if fetch_wins_at_start and not crossings:
        status = "always_fetch"
        discrete = feasible[0][0]
        interp = float(feasible[0][0])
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
            discrete = feasible[0][0] if fetch_wins_at_start else None
            interp = float(feasible[0][0]) if fetch_wins_at_start else None

    return {
        "status": status,
        "discrete_tokens": discrete,
        "interpolated_tokens": interp,
        "fetch_wins_at_start": fetch_wins_at_start,
        "fetch_wins_at_end": fetch_wins_at_end,
        "transitions": crossings,
        "infeasible_points": infeasible_count,
    }


def compute_analytical_sweep(
    chip: ChipSpec,
    model: ModelProfile,
    lengths: Sequence[int] = DEFAULT_PREFIX_LENGTHS,
) -> Dict[str, Any]:
    """Compute HBM-capacity & topology-aware roofline Recompute vs. KV-Fetch table."""
    gemm_tflops = chip.bf16_tflops_per_chip * chip.gemm_mfu * chip.chips
    attn_tflops = chip.bf16_tflops_per_chip * chip.attn_mfu * chip.chips
    hbm_eff_gb_s = chip.hbm_gb_s_per_chip * 0.85 * chip.chips
    weights_per_chip = model.weight_bytes / chip.chips
    hbm_budget_per_chip = chip.hbm_bytes_per_chip * HBM_USABLE_FRACTION

    weights_gb = model.weight_bytes / 1e9
    weight_read_us = (weights_gb / hbm_eff_gb_s) * 1e6
    kv_b = model.kv_bytes_per_tok
    has_ici = chip.chips > 1

    points: List[Dict[str, Any]] = []
    for prefix_len in lengths:
        kv_bytes_total = int(prefix_len * kv_b)
        kv_per_chip = kv_bytes_total / chip.chips
        hbm_used_per_chip = weights_per_chip + kv_per_chip
        hbm_feasible = hbm_used_per_chip <= hbm_budget_per_chip

        if not hbm_feasible:
            points.append({
                "prefix_len": int(prefix_len),
                "kv_bytes_total": kv_bytes_total,
                "hbm_used_gib_per_chip": round(hbm_used_per_chip / (1024**3), 2),
                "hbm_budget_gib_per_chip": round(hbm_budget_per_chip / (1024**3), 2),
                "hbm_feasible": False,
                "recompute_us_per_tok": None,
                "local_paged_kv_us_per_tok": None,
                "host_dma_kv_us_per_tok": None,
                "ici_kv_us_per_tok": None,
                "eth_25g_kv_us_per_tok": None,
            })
            continue

        linear_total_us = (model.linear_flops_per_tok * prefix_len) / (gemm_tflops * 1e6)
        attn_total_us = (model.attn_flops_per_tok(prefix_len) * prefix_len) / (attn_tflops * 1e6)
        total_recompute_us = chip.launch_floor_us + max(weight_read_us, linear_total_us) + attn_total_us
        recompute_us_per_tok = total_recompute_us / prefix_len

        local_paged_us_tok = (chip.paged_kv_setup_us / prefix_len) + (kv_b / (hbm_eff_gb_s * 1e3))
        host_dma_us_tok = (chip.host_dma_setup_us / prefix_len) + (kv_b / (chip.host_dma_gb_s * 1e3))
        ici_us_tok: Optional[float] = (
            round((chip.ici_setup_us / prefix_len) + (kv_b / (chip.ici_gb_s * 1e3)), 3)
            if has_ici
            else None
        )
        eth_25g_us_tok = (chip.eth_25g_setup_us / prefix_len) + (kv_b / (chip.eth_25g_gb_s * 1e3))

        points.append({
            "prefix_len": int(prefix_len),
            "kv_bytes_total": kv_bytes_total,
            "hbm_used_gib_per_chip": round(hbm_used_per_chip / (1024**3), 2),
            "hbm_budget_gib_per_chip": round(hbm_budget_per_chip / (1024**3), 2),
            "hbm_feasible": True,
            "recompute_us_per_tok": round(recompute_us_per_tok, 3),
            "local_paged_kv_us_per_tok": round(local_paged_us_tok, 3),
            "host_dma_kv_us_per_tok": round(host_dma_us_tok, 3),
            "ici_kv_us_per_tok": ici_us_tok,
            "eth_25g_kv_us_per_tok": round(eth_25g_us_tok, 3),
        })

    recomp = [p["recompute_us_per_tok"] for p in points]
    breakevens: Dict[str, Any] = {}
    for arm in ("local_paged_kv", "host_dma_kv", "ici_kv", "eth_25g_kv"):
        if arm == "ici_kv" and not has_ici:
            breakevens[arm] = {
                "status": "unavailable_single_chip",
                "discrete_tokens": None,
                "interpolated_tokens": None,
                "fetch_wins_at_start": False,
                "fetch_wins_at_end": False,
                "transitions": [],
                "infeasible_points": len(points),
            }
        else:
            breakevens[arm] = find_breakeven_prefix(lengths, recomp, [p[f"{arm}_us_per_tok"] for p in points])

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
    """Emit a fail-closed T0 freesilicon.bench-packet.v1 JSON from a live edge silicon report."""
    if edge_report.get("mock_mode") is not False:
        raise ValueError("edge_report.mock_mode must be explicitly false to emit a live bench packet")
    if edge_report.get("require_hw") is not True:
        raise ValueError("edge_report.require_hw must be explicitly true to emit a live bench packet")

    neg = edge_report.get("negative_control")
    if isinstance(neg, Mapping) and neg.get("executed") is True:
        if neg.get("accelerator_disabled_delta_observed") is not True:
            raise ValueError("negative_control was executed but failed to observe accelerator-disabled delta")

    points = edge_report.get("points") or []
    if not points:
        raise ValueError("edge_report.points must be non-empty to build a bench packet")

    total_hw_us = 0
    total_tiles = 0
    total_fb = 0
    for idx, p in enumerate(points):
        for req_key in ("hw_us", "tiles_dispatched", "fallback_ops", "ops_dispatched"):
            val = p.get(req_key)
            if not isinstance(val, int) or isinstance(val, bool):
                raise ValueError(f"points[{idx}].{req_key} must be an integer")
        if p["hw_us"] <= 0 or p["tiles_dispatched"] <= 0 or p["ops_dispatched"] <= 0:
            raise ValueError(
                f"points[{idx}] lacks live silicon engagement "
                f"(hw_us={p['hw_us']}, tiles={p['tiles_dispatched']}, ops={p['ops_dispatched']})"
            )
        if p["fallback_ops"] != 0:
            raise ValueError(f"points[{idx}] recorded fallback_ops={p['fallback_ops']} under require_hw=true")
        total_hw_us += p["hw_us"]
        total_tiles += p["tiles_dispatched"]
        total_fb += p["fallback_ops"]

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
            "offload_pct": 100.0,
            "require_hw": True,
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
    if model.analytical_only:
        raise ValueError(
            f"Preset {model_key!r} is analytical-only (no quantized W8A16 kernel in --mode jax-tpu); "
            "select 'qwen2.5-1.5b', 'llama-3-8b', or 'qwen3-32b'."
        )

    if dry_run:
        return {
            "schema": "freetpu.kv_breakeven.jax.v1",
            "mode": "dry_run",
            "spend_usd": 0.0,
            "model": model.name,
            "q_dim": model.q_dim,
            "kv_dim": model.kv_dim,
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

    hbm_limit_bytes = resolve_tpu_hbm_limit_bytes(devices[0])
    kv_b = model.kv_bytes_per_tok
    q_dim = model.q_dim
    kv_dim = model.kv_dim
    gqa_group = max(1, model.n_heads // model.n_kv_heads)
    page_tokens = 16

    key = jax.random.PRNGKey(0)
    w_q = jax.random.normal(key, (model.d_model, q_dim), dtype=jnp.bfloat16)
    w_k = jax.random.normal(key, (model.d_model, kv_dim), dtype=jnp.bfloat16)
    w_v = jax.random.normal(key, (model.d_model, kv_dim), dtype=jnp.bfloat16)
    w_o = jax.random.normal(key, (q_dim, model.d_model), dtype=jnp.bfloat16)
    w_gate = jax.random.normal(key, (model.d_model, model.d_ff), dtype=jnp.bfloat16)
    w_up = jax.random.normal(key, (model.d_model, model.d_ff), dtype=jnp.bfloat16)
    w_down = jax.random.normal(key, (model.d_ff, model.d_model), dtype=jnp.bfloat16)
    for w in (w_q, w_k, w_v, w_o, w_gate, w_up, w_down):
        w.block_until_ready()

    inv_sqrt_d = jnp.asarray(1.0 / math.sqrt(model.d_head), dtype=jnp.float32)

    @jax.jit
    def one_layer_prefill(x, wq, wk, wv, wo, wgate, wup, wdown, causal_mask):
        seq_len = x.shape[0]
        q = jax.lax.dot_general(x, wq, (((1,), (0,)), ((), ())))
        k = jax.lax.dot_general(x, wk, (((1,), (0,)), ((), ())))
        v = jax.lax.dot_general(x, wv, (((1,), (0,)), ((), ())))

        q_h = jnp.transpose(q.reshape(seq_len, model.n_heads, model.d_head), (1, 0, 2))
        k_h = jnp.repeat(
            jnp.transpose(k.reshape(seq_len, model.n_kv_heads, model.d_head), (1, 0, 2)),
            gqa_group,
            axis=0,
        )
        v_h = jnp.repeat(
            jnp.transpose(v.reshape(seq_len, model.n_kv_heads, model.d_head), (1, 0, 2)),
            gqa_group,
            axis=0,
        )

        scores = jnp.einsum("hqd,hkd->hqk", q_h.astype(jnp.float32), k_h.astype(jnp.float32)) * inv_sqrt_d
        scores = jnp.where(causal_mask[None, :, :], scores, -1e9)
        probs = jax.nn.softmax(scores, axis=-1).astype(jnp.bfloat16)
        attn_out = jnp.transpose(jnp.einsum("hqk,hkd->hqd", probs, v_h), (1, 0, 2)).reshape(
            seq_len, q_dim
        )

        o = jax.lax.dot_general(attn_out, wo, (((1,), (0,)), ((), ())))
        gate = jax.nn.silu(jax.lax.dot_general(o, wgate, (((1,), (0,)), ((), ()))))
        up = jax.lax.dot_general(o, wup, (((1,), (0,)), ((), ())))
        return jax.lax.dot_general(gate * up, wdown, (((1,), (0,)), ((), ())))

    @jax.jit
    def paged_kv_gather(pool, page_idx):
        return jnp.take(pool, page_idx, axis=0)

    points: List[Dict[str, Any]] = []
    for L in lengths:
        est_bytes = estimate_jax_step_bytes(model, L)
        if est_bytes > int(hbm_limit_bytes * 0.85):
            points.append({
                "prefix_len": int(L),
                "hbm_feasible": False,
                "estimated_hbm_gib": round(est_bytes / (1024**3), 2),
                "recompute_us_per_tok": None,
                "local_paged_kv_us_per_tok": None,
                "host_dma_kv_us_per_tok": None,
            })
            continue

        x = jax.random.normal(key, (L, model.d_model), dtype=jnp.bfloat16)
        causal_mask = jnp.tril(jnp.ones((L, L), dtype=jnp.bool_))
        x.block_until_ready()
        causal_mask.block_until_ready()
        one_layer_prefill(x, w_q, w_k, w_v, w_o, w_gate, w_up, w_down, causal_mask).block_until_ready()
        rec_times: List[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            one_layer_prefill(x, w_q, w_k, w_v, w_o, w_gate, w_up, w_down, causal_mask).block_until_ready()
            rec_times.append(((time.perf_counter() - t0) * 1e6 * model.n_layers) / L)

        n_pages = max(1, (L + page_tokens - 1) // page_tokens)
        kv_pool = jax.random.normal(key, (n_pages, page_tokens, kv_b // 2), dtype=jnp.bfloat16)
        perm = jnp.array(np.random.default_rng(42).permutation(n_pages), dtype=jnp.int32)
        kv_pool.block_until_ready()
        paged_kv_gather(kv_pool, perm).block_until_ready()
        paged_times: List[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            paged_kv_gather(kv_pool, perm).block_until_ready()
            paged_times.append(((time.perf_counter() - t0) * 1e6) / L)

        host_kv = np.ones((L, kv_b // 2), dtype=np.uint16)
        jax.device_put(host_kv, devices[0]).block_until_ready()
        dma_times: List[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            jax.device_put(host_kv, devices[0]).block_until_ready()
            dma_times.append(((time.perf_counter() - t0) * 1e6) / L)

        points.append({
            "prefix_len": int(L),
            "hbm_feasible": True,
            "estimated_hbm_gib": round(est_bytes / (1024**3), 2),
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
        lines.append(f"### Measured Edge Silicon (`rango` Tensor G5 `buenos_a0`, {m.get('name', 'Qwen2.5-1.5B')}, `mock={str(edge_report.get('mock_mode', False)).lower()}`, `pm={edge_report.get('perf_mode', 5)}`)")
        lines.append("")
        lines.append("| Prefix `L` | 1L-Surrogate Recompute (`us/tok`) | Host Paged DMA-BUF Gather (`us/tok`) | Host-DRAM DMA + Mapped Consumer (`us/tok`) | TCP Loopback (`us/tok`) | Modeled 5G NCM (`us/tok`) | HW `us` | Tiles |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for p in edge_report.get("points", []):
            gather_val = p.get("host_paged_dmabuf_gather_us_per_tok", p.get("local_paged_kv_us_per_tok", 0.0))
            lines.append(
                f"| {p['prefix_len']} | {p['recompute_us_per_tok']:.2f} | {gather_val:.2f} | "
                f"{p['host_dma_kv_us_per_tok']:.2f} | {p['net_tcp_kv_us_per_tok']:.2f} | "
                f"{p['modeled_ncm_5g_us_per_tok']:.2f} | {p['hw_us']} | {p['tiles_dispatched']} |"
            )
        lines.append("")

    for rep in analytical_reports:
        chip = rep["chip"]
        mod = rep["model"]
        lines.append(f"### Target Architecture (Gated) — Analytical Public-Spec (`{chip['sku']}`, `{mod['name']}`, `{mod['kv_bytes_per_tok']:,} B/tok`)")
        lines.append("")
        lines.append("| Prefix `L` | HBM Used/Cap (`GiB`) | Recompute (`us/tok`) | Local HBM Paged-KV (`us/tok`) | Host-DRAM DMA (`us/tok`) | Intra-Slice ICI (`us/tok`) | Host-NIC 25GbE (`us/tok`) |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for p in rep["points"]:
            hbm_s = f"{p['hbm_used_gib_per_chip']:.2f}/{p['hbm_budget_gib_per_chip']:.2f}"
            if not p["hbm_feasible"]:
                lines.append(f"| {p['prefix_len']} | {hbm_s} | OOM | OOM | OOM | OOM | OOM |")
            else:
                ici_s = f"{p['ici_kv_us_per_tok']:.2f}" if p["ici_kv_us_per_tok"] is not None else "N/A (1 chip)"
                lines.append(
                    f"| {p['prefix_len']} | {hbm_s} | {p['recompute_us_per_tok']:.2f} | {p['local_paged_kv_us_per_tok']:.2f} | "
                    f"{p['host_dma_kv_us_per_tok']:.2f} | {ici_s} | {p['eth_25g_kv_us_per_tok']:.2f} |"
                )
        lines.append("")
        for arm, be in rep["breakeven"].items():
            lines.append(f"- Breakeven `{arm}`: `{be['status']}` (discrete={be['discrete_tokens']}, interp={be['interpolated_tokens']}, infeasible_pts={be['infeasible_points']})")
        lines.append("")
    return "\n".join(lines)


def run_self_test() -> int:
    be_cross = find_breakeven_prefix([128, 256, 512, 1024], [10.0, 20.0, 40.0, 80.0], [50.0, 25.0, 12.5, 6.25])
    assert be_cross["status"] == "crossing" and be_cross["discrete_tokens"] == 512

    be_always = find_breakeven_prefix([128, 256], [20.0, 40.0], [5.0, 4.0])
    assert be_always["status"] == "always_fetch" and be_always["discrete_tokens"] == 128

    be_never = find_breakeven_prefix([128, 256], [5.0, 10.0], [50.0, 25.0])
    assert be_never["status"] == "never_fetch" and be_never["discrete_tokens"] is None

    be_infeasible = find_breakeven_prefix([128, 256], [None, None], [None, None])
    assert be_infeasible["status"] == "infeasible" and be_infeasible["infeasible_points"] == 2

    q32 = MODEL_PROFILES["qwen3-32b"]
    assert q32.q_dim == 8192 and q32.d_model == 5120 and q32.kv_dim == 1024
    assert estimate_jax_step_bytes(MODEL_PROFILES["llama-3-8b"], 32768) > 150 * (1024**3)

    v5e_bf16 = compute_analytical_sweep(CLOUD_TPU_SPECS["v5e-1"], MODEL_PROFILES["llama-3-8b"])
    for arm in ("local_paged_kv", "host_dma_kv", "ici_kv", "eth_25g_kv"):
        assert v5e_bf16["breakeven"][arm]["status"] in ("infeasible", "unavailable_single_chip")

    v5e_w8 = compute_analytical_sweep(CLOUD_TPU_SPECS["v5e-1"], MODEL_PROFILES["llama-3-8b-w8a16"])
    assert v5e_w8["breakeven"]["local_paged_kv"]["status"] == "always_fetch"
    assert v5e_w8["breakeven"]["ici_kv"]["status"] == "unavailable_single_chip"
    assert v5e_w8["points"][0]["ici_kv_us_per_tok"] is None

    v6e8 = compute_analytical_sweep(CLOUD_TPU_SPECS["v6e-8"], MODEL_PROFILES["llama-3-8b"])
    assert v6e8["breakeven"]["ici_kv"]["status"] == "always_fetch"

    fake_edge = {
        "mock_mode": False,
        "require_hw": True,
        "repeats": 3,
        "model": {"name": "Qwen2.5-1.5B"},
        "negative_control": {"executed": True, "accelerator_disabled_delta_observed": True},
        "points": [{"prefix_len": 128, "hw_us": 15000, "tiles_dispatched": 48, "fallback_ops": 0, "ops_dispatched": 4}],
        "breakeven": [{"arm": "host_paged_dmabuf_gather", "status": "always_fetch", "discrete_tokens": 128}],
    }
    pkt = build_bench_packet_from_edge_report(fake_edge, commit_sha="deadbeef")
    assert pkt["schema"] == "freesilicon.bench-packet.v1"
    assert pkt["engagement"]["require_hw"] is True and pkt["engagement"]["offload_pct"] == 100.0

    dry = run_jax_tpu_sweep("qwen3-32b", DEFAULT_PREFIX_LENGTHS, repeats=3, dry_run=True)
    assert dry["spend_usd"] == 0.0 and dry["q_dim"] == 8192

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
