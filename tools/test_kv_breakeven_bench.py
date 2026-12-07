#!/usr/bin/env python3
"""Unit tests for tools/kv_breakeven_bench.py (100% offline, zero spend)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kv_breakeven_bench as kvb  # noqa: E402


class _FakeDevice:
    def __init__(self, kind: str, stats: object) -> None:
        self.device_kind = kind
        self._stats = stats

    def memory_stats(self) -> object:
        return self._stats


class TestKvBreakevenBench(unittest.TestCase):
    def test_breakeven_crossing_and_edges(self) -> None:
        be = kvb.find_breakeven_prefix(
            [128, 256, 512, 1024],
            [10.0, 20.0, 40.0, 80.0],
            [60.0, 30.0, 15.0, 7.5],
        )
        self.assertEqual(be["status"], "crossing")
        self.assertEqual(be["discrete_tokens"], 512)
        self.assertGreater(be["interpolated_tokens"], 256.0)
        self.assertLess(be["interpolated_tokens"], 512.0)

        always = kvb.find_breakeven_prefix([128, 256], [40.0, 80.0], [5.0, 4.0])
        self.assertEqual(always["status"], "always_fetch")
        self.assertEqual(always["discrete_tokens"], 128)

        never = kvb.find_breakeven_prefix([128, 256], [5.0, 10.0], [80.0, 40.0])
        self.assertEqual(never["status"], "never_fetch")
        self.assertIsNone(never["discrete_tokens"])

        inf = kvb.find_breakeven_prefix([128, 256], [None, None], [None, None])
        self.assertEqual(inf["status"], "infeasible")
        self.assertEqual(inf["infeasible_points"], 2)

    def test_non_monotonic_u_curve_reports_both_transitions(self) -> None:
        be = kvb.find_breakeven_prefix(
            [128, 512, 4096, 32768],
            [90.0, 25.0, 30.0, 60.0],
            [46.0, 45.6, 45.5, 45.5],
        )
        self.assertEqual(be["status"], "crossing")
        self.assertEqual(len(be["transitions"]), 2)
        self.assertEqual(be["transitions"][0]["direction"], "recompute_wins_above")
        self.assertEqual(be["transitions"][1]["direction"], "fetch_wins_above")

    def test_qwen3_32b_dims_oom_guard_and_jax_preset_rejection(self) -> None:
        q32 = kvb.MODEL_PROFILES["qwen3-32b"]
        self.assertEqual(q32.q_dim, 8192)
        self.assertEqual(q32.d_model, 5120)
        self.assertEqual(q32.kv_dim, 1024)
        self.assertGreater(kvb.estimate_jax_step_bytes(kvb.MODEL_PROFILES["llama-3-8b"], 32768), 150 * (1024**3))
        with self.assertRaises(ValueError):
            kvb.run_jax_tpu_sweep("llama-3-8b-w8a16", [128], repeats=1, dry_run=True)

    def test_memory_stats_none_and_fallback(self) -> None:
        self.assertEqual(kvb.resolve_tpu_hbm_limit_bytes(_FakeDevice("TPU v6 lite", None)), 32 * (1024**3))
        self.assertEqual(kvb.resolve_tpu_hbm_limit_bytes(_FakeDevice("TPU v5 lite", {})), 16 * (1024**3))
        with self.assertRaises(RuntimeError):
            kvb.resolve_tpu_hbm_limit_bytes(_FakeDevice("Unknown TPU", None))

    def test_analytical_hbm_and_single_chip_ici_unavailable(self) -> None:
        v5e_bf16 = kvb.compute_analytical_sweep(kvb.CLOUD_TPU_SPECS["v5e-1"], kvb.MODEL_PROFILES["llama-3-8b"])
        for arm in ("local_paged_kv", "host_dma_kv", "eth_25g_kv"):
            self.assertEqual(v5e_bf16["breakeven"][arm]["status"], "infeasible")
        self.assertEqual(v5e_bf16["breakeven"]["ici_kv"]["status"], "unavailable_single_chip")

        for sku in ("v5e-1", "v6e-1"):
            rep = kvb.compute_analytical_sweep(kvb.CLOUD_TPU_SPECS[sku], kvb.MODEL_PROFILES["llama-3-8b-w8a16"])
            self.assertEqual(rep["breakeven"]["ici_kv"]["status"], "unavailable_single_chip")
            for p in rep["points"]:
                self.assertIsNone(p["ici_kv_us_per_tok"])

        v6e8 = kvb.compute_analytical_sweep(kvb.CLOUD_TPU_SPECS["v6e-8"], kvb.MODEL_PROFILES["llama-3-8b-w8a16"])
        self.assertEqual(v6e8["breakeven"]["ici_kv"]["status"], "always_fetch")

    def test_packet_builder_fails_closed_on_contradictions_and_neg_ctrl(self) -> None:
        base_pt = {"hw_us": 100, "tiles_dispatched": 4, "fallback_ops": 0, "ops_dispatched": 4}
        with self.assertRaises(ValueError):
            kvb.build_bench_packet_from_edge_report({"mock_mode": False, "require_hw": True, "points": []}, commit_sha="abc")
        with self.assertRaises(ValueError):
            kvb.build_bench_packet_from_edge_report({"mock_mode": True, "require_hw": True, "points": [base_pt]}, commit_sha="abc")
        with self.assertRaises(ValueError):
            kvb.build_bench_packet_from_edge_report({"mock_mode": False, "require_hw": False, "points": [base_pt]}, commit_sha="abc")
        with self.assertRaises(ValueError):
            kvb.build_bench_packet_from_edge_report(
                {"mock_mode": False, "require_hw": True, "points": [{"hw_us": 100, "tiles_dispatched": 4, "fallback_ops": 1, "ops_dispatched": 4}]},
                commit_sha="abc",
            )
        with self.assertRaises(ValueError):
            kvb.build_bench_packet_from_edge_report(
                {"mock_mode": False, "require_hw": True, "points": [{"hw_us": 100, "tiles_dispatched": 4}]},
                commit_sha="abc",
            )
        with self.assertRaises(ValueError):
            kvb.build_bench_packet_from_edge_report(
                {
                    "mock_mode": False,
                    "require_hw": True,
                    "negative_control": {"executed": True, "accelerator_disabled_delta_observed": False},
                    "points": [base_pt],
                },
                commit_sha="abc",
            )

    def test_cli_edge_import_and_packet_emission(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            edge_json = tmp / "edge.json"
            pkt_json = tmp / "pkt.json"
            edge_json.write_text(
                json.dumps({
                    "schema": "freetpu.kv_breakeven.v1",
                    "mock_mode": False,
                    "require_hw": True,
                    "repeats": 3,
                    "model": {"name": "Qwen2.5-1.5B", "kv_bytes_per_tok": 28672},
                    "negative_control": {"executed": True, "accelerator_disabled_delta_observed": True},
                    "points": [
                        {
                            "prefix_len": 128,
                            "recompute_us_per_tok": 6800.0,
                            "host_paged_dmabuf_gather_us_per_tok": 2.1,
                            "host_dma_kv_us_per_tok": 5.0,
                            "net_tcp_kv_us_per_tok": 11.0,
                            "modeled_ncm_5g_us_per_tok": 69.0,
                            "hw_us": 15000,
                            "tiles_dispatched": 48,
                            "fallback_ops": 0,
                            "ops_dispatched": 4,
                        }
                    ],
                    "breakeven": [],
                }),
                encoding="utf-8",
            )
            res = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve().parent / "kv_breakeven_bench.py"),
                    "--mode",
                    "edge-import",
                    "--edge-json",
                    str(edge_json),
                    "--bench-packet-out",
                    str(pkt_json),
                    "--commit-sha",
                    "abc1234",
                    "--markdown",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Host Paged DMA-BUF Gather", res.stdout)
            pkt = json.loads(pkt_json.read_text(encoding="utf-8"))
            self.assertEqual(pkt["schema"], "freesilicon.bench-packet.v1")
            self.assertTrue(pkt["engagement"]["require_hw"])
            self.assertEqual(pkt["engagement"]["hw_us"], 15000)
            self.assertEqual(pkt["engagement"]["tiles"], 48)


if __name__ == "__main__":
    unittest.main()
