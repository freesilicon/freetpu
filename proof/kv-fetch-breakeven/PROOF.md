# Recompute vs. KV-Fetch Breakeven Benchmark Proof (`freesilicon/freetpu#44`)

- **Base Commit:** `8a95d47633fb718c546b5b502943edae24143087` (`origin/main`)
- **Bench Packet Stamp (`T0`):** `[BENCH-OK tier=T0 backend=freetpu commit=8a95d47633fb hw_us=257334 offload_pct=100.0]`
- **Artifacts:**
  - [`artifacts/rango_qwen25_15b.json`](artifacts/rango_qwen25_15b.json) — Live Tensor G5 (`rango`) `/dev/edgetpu-soc` measurement (`mock=false`, `pm=5`, `repeats=3`)
  - [`artifacts/analytical_v5e_v6e_llama3_8b.json`](artifacts/analytical_v5e_v6e_llama3_8b.json) — Analytical `v5e-1` / `v6e-1` public-spec comparison + combined suite JSON
  - [`artifacts/bench_packet_t0.json`](artifacts/bench_packet_t0.json) — `freesilicon.bench-packet.v1` `T0` packet validated by `verify_bench_packet.py`

---

## 1. Live Edge Silicon Proof (`rango` — Pixel 10 Pro Fold, Tensor G5 `buenos_a0`)

- **Target Environment:** `Linux omamobile 7.3.0-rc6-omamobile-push1 #1 SMP PREEMPT Thu Dec 3 11:20:36 EST 2026 aarch64` (Alpine Linux v3.24, `/dev/edgetpu-soc` `laguna-mainline` iface `1.4`, `16` VII credits, `fw=1.1`, `/dev/dma_heap/system`, local `/lib/firmware/google/dive_interp_rv64.bin`).
- **Build & Execution Commands:**
  ```bash
  # Cross-compile clean-room static ARM64 Linux binary
  zig c++ -target aarch64-linux-musl -O2 -std=c++17 -fno-exceptions -fno-rtti \
    -DFREETPU_WITH_FREETILE=1 -DFREETPU_FREETILE_DEFAULT_ON_VAL=0 \
    -Ilibfreetpu/include -Ilibfreetpu/src -Ifreetile/include -Idocs/baremetal-vii -Idocs/kernel-abi \
    libfreetpu/src/*.cpp freetile/src/tile_ir.cpp freetile/src/buenos_emitter.cpp \
    libfreetpu/tests/freetpu_kv_breakeven.cpp -lm -lpthread -o freetpu_kv_breakeven

  # Execute on rango with fail-closed --require-hw and --negative-control
  ./freetpu_kv_breakeven --preset qwen2.5-1.5b --repeats 3 --perf-mode 5 \
    --require-hw --negative-control --json-out rango_qwen25_15b.json
  ```
- **Same-Run Silicon Engagement & Negative Control:**
  - `mock_mode = false`, `fallback_ops = 0` across all 9 prefix lengths (`128..32768`), total `hw_us = 257,334`, total `tiles = 816`, `pack_us = 0` after one-time `134,242.7 µs` prepack (`freetpu_gemm_prepack_quant_batch`).
  - Negative control (`16×1536×1536` `O` projection): TPU `wall_us = 571.6 µs` vs. `mock_mode=1` CPU `4,571.1 µs` (`accelerator_disabled_delta_observed = true`, `8.0×` speedup).
  - Phase timers at `L=32768` (`wall_us = 40,986`): `hash_us=77`, `pack_us=0`, `dma_sync_us=843`, `submit_us=802`, `wait_us=32,051`, `dequant_us=8,457`, `hw_us=30,244`.

### Measured `Qwen2.5-1.5B` (`28,672 B/tok` KV, BF16) Results on `rango`

| Prefix `L` | Recompute MXU+Attn (`µs/tok`) | MXU Proj (`µs/tok`) | Causal Attn (`µs/tok`) | Local Paged-KV (`µs/tok`) | Host-DRAM DMA (`µs/tok`) | TCP Loopback (`µs/tok`) | Modeled 5G NCM (`µs/tok`) | HW `µs` | Tiles |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 6,843.81 | 4,871.24 | 1,972.57 | 2.10 | 4.98 | 11.01 | 68.98 | 15,166 | 48 |
| 256 | 9,913.98 | 4,970.24 | 4,943.74 | 2.29 | 4.32 | 16.14 | 63.16 | 30,330 | 96 |
| 512 | 21,768.31 | 5,264.72 | 16,503.59 | 3.11 | 5.93 | 16.85 | 60.25 | 30,267 | 96 |
| 1024 | 53,759.54 | 5,964.65 | 47,707.74 | 4.21 | 7.57 | 15.79 | 58.80 | 30,229 | 96 |
| 2048 | 101,160.60 | 6,063.42 | 95,097.18 | 4.18 | 6.56 | 14.96 | 58.07 | 30,267 | 96 |
| 4096 | 252,354.50 | 6,664.48 | 245,680.85 | 4.00 | 5.28 | 14.29 | 57.71 | 30,277 | 96 |
| 8192 | 469,933.50 | 6,671.86 | 463,261.64 | 2.93 | 3.75 | 11.17 | 57.53 | 30,267 | 96 |
| 16384 | 532,160.68 | 5,643.64 | 526,517.04 | 1.85 | 3.14 | 4.07 | 57.44 | 30,287 | 96 |
| 32768 | 566,937.77 | 5,426.75 | 561,511.02 | 1.71 | 3.10 | 2.70 | 57.39 | 30,244 | 96 |

**Edge Silicon Breakeven Verdict (`rango`):**
- `local_paged_kv`: **Always fetch (`<= 128` tokens)** — `1.71–4.21 µs/tok` vs `6,844–566,938 µs/tok` recompute.
- `host_dma_kv`: **Always fetch (`<= 128` tokens)** — `3.10–7.57 µs/tok`.
- `net_tcp_kv` (loopback): **Always fetch (`<= 128` tokens)** — `2.70–16.85 µs/tok`.
- `modeled_ncm_5g` (`1.49 ms` RTT + `500 MB/s` effective 5 Gbps USB-C CDC-NCM per [`docs/TRACK_A_DUAL_PIXEL_CLUSTER.md`](../../docs/TRACK_A_DUAL_PIXEL_CLUSTER.md)): **Always fetch (`<= 128` tokens)** — `57.39–68.98 µs/tok`.

> Note: On Tensor G5, MXU throughput (`~0.5–1.0 TOPS` scale) is compute-bound relative to LPDDR5x / USB-C NCM bandwidth, so KV-fetch wins across the entire `128..32768` range.

---

## 2. Analytical Cloud TPU `v5e-1` / `v6e-1` Tables — Target Architecture (Gated, `$0` Spend)

> **Scope & Transport Precision:** Cloud TPU serving targets below are **Target Architecture (Gated)** pending live `freesilicon-benchmark-contract.md` gates (analytical public specs only; no paid Cloud TPU runtimes spun). **ICI** measurements/models apply strictly to **intra-slice** chip-to-chip transfer (`SparseCore` is compute/gather for paged-KV indexing, not a transport). Because GCE preempts *entire TPU slices*, Spot preemption KV evacuation to a standby slice must traverse **host NICs / Host-DRAM** (`eth_25g_kv` / `host_dma_kv`) with fenced epoch IDs, never intra-slice ICI.

Derived deterministically by `tools/kv_breakeven_bench.py --mode analytical --tpu all --model llama-3-8b --markdown` using published Google Cloud TPU `v5e` (`197 TFLOP/s` BF16, `819 GB/s` HBM, `400 Gbps` intra-slice ICI) and `v6e` (`918 TFLOP/s` BF16 spec + [`proof/cloud-tpu-v6e8/PROOF.md`](../cloud-tpu-v6e8/PROOF.md) measured `1,335.25 GB/s` HBM triad) specifications for `Llama-3-8B` (`131,072 B/tok` BF16 KV, `~16.06 GB` BF16 weights):

### `v5e-1` (`TPU v5 lite`, Analytical Public Spec)

| Prefix `L` | Recompute (`µs/tok`) | Local HBM Paged-KV (`µs/tok`) | Host-DRAM DMA (`µs/tok`) | ICI (`µs/tok`) | 25GbE (`µs/tok`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 182.12 | 0.54 | 9.13 | 3.55 | 46.25 |
| 256 | 130.51 | 0.36 | 8.66 | 3.41 | 45.88 |
| 512 | 131.13 | 0.28 | 8.43 | 3.35 | 45.70 |
| 1024 | 132.90 | 0.23 | 8.31 | 3.31 | 45.60 |
| 2048 | 136.70 | 0.21 | 8.25 | 3.29 | 45.56 |
| 4096 | 144.45 | 0.20 | 8.22 | 3.29 | 45.53 |
| 8192 | 160.00 | 0.19 | 8.21 | 3.28 | 45.52 |
| 16384 | 191.13 | 0.19 | 8.20 | 3.28 | 45.52 |
| 32768 | 253.42 | 0.19 | 8.20 | 3.28 | 45.51 |

- Breakevens (`v5e-1`): `local_paged_kv`, `host_dma_kv`, `ici_kv`, `eth_25g_kv` all `always_fetch` (`<= 128` tokens).

### `v6e-1` (`TPU v6 lite` Trillium, Analytical Public Spec + Measured HBM Triad)

| Prefix `L` | Recompute (`µs/tok`) | Local HBM Paged-KV (`µs/tok`) | Host-DRAM DMA (`µs/tok`) | ICI (`µs/tok`) | 25GbE (`µs/tok`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 111.75 | 0.43 | 4.88 | 1.51 | 46.25 |
| 256 | 56.03 | 0.27 | 4.49 | 1.41 | 45.88 |
| 512 | 28.33 | 0.19 | 4.29 | 1.36 | 45.70 |
| 1024 | 26.32 | 0.15 | 4.19 | 1.33 | 45.60 |
| 2048 | 27.08 | 0.14 | 4.14 | 1.32 | 45.56 |
| 4096 | 28.72 | 0.12 | 4.12 | 1.32 | 45.53 |
| 8192 | 32.04 | 0.12 | 4.11 | 1.31 | 45.52 |
| 16384 | 38.72 | 0.12 | 4.10 | 1.31 | 45.52 |
| 32768 | 52.08 | 0.12 | 4.10 | 1.31 | 45.51 |

- Breakevens (`v6e-1`):
  - `local_paged_kv`: `always_fetch` (`<= 128` tokens)
  - `host_dma_kv`: `always_fetch` (`<= 128` tokens)
  - `ici_kv`: `always_fetch` (`<= 128` tokens)
  - `eth_25g_kv`: **non-monotonic U-curve crossing** — fetch wins at `L=128..256` (weight-read bound recompute `56–112 µs/tok`), **MXU recompute wins at `L=512..16384`** (`26.3–38.7 µs/tok < 45.5 µs/tok`), and **KV-fetch crosses back to beat recompute at `L* ≈ 24,717` tokens (`32,768` discrete)** as `O(L²)` attention overtakes 25GbE transfer bandwidth.

---

## 3. Offline Verification & Ready-to-Run Cloud TPU Harness (`$0` Spend)

```bash
# CMake + CTest (includes freetpu_kv_breakeven_mock --smoke --negative-control)
cmake -S libfreetpu -B build-cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake -j
ctest --test-dir build-cmake --output-on-failure

# Python harness self-tests & unit tests (100% offline, $0 spend)
python3 tools/kv_breakeven_bench.py --self-test
python3 tools/test_kv_breakeven_bench.py -v
python3 tools/kv_breakeven_bench.py --mode jax-tpu --dry-run
```
