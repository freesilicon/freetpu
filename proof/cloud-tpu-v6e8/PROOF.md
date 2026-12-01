# Cloud TPU `v6e-8` (Trillium) Historical Baseline Proof Packet (`2026-11-22`)

- **Tracking & scope (`Refs #3`, `Refs #16`, `Refs #44` — closes no issues):** [freesilicon/freetpu#3](https://github.com/freesilicon/freetpu/issues/3) ([posted summary comment](https://github.com/freesilicon/freetpu/issues/3#issuecomment-7080992844)), [freesilicon/freetpu#16](https://github.com/freesilicon/freetpu/issues/16) (Phase 0 Google-stack comparator), and [freesilicon/freetpu#44](https://github.com/freesilicon/freetpu/issues/44) (Trillium `v6e-8` baseline serving & compiler-cliff evidence).
- **Baseline Capture Status (`2026-11-22`):** **Historical Google-stack baseline captured on Cloud TPU `v6e-8` hardware** (`8 × TPU v6 lite`). Directly recorded capture fields: `Linux-x86_64`, host `jax 0.6.2` ([`04_bench_v6e8.json`](artifacts/04_bench_v6e8.json), [`04_v6e8_8chip_fp8_hbm.json`](artifacts/04_v6e8_8chip_fp8_hbm.json)), container `jax 0.11.2` ([`02_tpu_cdi_container_jax.txt`](artifacts/02_tpu_cdi_container_jax.txt)), and `vllm/vllm-tpu:latest` resolved at capture time to `v0.33.0rc1.dev430+g7b77ed581` with `TMPFS` `927.46 GiB` available RAM ([`06_bracket3_root_causes.txt`](artifacts/06_bracket3_root_causes.txt)). Operator-recorded host environment details not emitted inside the saved artifacts: `2×4` topology, Ubuntu 22.04 x86_64 kernel `6.8.0-1015-gcp`, Docker `27.3.1`, and `1.4 TiB` host RAM.
- **Phase 2 & Subsequent Mainline Context:** At capture time (`2026-11-22`), **Ironwood (`tpu7x-standard-4t`, 4 chips / `768 GiB` HBM3e)** quota (`TPUS-PER-TPU-FAMILY` `tpu_family=tpu7x` + `PREEMPTIBLE-TPU7X`) was `WAITING_FOR_QUOTA`. On subsequent `main`, [`ops/tpu-cdi/`](../../ops/tpu-cdi/), [`ops/tpu-exporter/`](../../ops/tpu-exporter/), and [`router/freetpu_router.py`](../../router/freetpu_router.py) landed CDI `v1.1.0` opt-in plus `--network-mode isolated` / `--single-host-env` loopback coordinator options (PR `#24`) and the `_SSEReactor` router inflight-leak fix (PR `#22`). The prototype `bench/freetpu_bench.py` referenced below came from closed PR `#8` (`feat/freetpu-bench-playbooks`) and was **not** merged to `main` (current Cloud TPU benchmark tools on `main` live under [`tools/colab_tpu_bench.py`](../../tools/colab_tpu_bench.py) and [`experimental/cloud-tpu/`](../../experimental/cloud-tpu/)).

---

## 1. Hardware & VFIO Topology
- **PCI accelerators:** `8 × Google, Inc. Device [1ae0:006f]` (`TPU v6 lite` / `TPU v6e (Trillium)`), bound to `vfio-pci` across `0000:00:{0b..0e}.0` and `0000:80:{00..03}.0`, exposed via `/dev/vfio/{0..7}` + `/dev/vfio/vfio` (per [`artifacts/03_tpu_exporter_serving.prom`](artifacts/03_tpu_exporter_serving.prom) and [`artifacts/freetpu_cdi.json`](artifacts/freetpu_cdi.json); see Section 3 for the `/dev/vfio/1` vs `/dev/vfio/7` snapshot discrepancy on `0000:00:0e.0`).
- **Memory:** `256 GiB` HBM total (`8 × 34,359,738,368` B raw in `03_tpu_exporter_serving.prom` / `274,877,906,944` B in `06_serving_*.json`; JAX `hbm_bytes_limit = 33,550,233,600` B ≈ `31.25 GiB` usable per chip in `04_bench_v6e8.json`). Operator-recorded `1.4 TiB` host RAM (`927.46 GiB` `TMPFS` available RAM logged in `06_bracket3_root_causes.txt`).

---

## 2. CNCF CDI v0.6.0 (`ops/tpu-cdi`) Container Proof
- Generated CNCF CDI `v0.6.0` spec (`freetpu.dev/tpu`, 9 device entries: chips `0..7` + `all`, control node `10:196`, per-chip `/dev/vfio/{3,2,4,7,5,6,1,0}`): [`artifacts/freetpu_cdi.json`](artifacts/freetpu_cdi.json) (validator pass reported in the operator summary on `#3`, not saved as a separate validator output file).
- Container runtime output in [`artifacts/02_tpu_cdi_container_jax.txt`](artifacts/02_tpu_cdi_container_jax.txt) directly records the 9 VFIO nodes (`/dev/vfio/{0..7}` + `/dev/vfio/vfio`), `jax= 0.11.2`, `backend= tpu`, `count= 8`, `kind= TPU v6 lite`, and `cdi_matmul_sum= 512.0`. Per the operator launch report on `#3`, the container ran without `--privileged` (`vllm/vllm-tpu:latest` resolved to `v0.33.0rc1.dev430+g7b77ed581` in Bracket 3 logs; `...` denotes the omitted `512×512` `bfloat16` matmul command):
  ```bash
  docker run --rm \
    --device=freetpu.dev/tpu=all \
    --cap-add=IPC_LOCK \
    --ulimit memlock=-1:-1 \
    --net=host \
    --shm-size=16G \
    vllm/vllm-tpu:latest ...
  ```
- **Historical finding (`2026-11-22`, Docker bridge networking):** Operator-reported multi-chip `libtpu` coordinator initialization (`[::]:8353`) failed with `DEADLINE_EXCEEDED` on Docker's default bridge network, so the `2026-11-22` capture passed `--net=host` alongside CDI + `CAP_IPC_LOCK` + unlimited `memlock`. (Subsequent `main` PR `#24` added CDI `v1.1.0` opt-in and `--network-mode isolated` / `--single-host-env` loopback coordinator options; in current `ops/tpu-cdi/freetpu_cdi.py`, `docker-args` defaults to `isolated` and emits `--net=host` only with `--network-mode host`, independently of CDI version.)

---

## 3. Live `ops/tpu-exporter` Prometheus Telemetry
Two separate exporter capture files are preserved untouched under `artifacts/`:
- **Active serving scrape ([`artifacts/03_tpu_exporter_serving.prom`](artifacts/03_tpu_exporter_serving.prom)):** `0.093452 s` full 8-chip scrape (`device_id="0x006f"`, `generation="v6e"`), reporting `freetpu_tpu_devices_discovered 8`, `freetpu_tpu_health_status=1`, `freetpu_tpu_pci_enabled=1`, `freetpu_tpu_pid_telemetry_available=1`, `freetpu_tpu_active_pids=1` (`pid="49352"` across all 8 chips), and `freetpu_tpu_info_available 0` with `telemetry_source="sysfs-fallback"` (so live HBM usage and duty cycle were unavailable in this scrape). Maps chips `0..7` (`0000:00:{0b..0e}.0`, `0000:80:{00..03}.0`) to `/dev/vfio/{3,2,4,7,5,6,1,0}`, matching [`artifacts/freetpu_cdi.json`](artifacts/freetpu_cdi.json).
- **Separate `tpu-info` excerpt ([`artifacts/03_tpu_exporter_tpuinfo_ok.txt`](artifacts/03_tpu_exporter_tpuinfo_ok.txt)):** Truncated 10-line excerpt covering `chip="0"` through `chip="4"` only (no capture timestamp or boot ID), showing `freetpu_tpu_info_available 1` and `freetpu_tpu_pid_telemetry_available 1` (captured after `sudo pip3 install tpu-info` per the operator report).
- **VFIO index discrepancy across snapshots:** In `03_tpu_exporter_tpuinfo_ok.txt`, `chip="3"` (`pci_bdf="0000:00:0e.0"`) maps to `vfio_device="/dev/vfio/1"`, whereas both `03_tpu_exporter_serving.prom` and `freetpu_cdi.json` map `0000:00:0e.0` to `/dev/vfio/7` (and `0000:80:02.0` to `/dev/vfio/1`). Because `03_tpu_exporter_tpuinfo_ok.txt` lacks a timestamp or boot identifier, the difference between snapshots (e.g., separate VM/boot IOMMU numbering) is left explicitly documented and unresolved without modifying the raw capture files.

---

## 4. Compute & HBM Microbenchmarks (Prototype `bench/freetpu_bench.py` + 8-Chip Sweep)

- Raw outputs: [`artifacts/04_bench_v6e8.json`](artifacts/04_bench_v6e8.json) (timestamp `2026-11-22T05:27:56Z`), [`artifacts/04_bench_v6e8.md`](artifacts/04_bench_v6e8.md), [`artifacts/04_v6e8_8chip_fp8_hbm.json`](artifacts/04_v6e8_8chip_fp8_hbm.json) (no embedded timestamp).
- **Source provenance note:** The 1-chip `04_bench_v6e8.*` suite was produced by `bench/freetpu_bench.py` from closed prototype PR `#8` (`feat/freetpu-bench-playbooks`), which does **not** exist on `main`. Current Cloud TPU benchmark tooling on `main` lives in [`tools/colab_tpu_bench.py`](../../tools/colab_tpu_bench.py) and [`experimental/cloud-tpu/`](../../experimental/cloud-tpu/).

| Scope | Workload | Dtype | Median | Peak | Min / Timing Note |
| --- | --- | --- | ---: | ---: | --- |
| 1-chip | `gemm_bf16` (`1×64×32`) | `bf16` | — | — | `139.56 us` min (`145.88 us` med) |
| 1-chip | `gemm_bf16` (`8192³`) | `bf16` | `647.07 TFLOP/s` | **`651.03 TFLOP/s`** | `1,688.87 us` min (`1,699.21 us` med) |
| 1-chip | `gemm_int8` (`8192³`) | `int8` | `1,135.14 TOPS` | **`1,146.58 TOPS`** | `958.95 us` min (`968.61 us` med) |
| 1-chip | `fused_gemm_silu` (`4096³`) | `bf16+silu` | `435.68 TFLOP/s` | **`439.79 TFLOP/s`** | `312.51 us` min (`315.46 us` med) |
| 1-chip | `gemm_w8a16` (`4096³`) | `w8a16_bf16` | `366.04 TFLOP/s` | **`372.44 TFLOP/s`** | `369.02 us` min (`375.48 us` med) |
| 1-chip | `triad_bf16` (`1024 MiB` / `3072 MiB`) | `bf16` | `1,272.39 GB/s` | **`1,335.25 GB/s`** | `2,412.46 us` min (`2,531.64 us` med) |
| 8-chip | `8 × 4096³` matmul | `bf16` | `2,163.76 TFLOP/s` | **`2,413.06 TFLOP/s`** | `455.65 us` min (`508.15 us` med) |
| 8-chip | `8 × 4096³` FP8-input matmul (`float8_e4m3fn -> bf16` upcast) | `float8_e4m3fn->bf16` | `1,857.61 TFLOP/s` | **`1,946.90 TFLOP/s`** | `564.75 us` min (`591.90 us` med) |
| 8-chip | `8 × 4096³` matmul | `int8` | `2,731.84 TOPS` | **`2,934.46 TOPS`** | `374.69 us` min (`402.48 us` med) |
| 8-chip | `8 ×` HBM triad (`12.88 GB` traffic) | `bf16` | `4,591.76 GB/s` | **`4,667.68 GB/s`** | `2,760.45 us` min (`2,806.09 us` med) |

- **Rounding, FP8, and comms caveats:** In `04_bench_v6e8.json`, `triad_bf16` peak is `1335.245 GB/s` (rounded half-up to `1,335.25 GB/s` above; the scorecard summary in `04_bench_v6e8.md` line 10 displays `1335.24`). `04_v6e8_8chip_fp8_hbm.json` records `"dtype": "float8_e4m3fn->bf16"` (FP8 input upcast to `bf16`) with no XLA/HLO compiler lowering trace, so it establishes FP8-input (`e4m3fn -> bf16`) throughput rather than native FP8 hardware execution. In `04_bench_v6e8.json` / `04_bench_v6e8.md`, only the `LIVE RUN: TPU v6 lite (jax_tpu)` scorecard row is measured (the five other scorecard rows are `published-reference` comparators), and the `comms` suite targets host `tcp_loopback` (`127.0.0.1:37821`, `3.90 GB/s` peak, `20.595 us` 1-way median hop floor) rather than ICI chip-to-chip collectives.

---

## 5. `@freetpu.tile_kernel` Pallas/Mosaic Lowering & Float-Tolerance `cpu_ref` Parity

All 4 kernels (`64×512×512`, `block=64×512×512`) compiled via JAX `0.6.2` Pallas/Mosaic with `tpu_custom_call=True` (self-reported `mock: false` in the saved JSONs) and passed **float-tolerance parity checks** (`parity.cloud_tpu_pallas.ok: true`) against the NumPy `cpu_ref` baseline with nonzero BF16/W8A16 numerical residuals (`max_abs_err` from `7.63e-06` to `1.03e-02`, `nmse` from `2.41e-14` to `3.33e-05`). These JSON captures were generated by the prototype `examples/tile_dsl/{fused_gemm_silu,swiglu}.py` scripts from closed PR `#10` (`feat/freetpu-tile-dsl`), which do **not** exist on `main` (current `main` Tile IR / Mosaic code lives under [`freetile/`](../../freetile/)):

| Kernel | Dtype | `tpu_custom_call` | Median Elapsed (`hw_us`) | Min Elapsed (`min_hw_us`) | Max Abs Err | NMSE vs `cpu_ref` | Artifact |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `fused_matmul_silu` | `bf16` | `True` | `101.41 us` | `99.15 us` | `7.63e-06` | `2.41e-14` | [`05_tile_gemm_silu_bf16.json`](artifacts/05_tile_gemm_silu_bf16.json) |
| `fused_matmul_silu` | `w8a16` | `True` | `136.83 us` | `130.29 us` | `1.03e-02` | `1.05e-05` | [`05_tile_gemm_silu_w8a16.json`](artifacts/05_tile_gemm_silu_w8a16.json) |
| `swiglu` | `bf16` | `True` | `147.83 us` | `143.19 us` | `1.95e-03` | `1.56e-05` | [`05_tile_swiglu_bf16.json`](artifacts/05_tile_swiglu_bf16.json) |
| `swiglu` | `w8a16` | `True` | `153.47 us` | `141.30 us` | `1.62e-03` | `3.33e-05` | [`05_tile_swiglu_w8a16.json`](artifacts/05_tile_swiglu_w8a16.json) |

---

## 6. Historical Router Baseline: End-to-End `router/freetpu_router.py` (`v0.1.0`) + CDI `vllm/vllm-tpu:latest` Serving

Served OpenAI SSE traffic (`TP=8`; operator-recorded flags `max_tokens=128`, `max_model_len=4096`) through the initial `v0.1.0` `ThreadingHTTPServer` [`router/freetpu_router.py`](../../router/freetpu_router.py) prior to PR `#22`'s `_SSEReactor` fix (`28/28` HTTP `200`, `3,488` completion tokens per model in [`artifacts/06_router_metrics.prom`](artifacts/06_router_metrics.prom); see [`docs/router/vllm-tpu-v6e8-batch-scaling.md`](../../docs/router/vllm-tpu-v6e8-batch-scaling.md) for current router behavior):

| Model | Quant / Mode | 1-Stream Med TTFT | 1-Stream Decode | `c=8` Agg tok/s | `c=16` Agg tok/s | Spot `$ / 1M` (implied `~$6.48/hr`) | Flex `$ / 1M` (implied `~$10.80/hr`) | Artifact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Qwen/Qwen3-32B` | BF16 (`flax_nnx`, `TP=8`) | `17.99 ms` | `124.91 tok/s` | `883.29` | **`953.17`** | **`$1.89`** | **`$3.15`** | [`06_serving_bracket1_32b.json`](artifacts/06_serving_bracket1_32b.json) |
| `unsloth/Llama-3.3-70B-Instruct` | BF16 (`flax_nnx`, `TP=8`) | `31.09 ms` | `60.51 tok/s` | `463.60` | **`632.73`** | **`$2.84`** | **`$4.74`** | [`06_serving_bracket2_70b.json`](artifacts/06_serving_bracket2_70b.json) |

### Telemetry & Historical Router Caveats (Observed in Raw Artifacts)
- **HBM telemetry unavailable (`hbm_used_gib: 0.0` fallback):** Both [`06_serving_bracket1_32b.json`](artifacts/06_serving_bracket1_32b.json) (scraped `2026-11-22 05:57:18 UTC`) and [`06_serving_bracket2_70b.json`](artifacts/06_serving_bracket2_70b.json) (scraped `2026-11-22 06:02:57 UTC`) record `tpu_exporter_snapshot.hbm_used_gib: 0.0` while the underlying `router_health_snapshot.backends[0].tpu_telemetry.hbm_used_bytes` (plus `max_hbm_utilization_ratio`, `avg_hbm_utilization_ratio`, `avg_duty_cycle_percent`, and `max_duty_cycle_percent`) are all `null`. Treat live HBM utilization and duty cycle during serving as **unavailable**, not `0.0 GiB`.
- **Historical `v0.1.0` router ghost inflight counts:** Both serving health snapshots retain leaked inflight counters (`active_inflight: 26` / `inflight: 26`, `latency_ms: 5603.892` in Bracket 1; `active_inflight: 24` / `inflight: 24`, `latency_ms: 6010.352` in Bracket 2) even though peak benchmark concurrency was `c=16`. This matches the original `ThreadingHTTPServer` SSE leak documented in [`docs/router/vllm-tpu-v6e8-batch-scaling.md`](../../docs/router/vllm-tpu-v6e8-batch-scaling.md) and resolved in PR `#22`.
- **Prometheus metrics snapshot ([`06_router_metrics.prom`](artifacts/06_router_metrics.prom)):** Shows `28` HTTP `200` requests and `3,488` completion tokens per model, `freetpu_router_active_inflight 0`, `freetpu_router_backend_tpu_healthy_chips 8`, and `freetpu_router_backend_healthy 0` at scrape time, with no sample values emitted for `freetpu_router_estimated_cost_usd_total`. Neither bracket JSON embeds an hourly-rate field; Spot (`~$6.48/hr`) and Flex (`~$10.80/hr`) hourly rates are implied by the saved `usd_per_1m_out_spot` / `usd_per_1m_out_flex` and `aggregate_tok_s` values.

### Bracket 3 Root-Cause Findings (`artifacts/06_bracket3_root_causes.txt`)
Curated log excerpts and notes preserved in [`artifacts/06_bracket3_root_causes.txt`](artifacts/06_bracket3_root_causes.txt):
- **`openai/gpt-oss-120b` (`60.77 GiB` MXFP4):**
  - `TP=8` without EP failed sharding MXFP4 scale axis size `6` across `8` chips (`IndivisibleError`).
  - `--enable-expert-parallel` resolved sharding before hitting two upstream compiler limits on Trillium `v6e` (the saved excerpts show `total_hbm_limit_gb=124.97GiB` on `pid=553` for default GMM EP vs `total_hbm_limit_gb=249.94GiB`, `total_hbm_used_gb=66.26GiB`, `8.28 GiB` per chip across `8` chips, `TPU KV cache size: 1,120,442 tokens` on `pid=590` with `MOE_TC_PERMUTE=1`):
    1. Default `GMM EP` (`pid=553`) hit JAX SparseCore lowering `NotImplementedError` on `pltpu.async_copy` (`sc_lowering.py:645` cited in the operator summary on `#3`).
    2. SparseCore-bypass paths: `MOE_TC_PERMUTE=1` (`pid=590` log confirms `MOE_TC_PERMUTE: EP permute and combine on the TensorCore`) and `USE_MOE_EP_KERNEL=1` (`pid=552` log confirms `[MoE]: Using fused MoE EP kernel`) bypassed SparseCore and failed in `v6e` Mosaic lowering with `f4E2M1FN` type errors (`gmm_v2`: `Unsupported type 'vector<8x128x8xf4E2M1FN>'` in `tpu.unpack_subelements`; `fused_ep_moe`: `Bad lhs/rhs type: 'vector<16x256xbf16>' 'vector<256x256xf4E2M1FN>'` in `tpu.matmul`). For `ONEHOT_MOE_PERMUTE_THRESHOLD=32768`, the saved file records only the editorial summary note `(same sharding + same gmm_v2 Unsupported type 'vector<8x128x8xf4E2M1FN>' failure)` (SparseCore-bypass diagnosis for that flag comes from the operator summary on `#3`).
- **`Qwen/Qwen3-235B-A22B-Instruct-2507-FP8` (`220.19 GiB` checkpoint on `TMPFS`, `927.46 GiB` available RAM):** `pid=537` loaded checkpoint weights in `53.03 seconds`, then hit `RESOURCE_EXHAUSTED` (`RuntimeProgramAllocationFailure`) during `jit__process_quantized_moe_weights_impl` (`864.12M` requested vs `592.05M` free/reservable).
- **`Qwen/Qwen3-235B-A22B-GPTQ-Int4`:** rejected upfront by `vllm-tpu` (`auto_gptq quantization is currently not supported in tpu`).

---

## Repro Summary (Historical Capture vs. Current `main` Tree)
1. **CDI setup (reproduction step for current `main` at [`ops/tpu-cdi/freetpu_cdi.py`](../../ops/tpu-cdi/freetpu_cdi.py)):** The historical packet's reproduction instructions specify enabling `features.cdi=true` in `/etc/docker/daemon.json` and generating `/etc/cdi/freetpu.json` (`sudo python3 ops/tpu-cdi/freetpu_cdi.py generate --validate --output /etc/cdi/freetpu.json`; the generated spec is saved at [`artifacts/freetpu_cdi.json`](artifacts/freetpu_cdi.json)). Current `main` defaults to boot-scoped `/var/run/cdi/freetpu.json` and adds `--cdi-version 1.1.0` and `--network-mode isolated` / `--single-host-env`; see [`docs/cloud-tpu/ops-container-telemetry.md`](../../docs/cloud-tpu/ops-container-telemetry.md).
2. **Exporter telemetry (on current `main` at [`ops/tpu-exporter/tpu_exporter.py`](../../ops/tpu-exporter/tpu_exporter.py)):** Install `tpu-info` (`sudo pip3 install tpu-info`) and start `sudo python3 ops/tpu-exporter/tpu_exporter.py --host 127.0.0.1 --port 9400`.
3. **Microbenchmarks & Tile DSL scripts (historical closed PR branches — NOT on `main`):** The `04_bench_v6e8.*` and `05_tile_*.json` artifacts were captured from `bench/freetpu_bench.py` (closed PR `#8`, `feat/freetpu-bench-playbooks`) and `examples/tile_dsl/{fused_gemm_silu,swiglu}.py` (closed PR `#10`, `feat/freetpu-tile-dsl`), which are **absent from `main`**. On current `main`, use [`tools/colab_tpu_bench.py`](../../tools/colab_tpu_bench.py), [`experimental/cloud-tpu/`](../../experimental/cloud-tpu/), and [`freetile/`](../../freetile/).
4. **Serving & Router (on current `main` at [`router/freetpu_router.py`](../../router/freetpu_router.py)):** Launch `vllm/vllm-tpu` with `--device=freetpu.dev/tpu=all --cap-add=IPC_LOCK --ulimit memlock=-1:-1 --net=host --shm-size=64G` (pinned `v0.33.0` + current router playbook documented in [`docs/router/vllm-tpu-v6e8-batch-scaling.md`](../../docs/router/vllm-tpu-v6e8-batch-scaling.md)) and route traffic through `router/freetpu_router.py`.
