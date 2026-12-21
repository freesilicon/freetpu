# Tensor G6 Q8_0 / W8A16 End-to-End Inference Proof

**PASS, 2026-12-21.** Verified real quantized `Q8_0` GGUF end-to-end inference on a Pixel 11 Pro XL (Tensor G6 EdgeTPU, `/dev/edgetpu-soc`, zero vendor SDK libraries mapped) using `libfreetpu` + stacked `ggml-freetpu` `Q8_0` `MUL_MAT` backend support with persistent immutable weight caching and sibling `MUL_MAT` batching.

- Device: Pixel 11 Pro XL (Tensor G6), Android 16 arm64, 4 KiB pages, `/dev/edgetpu-soc` (interface `1.6`, FW `1.1`, 16 credits), `tpu_max=1286MHz`, `sram=4194304`, `perf_mask=0x7c` (pinned with `taskset 7c`, `-t 4`).
- Interpreter: device-local Tensor G6 RV64 DIVE image extracted from the device's own compiled EdgeTPU cache (643,073 bytes, not distributed).
- Vendor isolation: `/proc/<pid>/maps` audit during live `llama-perplexity` execution confirmed `MAPS_VENDOR_COUNT=0` (no vendor runtime/compiler libraries mapped).
- Kernel continuity: pre/post fault diffs across every burst reported `status=CLEAN new_faults=0 gap=False`.

## 1. M1 — Q8_0 / W8A16 Parity & Backend Ops

- `tpu_soc_probe --require-tpu-gemm`: `PASS shape=1x64x64 mock=0 credits=16 emitter=attached+used freetile=0 flags=0x8 hw_us=31 worst_err=0`
- `tensor_g6_q8_oracle` (20 measured iterations + warmup per shape, `cpu_fb=0`, `w_evict=0`, `sat_retries=0`, `spin_hits=324`, `poll_waits=0`):

| Case | M | K | N | Tiles | `hw_us` min/p50/p95 | `wall_us` min/p50/p95 | Max rel L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `smollm_q_m1` | 1 | 576 | 576 | 1 | 59 / 59 / 64 | 169 / 172 / 181 | 0.005987 |
| `smollm_kv_m1` | 1 | 576 | 192 | 1 | 45 / 45 / 46 | 157 / 162 / 182 | 0.005817 |
| `smollm_gu_m1` | 1 | 576 | 1536 | 1 | 73 / 74 / 79 | 185 / 215 / 232 | 0.005923 |
| `smollm_dn_m1` | 1 | 1536 | 576 | 1 | 72 / 73 / 78 | 185 / 189 / 250 | 0.006270 |
| `qwen05_q_m1` | 1 | 896 | 896 | 1 | 57 / 60 / 60 | 164 / 168 / 173 | 0.006120 |
| `qwen05_kv_m1` | 1 | 896 | 128 | 1 | 45 / 46 / 46 | 153 / 158 / 305 | 0.006997 |
| `qwen05_gu_m1` | 1 | 896 | 4864 | 3 | 224 / 225 / 226 | 429 / 435 / 636 | 0.006282 |
| `qwen05_dn_m1` | 1 | 4864 | 896 | 3 | 223 / 224 / 225 | 424 / 451 / 454 | 0.006317 |
| `smollm_q_m16` | 16 | 576 | 576 | 16 | 816 / 821 / 825 | 1315 / 1350 / 1364 | 0.006003 |
| `smollm_gu_m16` | 16 | 576 | 1536 | 16 | 1044 / 1049 / 1051 | 1557 / 1598 / 1620 | 0.006038 |
| `qwen05_q_m16` | 16 | 896 | 896 | 16 | 814 / 821 / 824 | 1320 / 1345 / 1362 | 0.006192 |
| `qwen05_kv_m16` | 16 | 896 | 128 | 16 | 582 / 588 / 591 | 1090 / 1112 / 1126 | 0.006081 |
| `smollm_qkv_m1` | 1 | 576 | 576+192+192 | 1 | p50=60 | p50=194 | 0.006661 |
| `qwen05_qkv_m1` | 1 | 896 | 896+128+128 | 1 | p50=74 | p50=217 | 0.006743 |
| `smollm_qkv_m16` | 16 | 576 | 576+192+192 | 16 | p50=820 | p50=1340 | 0.006083 |

- `test-backend-ops test -b FreeTPU -o MUL_MAT`: **135/135 tests passed** (`Backend FreeTPU: OK`, `2/2 backends passed`, `tiles=39880`, `hw_us=1866372`, `w_evict=0`, `cpu_fb=0`).

## 2. M2 — End-to-End Quantized GGUF Inference `[T1 BURST]`

Numbers below are **T1 PR-gate bursts** (`llama-bench -t 4 -p 128 -n 64 -r 3 -lm mmap --repack 0`, pinned `taskset 7c`, USB attached — not sustained T2 energy claims). All FreeTPU arms verified `cpu_fb=0`, `w_evict=0`, `sat_retries=0`, and `0` new kernel faults.

### Models & Corpus
- `SmolLM2-135M-Instruct-Q8_0.gguf` (136.40 MiB, SHA-256 `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83`)
- `qwen2.5-0.5b-instruct-q8_0.gguf` (638.74 MiB, SHA-256 `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e`)
- Perplexity corpus (Project Gutenberg #11 excerpt, 8 chunks, `c=512`, SHA-256 `0bd68140552fcccc98f9094687aa5bdc1fa76fc1d8eb046fc2f84a1320fa8d1e`)

### Throughput (`[T1 BURST]`, matched `mmap`, `--repack 0`, `-t 4`, `taskset 7c`)

| Model | Test | CPU-only (`repack=0`) | FreeTPU Baseline | FreeTPU + Sibling Batching | FreeTPU Opt vs Base |
| --- | --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M Q8_0 | `pp128` | 583.60 ± 62.29 t/s | 61.20 ± 0.17 t/s | **69.23 ± 0.08 t/s** | +13.1% |
| SmolLM2-135M Q8_0 | `tg64` | 209.21 ± 3.84 t/s | 24.81 ± 0.20 t/s | **30.09 ± 0.22 t/s** | +21.3% |
| Qwen2.5-0.5B Q8_0 | `pp128` | 96.69 ± 1.22 t/s | 33.46 ± 0.08 t/s | **36.06 ± 0.68 t/s** | +7.8% |
| Qwen2.5-0.5B Q8_0 | `tg64` | 27.08 ± 0.06 t/s | 14.91 ± 0.05 t/s | **16.99 ± 0.32 t/s** | +14.0% |

Reference CPU `--repack 1` on SmolLM2-135M: `pp128 = 780.80 ± 112.34 t/s`, `tg64 = 226.03 ± 0.93 t/s`.

Dynamic backend plugin (`-DGGML_BACKEND_DL=ON`, `libggml-freetpu.so`) smoke on SmolLM2-135M:
- `pp16 = 58.63 t/s` (`tiles=5718`, `horiz_fusions=960`, `w_evict=0`, `cpu_fb=0`)
- `tg8 = 21.42 t/s` (`tiles=1836`, `horiz_fusions=270`, `w_evict=0`, `cpu_fb=0`)

### Quality & Greedy Parity
- Greedy `llama-cli --temp 0 --seed 42 -n 64` prompt `"The capital of France is"`: exact match on both models (`"The capital of France is Paris."`).
- `SmolLM2-135M` perplexity (8 chunks, `c=512`, `t=4`):
  - CPU-only: `13.5634 ± 0.72669`
  - FreeTPU baseline (903,609 tiles, `cpu_fb=0`): `13.6220 ± 0.73093` (`+0.43%`)
  - FreeTPU + sibling batching (780,669 tiles, `horiz_fusions=122940`, `cpu_fb=0`): `13.6220 ± 0.73093` (`+0.43%`, within `<= +1.0%` gate)

### Phase Breakdown (SmolLM2-135M `tg64`, FreeTPU + Sibling Batching)
- `calls=29143` (`151.0` calls/token across 193 tokens), `tiles=39372`, `horiz_fusions=5790`, `horiz_saved=5790`, `w_hits=39168`, `w_misses=204`, `w_evict=0`, `w_bytes=270532608`, `cpu_fb=0`, `sat_retries=0`, `spin_hits=39303`, `poll_waits=1`
- `wall_us=6436132` (100%): `hw_us=2580360` (40.1%), `hash_us=22004` (0.3%), `pack_us=137961` (2.1%), `submit_us=226213` (3.5%), `dma_sync_us=140737` (2.2%), `quant_us=8855` (0.1%), `dequant_us=25910` (0.4%), non-`hw` wait residual `wait_us - hw_us = 3238307` (50.3%, ~82.2 µs/tile MCU/VII round-trip floor at `M=1`).
- Sum of non-overlapping phases: `6380347` (`99.13%` of `wall_us`).

### Thermals (USB attached)
- M1 (`tpu_soc_probe` + `tensor_g6_q8_oracle` + `test-backend-ops`): `soc_therm` `30.95 -> 30.88 °C`, `VIRTUAL-SKIN` `28.52 -> 28.55 °C`, battery `27.3 -> 27.5 °C` (`+0.2 °C`).
- M2 post-optimization continuous burst (~2m13s across `test-backend-ops`, SmolLM2 bench/CLI/PPL, Qwen2.5-0.5B bench/CLI, DL smoke): `soc_therm` `39.09 -> 52.20 °C` (`+13.11 °C`), `VIRTUAL-SKIN` `35.43 -> 39.51 °C` (`+4.08 °C`), battery `33.6 -> 37.0 °C` (`+3.4 °C`).

## 3. Host Verification
- Root CMake/CTest (`-DFREETPU_WERROR=ON`): 10/10 passed (`freetpu_malibu_test` 7/7 including default W8A16 mode and hook-backed Q8_0 batch tests).
- Standalone `freetile`: 6/6 passed.
- Standalone `aot-guard`: 2/2 passed.
- `python3 -m unittest discover -s tools/tests -q`: 15/15 OK.
