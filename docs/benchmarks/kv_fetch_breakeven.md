# Recompute vs. KV-Fetch Breakeven Benchmark Proof (`freesilicon/freetpu#44`)

- **Base Commit:** `8a95d47633fb718c546b5b502943edae24143087` (`origin/main`)
- **Verification Status:**
  - **Host Mock & Unit Suite (`ctest` + `unittest`):** PASS (`6/6` CTest + `7/7` Python unit tests + `--self-test` + clean-room audit) on the current post-audit code.
  - **ARM64 Linux Binary (`rango` target):** Cross-compiled cleanly via `zig c++ -target aarch64-linux-musl -O2 -std=c++17 -fno-exceptions -fno-rtti` (`ELF 64-bit LSB executable, ARM aarch64, statically linked`).
  - **Edge Silicon (`rango`):** `rango` was unreachable during the post-audit re-capture (`fe80::2493:eaff:fe23:46d8` timed out / `No route to host`), so the pre-audit hot-pool-cycled capture was retired rather than citing unsubstantiated fetch numbers. Re-run the staged binary on `rango` once connected to emit the post-fix `T0` `bench_packet.json`.
- **Artifacts:**
  - [`artifacts/analytical_v5e_v6e_llama3_8b_w8a16.json`](artifacts/analytical_v5e_v6e_llama3_8b_w8a16.json) — HBM-capacity-aware and topology-aware analytical `v5e-1` / `v6e-1` public-spec tables (`Llama-3-8B-W8A16`, `$0` spend)

---

## 1. Edge Silicon Harness (`libfreetpu/tests/freetpu_kv_breakeven.cpp`)

Full-prefix C++17 microbenchmark across prefix lengths `L in {128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768}`:
1. **Prefill Recompute Surrogate (`1_layer_sampled_batch_scaled_surrogate`):** Dataflow-wired 1-layer `QKV -> CausalAttn(Q,K,V) -> O -> SwiGLU(gate*up) -> down` over prepacked `Q8_0` weights on `/dev/edgetpu-soc` (`--require-hw` enforces `tiles > 0`, `hw_us > 0`, `fallback_ops == 0`) with sampled causal-masked multi-head attention across full `L`-row projected K/V buffers, scaled by `n_layers` and `L`.
2. **Host-Side Paged DMA-BUF Gather (`host_paged_dmabuf_gather_unified_ram`):** Full-prefix DMA-BUF slab allocation (`16 MiB` slabs covering full `L * kv_bytes_per_tok` bytes, zero cycling), Fisher-Yates shuffled page-table gather into a distinct full-prefix host buffer with per-slab `freetpu_buffer_sync_to_cpu` (labeled as host-side unified-RAM gather, not an on-TPU HBM gather).
3. **Host-DRAM → Device DMA KV Load + Mapped Consumer (`host_dma_alloc_write_sync_plus_mapped_consumer`):** Per-prefix fresh `FREETPU_BUF_TO_DEVICE | FREETPU_BUF_NO_POOL` slab allocation, full-prefix `freetpu_buffer_write` + `freetpu_buffer_sync_to_device`, and a 1-row consumer projection reading the CPU-mapped staging pointer (`staged_ptr`) with `--require-hw` fallback enforcement.
4. **Inter-Node / Socket KV Transfer:** Full-prefix bounded POSIX `TCP_NODELAY` stream (`SO_RCVTIMEO`/`SO_SNDTIMEO`, `SIGPIPE` suppressed / `MSG_NOSIGNAL`, `--peer <ip:port>` or loopback sink) with verified server byte count and `ack == 1` check.

### Staging & Live Execution Command (for `rango` when connected)

```bash
# 1. Cross-compile clean-room static ARM64 Linux binary
zig c++ -target aarch64-linux-musl -O2 -std=c++17 -fno-exceptions -fno-rtti \
  -DFREETPU_WITH_FREETILE=1 -DFREETPU_FREETILE_DEFAULT_ON_VAL=0 \
  -Ilibfreetpu/include -Ilibfreetpu/include/freetpu -Ilibfreetpu/src -Ilibfreetpu/src/abi -Ifreetile/include \
  libfreetpu/src/*.cpp freetile/src/tile_ir.cpp freetile/src/buenos_emitter.cpp freetile/src/buenos_splines.cpp \
  freetile/src/edgetpu_packets.cpp freetile/src/edgetpu_gemm_packets.cpp freetile/src/gemm_stream.cpp \
  libfreetpu/tests/freetpu_kv_breakeven.cpp -lm -lpthread -o freetpu_kv_breakeven

# 2. Run on rango and generate T0 freesilicon.bench-packet.v1 JSON
./freetpu_kv_breakeven --preset qwen2.5-1.5b --repeats 3 --perf-mode 5 \
  --require-hw --negative-control --json-out rango_qwen25_15b.json

python3 tools/kv_breakeven_bench.py --mode edge-import \
  --edge-json rango_qwen25_15b.json --commit-sha "$(git rev-parse HEAD)" \
  --bench-packet-out proof/kv-fetch-breakeven/artifacts/bench_packet_t0.json --markdown
```

---

## 2. Analytical Cloud TPU `v5e-1` / `v6e-1` Tables — Target Architecture (Gated, `$0` Spend)

> **Scope & Transport Precision:** Cloud TPU serving targets below are **Target Architecture (Gated)** pending live `freesilicon-benchmark-contract.md` gates (analytical public specs only; no paid Cloud TPU runtimes spun). **ICI** applies strictly to multi-chip **intra-slice** transfer (marked **`N/A (1 chip)`** on single-chip `v5e-1` and `v6e-1`; `SparseCore` is compute/gather for paged-KV indexing, not a transport). Because GCE preempts *entire TPU slices*, Spot preemption KV evacuation to a standby slice must traverse **host NICs / Host-DRAM** (`eth_25g_kv` / `host_dma_kv`) with fenced epoch IDs, never intra-slice ICI. HBM feasibility checks enforce a `90%` usable HBM ceiling (`weights + KV <= 0.90 * HBM`); BF16 `Llama-3-8B` (`~16.06 GB` weights) exceeds `v5e-1` `16 GiB` HBM, whereas `Llama-3-8B-W8A16` (`~8.03 GB` weights, BF16 KV) fits through `32,768` tokens.

Derived deterministically by `tools/kv_breakeven_bench.py --mode analytical --tpu all --model llama-3-8b-w8a16 --markdown` using published Google Cloud TPU `v5e` (`197 TFLOP/s` BF16, `819 GB/s` HBM) and `v6e` (`918 TFLOP/s` BF16 spec + [`proof/cloud-tpu-v6e8/PROOF.md`](../cloud-tpu-v6e8/PROOF.md) measured `1,335.25 GB/s` HBM triad) specifications (`131,072 B/tok` BF16 KV):

### `v5e-1` (`TPU v5 lite`, `Llama-3-8B-W8A16`, Analytical Public Spec)

| Prefix `L` | HBM Used/Cap (`GiB`) | Recompute (`µs/tok`) | Local HBM Paged-KV (`µs/tok`) | Host-DRAM DMA (`µs/tok`) | Intra-Slice ICI (`µs/tok`) | Host-NIC 25GbE (`µs/tok`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 7.49/14.40 | 130.72 | 0.54 | 9.13 | N/A (1 chip) | 46.25 |
| 256 | 7.51/14.40 | 130.51 | 0.36 | 8.66 | N/A (1 chip) | 45.88 |
| 512 | 7.54/14.40 | 131.13 | 0.28 | 8.43 | N/A (1 chip) | 45.70 |
| 1024 | 7.60/14.40 | 132.90 | 0.23 | 8.31 | N/A (1 chip) | 45.60 |
| 2048 | 7.73/14.40 | 136.70 | 0.21 | 8.25 | N/A (1 chip) | 45.56 |
| 4096 | 7.98/14.40 | 144.45 | 0.20 | 8.22 | N/A (1 chip) | 45.53 |
| 8192 | 8.48/14.40 | 160.00 | 0.19 | 8.21 | N/A (1 chip) | 45.52 |
| 16384 | 9.48/14.40 | 191.13 | 0.19 | 8.20 | N/A (1 chip) | 45.52 |
| 32768 | 11.48/14.40 | 253.42 | 0.19 | 8.20 | N/A (1 chip) | 45.51 |

- Breakevens (`v5e-1`): `local_paged_kv`, `host_dma_kv`, `eth_25g_kv` `always_fetch` (`<= 128` tokens, `infeasible_pts=0`); `ici_kv` `unavailable_single_chip`.

### `v6e-1` (`TPU v6 lite` Trillium, `Llama-3-8B-W8A16`, Analytical Public Spec + Measured HBM Triad)

| Prefix `L` | HBM Used/Cap (`GiB`) | Recompute (`µs/tok`) | Local HBM Paged-KV (`µs/tok`) | Host-DRAM DMA (`µs/tok`) | Intra-Slice ICI (`µs/tok`) | Host-NIC 25GbE (`µs/tok`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 7.49/28.80 | 56.47 | 0.43 | 4.88 | N/A (1 chip) | 46.25 |
| 256 | 7.51/28.80 | 28.39 | 0.27 | 4.49 | N/A (1 chip) | 45.88 |
| 512 | 7.54/28.80 | 26.03 | 0.19 | 4.29 | N/A (1 chip) | 45.70 |
| 1024 | 7.60/28.80 | 26.32 | 0.15 | 4.19 | N/A (1 chip) | 45.60 |
| 2048 | 7.73/28.80 | 27.08 | 0.14 | 4.14 | N/A (1 chip) | 45.56 |
| 4096 | 7.98/28.80 | 28.72 | 0.12 | 4.12 | N/A (1 chip) | 45.53 |
| 8192 | 8.48/28.80 | 32.04 | 0.12 | 4.11 | N/A (1 chip) | 45.52 |
| 16384 | 9.48/28.80 | 38.72 | 0.12 | 4.10 | N/A (1 chip) | 45.52 |
| 32768 | 11.48/28.80 | 52.08 | 0.12 | 4.10 | N/A (1 chip) | 45.51 |

- Breakevens (`v6e-1`):
  - `local_paged_kv`: `always_fetch` (`<= 128` tokens)
  - `host_dma_kv`: `always_fetch` (`<= 128` tokens)
  - `ici_kv`: `unavailable_single_chip`
  - `eth_25g_kv`: **non-monotonic U-curve crossing** — fetch wins at `L=128` (weight-read bound recompute `56.47 µs/tok`), **MXU recompute wins at `L=256..16384`** (`26.03–38.72 µs/tok < 45.52–45.88 µs/tok`), and **KV-fetch crosses back to beat recompute at `L* ≈ 24,717` tokens (`32,768` discrete)** as `O(L²)` attention overtakes 25GbE host-NIC bandwidth.

---

## 3. Verified Local Commands (`$0` Spend)

```bash
# CMake + CTest (includes freetpu_kv_breakeven_mock --smoke --negative-control)
cmake -S libfreetpu -B build-cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake -j
ctest --test-dir build-cmake --output-on-failure

# Sub-page prefix boundary check (L < page_tokens=16)
./build-cmake/freetpu_kv_breakeven --mock --smoke --lengths 8,16,128 --page-tokens 16 --negative-control

# Python harness self-tests & unit tests (100% offline, $0 spend)
python3 tools/kv_breakeven_bench.py --self-test
python3 tools/test_kv_breakeven_bench.py -v
python3 tools/kv_breakeven_bench.py --mode jax-tpu --dry-run
```
