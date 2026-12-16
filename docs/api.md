# `libfreetpu` C11 API Reference

Public header: [`libfreetpu/include/freetpu.h`](../libfreetpu/include/freetpu.h) (strict C11 and C++17 compatible).

## Version Macros

```c
#define FREETPU_API_VERSION_MAJOR 0u
#define FREETPU_API_VERSION_MINOR 2u
#define FREETPU_API_VERSION_PATCH 2u
```

## Device Probe & Context Lifecycle

| Function | Purpose |
| --- | --- |
| `int freetpu_is_available(void)` | Lightweight probe returning `1` if `/dev/edgetpu-soc` and `/dev/dma_heap/system` can be opened, else `0`. |
| `freetpu_target_t freetpu_detect_target(void)` | Detects the active Tensor SoC target (`FREETPU_TARGET_BUENOS_A0`, `FREETPU_TARGET_MALIBU`, or `FREETPU_TARGET_UNKNOWN`), honoring `FREETPU_TARGET`. |
| `const char* freetpu_target_name(freetpu_target_t target)` | Canonical string for a `freetpu_target_t` (`"buenos_a0"`, `"malibu"`, `"unknown"`). |
| `freetpu_status_t freetpu_query_device_info(const freetpu_context_t* ctx, freetpu_device_info_t* out_info)` | Populates target topology (`sram_budget_bytes`, `gxp_core_count`, `host_perf_cpu_mask`, `host_sme_thread_cap`), capability flags, and live EdgeTPU/GXP driver versions when reachable. |
| `freetpu_config_t freetpu_config_default(void)` | Returns default configuration (`mock_mode = 0`, `device_path = "/dev/edgetpu-soc"`, `perf_mode = 5`, `buffer_pool_max_bytes = 64 MiB`). |
| `freetpu_status_t freetpu_context_create(const freetpu_config_t* cfg, freetpu_context_t** out_ctx)` | Opens the TPU device (or initializes host mock mode when `cfg->mock_mode = 1`). |
| `void freetpu_context_destroy(freetpu_context_t* ctx)` | Releases graphs, weight caches, DMA-BUF pools, wake locks, and device descriptors. |
| `const char* freetpu_status_string(freetpu_status_t status)` | Human-readable name for a status code. |
| `const char* freetpu_context_last_error(const freetpu_context_t* ctx)` | Last error string on `ctx` (empty string if none; never `NULL` for a valid `ctx`). |
| `int freetpu_context_is_mock(const freetpu_context_t* ctx)` | Returns `1` if `ctx` was created with `mock_mode = 1`. |
| `uint32_t freetpu_context_credit_size(const freetpu_context_t* ctx)` | Returns concurrent VII credit ring depth (`16` on Tensor G5). |
| `freetpu_status_t freetpu_context_set_perf_mode(freetpu_context_t* ctx, uint32_t perf_mode)` | Sets DVFS profile (`0..5`, default `5` = peak OPP). |
| `freetpu_status_t freetpu_context_set_profile(freetpu_context_t* ctx, int enable)` | Enables/disables per-call profiling telemetry (see `freetpu_context_get_profile` / `reset_profile`). |
| `freetpu_status_t freetpu_context_set_weight_cache_cap(freetpu_context_t* ctx, uint64_t cap_bytes)` | Sets weight DMA-BUF cache byte budget. |

## Builtin Emitter & Firmware Extraction

### Firmware and Interpreter Extraction

To run synthesized microkernels on real Tensor G5 silicon, attach the clean-room C++17 emitter after creating a context:

```c
freetpu_status_t st = freetpu_gemm_register_builtin_emitter(ctx, NULL);
```

When `dive_interp_path` is `NULL`, `libfreetpu` checks `FREETPU_DIVE_INTERP_PATH` and then probes:

1. `$XDG_DATA_HOME/freetpu/dive_interp_rv64.bin` (or `$HOME/.local/share/freetpu/dive_interp_rv64.bin`)
2. `/usr/local/share/freetpu/dive_interp_rv64.bin`
3. `/usr/share/freetpu/dive_interp_rv64.bin`
4. `/usr/lib/firmware/google/dive_interp_rv64.bin`
5. `/lib/firmware/google/dive_interp_rv64.bin`
6. `/usr/share/omamobile/tpu/dive_interp_rv64.bin`
7. `/data/local/tmp/tpu_open_stack/dive_interp_rv64.bin` (Android fallback)

Callers can also extract `ext[1]` (`dive_interp_rv64.bin`) from an on-device `.dgc0` container via `freetpu_gemm_extract_dive_interp_from_dgc0()`.

> **Important:** If no emitter is registered on a live device, GEMM calls fall back to the CPU reference implementation (`tiles = 0`, `hw_us = 0`). Always check the return status of `freetpu_gemm_register_builtin_emitter()` fail-closed if hardware execution is required.

## GEMM, Quantized Weights & Immutable Cache

| Function | Purpose |
| --- | --- |
| `freetpu_gemm_matmul_int8(...)` | Tiled `INT8 x INT8 -> INT32` matrix multiply (`B` transposed `[N, K]`). |
| `freetpu_gemm_matmul_f32_q8_0(...)` | Tiled `FP32 x Q8_0 -> FP32` matmul (`K % 32 == 0`, outlier peeling + saturation retry). |
| `freetpu_gemm_matmul_f32_quant(...)` | Tiled `FP32 x {Q8_0, Q4_0, Q4_K, Q6_K, IQ4_NL, IQ4_XS} -> FP32` matmul. |
| `freetpu_gemm_matmul_f32_quant_batch(...)` | Shared-`A` batched dispatch across sibling projections (e.g., `Q/K/V`, `gate/up`). |
| `freetpu_gemm_swiglu_f32_quant(...)` | Chained in-SRAM `SwiGLU` MLP block (`gate`, `up`, `down`). |
| `freetpu_gemm_register_immutable_weights(...)` / `unregister` | Pins host weight buffers in the `O(1)` weight DMA-BUF cache to eliminate per-call hashing and repacking. |

## Buffers, External DMA-BUF & Async Execution

- **Pooled buffers:** `freetpu_buffer_alloc`, `freetpu_buffer_free`, `freetpu_buffer_data`, `freetpu_buffer_iova`, `freetpu_buffer_sync_to_device`, `freetpu_buffer_sync_to_cpu`, `freetpu_buffer_write`, `freetpu_buffer_read`.
- **Zero-copy DMA-BUF import:** `freetpu_dmabuf_map` / `freetpu_dmabuf_unmap` (maps external Linux `dma_buf` FDs into the context's 36-bit EdgeTPU IOMMU domain).
- **Graphs & 16-credit async ring:** `freetpu_graph_register_dgc0`, `freetpu_graph_release`, `freetpu_graph_invoke`, `freetpu_graph_submit_async`, `freetpu_graph_wait`, `freetpu_graph_wait_all`.

## Status Codes

| Code | Meaning |
| --- | --- |
| `FREETPU_OK` (`0`) | Operation succeeded |
| `FREETPU_ERR_INVALID_ARG` | Null pointer, bad shape/alignment, or invalid option |
| `FREETPU_ERR_NO_MEMORY` | Host or DMA-BUF allocation failure |
| `FREETPU_ERR_DEVICE` | `/dev/edgetpu-soc` or `/dev/dma_heap/system` open/setup failure |
| `FREETPU_ERR_IOCTL` | Kernel ioctl error |
| `FREETPU_ERR_TIMEOUT` | Hardware or `eventfd` wait timed out |
| `FREETPU_ERR_BAD_DGC0` | Malformed `.dgc0` container |
| `FREETPU_ERR_BUSY` | All 16 async credits occupied |
| `FREETPU_ERR_NOT_FOUND` | Missing file (e.g., `dive_interp_rv64.bin`) or unmapped resource |
| `FREETPU_ERR_UNSUPPORTED` | Shape/format unsupported by hardware emitter |
| `FREETPU_ERR_FW_ERROR` | Firmware reported execution error |
| `FREETPU_ERR_OVERFLOW` | Output buffer too small or arithmetic overflow |
| `FREETPU_ERR_IO` | File I/O failure |

## Threading

A `freetpu_context_t*` is **not** shared concurrently across caller threads without external synchronization; create one context per worker or guard calls with a mutex. Internal NEON dequantization/packing uses a private worker pool sized via `FREETPU_THREADS`.
