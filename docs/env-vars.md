# `libfreetpu` Environment Variables

All environment variables read by `libfreetpu/src/` at context creation or runtime.

> **Mock mode note:** Offline host mock mode is configured via `freetpu_config_t::mock_mode = 1` in C/C++ (there is **no** `FREETPU_MOCK` library environment variable).

## Stable / User-Facing Variables

| Variable | Default | Description |
| --- | --- | --- |
| `FREETPU_DIVE_INTERP_PATH` | *(probed)* | Explicit path to the user-supplied RV64 DIVE interpreter image (`dive_interp_rv64.bin`) or a `.dgc0` container to extract `ext[1]` from. |
| `FREETPU_PROFILE` | `0` | Set to `1` to print per-context profiling totals (`tiles`, `hw_us`, `wall_us`, cache hits/evictions, fallback counts) on destroy. |
| `FREETPU_VERBOSE` | `0` | Set to `1` for verbose runtime diagnostic logs. |
| `FREETPU_PERF_MODE` | `5` | DVFS power profile (`0..5`; `5` = peak `1,286.4 MHz` OPP). |
| `FREETPU_WAKELOCK` | `1` (at peak) | Set to `0` or `1` to explicitly disable/enable firmware WakeLock (`AcquireWakeLock` / `ReleaseWakeLock`). |
| `FREETPU_WEIGHT_CACHE_MB` | *(auto)* | Override weight DMA-BUF cache byte budget in MiB. |
| `FREETPU_CACHE_CAP` | *(auto)* | Alternative byte budget override (bytes or suffixed value) for the weight cache. |
| `FREETPU_WEIGHT_CACHE_ENTRIES` | *(RLIMIT-clamped)* | Override max cached weight tile descriptors (auto-clamped against `RLIMIT_NOFILE`). |
| `FREETPU_THREADS` | *(auto)* | Number of internal host worker threads for NEON dequantization and weight packing. |
| `FREETPU_TARGET` | *(auto-detected)* | Override runtime target classification (`buenos_a0`, `malibu`). |
| `FREETPU_TRANSPORT` | `direct` | Execution transport (`direct` for `/dev/edgetpu-soc`, or `southbound` when built with `-DFREETPU_ENABLE_SOUTHBOUND=ON`; see [`docs/libfreetpu/southbound.md`](libfreetpu/southbound.md)). |
| `FREETPU_SOUTHBOUND_LIB` | *(phone system lib)* | Optional explicit shared library path passed to `SouthboundOptions::library_path` when `FREETPU_TRANSPORT=southbound`. |

## Experimental / Low-Level Tuning Variables

| Variable | Default | Description |
| --- | --- | --- |
| `FREETPU_FREETILE` | build default (`0`) | Set to `1` to route supported GEMM/SwiGLU shapes through the FreeTile `BUENOS_A0` emitter (auto-falls back to legacy emitter for unsupported shapes). |
| `FREETPU_GEMM_CORES` | `1` | Tensor G6 only. `2`..`6` splits [supported GEMMs](isa-gemm/tensor_g6_gemm_packets.md#in-libfreetpu) over that many cores per tile. Meant for prefill: with many rows, INT8 GEMMs run in [row batches](isa-gemm/tensor_g6_gemm_packets.md#results-on-tensor-g6). `M = 1` GEMMs get slower. Any other value keeps one core, and so does a build with `FREETPU_ENABLE_FREETILE=OFF`. |
| `FREETPU_W8A16` | `1` on Tensor G6, else `0` | `W8A16` (FP16 activation) execution of quantized GEMMs. On Tensor G6 it pads and slices any `K` and `N` to supported tiles and runs `M > 1` row by row, after the [row batches](isa-gemm/tensor_g6_gemm_packets.md#in-libfreetpu) of `FREETPU_GEMM_CORES`. Set to `0` to use INT8 tiles, and the CPU where there are none. |
| `FREETPU_ASYNC_DEQUANT` | `1` | Enable/disable SPSC overlapped async NEON dequantization. Tensor G6 row batches never use it. |
| `FREETPU_STRICT_WEIGHT_HASH` | `1` | Set to `0` to relax strict weight content hashing for mutable weight buffers. |
| `FREETPU_MAX_OUTLIER_COLS` | *(built-in)* | Override maximum activation outlier columns peeled per matmul. |
| `FREETPU_SPIN_US` | *(built-in)* | Adaptive busy-spin window (microseconds) before blocking on `eventfd` poll. |
| `FREETPU_DISABLE_LARGE_TILES` | `0` | Set to `1` to disable `M=1` / `M=64` hardware-looped large tiles. |
| `FREETPU_DISABLE_BATCHED_LARGE_TILES` | `0` | Set to `1` to disable `M=64` batched prefill large tiles only. |
| `FREETPU_DISABLE_HORIZ_FUSION` | `0` | Set to `1` to disable horizontal projection fusion. |
| `FREETPU_DISABLE_SWIGLU_CHAIN` | `0` | Set to `1` to disable chained in-SRAM SwiGLU execution. |
| `FREETPU_SWIGLU_FAST_CHAIN` | `0` | Enable experimental fast-chain SwiGLU path. |
| `FREETPU_SWIGLU_PREFILL` | `0` | Enable chained SwiGLU during batched prefill. |
| `FREETPU_SWIGLU_MAX_CREST` | *(built-in)* | Float threshold clamping SwiGLU intermediate crest values before fallback. |
| `FREETPU_PARAM_SWAP_SLOTS` | *(built-in)* | Override parameter-ring swap slot count. |
| `FREETPU_SHARE_IMAGE` | `1` | Share DIVE image allocations across cached graphs. |
| `FREETPU_SHARE_ZERO_PARAMS` | `1` | Share zero-initialized parameter buffers across cached graphs. |
| `FREETPU_FW_PRIORITY` | *(profile)* | Raw Litebuf VII firmware priority byte (`+0x1c`). |
| `FREETPU_CORE_POWER_STATE` | *(profile)* | Raw `TpuCorePowerState` byte (`+0x1d`). |
| `FREETPU_MEM_POWER_STATE` | *(profile)* | Raw `MemoryPowerState` byte (`+0x1e`). |
| `FREETPU_QOS_CLASS` | *(profile)* | Raw `qos_class` byte (`+0x1f`). |
| `FREETPU_CLUSTER_ID` | *(profile)* | Override hardware cluster ID byte. |
| `FREETPU_PRIORITY` | *(profile)* | Override kernel submission priority. |

## `FREETPU_W8A16` with `FREETPU_GEMM_CORES`

On Tensor G6 both default to `1`: unset and `1` give the same result for each of them. Both are read when a context is created. The first rule that fits decides:

1. **2 to 6 cores:** [row batches and the `K = 64` row split](isa-gemm/tensor_g6_gemm_packets.md#in-libfreetpu) run as **INT8, even with `FREETPU_W8A16=1`**.
2. **`FREETPU_W8A16=1`:** all other rows run one by one, quantized GEMMs as W8A16 and `freetpu_gemm_matmul_int8` as INT8. With 2 to 6 cores, `freetpu_gemm_matmul_int8` skips this rule.
3. **Otherwise:** INT8 tiles where there are some, else the CPU.

W8A16 keeps FP16 activations. INT8 rounds activations and outputs to 8 bits, so for quantized GEMMs with `M > 1` **more cores can lower the precision**. Leave `FREETPU_GEMM_CORES` unset to keep W8A16.

Launches for each combination (2 and 6 cores differ only where noted):

| GEMM | `W8A16=1`, 1 core (default) | `W8A16=1`, 2 or 6 cores | `W8A16=0`, 1 core | `W8A16=0`, 2 or 6 cores |
| --- | --- | --- | --- | --- |
| Q8_0 `1x512x512` | 1 W8A16 | 1 W8A16 | 1 INT8 | 1 INT8 |
| Q8_0 `1x896x896` | 1 W8A16 | 1 W8A16 | CPU | CPU |
| Q8_0 `6x64x64` | 6 W8A16 | **INT8**: 3 with 2 cores, 1 with 6 | CPU | INT8: 3 with 2 cores, 1 with 6 |
| Q8_0 `8x512x512` (too little work for a batch) | 8 W8A16 | 8 W8A16 | CPU | CPU |
| Q8_0 `64x512x512` | 64 W8A16 | **1 INT8** | CPU | 1 INT8 |
| Q8_0 `64x896x896` | 64 W8A16 | **2 INT8** | CPU | 2 INT8 |
| Q8_0 `67x512x512` | 67 W8A16 | **1 INT8** (64 rows), 3 W8A16 | CPU | 1 INT8 (64 rows), CPU (3 rows) |
| INT8 `1x512x512` | 1 INT8 | 1 INT8 | 1 INT8 | 1 INT8 |
| INT8 `6x64x64` | 6 INT8 | INT8: 3 with 2 cores, 1 with 6 | CPU | INT8: 3 with 2 cores, 1 with 6 |
| INT8 `64x512x512` | 64 INT8 | 1 INT8 | CPU | 1 INT8 |

`test_env_precedence` in [`freetpu_malibu_multicore_test.cpp`](../libfreetpu/tests/freetpu_malibu_multicore_test.cpp) checks this table on a simulated device.
