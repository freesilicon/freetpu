# SouthBound Transport (Optional, No Root)

`libfreetpu` normally opens `/dev/edgetpu-soc` itself. Where that is not allowed, this transport runs programs through the phone's own TPU service instead. It loads the system's `libedgetpu_litert.so` with `dlopen` and uses the SouthBound API that Google publishes under Apache-2.0 in LiteRT ([`sb_api.h`](https://github.com/google-ai-edge/LiteRT/blob/952c8115a6ab63a17691d113a2001ad9412807ce/litert/vendors/google_tensor/dispatch/sb_api.h)). No vendor file or header is part of this repository.

The transport declares the few functions, constants and attribute keys it needs itself. They all come from the same public LiteRT commit: `sb_api.h` for functions and constants, [`sb_api_features.h`](https://github.com/google-ai-edge/LiteRT/blob/952c8115a6ab63a17691d113a2001ad9412807ce/litert/vendors/google_tensor/dispatch/sb_api_features.h) for the first version with each feature, [`litert_dispatch_device_context.cc`](https://github.com/google-ai-edge/LiteRT/blob/952c8115a6ab63a17691d113a2001ad9412807ce/litert/vendors/google_tensor/dispatch/litert_dispatch_device_context.cc) for `edgetpu_use_tpu_tachyon` and [`litert_dispatch_graph.cc`](https://github.com/google-ai-edge/LiteRT/blob/952c8115a6ab63a17691d113a2001ad9412807ce/litert/vendors/google_tensor/dispatch/litert_dispatch_graph.cc) for `edgetpu_performance_mode`.

It is off by default:

```sh
cmake -S . -B build -DFREETPU_ENABLE_SOUTHBOUND=ON
```

With the option off, `libfreetpu.a` contains no reference to `dlopen`, `dlsym`, or SouthBound symbols. With it on, the direct `/dev/edgetpu-soc` path remains the strict default unless explicitly opted in at runtime. Internal declarations live in [`libfreetpu/src/freetpu_southbound.h`](../../libfreetpu/src/freetpu_southbound.h) and [`libfreetpu/src/freetpu_transport.h`](../../libfreetpu/src/freetpu_transport.h).

## Clean-room `DMG0` container builder

The TPU service takes a `DMG0` multi-graph model container, not a bare `DGC0`. [`libfreetpu/src/freetpu_southbound_container.cpp`](../../libfreetpu/src/freetpu_southbound_container.cpp) builds and validates `DMG0` containers 100% clean-room from Apache-2.0 FlatBuffers wire encoding and FreeTPU's existing clean-room `DGC0` framing (`DWS0`/`DGD0`/`ExternalBuffer`).

| Function | Purpose |
| --- | --- |
| `ob::build_southbound_program` | Wraps one validated `DGC0` (static-weight or weightless/dynamic-weight) into a `DMG0` `ob::SouthboundProgram`. |
| `ob::build_southbound_multigraph_container` | Packs one or more uniquely named `DGC0` functions into a single shared `DMG0` container. |
| `ob::build_southbound_gemm_program` | Emits a clean-room GEMM `DGC0` (static-weight or 2-input dynamic-weight) and packages it as a `SouthboundProgram`. |
| `ob::inspect_southbound_container` | Structurally validates `DMG0` headers, alignment, function names, and embedded `DGC0` descriptors. |

| `SouthboundProgram` field | Meaning |
| --- | --- |
| `container` | `DMG0` container bytes, with or without static weights. Each embedded `DGC0` payload is 4096-byte aligned (preserving 4096-byte `DGD0` and 64-byte `DWS0`/`MultiExecutable`/`ExternalBuffer` alignment). The transport keeps the bytes alive until the model is unloaded, as `sb_api.h` requires. |
| `function` | Non-empty name of the function inside the `DMG0` container. |
| `input_bytes`, `output_bytes` | Size of each input and output, none of them 0. They are bound by position, so the order matches the program. |

Static weights are optional (`weights = nullptr`, `weights_size = 0`):

- For **weightless / dynamic-weight / MoE-pool graphs** (2-input `DGC0` with no `ext[2]`), pass `weights = nullptr, weights_size = 0` and pass the weight buffer as an ordinary input tensor at run time without rebuilding the container.
- For **static-weight graphs** (`DGC0` with `ext[2]`), passing `weights = nullptr, weights_size = 0` keeps the embedded `ext[2]` bytes as-is, while passing a matching `(weights, weights_size)` buffer splices the new static weights into `ext[2]` and refreshes `DGC0` hashes.

The builder enforces non-empty NUL-free function names, strict `DGC0` parsing, 64-byte `ExternalBuffer` alignment, non-zero I/O byte counts, and FlatBuffer size overflow guards (`<= 0x70000000` bytes).

## Opt-in `freetpu_context_create` wiring

The public C API (`freetpu.h`) is unchanged. When built with `-DFREETPU_ENABLE_SOUTHBOUND=ON`, callers opt in via environment variables while leaving direct `/dev/edgetpu-soc` as the default:

```sh
FREETPU_TRANSPORT=southbound ./your_app
```

- `FREETPU_TRANSPORT`: unset or `direct` uses `/dev/edgetpu-soc` (default). `southbound` opens `ob::SouthboundDevice` (returns `FREETPU_ERR_UNSUPPORTED` when built with `-DFREETPU_ENABLE_SOUTHBOUND=OFF`). Any other value returns `FREETPU_ERR_INVALID_ARG`.
- `FREETPU_SOUTHBOUND_LIB`: optional explicit shared library path passed to `SouthboundOptions::library_path` (for stand-in testing or custom paths; unset loads the phone's `libedgetpu_litert.so` with the `LD_LIBRARY_PATH` guard).
- `perf_mode` (`freetpu_config_t::perf_mode`, `FREETPU_PERF_MODE`, and `freetpu_context_set_perf_mode`) maps `0..5` directly to `SouthboundOptions::performance_mode` (`edgetpu_performance_mode`). Older libraries (`< 0.18` or missing `thrGraphAnnotateGraph`) skip it gracefully without failing graph load.
- `mock_mode = 1` continues to run the offline mock device regardless of `FREETPU_TRANSPORT`.
- Graphs registered via `freetpu_graph_register_dgc0` are automatically packaged into clean-room `DMG0` containers (`function = "main"`), cached in the context's LRU graph cache, and executed synchronously (`freetpu_context_credit_size(ctx) == 1`). Direct VII `override_params` is rejected with `FREETPU_ERR_UNSUPPORTED` (pass dynamic weights as an input buffer instead); high-level `freetpu_gemm_matmul_*` and `freetpu_gemm_swiglu_f32_quant` helpers automatically route through static-weight cached graphs on SouthBound so callers work without changes.

## Behavior

- **Runs** are synchronous and one at a time per process, because the SouthBound API is not thread-safe. The service has no timeout.
- **The lock** is one per process, for all calls made by this transport. It does not cover other code in the same process that uses `libedgetpu_litert.so`, such as LiteRT.
- **Containers:** the service may keep identical container bytes only once per context, and then one unload ends them for every model that uses them. The transport therefore compares the bytes itself, loads them once per device and unloads them with the last model. This also saves the memory for a second copy.
- **A failed run:** if invoke or wait fails, it is not known whether the TPU has stopped. Treat the outputs as undefined and do not reuse the buffers for anything else.
- **A refused release** can be repeated. A model cannot run anymore once `unload()` was called. If a failed `load()` cannot be undone, the next `load()` tries that first and fails if the service still refuses.
- **The library stays loaded** after the last device is closed. There is no `dlclose` on purpose, because the library may keep its own threads.
- **Buffers** are dma-bufs allocated from `/dev/dma_heap/system` on Linux/Android. Repeating a run with the same buffers skips attach and prepare. To update a buffer in place, pass the same handle as input and output. CPU cache syncs stay with the caller.
- **Speed:** sets LiteRT's public `edgetpu_performance_mode` to `5` (burst) unless told otherwise via `perf_mode` / `FREETPU_PERF_MODE`. Changes via `freetpu_context_set_perf_mode` apply to subsequent graph loads. If the library is too old or refuses the value, the program still runs.

| SouthBound version | Effect |
| --- | --- |
| below 0.15 | Not supported: no dma-buf registration. |
| below 0.17 | The function name is not sent, so the container must hold one function. |
| below 0.18 | No performance mode. |

- **In a terminal**, `LD_LIBRARY_PATH` must list `/system/lib64` before `/vendor/lib64`. Otherwise the client library aborts the process, so the transport refuses to load it. Only whole entries count, with or without a slash at the end. A `library_path` in `SouthboundOptions` (or `FREETPU_SOUTHBOUND_LIB`) bypasses this check.

## Test

`freetpu_southbound_test` runs offline against `tests/fake_southbound.cpp`, a stand-in library that enforces the call rules of `sb_api.h`, both with and without shared containers. It covers:

- `SouthboundDevice` lifecycle, version negotiation, error/release retry, shared containers, and thread serialization.
- Clean-room `DMG0` container construction and structural validation for static-weight, weightless/dynamic-weight, and multi-function containers (plus overflow, alignment, zero-byte, and malformed-input guards).
- End-to-end `freetpu_context_create` opt-in SouthBound wiring, default direct-path isolation, `perf_mode` propagation (`0..5` and `< 0.18` skip), and `-DFREETPU_ENABLE_SOUTHBOUND=OFF` rejection.

CMake builds it with the option on or off. CI also builds, installs and links the library with the option on, and checks that `libfreetpu.a` has no `dlopen` or `dlsym` with it off.
