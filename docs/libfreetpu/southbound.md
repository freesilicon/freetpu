# SouthBound Transport (Optional, No Root)

`libfreetpu` normally opens `/dev/edgetpu-soc` itself. Where that is not allowed, this transport runs programs through the phone's own TPU service instead. It loads the system's `libedgetpu_litert.so` with `dlopen` and uses the SouthBound API that Google publishes under Apache-2.0 in LiteRT ([`sb_api.h`](https://github.com/google-ai-edge/LiteRT/blob/952c8115a6ab63a17691d113a2001ad9412807ce/litert/vendors/google_tensor/dispatch/sb_api.h)). No vendor file or header is part of this repository.

The transport declares the few functions, constants and attribute keys it needs itself. They all come from the same public LiteRT commit: `sb_api.h` for functions and constants, [`sb_api_features.h`](https://github.com/google-ai-edge/LiteRT/blob/952c8115a6ab63a17691d113a2001ad9412807ce/litert/vendors/google_tensor/dispatch/sb_api_features.h) for the first version with each feature, [`litert_dispatch_device_context.cc`](https://github.com/google-ai-edge/LiteRT/blob/952c8115a6ab63a17691d113a2001ad9412807ce/litert/vendors/google_tensor/dispatch/litert_dispatch_device_context.cc) for `edgetpu_use_tpu_tachyon` and [`litert_dispatch_graph.cc`](https://github.com/google-ai-edge/LiteRT/blob/952c8115a6ab63a17691d113a2001ad9412807ce/litert/vendors/google_tensor/dispatch/litert_dispatch_graph.cc) for `edgetpu_performance_mode`.

It is off by default:

```sh
cmake -S . -B build -DFREETPU_ENABLE_SOUTHBOUND=ON
```

With the option off, `libfreetpu.a` contains no reference to `dlopen`. With it on, the direct path still does not use the transport. The interface is internal for now: [`libfreetpu/src/freetpu_southbound.h`](../../libfreetpu/src/freetpu_southbound.h).

## Interface to the container builder

The service takes a model container, not a bare `DGC0`. The builder fills one struct per program:

| `SouthboundProgram` field | Meaning |
| --- | --- |
| `container` | Container bytes, with or without weights. The transport keeps them until the model is unloaded, as `sb_api.h` requires. |
| `function` | Name of the function inside the container. |
| `input_bytes`, `output_bytes` | Size of each input and output, none of them 0. They are bound by position, so the order has to match the program. |

The service keeps its own copy of weights inside the container, so changing those needs a new container. Weights that change between runs, such as a pool of experts, are passed as an ordinary input instead.

## Behavior

- **Runs** are synchronous and one at a time per process, because the SouthBound API is not thread-safe. The service has no timeout.
- **The lock** is one per process, for all calls made by this transport. It does not cover other code in the same process that uses `libedgetpu_litert.so`, such as LiteRT.
- **Containers:** the service may keep identical container bytes only once per context, and then one unload ends them for every model that uses them. The transport therefore compares the bytes itself, loads them once per device and unloads them with the last model. This also saves the memory for a second copy.
- **A failed run:** if invoke or wait fails, it is not known whether the TPU has stopped. Treat the outputs as undefined and do not reuse the buffers for anything else.
- **A refused release** can be repeated. A model cannot run anymore once `unload()` was called. If a failed `load()` cannot be undone, the next `load()` tries that first and fails if the service still refuses.
- **The library stays loaded** after the last device is closed. There is no `dlclose` on purpose, because the library may keep its own threads.
- **Buffers** are dma-bufs. Repeating a run with the same buffers skips attach and prepare. To update a buffer in place, pass the same handle as input and output. CPU cache syncs stay with the caller.
- **Speed:** sets LiteRT's public `edgetpu_performance_mode` to `5` (burst) unless told otherwise. If the library is too old or refuses the value, the program still runs.

| SouthBound version | Effect |
| --- | --- |
| below 0.15 | Not supported: no dma-buf registration. |
| below 0.17 | The function name is not sent, so the container must hold one function. |
| below 0.18 | No performance mode. |

- **In a terminal**, `LD_LIBRARY_PATH` must list `/system/lib64` before `/vendor/lib64`. Otherwise the client library aborts the process, so the transport refuses to load it. Only whole entries count, with or without a slash at the end. A `library_path` in `SouthboundOptions` bypasses this check.

## Test

`freetpu_southbound_test` runs offline against `tests/fake_southbound.cpp`, a stand-in library that enforces the call rules of `sb_api.h`, both with and without shared containers. CMake builds it with the option on or off. CI also builds, installs and links the library with the option on, and checks that `libfreetpu.a` has no `dlopen` or `dlsym` with it off.
