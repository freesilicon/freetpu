# freetpu-aot-guard

Standalone, zero-dependency clean-room C11 / C++17 module and test suite in [`freesilicon/freetpu`](https://github.com/freesilicon/freetpu).

`freetpu-aot-guard` provides two defensive runtime components for EdgeTPU / NNAPI / LiteRT compilation pipelines:

1. **`aot_cache_guard` — 5-Input Content-Addressed AOT Cache Keyer & Envelope Validator:**
   - Eliminates false cache hits when compilation callers reuse an opaque 32-byte token across modified graphs, edited weights, compiler updates, target changes, or option changes.
   - Computes a domain-separated, length-prefixed FIPS 180-4 SHA-256 cache key over all **5 inputs**:
     1. `graph_digest[32]` (SHA-256 of serialized graph topology / op list)
     2. `weights_digest[32]` (SHA-256 of model weights)
     3. `compiler_version` (non-empty compiler/runtime version string)
     4. `target_profile` (non-empty EdgeTPU hardware target profile string, e.g. `"tensor-g6-v1"`)
     5. `compile_options` (`execution_preference`, `priority`, `flags`, optional `extra_options`)
   - Provides constant-time digest comparison and a clean-room bounds/version validator for `[uint32_le hdr_len][header_bytes][payload_bytes][metadata_bytes]` AOT cache containers, catching truncated blobs, malformed headers, compiler/profile mismatches, key mismatches, and policy mismatches before reuse.

2. **`sram_partitioner` — `< 4 MiB` On-Chip SRAM Subgraph Partitioner:**
   - Prevents `~60 s` HAL compiler watchdog stalls (which ignore caller `setTimeout` values) triggered when over-eager EdgeTPU delegation includes oversize FP32 tail operators.
   - Performs overflow-safe tensor byte footprint calculation across `INT8`, `FP16`, `BF16`, `INT32`, `FP32`, and `INT64`/`FP64`.
   - Enforces a strict `< 4 MiB` (`4,194,304 B`) on-chip SRAM working-set budget (configurable), explicitly catching oversize tail ops such as `[1, 19206, 90]` `INT8 -> FP32 DEQUANTIZE` (`6,914,160 B > 4 MiB`) and peeling back immediately preceding wide tail `CONCATENATION` + `LOGISTIC` cascades.
   - Cuts the EdgeTPU delegate prefix cleanly (e.g., ops `0..259`) and routes the tail subgraph (`CONCATENATION + LOGISTIC + DEQUANTIZE + TFLite_Detection_PostProcess`) to `CPU/SME2` (when `has_sme2 = true`) or `CPU/NEON`.

## Repository Layout

```text
include/freetpu/
  aot_cache_guard.h    # C11 SHA-256, 5-input cache keyer & container envelope validator
  sram_partitioner.h   # C11 overflow-safe tensor sizing & <4 MiB SRAM graph partitioner
  aot_guard.hpp        # Idiomatic C++17 RAII / Span wrapper (exception-free)
src/
  sha256.c             # Zero-dependency FIPS 180-4 SHA-256 implementation
  aot_cache_guard.c    # 5-input content-addressed key derivation & container checks
  sram_partitioner.c   # <4 MiB SRAM working-set partitioning & tail cascade peeling
tests/
  test_aot_guard.cpp   # C++17 unit test suite (NIST SHA-256, 5-input keyer, warm hit, SRAM)
```

## Building & Testing

### Make (GNU Make 3.81+ / Clang)

```bash
make -C aot-guard test
```

This builds `src/*.c` with `clang -std=c11 -Wall -Wextra -Werror -Wpedantic`, runs a `-fno-exceptions` C++17 header smoke test, compiles `tests/test_aot_guard.cpp` with `clang++ -std=c++17 -Wall -Wextra -Werror -Wpedantic`, and executes all tests.

### CMake

```bash
cmake -S aot-guard -B build-aot-guard
cmake --build build-aot-guard
ctest --test-dir build-aot-guard --output-on-failure
```

## Quick Usage (C++17)

```cpp
#include "freetpu/aot_guard.hpp"

freetpu::CompileOptions opts{};
opts.execution_preference = 2U;
opts.priority = 100;
opts.flags = 0x01U;
opts.extra_options = "opt_level=3";

auto key = freetpu::AotCacheGuard::compute_key_from_buffers(
    graph_span, weights_span, "edgetpu-compiler-2026.05.11-0.5",
    "tensor-g6-v1", opts);

freetpu::SramPartitioner partitioner(
    FTPU_DEFAULT_SRAM_BUDGET_BYTES, /*has_sme2=*/true);
auto plan = partitioner.partition(ops);
```

## License

Licensed under the [Apache License, Version 2.0](../LICENSE).
