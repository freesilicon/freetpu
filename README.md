# FreeTPU (`libfreetpu`)

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-0.2.2-informational.svg)](CHANGELOG.md)
[![CI](https://github.com/freesilicon/freetpu/actions/workflows/ci.yml/badge.svg)](https://github.com/freesilicon/freetpu/actions/workflows/ci.yml)

Clean-room C11/C++17 userspace runtime library, FreeTile VLIW/DGC0 synthesizer, and hardware ISA specifications for **Google Tensor EdgeTPU** accelerators (Tensor G5 today; designed to extend to Tensor G6 and later generations). `libfreetpu` talks directly to `/dev/edgetpu-soc` and `/dev/dma_heap/system` with zero proprietary userspace `.so` dependencies and includes an offline host mock mode for CI and development.

> Looking for **Google Cloud TPU (`v5e` / `v6e` / `tpu7x`)** VFIO runtime, PJRT/StableHLO `llama.cpp` backend, container ops, or serving router? See [freesilicon/freetpu-cloud](https://github.com/freesilicon/freetpu-cloud).

---

## Version

`0.2.2` (public C11 ABI macros in [`libfreetpu/include/freetpu.h`](libfreetpu/include/freetpu.h); immutable tag `v0.2.1` remains unchanged for [`ggml-org/llama.cpp#33715`](https://github.com/ggml-org/llama.cpp/pull/33715)).

---

## Supported Hardware, OS & Data Types

### Hardware & OS

| Target | Status | Notes |
| --- | --- | --- |
| Google Tensor G5 (`buenos_a0`, Pixel 10 family) | Supported | Linux arm64 (`buenos.ko` ABI `1.4`) & Android arm64 (API 34+) |
| Linux / macOS host (x86_64, arm64) | Mock mode | Offline unit tests & API validation via `freetpu_config_t::mock_mode = 1` |
| Google Tensor G6 (`malibu` / `santafe`, Pixel 11 family) | Phase 1 | Target detection, CPU/SME2 affinity (`0x7C`), GXP/EdgeTPU topology headers & [`gxp_malibu_probe`](libfreetpu/tests/gxp_malibu_probe.cpp) live-verified; bare-metal ioctl bring-up gated on root/SELinux access |

### Data Types & Operations

| Layer | Supported Formats / Operations | Notes |
| --- | --- | --- |
| **`libfreetpu` C API** | `INT8`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS` GEMM; `W8A16` (FP16/BF16); Mode-A `GEMM + SiLU/GELU`; chained in-SRAM `SwiGLU`; immutable weight caching; external DMA-BUF import | Dynamic activation quantization with outlier channel peeling and saturation retry |
| **`ggml-freetpu` (`llama.cpp#33715`)** | Contiguous `F32` `MUL_MAT` (dynamically quantized to `Q8_0` / `INT8` on TPU; `M >= 16`, `K % 32 == 0`, `K <= 133144`) | Initial upstream PR; quantized weight formats and `MUL_MAT_ID` follow in subsequent PRs |

---

## Runtime Requirements & Clean-Room Policy

`freesilicon/freetpu` is strictly **clean-room source and specification only**. No proprietary binaries, firmware blobs, `.so`, `.ko`, `.dgc0`, or model files are distributed in this repository.

Running synthesized microkernels on physical Tensor G5 hardware requires:

1. Kernel device nodes: `/dev/edgetpu-soc` and `/dev/dma_heap/system` (see [`packaging/arch/99-edgetpu.rules`](packaging/arch/99-edgetpu.rules) for non-root udev access).
2. The device owner's **target-specific** RV64 DIVE interpreter image (`dive_interp_rv64.bin`; observed sizes: Buenos/G5 638,977 bytes, Santafe/G6 643,073 bytes; do not interchange), supplied locally via `FREETPU_DIVE_INTERP_PATH` or placed in one of the standard search paths (`/usr/share/freetpu/dive_interp_rv64.bin`, `/usr/local/share/freetpu/dive_interp_rv64.bin`, `$XDG_DATA_HOME/freetpu/dive_interp_rv64.bin`, or `/usr/lib/firmware/google/dive_interp_rv64.bin`). See [`freetpu_gemm_extract_dive_interp_from_dgc0`](docs/api.md#firmware-and-interpreter-extraction).

If `/dev/edgetpu-soc` is unavailable, `freetpu_is_available()` returns `0` cleanly without error.

---

## Build, Test & Install

### Prebuilt Releases (`FREETPU_ROOT` Drop-In)

Prebuilt `linux-aarch64`, `linux-x86_64`, and `android-arm64-v8a` release tarballs (containing `include/freetpu.h`, `lib/libfreetpu.a`, CMake config, `pkg-config`, and `bin/{tpu_soc_probe,freetpu_selftest}`) are published on [GitHub Releases](https://github.com/freesilicon/freetpu/releases):

```sh
tar -xzf libfreetpu-v0.2.2-linux-aarch64.tar.gz
# Point llama.cpp (or any CMake consumer) directly at the unpacked prefix:
cmake -S /path/to/llama.cpp -B build -DGGML_FREETPU=ON -DFREETPU_ROOT="$PWD/libfreetpu-v0.2.2-linux-aarch64"
```

### Standard Build & Install (Root CMake)

```sh
git clone https://github.com/freesilicon/freetpu.git
cd freetpu

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
cmake --install build --prefix /opt/freetpu
```

Standalone library configuration (`cmake -S libfreetpu -B build ...`) produces the same install tree:

- `<prefix>/include/freetpu.h`
- `<prefix>/include/freetpu/edgetpu_buenos_uapi.h`
- `<prefix>/lib/libfreetpu.a` (PIC static archive with FreeTile `BUENOS_A0` emitter embedded)
- `<prefix>/lib/cmake/freetpu/freetpuConfig.cmake` (`freetpu::freetpu`)
- `<prefix>/lib/pkgconfig/freetpu.pc`

### CMake Options

| Option | Default | Description |
| --- | --- | --- |
| `FREETPU_BUILD_TESTS` | `ON` | Build `libfreetpu` host unit tests and device self-test tools |
| `FREETPU_BUILD_EXAMPLES` | `ON` | Build `examples/minimal_gemm.c` (root CMake only) |
| `FREETPU_ENABLE_FREETILE` | `ON` | Embed the zero-dep C++17 FreeTile `BUENOS_A0` emitter (fails closed if `freetile/` is absent) |
| `FREETPU_FREETILE_DEFAULT_ON` | `OFF` | Enable FreeTile by default at runtime without `FREETPU_FREETILE=1` |
| `FREETPU_WERROR` | `OFF` | Treat compiler warnings as errors (enabled in CI) |

### Using with `llama.cpp`

After installing `libfreetpu` to `/opt/freetpu`, build `llama.cpp` with the [`ggml-freetpu`](https://github.com/ggml-org/llama.cpp/pull/33715) backend:

```sh
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_FREETPU=ON \
  -DFREETPU_ROOT=/opt/freetpu
cmake --build build --target test-backend-ops llama-bench llama-perplexity -j
```

---

## C API & Environment Variables

- Minimal offline C11 example: [`examples/minimal_gemm.c`](examples/minimal_gemm.c)
- Public C11/C++17 API reference (lifecycle, buffers, GEMM, immutable weight cache, async credits, status codes): [`docs/api.md`](docs/api.md)
- Runtime environment variables (`FREETPU_DIVE_INTERP_PATH`, `FREETPU_PROFILE`, `FREETPU_PERF_MODE`, `FREETPU_WEIGHT_CACHE_MB`, etc.): [`docs/env-vars.md`](docs/env-vars.md)

---

## Validation & Performance

### Offline Host Validation

```sh
ctest --test-dir build --output-on-failure
./build/freetpu_example_minimal_gemm
```

### Reference Tensor G5 Silicon Measurements

Measured on Google Pixel 10 Pro Fold (Tensor G5 `buenos_a0`, Linux `7.3.0-rc6`, `FREETPU_PROFILE=1` confirming hardware tiles and `hw_us > 0`):

| Workload | Command / Scope | FreeTPU | CPU Baseline | Notes |
| --- | --- | ---: | ---: | --- |
| `llama.cpp` `test-backend-ops` (`#33715`) | `test-backend-ops test -b FreeTPU` | **27/27 PASS** | — | `7,468` TPU tiles, `hw_us = 229 ms` |
| `llama-bench` `SmolLM2-135M-F32` (`pp512`, `-t 1/2/4`) | `llama-bench -p 512 -n 128 -t 1,2,4 -r 3` | **607 / 660 / 650 t/s** | 130 / 226 / 358 t/s | `4.67x / 2.92x / 1.81x` speedup (`~6,775` tiles, `hw_us ≈ 686 ms`) |
| `llama-perplexity` `SmolLM2-135M-F32` (WikiText-2) | `llama-perplexity -c 512 --chunks 100 -t 4` | **19.67 ± 0.36** | 18.92 ± 0.35 | Expected loss from F32→Q8_0/INT8 down-quant (`183,496` tiles, `hw_us = 19.5 s`) |

Detailed hardware microbenchmarks, DVFS/power sweeps, and quantized kernel reports live in [`docs/benchmarks/`](docs/benchmarks/PHASE8_PERF_REPORT.md).

---

## Architecture

<p align="center">
  <img src=".github/assets/architecture-diagram.svg" alt="FreeTPU execution pipeline from ggml-freetpu through libfreetpu and Litebuf VII to /dev/edgetpu-soc and the 4x4 serpentine PE mesh" width="100%">
</p>

---

## Repository Layout & Documentation

| Path | Purpose |
| --- | --- |
| [`libfreetpu/`](libfreetpu/include/freetpu.h) | Public C11/C++17 library (`freetpu.h`, `libfreetpu.a`, CMake/pkg-config, unit tests, `freetpu_selftest`, `tpu_soc_probe`) |
| [`freetile/`](freetile/README.md) | Zero-dependency C++17 Tile IR and `BUENOS_A0` VLIW/DGC0 emitter |
| [`aot-guard/`](aot-guard/README.md) | Zero-dependency C11/C++17 AOT cache key validator and `< 4 MiB` SRAM partitioner |
| [`examples/`](examples/minimal_gemm.c) | Minimal standalone C11 consumer example |
| [`tools/`](tools/emit_custom_gemm.py) | Standalone bare-metal runner ([`tools/runner/`](tools/runner/CMakeLists.txt)) and Python DGC0/ISA verification scripts |
| [`packaging/`](packaging/arch/PKGBUILD) | Arch Linux ARM `PKGBUILD` and udev rules |
| [`docs/`](docs/api.md) | API reference, env vars, hardware specs, errata, kernel ABI, Litebuf VII protocol, and ISA specifications |

### Key Documentation

- [C API Reference](docs/api.md) & [Environment Variables](docs/env-vars.md)
- [Hardware Specs (Tensor G5)](docs/hardware-specs.md), [Hardware Specs (Tensor G6 `malibu`)](docs/hardware-specs-malibu.md) & [Hardware Errata (`DEQUANTIZE(INT4)` & `W8A16`)](docs/hardware-errata.md)
- [Tensor G6 Phase 1 Bring-Up Proof](proof/malibu-tensor-g6-bringup/PROOF.md)
- [Litebuf VII Wire Protocol](docs/baremetal-vii/litebuf_vii_protocol.md) & [DVFS / Power States / WakeLock](docs/baremetal-vii/dvfs_power_states.md)
- [Kernel UAPI Reference](docs/kernel-abi/README.md)
- [Multi-Tile GEMM ISA](docs/isa-gemm/multitile_gemm_isa.md), [Tensor G6 GEMM Packets](docs/isa-gemm/tensor_g6_gemm_packets.md), [Chained Fusion & W8A16](docs/isa-gemm/chained_fusion_and_w8a16_spec.md), [DMA & TTU Bitfields](docs/isa-dma/dma_ttu_bitfields.md), [Vector ALU ISA](docs/isa-vec/vector_alu_isa.md), [`0x640` Minimax Splines](docs/int4-splines/splines_silu_gelu_exp.md)

---

## License

Licensed under the [Apache License 2.0](LICENSE).
