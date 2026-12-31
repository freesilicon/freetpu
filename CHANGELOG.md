# Changelog

All notable changes to `freesilicon/freetpu` are documented here.

## Unreleased

### Added
- **Tensor G6 row batches** (`FREETPU_GEMM_CORES=2..6`): INT8 GEMMs with 8 or more rows run up to `72 x 512 x 2048` in one launch on up to six cores. These GEMMs ran on the CPU before. Calls with too little work still do.
- **Tensor G6 Q8_0 on W8A16**: quantized GEMMs with any `K` and `N` are padded and sliced to W8A16 tiles, and `M > 1` runs row by row. `FREETPU_GEMM_CORES` row batches keep priority.
- `cpu_fb` in the `FREETPU_PROFILE=1` output counts tiles that ran on the CPU.
- **SouthBound transport** (`-DFREETPU_ENABLE_SOUTHBOUND=ON`, off by default): runs a model container through the phone's own `libedgetpu_litert.so`, for processes that cannot open `/dev/edgetpu-soc`. Internal interface, not used by the direct path yet. See [`docs/libfreetpu/southbound.md`](docs/libfreetpu/southbound.md).

### Fixed
- Tensor G6 core splits hung with several output blocks on a tile, and with one core on the last tile.
- Narrow-memory reservation of Tensor G6 W8A16 `1536x512` and `2048x512`.

### Changed
- `FREETPU_W8A16` defaults to `1` on Tensor G6. Set it to `0` for the INT8 path.
- The strict weight hash runs eight lanes side by side. It is 2.6 to 4.4 times faster on Tensor G6, which makes a W8A16 `1x2048x2048` call 3 times faster.
- GEMM calls hash the weights once for all rows. Tensor G6 W8A16 calls with `M > 1` hashed them again for every row, 64 times for `M = 64`.

## [0.2.2] - 2026-12-08

### Changed
- **Repository scope split:** Focused `freesilicon/freetpu` on the Google Tensor EdgeTPU (`Tensor G5` today, `G6+` next) C11/C++17 library, FreeTile emitter, AOT guard, and ISA specs. Extracted the Cloud TPU (`v5e`/`v6e`/`tpu7x`) stack (`libopentpu`, `llama-cpp-cloudtpu`, `ops`, `router`, Cloud tools/docs) with full git history to [freesilicon/freetpu-cloud](https://github.com/freesilicon/freetpu-cloud).
- **Removed legacy `llama-cpp-edgetpu/` overlay:** Superseded by upstream [`ggml-org/llama.cpp#33715`](https://github.com/ggml-org/llama.cpp/pull/33715) (`ggml-freetpu`). The historical overlay remains accessible at immutable tag `v0.2.1`.
- **Moved bare-metal runner & reports:** Relocated `runtime/` to `tools/runner/` and benchmark reports to `docs/benchmarks/`.
- **Header & build hygiene:**
  - Relocated `edgetpu_buenos_uapi.h` to `libfreetpu/include/freetpu/` and private wire/UAPI headers (`litebuf_vii_wire.h`, `gcip_uapi.h`, `gxp_laguna_uapi.h`) to `libfreetpu/src/abi/`.
  - Added root `CMakeLists.txt` (parsing version directly from `libfreetpu/include/freetpu.h`) while keeping `cmake -S libfreetpu` standalone-compatible.
  - Defaulted `FREETPU_WERROR=OFF` for downstream installs (kept `ON` in CI) and made missing `freetile/` fail closed when `FREETPU_ENABLE_FREETILE=ON`.
  - Added relocatable `freetpu.pc` (`pkg-config`) and pure-C11 offline mock example [`examples/minimal_gemm.c`](examples/minimal_gemm.c).
  - Updated `packaging/arch/PKGBUILD` to `0.2.2` and `https://github.com/freesilicon/freetpu`.
- **Documentation:** Rewrote `README.md` in a concise library reference layout and added `CONTRIBUTING.md`, `docs/api.md`, and `docs/env-vars.md`.

### Compatibility
- Zero C11 ABI, symbol, struct-layout, or enum-value changes relative to `v0.2.1`.
- Tag `v0.2.1` (`663e4e0`) is untouched.

## [0.2.1] - 2026-12-06

### Fixed
- Clamped `weight_cache_default_max_entries` for finite `RLIMIT_NOFILE` limits (e.g., `1920` entries at `RLIMIT_NOFILE = 4096`) to prevent `EMFILE` descriptor exhaustion under sustained quantized workloads ([#60](https://github.com/freesilicon/freetpu/pull/60)).

### Added
- Added lightweight `freetpu_is_available()` hardware availability probe ([#59](https://github.com/freesilicon/freetpu/pull/59)).

## [0.2.0] - 2026-12-05

### Changed
- Renamed public C11/C++17 library, header, symbols, and CMake package from `libopenbuenos` / `ob_*` to canonical `libfreetpu` / `freetpu.h` / `freetpu_*` ([#54](https://github.com/freesilicon/freetpu/pull/54), [#55](https://github.com/freesilicon/freetpu/pull/55), [#58](https://github.com/freesilicon/freetpu/pull/58)).
- Added `aot-guard` 5-input SHA-256 AOT cache validator and `< 4 MiB` SRAM partitioner ([#53](https://github.com/freesilicon/freetpu/pull/53)).
