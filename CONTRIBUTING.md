# Contributing to FreeTPU

Thank you for contributing to `freesilicon/freetpu`.

## Clean-Room Policy (Mandatory)

`freesilicon/freetpu` is strictly **clean-room open-source code and specification only**:

- **No proprietary binaries or artifacts:** Never commit `.so`, `.ko`, `.bin`, `.img`, `.apk`, `.gguf`, `.tflite`, `.dgc0`, `.dmg0`, or `dive_interp_rv64.bin`.
- **No proprietary source code:** All C/C++/Python implementations must be clean-room originals derived from public kernel UAPI contracts and independent hardware observation.
- **No private paths or internal notes:** CI enforces a clean-room audit rejecting local host paths, private organization references, and device serial numbers.

## Local Build & Test Loop (No Hardware Required)

All host tests run offline in mock mode (`freetpu_config_t::mock_mode = 1`):

```sh
# Build & test libfreetpu + C11 example with strict warnings
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFREETPU_WERROR=ON
cmake --build build -j
ctest --test-dir build --output-on-failure

# Test standalone FreeTile and AOT Guard suites
cmake -S freetile -B build-freetile -DCMAKE_BUILD_TYPE=Release
cmake --build build-freetile -j
ctest --test-dir build-freetile --output-on-failure

cmake -S aot-guard -B build-aot-guard -DCMAKE_BUILD_TYPE=Release -DFREETPU_AOT_GUARD_BUILD_TESTS=ON
cmake --build build-aot-guard -j
ctest --test-dir build-aot-guard --output-on-failure
```

To verify C11/C++17 header cleanliness:

```sh
make -C libfreetpu verify-header-host
```

## Public C11 ABI Stability

`libfreetpu/include/freetpu.h` is consumed directly by external backends such as `ggml-freetpu` in `llama.cpp`:

- Keep `freetpu.h` valid under strict `-std=c11 -Wall -Wextra -Wpedantic -Werror` and `-std=c++17`.
- Preserve existing C symbol names, struct layouts, and enum values across `0.2.x` releases; new capabilities should be strictly additive.
- Keep `FREETPU_API_VERSION_{MAJOR,MINOR,PATCH}` in `libfreetpu/include/freetpu.h` as the single version source of truth (CMake parses it automatically; update `packaging/arch/PKGBUILD` and `CHANGELOG.md` in sync when cutting a release).

## License

All contributions are licensed under the [Apache License 2.0](LICENSE).
