# Proof: `libfreetpu` Canonical Weight-Cache Cap & Auto-Sizing (Refs #40)

## Scope & Issue Context

This PR completes the canonical `libfreetpu` weight-cache cap surface for
[freesilicon/freetpu#40](https://github.com/freesilicon/freetpu/issues/40)
following the `libopenbuenos` -> `libfreetpu` rename in `#54` / `#55`
(`Refs #40` — does **not** close `#40`; live Pixel 10 solo + DSpark silicon
re-benchmark proof remains open on `#40`).

Core `MemAvailable`-guarded auto-sizing (`MemAvailable/3` below `2 GiB`,
`min(1536 MiB, MemAvailable/2)` at `>= 2 GiB`, `512 MiB` explicit OOM headroom
guard, `1 MiB` floor) and telemetry (`ob_weight_cache_stats_t`,
`ob_context_set_weight_cache_cap`, `ob_context_get_weight_cache_stats`) landed
in `#45`. This PR wires the canonical `FREETPU_*` environment variables and
C11/C++17 aliases across `libfreetpu` and `llama-cpp-edgetpu`, extends host and
adversarial coverage, and enables `openbuenos_adversarial_test` in the `Make`
test target as well as CMake/CTest.

## What Shipped

| Surface | Location | Summary |
|---|---|---|
| Canonical env vars & precedence | `libfreetpu/src/ob_gemm.cpp`, `llama-cpp-edgetpu/ggml-edgetpu.cpp` | Adds `FREETPU_WEIGHT_CACHE_MB`, `FREETPU_CACHE_CAP` (`> 1048576` byte cap >= 1.5 GiB; `<= 1048576` graph-entry count), and `FREETPU_WEIGHT_CACHE_ENTRIES` with canonical-first precedence and backwards-compatible `OPENBUENOS_*` fallback. |
| Canonical C11/C++17 aliases (ABI-neutral) | `libfreetpu/include/freetpu.h` | Exposes `FREETPU_HAS_WEIGHT_CACHE_STATS`, `freetpu_weight_cache_stats_t`, `freetpu_context_set_weight_cache_cap`, and `freetpu_context_get_weight_cache_stats` without altering `ob_config_t` (48 B LP64) or `ob_profile_stats_t` (216 B LP64). |
| Build, tests & docs | `libfreetpu/Makefile`, `libfreetpu/tests/openbuenos_host_test.cpp`, `libfreetpu/tests/openbuenos_adversarial_test.cpp`, `docs/libfreetpu/README.md` | Wires `openbuenos_adversarial_test` into `make -C libfreetpu test`, verifies `FREETPU_*` hostile inputs, precedence, `w_peak = 916 MiB` zero steady-state evictions, and OOM headroom clamping. |

## Host-Verified Proof (Observed)

| Check | Result |
|---|---|
| `make -C libfreetpu verify-header-host host test` (`-Wall -Wextra -Wpedantic -Werror`) | PASS (`28/28` host suites + `openbuenos_adversarial_test` + `ob_quant_unpack_test` + `openbuenos_pool_guards_test`) |
| `clang -x c -std=c11 -fsyntax-only -Wall -Wextra -Werror -Ilibfreetpu/include llama-cpp-edgetpu/openbuenos_shim.c` | PASS |
| ASan + UBSan (`-fsanitize=address,undefined -fno-sanitize-recover=all`) on `openbuenos_adversarial_test` | PASS (`0` errors) |
| TSan (`-fsanitize=thread -fno-sanitize-recover=all`) on `openbuenos_adversarial_test` | PASS (`0` warnings) |
| `w_peak = 916 MiB` steady-state eviction check (`16 GiB` auto `1536 MiB`, Pixel 10 `2688 MiB -> 1344 MiB`, explicit `FREETPU_CACHE_CAP=1610612736`) | `0` cold evictions, `0` steady-state evictions (`896 MiB` control triggers `> 0` evictions) |
| OOM headroom clamp (`4 GiB` available + `FREETPU_WEIGHT_CACHE_MB=4096` / `OPENBUENOS_CACHE_CAP=4294967296`) | Clamped to `3584 MiB` (`MemAvailable - 512 MiB`) |

Reproduce (host, no device required):

```bash
make -C libfreetpu verify-header-host host test
clang -x c -std=c11 -fsyntax-only -Wall -Wextra -Werror -Ilibfreetpu/include llama-cpp-edgetpu/openbuenos_shim.c
```

## Remaining Human-Gated Hardware Proof (Open on #40)

Live Pixel 10 (`Tensor G5`) silicon re-benchmark comparing the `896 MiB` cap
baseline (`0.60 t/s` solo / `1.05 t/s` with DSpark speculative decode) against
the zero-thrash `libfreetpu` auto-sized / `FREETPU_WEIGHT_CACHE_MB=1536` cap on
`PocketCoder-13B-A3B-Q4_0.gguf` was intentionally **not** run in this host PR
and remains open as a human-gated device proof step on `#40`.
