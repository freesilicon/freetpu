# Proof: Branchless VREG IQ4_XS Select-Tree LUT (freesilicon/freetpu#43)

## Issue context (quoted baseline, not this PR's measurement)

Issue #43 reports that on Cloud TPU `v5e`/`v6e`, XLA `gather`-based
4-bit codebook dequantization hits a compiler cliff on non-power-of-2
MoE shapes (e.g. `2304x2304`), and that a branchless VREG select-tree
LUT measured **211x vs XLA gather, faster than BF16** on live silicon.
Those timing numbers are the issue's baseline. **This PR makes no new
hardware timing claim**: its proof is host bit-exactness + static IR
verification + a ready-to-run on-device benchmark command (below).

## What shipped

| Piece | Location |
|---|---|
| Select-tree core (15 selects, 0 gather), IQ4_XS/IQ4_NL/NF4/FP4 tables, GGUF block dequant + matmul, StableHLO snippet emitter | `freetile/include/freetile/select_tree_lut.hpp`, `freetile/src/select_tree_lut.cpp` |
| FreeTile IR wiring: `QuantFormat::IQ4_XS/IQ4_NL/NF4/FP4`, `quant_is_codebook4()`, U4 planner/validator path | `freetile/include/freetile/tile_ir.hpp`, `freetile/src/tile_ir.cpp` |
| Mosaic guard: codebook formats refuse numeric uitofp dequant and route to the StableHLO select-tree | `freetile/src/mosaic_emitter.cpp` |
| Cloud TPU StableHLO lowering: `emit_select_tree_lut4_program()` (complete module, builder-native `stablehlo.select`) | `llama-cpp-cloudtpu/stablehlo_emitter.hpp`, `llama-cpp-cloudtpu/stablehlo_emitter.cpp` |
| Python/NumPy mirror + tests | `tools/select_tree_lut.py`, `tools/test_select_tree_lut.py` |
| C++ bit-exact tests | `freetile/tests/test_select_tree_lut.cpp`, `llama-cpp-cloudtpu/tests/test_cloudtpu_host.cpp` (`test_select_tree_lut4_program`) |

Algorithm: for index bits `b0..b3`, level 0 computes
`s_i = select(b0, T[2i+1], T[2i])` (8 selects), then 4, 2, 1 selects
on `b1`, `b2`, `b3` — 15 selects total, every leaf a VREG constant,
zero dynamic memory gather. 2/3-bit codebooks truncate the same tree
(3 / 7 selects, `select_tree_f32(idx, table, bits)`); grid codebooks
(IQ2/IQ3-style) apply the primitive per scalar sub-lookup.

## Host-verified proof (this PR, observed)

All diffs are select-tree vs direct-index reference with identical
scale arithmetic and float accumulation order, so `0.0` is exact, and
the IQ4_XS dequantizer was additionally cross-checked `0.0` against
the independent `libopenbuenos` scalar reference
(`ob::quant::dequant_row_scalar_f32`, `K=2304`).

| Check | Result |
|---|---|
| Exhaustive 16-index tree vs table (IQ4_NL, IQ4_XS, NF4, FP4; f32 + i32 mask-blend) | exact |
| IQ4_XS dequant, full weight matrices `2304², 3072², 4096², 6144²` (every row) | `max_abs_diff = 0.0` |
| IQ4_XS dequant+matmul `1x2304x2304` full; `64/128x2304x2304`, `128x3072x3072`, `128x4096x4096`, `64x6144x6144` at full K,N with M-tile 8 (CI speed) | `max_abs_diff = 0.0` |
| IQ4_NL, NF4, FP4 dequant rows | `max_abs_diff = 0.0` |
| Emitted StableHLO (both emitters, `2304/3072/4096/6144`) | exactly 15 `stablehlo.select`, **0 `stablehlo.gather`** |
| FreeTile planning `IQ4_XS` on v5e+v6e, K=N in {2304, 3072, 4096, 6144}, M=64 | plans; U4 weights; Mosaic refuses with select-tree diagnostic |
| ASan+UBSan (`-fno-sanitize-recover=all`) on the new C++ suite | clean |
| Repo suites: `make -C freetile test`, `make -C libopenbuenos verify-header-host host test`, `make -C libopentpu verify-header-host host test`, cloudtpu host test (mock), Python tests | all pass |

Reproduce (host, no TPU required):

```bash
make -C freetile test                       # includes test_select_tree_lut
python3 tools/select_tree_lut.py --self-test
python3 tools/test_select_tree_lut.py -v
# llama-cpp-cloudtpu host suite (CMake hosts):
cmake -S llama-cpp-cloudtpu -B build-cloudtpu -DCMAKE_BUILD_TYPE=Release
cmake --build build-cloudtpu && ctest --test-dir build-cloudtpu --output-on-failure
```

Known scope limits, stated plainly: the FreeTile planner's existing
`M <= 64` small-batch scope is unchanged (the host dequant+matmul
reference covers any M; the `128x...` shapes are verified at M-tile 8
with full K and N). The select-tree is wired as the StableHLO
codebook lowering (`emit_select_tree_lut4_program` + snippet emitter);
GGUF `IQ4_XS` tensor ingestion in `ggml-cloudtpu.cpp` (new storage
kind) remains follow-up work and is not claimed here.

## Live Cloud TPU benchmark (ready to run, not run by this PR)

On a Cloud TPU `v5e`/`v6e` VM with `libtpu.so`:

```bash
# 1. Correctness on silicon (same host suite, live PJRT):
CLOUDTPU_MOCK=0 ./build-cloudtpu/test_cloudtpu_host
# 2. Timing harness entry points already in this repo:
python3 tools/colab_tpu_bench.py --help
python3 tools/select_tree_lut.py --bench-harness
# Compare: select-tree StableHLO (this PR) vs a gather-based LUT vs BF16
# dense at 1x2304x2304, 128x2304x2304, 128x4096x4096; expect the issue's
# qualitative result (gather cliff removed). Report observed numbers
# with the exact libtpu/TPU build; do not reuse the issue's 211x figure
# as this PR's result.
```
