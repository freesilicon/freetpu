# Proof: Phase-1 Branchless VREG IQ4_XS Select-Tree LUT (Refs #43)

## Scope & Issue Context

This PR delivers **Phase 1** for [freesilicon/freetpu#43](https://github.com/freesilicon/freetpu/issues/43)
(`Refs #43` — does **not** close `#43`): the host select-tree math,
GGUF `IQ4_XS`/`IQ4_NL` + sequential `NF4`/`FP4` decoders, standalone
StableHLO select-tree LUT emitters, TileIR codebook planning/Mosaic
refusal guard, and parity/sanitizer tests. Full `ggml-cloudtpu.cpp` runtime
GGUF ingestion/wiring, dispatch-amortized BF16 parity, bare-metal VFIO
`codebook_dequant`, and live Cloud TPU `v5e`/`v6e` silicon timing remain
open on `#43`.

Issue `#43` reports that on Cloud TPU `v5e-1`, XLA `gather`-based
4-bit codebook dequantization hits a compiler cliff tied to tensor size
on non-power-of-2 MoE shapes (e.g. `2304x2304`), and that a branchless
VREG select-tree LUT measured **211x vs XLA gather, faster than BF16**
using a `uint8` + NF4 proxy on live `v5e-1` silicon.
Those timing numbers are the issue's baseline. **This PR makes no new
hardware timing claim**: its proof is host bit-exactness + StableHLO IR
text/Mock-PJRT verification + ready-to-run on-device PJRT correctness
and TPU bench entry commands (below).

## What shipped

| Piece | Location |
|---|---|
| Select-tree core (15 selects, 0 gather), IQ4_XS/IQ4_NL/NF4/FP4 tables, GGUF IQ4_XS/IQ4_NL + sequential NF4/FP4 decoders + matmul, StableHLO snippet emitter | `freetile/include/freetile/select_tree_lut.hpp`, `freetile/src/select_tree_lut.cpp` |
| FreeTile IR wiring: `QuantFormat::IQ4_XS/IQ4_NL/NF4/FP4`, `quant_is_codebook4()`, `LoweringTarget::STABLEHLO_SELECT_TREE`, U4 planner/validator path | `freetile/include/freetile/tile_ir.hpp`, `freetile/src/tile_ir.cpp` |
| Mosaic guard: codebook formats throw to refuse numeric `uitofp` dequant (requiring the StableHLO select-tree lowering instead) | `freetile/src/mosaic_emitter.cpp` |
| Cloud TPU StableHLO lowering: `emit_select_tree_lut4_program()` (complete module, builder-native `stablehlo.select`, `U32`/`U8`/`U4`) | `llama-cpp-cloudtpu/stablehlo_emitter.hpp`, `llama-cpp-cloudtpu/stablehlo_emitter.cpp` |
| Python/NumPy reference mirror + tests (produces no MLIR IR) | `tools/select_tree_lut.py`, `tools/test_select_tree_lut.py` |
| C++ bit-exact & PJRT execution tests | `freetile/tests/test_select_tree_lut.cpp`, `llama-cpp-cloudtpu/tests/test_cloudtpu_host.cpp` (`test_select_tree_lut4_program`) |

Algorithm: for index bits `b0..b3`, level 0 computes
`s_i = select(b0, T[2i+1], T[2i])` (8 selects), then 4, 2, 1 selects
on `b1`, `b2`, `b3` — 15 selects total, every leaf a constant splat,
zero `stablehlo.gather` ops (VREG residency on TPU silicon remains to be
verified on `v5e`/`v6e` XLA compilation). 2/3-bit codebooks truncate the
same tree (3 / 7 selects, `select_tree_f32(idx, table, bits)`); grid
codebooks (IQ2/IQ3-style) apply the primitive per scalar sub-lookup.

## Host-verified proof (this PR, observed)

All diffs compare `use_select_tree=true` vs `false` with identical scale
arithmetic and float accumulation order, so bit-exact (`0.0` diff, matching
IEEE float bit patterns) holds by construction; the IQ4_XS decoder is
additionally verified in `test_select_tree_lut` against an independent inline
scalar decoder (`scalar_iq4_xs_ref`) on 14 sampled tail widths (`k=0..300`).

| Check | Result |
|---|---|
| Exhaustive 16-index tree vs table (IQ4_NL, IQ4_XS, NF4, FP4; f32 + i32 mask-blend) | bit-exact (incl. `-0.0f` sign bit) |
| IQ4_XS dequant, full weight matrices `2304², 3072², 4096², 6144²` (select-tree vs direct, every row) + 14 sampled tails `k=0..300` (vs direct & scalar ref) | `max_abs_diff = 0.0` (bit-exact) |
| IQ4_XS dequant+matmul `1x2304x2304` full; `64/128x2304x2304`, `128x3072x3072`, `128x4096x4096`, `64x6144x6144` at full K,N with M-tile 8 (CI speed) + tail matmul `k=0,1,31,257` | `max_abs_diff = 0.0` (bit-exact) |
| IQ4_NL (incl. 14 sampled tails `k=0..300`); NF4 & FP4 caller-supplied `scales32` + sequential nibbles (`dequant_codebook4_row`) | `max_abs_diff = 0.0` (bit-exact) |
| Emitted StableHLO (`emit_stablehlo_select_tree_lut4` snippet text check at `2304²` + SSA chaining; `emit_select_tree_lut4_program` text checks at `2304/3072/4096/6144` + Mock PJRT exec at `4x8`) | 15 `stablehlo.select`, **0 `stablehlo.gather`**; Mock PJRT exec bit-exact over `0..31` (`U32`/`U8`) and `0..15` repeated (`U4`) |
| FreeTile planning (`IQ4_XS` on `v5e`+`v6e` across `2304/3072/4096/6144`, `M=64`; `IQ4_NL`/`NF4`/`FP4` on `v6e`, `2304²`) | plans `STABLEHLO_SELECT_TREE` + U4 weights; Mosaic throws with select-tree diagnostic |
| ASan+UBSan (`-fno-sanitize-recover=all`) on the new C++ suite | clean |
| Repo suites: `cmake`/`make` `freetile` + `libopenbuenos` + `libopentpu` + `llama-cpp-cloudtpu` (mock) + Python tests | all pass |

Reproduce (host, no TPU required):

```bash
cmake -S freetile -B build-freetile -DCMAKE_BUILD_TYPE=Release
cmake --build build-freetile && ctest --test-dir build-freetile --output-on-failure
clang++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Wpedantic -Werror -Ifreetile/include freetile/src/select_tree_lut.cpp freetile/src/tile_ir.cpp freetile/src/mosaic_emitter.cpp freetile/tests/test_select_tree_lut.cpp -o /tmp/test_select_tree_san && /tmp/test_select_tree_san
make -C libopenbuenos verify-header-host host test
python3 tools/select_tree_lut.py --self-test
python3 tools/test_select_tree_lut.py -v
# llama-cpp-cloudtpu host suite (CMake hosts):
cmake -S llama-cpp-cloudtpu -B build-cloudtpu -DCMAKE_BUILD_TYPE=Release
cmake --build build-cloudtpu && ctest --test-dir build-cloudtpu --output-on-failure
```

Known scope limits, stated plainly: this PR delivers Phase 1 only (`Refs #43`);
the FreeTile planner's existing `M <= 64` small-batch scope is unchanged (the host
dequant+matmul reference covers any M; the `128x...` shapes are verified at
M-tile 8 with full K and N). Standalone StableHLO emitters (`emit_select_tree_lut4_program`
and snippet emitter) are verified via text assertions + Mock PJRT (`4x8` `U32`/`U8`/`U4`),
while `NF4`/`FP4` use sequential nibbles + caller-supplied `scales32` rather than
GGUF packed superblocks. Real XLA/StableHLO verifier (`stablehlo-opt`), GGUF `IQ4_XS`
tensor ingestion/wiring in `ggml-cloudtpu.cpp`, dispatch-amortized BF16 parity,
bare-metal VFIO `codebook_dequant`, and live Cloud TPU `v5e`/`v6e` silicon proof
remain open on `#43`.

## Live Cloud TPU verification & bench entry points (not run by this PR)

On a Cloud TPU `v5e`/`v6e` VM with `libtpu.so`:

```bash
# 1. Correctness on silicon (runs test_select_tree_lut4_program on live PJRT):
CLOUDTPU_MOCK=0 ./build-cloudtpu/test_cloudtpu_host
# 2. Existing repo TPU bench CLI / command printer (performs no timing itself):
python3 tools/colab_tpu_bench.py --help
python3 tools/select_tree_lut.py --bench-harness
# Compare: select-tree StableHLO (this PR) vs a gather-based LUT vs BF16
# dense at 1x2304x2304, 128x2304x2304, 128x4096x4096; report observed
# numbers with the exact libtpu/TPU build (do not reuse #43's v5e-1 211x
# baseline as this PR's result).
```
