# Proof: Phase-2 Branchless VREG IQ4_XS Select-Tree Kernel & Runtime Wiring (Refs #43)

## Scope & Issue Context

This PR delivers **Phase 2** for [freesilicon/freetpu#43](https://github.com/freesilicon/freetpu/issues/43)
(`Refs #43` — does **not** close `#43`), building on the Phase-1 host math and
standalone select-tree primitives landed in `#46`.

What Phase 2 completes on host/Mock-PJRT + GGML runtime:
- **Cloud TPU `IQ4_XS_LUT` & `IQ4_NL_LUT` StableHLO lowering (`llama-cpp-cloudtpu/stablehlo_emitter.{hpp,cpp}`):** wires the 4-level branchless VREG select-tree LUT (`15` `stablehlo.select`, **`0` `stablehlo.gather`**) directly into `emit_stablehlo_program()` for `MUL_MAT` (`F32` exact with `precision = [HIGHEST, HIGHEST]`, `BF16` MXU + `mm_pad_m` small-batch decode padding, `FP8` MXU on `tpu7x`, SPMD `SHARD_N`/`SHARD_K`), `GET_ROWS`, and `CPY`, supporting both native `U4` and packed `U8` bitcast-to-`U4` HBM storage.
- **GGUF `GGML_TYPE_IQ4_XS` & `GGML_TYPE_IQ4_NL` runtime ingestion (`llama-cpp-cloudtpu/ggml-cloudtpu.cpp`):** alignment-safe byte-offset unpacking of canonical 136-byte/256-weight `block_iq4_xs` (split nibbles + 6-bit sub-scales `ls - 32` + `kvalues_iq4nl`) and 18-byte/32-weight `block_iq4_nl` into K-major N-minor HBM buffers, lossless readback via 8-byte header metadata, HBM allocation sizing, partial-upload slot shape/type recording for SPMD consistency, and `MUL_MAT`/`GET_ROWS` dispatch.
- **Portable FreeTile `codebook_dequant` semantic op & codebook extensibility (`freetile/`):** adds `CodebookDequantOp` / `plan_codebook_dequant_op()` across all 4 scalar 4-bit codebook formats (`IQ4_XS`, `IQ4_NL`, `NF4`, `FP4`) targeting Cloud TPU (`stablehlo.select_tree` with `v5e` 16 MiB VMEM gather-cliff characterization `<= 5.31M` vs `>= 9.44M` elements), ARM SME2 (`sme2.luti4`), Qualcomm HVX (`hvx.vlut`), and PowerVR Volcanic (`volcanic.select_tree`); adds generic 1..4-bit `emit_stablehlo_select_tree_lut()` (`3` / `7` / `15` selects, `0` gather — composable scalar sub-lookup primitive for future grid-codebook decoders such as `IQ2_XXS`/`IQ3_XXS`) and packed 18-byte/32-weight `BlockCodebook4` (`NF4`, `FP4_E2M1`, `IQ4_NL`) dequantization.
- **Gates 1–4 Reproducible Cloud TPU Benchmark Script (`tools/select_tree_lut.py --emit-jax-bench`):** clean-room script feeding canonical 136-byte `IQ4_XS` superblocks, asserting `0.0` parity (including an independent scalar row-0 decoder) before timing, sweeping `512^2..6144^2`, testing XLA gather footguns (`mode="promise_in_bounds"`, `int32`, flat 1D indices), and running dispatch-amortized `lax.fori_loop` `BF16` parity with `jax.lax.optimization_barrier` + lowered/compiled IR checks.

**This PR makes no new live-silicon timing claim.** Live Cloud TPU `v5e`/`v6e`
timing runs and bare-metal `/dev/vfio/0` (`MAPS_LIBTPU=0`) proof remain
human-gated follow-ups on `#43`. Scope boundaries, stated plainly:
- Standalone `test_cloudtpu_host` verifies `stablehlo_emitter` + Host Mock PJRT
  directly (passing unpacked `U4`/`U8` indices and scales): the `2304 / 3072 / 4096 / 6144`
  x `M=1,64,128` MLIR sweep verifies `IQ4_XS_LUT`, while executable IEEE bit-exact
  `MUL_MAT` and `GET_ROWS` parity runs on `M=4, K=256, N=16` for both `IQ4_XS_LUT`
  and `IQ4_NL_LUT`.
- GitHub CI's `llama.cpp b12608` overlay job compiles `ggml-cloudtpu.cpp` against
  pinned `b12608` headers and runs `test-backend-ops` (`ADD`, `RMS_NORM`, `SCALE`);
  end-to-end GGML `IQ4_XS`/`IQ4_NL` `test-backend-ops -o MUL_MAT` execution on
  live Cloud TPU remains part of the human-gated silicon verification below.

## Host-Verified Proof (Observed)

| Check | Result |
|---|---|
| `freetile` C++17 suite (`test_select_tree_lut`, `test_freetile`, `test_splines_and_flash_attn`, `test_buenos_parity`, `test_freetile_twin`) | PASS (`0.0` bit-exact diff on `2304^2 / 3072^2 / 4096^2 / 6144^2`, packed `NF4`/`FP4`/`IQ4_NL`, 2/3-bit 3/7-select MLIR, 4 portable `codebook_dequant` backends, Mosaic refusal guard) |
| `freetile` ASan + UBSan (`-fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Wpedantic -Werror`) | PASS (`0` errors/warnings) |
| `llama-cpp-cloudtpu` Host + Mock PJRT (`test_cloudtpu_host`, `pjrt_runtime_guards_test`) | PASS (`IQ4_XS_LUT` MLIR `15` selects / `0` gather across `2304 / 3072 / 4096 / 6144` x `M=1,64,128`; `HIGHEST` F32 dot precision + IEEE bit-exact `MUL_MAT` & `GET_ROWS` parity on `M=4, K=256, N=16` for `IQ4_XS_LUT` `U4`/`U8`-bitcast and `IQ4_NL_LUT` `U4`; `BF16` `M=1` `pad8` `NMSE < 5e-4`) |
| `llama-cpp-cloudtpu` ASan + UBSan on `test_cloudtpu_host` | PASS (`0` errors) |
| Python syntax / CI suite (`tools/select_tree_lut.py`, `tools/test_select_tree_lut.py`) | `py_compile` + bench script `compile()` PASS locally; full NumPy suite runs in PR CI |
| GitHub CI (`llama.cpp b12608` overlay compile + `ADD`/`RMS_NORM`/`SCALE` + clean-room audit) | Runs on PR push in GitHub Actions |

Reproduce (host, no TPU required):

```bash
make -C freetile test
clang++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
  -Wall -Wextra -Wpedantic -Werror -Ifreetile/include \
  freetile/src/select_tree_lut.cpp freetile/src/tile_ir.cpp freetile/src/mosaic_emitter.cpp \
  freetile/tests/test_select_tree_lut.cpp -o /tmp/test_select_tree_san && /tmp/test_select_tree_san
cmake -S llama-cpp-cloudtpu -B build-cloudtpu -DCMAKE_BUILD_TYPE=Release
cmake --build build-cloudtpu && ctest --test-dir build-cloudtpu --output-on-failure
python3 tools/select_tree_lut.py --self-test
python3 tools/test_select_tree_lut.py -v
```

## Remaining Human-Gated Silicon Proof (Open on #43)

On an approved Cloud TPU `v5e` / `v6e` VM with `libtpu.so` (not run by this PR):

```bash
# 1. Live PJRT correctness (runs test_select_tree_lut4_program + test_iq4xs_select_tree_matmul_and_get_rows):
CLOUDTPU_MOCK=0 ./build-cloudtpu/test_cloudtpu_host

# 2. 5-gate timing sweep (canonical 136 B IQ4_XS parity, VMEM cliff 512^2..6144^2,
#    gather promise_in_bounds/int32/1D check, loop-carried lax.fori_loop BF16 parity):
python3 tools/select_tree_lut.py --emit-jax-bench > /tmp/tpu_iq4xs_bench.py
python3 /tmp/tpu_iq4xs_bench.py

# 3. GGML backend-ops verification on live Cloud TPU:
CLOUDTPU_MOCK=0 ./build-cloudtpu-b12608/bin/test-backend-ops test -b CLOUDTPU -o MUL_MAT
```
