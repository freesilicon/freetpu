# Tensor G6 (`malibu` / `kodiak`) Phase 2 Live Silicon Bring-Up Proof

- **Target Hardware:** Google Pixel 11 Pro XL (`kodiak`, Tensor G6 `malibu` / `santafe`)
- **Active Build & Kernel:** `CP4A.261205.008.B2`, Linux `6.12.81-android16-6-gda51e9e59a3c-ab16583845-4k`, `aarch64`, `slot=_b`
- **Scope:** Phase 2 live `/dev/edgetpu-soc` (`santafe_a0` clean-room INT8 & W8A16 VLIW execution) and `/dev/gxp` (Aurora DSP ioctl verification) proof packet. Stock `CP4A.261205.008.B2` `slot=_b` partition images were backed up and SHA-256-verified locally prior to reversible root bring-up; after verification, device temporary files were removed and the device returned clean with zero active locks.

---

## 1. Live Silicon Results (`/dev/edgetpu-soc` + `/dev/gxp`)

All Android ARM64 test binaries (`freetpu_selftest`, `tpu_soc_probe`, `gxp_malibu_probe`) were cross-compiled with Android NDK `clang++` (API 34, `-Wall -Wextra -Wpedantic -Werror`) and executed live on `kodiak` (`--dive-interp <dive-interpreter-path>`).

### 1.1 Aurora GXP DSP (`gxp_malibu_probe --strict --json`)

```json
{"mode":"live","query_status":"FREETPU_OK","target":"malibu","tpu_codename":"santafe","caps":"0xfe","perf_mask":"0x7c","sme2":1,"gxp_opened":true,"open_errno":0,"gxp_iface":"1.34","gxp_build":"g920d2c6e75f1","core_count":2,"features":1,"max_vd_alloc":15,"max_vd_act":15,"total_iova_size":3072,"ctr_rc":0,"ctr_errno":0,"ctr_delta":2586,"direct_cmd_errno":95,"vd1_rc":0,"vd1_errno":0,"vd2_rc":0,"vd2_errno":0,"vd3_rc":-1,"vd3_errno":22,"wakelock_acq_rc":0,"wakelock_acq_errno":0,"wakelock_rel_rc":0,"wakelock_rel_errno":0,"dmabuf_map_rc":0,"dmabuf_map_errno":0,"dmabuf_iova":"0xc1ffe000","iif_fence_rc":0,"iif_fence_errno":0,"maps_vendor":0}
```

- `/dev/gxp` (`iface=1.34`, build `g920d2c6e75f1`, `2` DSP cores, `max_vd_alloc=15`, `total_iova_size=3072`): VD allocation (`vd1_rc=0`, `vd2_rc=0`, 3rd over-quota rejected cleanly with `vd3_rc=-1, errno=22`), wake lock acquire/release (`rc=0`), monotonic global counter read under wake lock (`ctr_rc=0`, `ctr_delta=2586`), DMA-BUF map/unmap (`dmabuf_map_rc=0`, `iova=0xc1ffe000`), `/dev/iif` fence create (`iif_fence_rc=0`), MCU-mode rejection of legacy direct mailbox command (`errno=95 EOPNOTSUPP`), and `maps_vendor=0`.

### 1.2 EdgeTPU UAPI & INT8 GEMM (`tpu_soc_probe` + `freetpu_selftest --emit-gemm`)

**`tpu_soc_probe --require-tpu-gemm --dive-interp <path>`:**

```text
uapi_probe: PASS dev=/dev/edgetpu-soc iface=1.6 build="g578042b74fa8" credits=16(ioctl) fw=1.1 vii=3 kci=3 fatal=0x0 dmabuf_iova=0xfffebf000
target_info: target=malibu codename=santafe caps=0xfe sram=4194304 tpu_max=1286MHz gxp_cores=2 gxp_iface=1.34 perf_mask=0x7c sme_cap=5
gemm_probe: PASS shape=1x64x64 mock=0 credits=16 buf_iova=0xfffe8d000 emitter=attached+used freetile=0 flags=0x8 hw_us=30 wall_us=7977 worst_err=0
```

**`freetpu_selftest --emit-gemm <M> <K> <N> --dive-interp <path> --iters 100 --profile`:**

| Shape | Iterations | `ok` | `hw_us` | `wall_us` | `max_abs_err` | `f32_nmse` | `f32_tok2_hits` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1x64x64` | 100 | 1 | 30 | 133 | 0 | `2.90e-04` | `1/1` |
| `1x128x128` | 100 | 1 | 30 | 145 | 0 | `1.56e-04` | `1/1` |
| `1x512x512` | 100 | 1 | 35 | 275 | 0 | `1.46e-04` | `1/1` |

### 1.3 EdgeTPU W8A16(FP16) — Two Cold Sessions (`--test-w8a16 --iters 100 --profile`)

Every test case passed across **2 separate cold process sessions** (`100` warm iterations per shape per session, `800` total warm dispatches per session) with `flags=0xa` (`FREETPU_STAT_FLAG_EMITTER_USED | FREETPU_STAT_FLAG_CACHE_HIT`, `FREETPU_STAT_FLAG_CPU_FALLBACK == 0`, `hw_us > 0`, `relL2 < 5e-4`):

| Test Case | Session 1 `hw_us` / `gbps` | Session 2 `hw_us` / `gbps` | `relL2` | `flags` / `hit` |
| --- | --- | --- | --- | --- |
| `pt_1x1536x1536` | `93 us` / `25.37 GB/s` | `94 us` / `25.10 GB/s` | `2.181e-04` | `0xa` / `1` |
| `pt_1x2048x2048` | `143 us` / `29.33 GB/s` | `142 us` / `29.54 GB/s` | `2.133e-04` | `0xa` / `1` |
| `pt_1x1536x2048` | `114 us` / `27.59 GB/s` | `114 us` / `27.59 GB/s` | `2.085e-04` | `0xa` / `1` |
| `pt_1x2048x1536` | `115 us` / `27.35 GB/s` | `114 us` / `27.59 GB/s` | `2.037e-04` | `0xa` / `1` |
| `pt_1x1024x1024` | `59 us` / `17.77 GB/s` | `59 us` / `17.77 GB/s` | `2.032e-04` | `0xa` / `1` |
| `pt_1x512x512` | `38 us` / `6.90 GB/s` | `37 us` / `7.08 GB/s` | `2.177e-04` | `0xa` / `1` |
| `pt_1x1536x1536_spike75` | `93 us` / `25.37 GB/s` | `93 us` / `25.37 GB/s` | `5.347e-05` | `0xa` / `1` |
| `pt_1x1536x1536_prescale50k` | `93 us` / `25.37 GB/s` | `93 us` / `25.37 GB/s` | `2.264e-04` | `0xa` / `1` |

### 1.4 Thermal, ODPM Rail Telemetry & Kernel `dmesg` Health

- **Thermal (`thermal_zone19`, `TPU`):** `25.0 °C` pre-burst -> `33.0 °C` post-burst across both cold W8A16 sessions (`1,600+` dispatches).
- **ODPM (`S7M_VDD_TPU` / `S4M_VDD_AUR`):**
  - Pre Session 1 (`T=4308044 ms`): `S4M_VDD_AUR=46546`, `S7M_VDD_TPU=50562648`
  - Post Session 2 (`T=4310452 ms`): `S4M_VDD_AUR=46546`, `S7M_VDD_TPU=50794767`
- **Kernel `dmesg`:** Clean `edgetpu santafe: Powering up` -> `loaded prod firmware (1.1 962493364)` -> `Powering down` cycles with **zero** IOMMU page faults, FW panics, or crashes.

---

## 2. Host & CI Verification

Verified after all code changes in the isolated `feat/malibu-tensor-g6-phase2-bringup` worktree:
- `make -C libfreetpu verify-header-host host test android verify-android`: `29/29` `freetpu_host_test` (external corpus checks skipped without `FREETPU_CORPUS_DIR`), `freetpu_quant_unpack_test`, `freetpu_pool_guards_test`, `4/4` `freetpu_malibu_test` (including `test_santafe_dgc0_synthesis`), plus NDK API 34 ARM64 `verify-android` (`0` vendor `DT_NEEDED`, `0` dynamic loader symbols).
- Root CMake (`-DFREETPU_WERROR=ON`): `9/9` `ctest` passed.
- Standalone `freetile` CMake: `6/6` `ctest` passed.
- Standalone `aot-guard`: `2/2` `ctest` + Make `test` + ASan/UBSan `test` passed.
- UAPI/wire headers & `tools/runner`: C11/C++17 syntax checks (`-Wall -Wextra -Werror`) passed via host `clang`/`clang++` (`litebuf_vii_wire.h`, `malibu_hw_defs.h`) and NDK API 34 `clang` (`gcip_uapi.h`, `edgetpu_buenos_uapi.h`, `gxp_laguna_uapi.h`, `gxp_malibu_uapi.h`); `tools/runner` CMake configures cleanly (`tpu_baremetal_runner` Linux/Android target skipped on Darwin host).
- Python ISA & DGC0 self-tests: `tools/tests` (`15/15` `unittest`), `emit_custom_gemm.py --self-test` (`9/9`), `dgc0_builder.py --self-test`, `spline_0x640.py --self-test --no-emit`, and `pack_int4.py` passed (`verify_*` external corpus scripts skipped without `FREETPU_CORPUS_DIR`).
- Upstream install & consumer contract: `cmake --install`, version sync (`0.2.2`), `find_path`/`find_library`, and `find_package(freetpu CONFIG)` CMake consumer executables passed (`minimal_gemm` mock execution); `clean-room-audit` (`139` files) and `public-roads-firewall` (`0` violations) passed.
