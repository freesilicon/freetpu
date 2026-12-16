# Tensor G6 (`malibu` / `kodiak`) Phase 1 Live Silicon Bring-Up Proof

- **Target Hardware:** Google Pixel 11 Pro XL (`kodiak`, Tensor G6 `malibu` / `santafe`)
- **Active Build & Kernel:** `CP4A.261205.008.B2`, Android `17`, Linux `6.12.81-android16-6-gda51e9e59a3c-ab16583845-4k`, `slot=_b`, `ro.boot.flash.locked=0`
- **Scope:** Phase 1 clean-room target enablement + non-destructive live device probe (zero reboot, zero partition flashing)

---

## 1. Live Device Probe Results (`kodiak`, Unrooted `u:r:shell:s0`)

All Android ARM64 binaries (`gxp_malibu_probe`, `tpu_soc_probe`, `freetpu_selftest`) were cross-compiled with Android NDK `clang++` (API 34) and verified with `llvm-readelf -d` and `llvm-nm -u` prior to device execution:

- **ELF Dynamic Linkage (`DT_NEEDED`):** Strictly `[libm.so, libdl.so, libc.so]` (`0` vendor/Google `.so` dependencies).
- **Dynamic Loader Symbols:** `0` references to `dlopen`, `dlsym`, `dlclose`, `dlerror`.
- **Runtime `/proc/self/maps` Audit:** `maps_vendor=0` (`0` Google/vendor ML/GXP library mappings).

### 1.1 Hardware & Sysfs Observations (Zero-Override Auto-Detection)

- **Sysfs EdgeTPU Topology (`/sys/class/edgetpu`):**
  - `edgetpu-soc -> ../../devices/platform/sswrp_tpu@36000000/36558000.santafe/edgetpu/edgetpu-soc`
  - `edgetpu-limited -> ../../devices/platform/sswrp_tpu@36000000/36558000.santafe/edgetpu/edgetpu-limited`
  - `santafe -> ../../devices/platform/sswrp_tpu@36000000/36558000.santafe/edgetpu/santafe`
- **CPU Frequency Cluster (`cpuinfo_max_freq`):**
  - `cpu0..1`: `2,649,000 kHz`
  - `cpu2..5`: `3,379,000 kHz`
  - `cpu6`: `4,109,000 kHz`
- **CPU ISA Features (`/proc/cpuinfo`):** `sme`, `sme2`, `smei8i32`, `smef16f32`, `smeb16f32`, `smef32f32`, `smei16i32`, `smebi32i32`, `i8mm`, `bf16`, `sve2`
- **Device Nodes & SELinux Boundary (`uid=2000`, `u:r:shell:s0`):**
  - `/dev/gxp`: `0666` (`system:camera`, `u:object_r:gxp_device:s0`) -> `open(O_RDWR)` blocked by enforcing SELinux (`errno=13 Permission denied`)
  - `/dev/edgetpu-soc`: `0660` (`system:system`, `u:object_r:edgetpu_device:s0`) -> `open(O_RDWR)` blocked (`errno=13 Permission denied`)
  - `/dev/santafe`: `0600` (`root:root`, `u:object_r:device:s0`) -> `open` blocked (`errno=13 Permission denied`)
  - `/dev/iif`: `0666` (`system:system`, `u:object_r:iif_device:s0`) -> `F_OK` confirmed
  - `/dev/dma_heap/system`: `0444` (`system:system`, `u:object_r:dmabuf_system_heap_device:s0`) -> `open(O_RDONLY)` succeeded
- **Root Binary Check:** `su` not present (`which su` absent; `su -c id` unavailable).

### 1.2 Live Binary Outputs on `kodiak` ARM64

**`gxp_malibu_probe --json` (zero `FREETPU_TARGET` env override):**
```json
{"mode":"live","query_status":"FREETPU_OK","target":"malibu","tpu_codename":"santafe","caps":"0xf8","perf_mask":"0x7c","sme2":1,"gxp_opened":false,"open_errno":13,"gxp_iface":"0.0","gxp_build":"","core_count":0,"features":0,"max_vd_alloc":0,"max_vd_act":0,"total_iova_size":0,"ctr_delta":0,"direct_cmd_errno":0,"vd1_rc":-1,"vd1_errno":0,"vd2_rc":-1,"vd2_errno":0,"vd3_rc":-1,"vd3_errno":0,"wakelock_acq_rc":-1,"wakelock_acq_errno":0,"wakelock_rel_rc":-1,"dmabuf_map_rc":-1,"dmabuf_map_errno":0,"dmabuf_iova":"0x0","iif_fence_rc":-1,"iif_fence_errno":0,"maps_vendor":0}
```

**`tpu_soc_probe --no-gemm` (unrooted shell):**
```text
uapi: open(/dev/edgetpu-soc) failed: errno=13 (Permission denied)
```

**`FREETPU_TARGET=malibu tpu_soc_probe --mock` (ARM64 execution on physical `kodiak`):**
```text
uapi_probe: SKIP (mock mode enabled; dev=/dev/edgetpu-soc heap=/dev/dma_heap/system)
target_info: target=malibu codename=santafe caps=0xe1 sram=4194304 tpu_max=1286MHz gxp_cores=2 gxp_iface=0.0 perf_mask=0x7c sme_cap=5
gemm_probe: PASS shape=1x64x64 mock=1 credits=16 buf_iova=0x100010000 emitter=none(cpu_fallback) freetile=0 flags=0x5 hw_us=0 wall_us=217 worst_err=0
```

---

## 2. Host & Cross-Compilation Verification

| Suite | Outcome | Notes |
| --- | --- | --- |
| Root CMake (`-DFREETPU_WERROR=ON`) | **9/9 PASS** | Includes `freetpu_host_test`, `freetpu_malibu_test`, `gxp_malibu_probe_mock`, `tpu_soc_probe_mock`, `freetpu_example_minimal_gemm` |
| FreeTile standalone CMake | **6/6 PASS** | Includes `freetile_malibu_target_tests`, `freetile_splines_flash_attn_tests`, `freetile_twin_tests` |
| AOT-Guard standalone CMake | **2/2 PASS** | `freetpu_aot_guard_tests` + `-fno-exceptions` suite |
| `libfreetpu` Makefile (`verify-header`, `host`, `test`, `android`, `verify-android`) | **PASS** | Host + NDK API 34 C11/C++17 header checks (incl. `gxp_malibu_uapi.h`), `freetpu_malibu_test` (3/3), `verify-android` on `freetpu_selftest`, `tpu_soc_probe`, `gxp_malibu_probe` |
| Python ISA & DGC0 self-tests | **PASS** | All `tools/dgc0/*.py` and `tools/*.py` self-tests |
| Upstream CMake / pkg-config consumer contract | **PASS** | Verified via `FREETPU_ROOT`, `find_package(freetpu CONFIG)`, and `pkg-config` |

---

## 3. Phase 2 Human Gate (Direct `/dev/edgetpu-soc` & `/dev/gxp` Ioctl Bring-Up)

Live ioctl probing on `kodiak` (`CP4A.261205.008.B2`, `slot=_b`, `flash.locked=0`) stopped cleanly before any reboot or flashing because:
1. No `su` binary is currently present and enforcing SELinux (`u:r:shell:s0`) denies `open(/dev/gxp)` and `open(/dev/edgetpu-soc)` (`errno=13`).
2. No SHA-256-verified backup of stock `CP4A.261205.008.B2` (`boot_b`, `init_boot_b`, `dtbo_b`, and NV partitions) exists locally yet, and sibling Vulkan workflows rely on unrooted continuity.

**Phase 2 Path Selection & Pass Oracle (once backup & root/kernel gate opens):**
1. **Primary bring-up path:** Direct `/dev/edgetpu-soc` (`santafe` Litebuf VII + `/dev/dma_heap/system`) paired with Path B `/dev/gxp` + `/dev/iif` under GSA-authenticated firmware (`work_mode=mcu`, avoiding TZPC `work_mode=direct` reset). Switch cleanly to Path C NS-EL1 non-pKVM `arm-smmu-v3` (`kvm-arm.mode=none arm_smmu_v3_kvm.disable=1 arm_smmu_v3_kvm.smc_s2=false`) if firmware handshake or DMA blocks after 2 bounded attempts.
2. **Pass oracle:** Deterministic nontrivial `W8A16` tensor op (`freetpu_selftest --test-w8a16 --iters 100` with hardware execution confirmed: `FREETPU_STAT_FLAG_CPU_FALLBACK == 0`, `hw_us > 0`) matching FP32/FP64 CPU reference across `100` consecutive iterations over `2` cold sessions without hangs.

**Next owner-gated step for Phase 2:** Coordinate a `kodiak` maintenance window, capture & SHA-256-verify the stock `CP4A.261205.008.B2` `slot=_b` partition backup (`boot_b`, `init_boot_b`, `dtbo_b`, NV), and authorize root/kernel bring-up before any reboot or flash.
