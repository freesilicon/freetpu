# Pixel Tensor G6 (`malibu` / `santafe`) Hardware & Runtime Specifications

Clean-room hardware topology, kernel device-node contract, and runtime enablement parameters for Google Pixel 11 Pro XL (`kodiak`, Tensor G6 `malibu` / `santafe` EdgeTPU + `google,gxp-mbu` Aurora DSP).

---

## 1. SoC Compute & Memory Topology

| Subsystem | Verified Specification | Source / Header |
| --- | --- | --- |
| **SoC / EdgeTPU Target** | `malibu` (`santafe`, `google,edgetpu-malibu`) | [`malibu_hw_defs.h`](../libfreetpu/src/abi/malibu_hw_defs.h) |
| **CPU Cluster (7 cores)** | `2x` `0xd8b` @ `2.649 GHz` (`cpu0..1`), `4x` `0xd8b` @ `3.379 GHz` (`cpu2..5`), `1x` `0xd8c` @ `4.109 GHz` (`cpu6`) | Live `cpuinfo_max_freq` + `/proc/cpuinfo` (`CP4A.261205.008.B2`) |
| **Non-LITTLE Perf Mask** | `0x7C` (CPUs `2..6`), SME2 thread cap `5` | `compute_perf_cpu_mask()` |
| **CPU Vector / Matrix ISA** | `ARMv9` `SVE2` + `SME` + `SME2` (`smei8i32`, `smef16f32`, `smeb16f32`, `smef32f32`, `smei16i32`, `smebi32i32`, `i8mm`, `bf16`) | Live `/proc/cpuinfo` `Features` |
| **EdgeTPU Platform Node** | `/sys/devices/platform/sswrp_tpu@36000000/36558000.santafe` | Live `/sys/class/edgetpu/` symlinks |
| **EdgeTPU MMIO Regions** | `top` `0x36558000+0x3e9000`, `lpcm` `0x36009000+0xd034`, split `kci` (`0x3650c000`), `vii` (`0x3650e000`), `iif` (`0x36510000`) (`0x2000` each) | [`malibu_hw_defs.h`](../libfreetpu/src/abi/malibu_hw_defs.h) |
| **EdgeTPU IOMMU & VFIO** | `5` host SIDs (`0x00..0x90` subset) + `3` VFIO guest mailboxes; `36-bit` DMA aperture `0x84000000 + 0xf7bf00000` | [`malibu_hw_defs.h`](../libfreetpu/src/abi/malibu_hw_defs.h) |
| **EdgeTPU MAC Array** | `16` tiles (`4x4`) x `6` cores x `32` cells x `4` = **`12,288` INT8 MACs/cycle** (see [EdgeTPU compute geometry](#edgetpu-compute-geometry)) | [`malibu_profile.hpp`](../freetile/include/freetile/malibu_profile.hpp) |
| **EdgeTPU On-Chip Memory** | `640 KiB` (`655,360 B`) narrow SRAM per tile, `10 MiB` total; **`512 KiB`** shared memory (`8,192` rows x `64 B`, 13-bit row address) | [`malibu_profile.hpp`](../freetile/include/freetile/malibu_profile.hpp) |
| **EdgeTPU Residency Knee & OPPs** | Throughput knee measured at `4 MiB`; its cause is open and it is not the size of any on-chip memory. `16` OPPs up to `1286.4 MHz` (`1113.6 MHz` sustained sweet spot), `16` VII credits | [`malibu_profile.hpp`](../freetile/include/freetile/malibu_profile.hpp) |
| **Aurora GXP DSP (`google,gxp-mbu`)** | `2` DSP cores (`0x388a0000+0x240000`, `lpm` `0x38000000+0x40000`), peak `1190.4 MHz`, `3.0 GiB` DMA window (`0x02000000+0xc0000000`) | [`gxp_malibu_uapi.h`](../libfreetpu/src/abi/gxp_malibu_uapi.h) |
| **HW-IIF Inter-IP Tables** | `iif_wait_table` `0xa1360000+0x20000`, `iif_signal_table` `0xa1380000+0x20000`, `gxp-tpu-mbx-offset` `0x5c000` | [`malibu_hw_defs.h`](../libfreetpu/src/abi/malibu_hw_defs.h) |

### EdgeTPU compute geometry

| Level | INT8 x INT8 MACs/cycle |
| --- | ---: |
| Cell | `4` |
| Core (`32` cells) | `128` |
| Tile (`6` parallel tensorop cores) | `768` |
| Chip (`16` tiles) | **`12,288`** |

- Counting two operations per MAC, the peak is `24.576 GOPS/MHz`: `27.5 TOPS` at `1,120 MHz` and `31.6 TOPS` at `1,286.4 MHz`.
- INT16 x INT8 and BF16/FP16 run at half the INT8 MAC rate. INT4 activations are not supported for convolution.
- The elementwise and reduce path handles `16 B` per cycle per tile.
- These are architectural peaks. A single-core throughput sweep on silicon is still needed to confirm them.
- Packet layouts: [Tensor G6 packet widths](isa-dma/dma_ttu_bitfields.md#10-tensor-g6-santafe_a0-packet-widths) and [GEMM packets](isa-gemm/tensor_g6_gemm_packets.md).
- By default GEMM streams enable one core per tile, so they reach at most `2,048` MACs/cycle. `FREETPU_GEMM_CORES` enables up to six, [host-verified only](isa-gemm/tensor_g6_gemm_packets.md#6-multi-core-streams-experimental).

---

## 2. Live Kernel Device Nodes & Access Boundary (`CP4A.261205.008.B2`)

Observed on `kodiak` (`Android 17`, Linux `6.12.81-android16-6-gda51e9e59a3c-ab16583845-4k`, `slot=_b`, `ro.boot.flash.locked=0`) from unprivileged `u:r:shell:s0`:

| Node | Mode & Ownership | SELinux Context | Shell Access (`uid=2000`) | Notes |
| --- | --- | --- | --- | --- |
| `/dev/gxp` | `0666` (`system:camera`) | `u:object_r:gxp_device:s0` | `open(O_RDWR)` -> `EACCES` (`errno=13`) | Unix `0666` gated by enforcing SELinux `gxp_device` policy |
| `/dev/edgetpu-soc` | `0660` (`system:system`) | `u:object_r:edgetpu_device:s0` | `open(O_RDWR)` -> `EACCES` (`errno=13`) | Symlinked from `/dev/edgetpu` (`487:1`) |
| `/dev/edgetpu-limited` | `0660` (`system:system`) | `u:object_r:edgetpu_device:s0` | Not directly openable | Limited interface (`487:2`) |
| `/dev/santafe` | `0600` (`root:root`) | `u:object_r:device:s0` | `EACCES` (`errno=13`) | Root-only device node (`487:0`) |
| `/dev/iif` | `0666` (`system:system`) | `u:object_r:iif_device:s0` | `F_OK` (`stat`/`access`) succeeds | Inter-IP fence character device (`488:0`) |
| `/dev/dma_heap/system` | `0444` (`system:system`) | `u:object_r:dmabuf_system_heap_device:s0` | `open(O_RDONLY)` succeeds | System DMA-BUF allocator (`248:7`) |

- **Phase 1 (unrooted):** `libfreetpu` automatically detects `FREETPU_TARGET_MALIBU` via `/sys/class/edgetpu/` (`36558000.santafe`), probes `/dev/iif` and `/dev/dma_heap/system`, computes `host_perf_cpu_mask = 0x7C` from `cpuinfo_max_freq`, and detects `FREETPU_CAP_CPU_SME2` from `/proc/cpuinfo`.
- **Phase 2 (privileged root/kernel bring-up, validated on `CP4A.261205.008.B2`):**
  - `/dev/edgetpu-soc` (`iface=1.6`, build `g578042b74fa8`, `fw=1.1`, `credits=16`, `vii=3`, `kci=3`, `fatal=0x0`) executes live INT8 (`M=1`, `64x64`, `128x128`, `512x512`, `max_abs_err=0`) and PT `W8A16` (`M=1`, `{512..2048}x{512..2048}`, `relL2 <= 2.264e-4`, peak `29.54 GB/s` at `1x2048x2048`) via clean-room `santafe_a0` VLIW emission (`FREETPU_STAT_FLAG_CPU_FALLBACK == 0`, zero IOMMU faults).
  - `santafe_a0` VII firmware registration requires `cluster_id = 0` (`FREETPU_CLUSTER_ID` override preserved) and `exec_field_31 = 3` (`tile_group` mask `3`, resolved automatically by `resolve_cluster_id()` / `resolve_tile_group_mask()`).
  - `/dev/gxp` (`iface=1.34`, build `g920d2c6e75f1`, `cores=2`, `max_vd_alloc=15`, `total_iova_size=3072`) supports VD allocation, wake lock acquire/release, monotonic global counter reads (`ctr_delta=2586` under wake lock), DMA-BUF map/unmap (`iova=0xc1ffe000`), and `/dev/iif` fence creation, while non-destructively rejecting legacy direct mailbox commands (`errno=95 EOPNOTSUPP`) in MCU mode.
- **Telemetry `mmap` buffers:** on the single-cluster `santafe` driver only buffer indices `{0, 1, 8}` (log, trace, hwtrace) are valid; do not map the additional per-core log/trace indices `2..7` declared in the Buenos UAPI header.

---

## 3. Target Discovery & FreeTile Integration

- **C API:** `freetpu_detect_target()`, `freetpu_target_name()`, and `freetpu_query_device_info(ctx, &info)` in [`libfreetpu/include/freetpu.h`](../libfreetpu/include/freetpu.h) (`FREETPU_HAS_TARGET_INFO=1`).
- **Environment override:** `FREETPU_TARGET=malibu|buenos_a0` overrides runtime target classification for host testing and A/B validation.
- **FreeTile IR:** `ChipTarget::MALIBU_A0` in [`tile_ir.hpp`](../freetile/include/freetile/tile_ir.hpp) routes through `LoweringTarget::FREETPU_DGC0_HOOK` and `MemorySpace::SRAM` while preserving Day-1 safe `supports_s4_native=false` and `supports_mosaic=false`.
