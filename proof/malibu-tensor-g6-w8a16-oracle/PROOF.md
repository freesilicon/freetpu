# Tensor G6 W8A16 silicon oracle — 100 consecutive passes

**PASS, 2026-12-18.** Two cold processes × three shapes × two APIs × 100 measured calls = **1,200/1,200**. All 12 warmup calls also passed. No mock execution, CPU fallback, lost hardware credit or new kernel fault during the corrected run. The earlier, failed INT8 preflight is documented below.

- Source: `aad8eac3e84c59c337734859f82d2164954f7d2f` ([oracle](../../libfreetpu/tests/malibu_w8a16_oracle.cpp)). Pixel 11 Pro XL (`kodiak`), `CP4A.261205.008.B2`, Linux `6.12.81-android16-6-gda51e9e59a3c-ab16583845-4k`, 4 KiB pages. Auto-detected `malibu` / `santafe`, caps `0xfe`; `santafe_a0` emitter.
- **EdgeTPU** `/dev/edgetpu-soc` executes GEMM. Interface 1.6, build `g578042b74fa8`, FW 1.1, VII 3, KCI 3, 16 credits, fatal `0x0`. INT8 1×64×64 preflight: `mock=0 flags=0x8 hw_us=31 worst_err=0`.
- **GXP** `/dev/gxp` is a separate probe, not the GEMM backend. Interface 1.34, build `g920d2c6e75f1`, two cores, counter Δ1430, wake lock, DMA-BUF map/unmap and IIF fence succeeded, `maps_vendor=0`. Three-core request rejected (`EINVAL`), direct command unsupported (`EOPNOTSUPP`). The optional GXP sync ioctl returned `EINVAL`; this is not a successful GXP sync claim. The oracle's separate DMA-BUF CPU access syncs all succeeded.

## Per-dispatch checks

Each process starts with a fresh context, two distinct 8 KiB system-heap mappings and a reproducible MT19937 stream (seed 8401). Each shape gets new signed INT8 weights. For each new activation row, run the scaled tile API (unit scales) then the external DMA-BUF API, poisoning the destination with NaNs before each call. No retries. Compare **every** finite output vector to a fresh FP64 dot product of the original FP32 row and weights. For K=512, multiples of 1/32 give exact FP16 inputs and exact FP32 partial sums; require zero error. Larger shapes include FP16 rounding; require relative L2 < 0.0005. Errors below include warmups.

Require successful status and VII response, increasing sequence, emitter used, no mock/fallback flags, one dispatched tile, positive hardware and wall time, and matching cache flag/count (miss only on first tile of each shape). After every call, compare cumulative profile calls, tiles and hardware microseconds with the running sums. **6/6 negative controls per process**: missing emitter and unsupported K → unsupported; aliased IOVAs, short input and oversized mapping request → invalid argument; unmapped IOVA → not found. Each must clear seeded credit and leave the profile at zero.

| Session | Calls = tiles | HW µs | Profile wall µs | Weight hits/misses | Evictions |
|---|---:|---:|---:|---:|---:|
| A | 606 | 60439 | 592914 | 603/3 | 0 |
| B | 606 | 60198 | 599921 | 603/3 | 0 |

## Results

Every row is **100/100** after one checked warmup per API. Each series is independently sorted **min / p50 / p95 / max** (nearest rank). GOPS = `2*K*N / (1000 * hw_us)`, not end-to-end throughput. Wall time is the library call's own counter, excluding the external caller's copies, synchronization and reference calculation. Hardware medians moved by ≤1 µs between processes; wall-time outliers reached 3,097 µs.

| Session | K×N | API | Hardware µs | Wall µs | GOPS |
|---|---|---|---|---|---|
| A | 512×512 | tile | 36/39/40/47 | 238/270/326/747 | 11.155/13.443/13.797/14.564 |
| A | 512×512 | DMA-BUF | 38/39/40/44 | 236/264/323/365 | 11.916/13.443/13.797/13.797 |
| A | 1536×2048 | tile | 114/115/119/120 | 989/1050/1125/1197 | 52.429/54.708/54.708/55.188 |
| A | 1536×2048 | DMA-BUF | 115/115/119/120 | 978/1057/1110/1158 | 52.429/54.708/54.708/54.708 |
| A | 2048×2048 | tile | 143/144/144/145 | 1274/1428/1447/2465 | 57.852/58.254/58.662/58.662 |
| A | 2048×2048 | DMA-BUF | 143/144/145/145 | 1262/1416/1437/3097 | 57.852/58.254/58.662/58.662 |
| B | 512×512 | tile | 38/39/42/46 | 236/264/298/1245 | 11.398/13.443/13.797/13.797 |
| B | 512×512 | DMA-BUF | 38/39/41/43 | 229/260/294/999 | 12.193/13.443/13.797/13.797 |
| B | 1536×2048 | tile | 114/115/116/116 | 988/1086/1126/1180 | 54.237/54.708/54.708/55.188 |
| B | 1536×2048 | DMA-BUF | 114/115/116/116 | 978/1091/1117/1201 | 54.237/54.708/54.708/55.188 |
| B | 2048×2048 | tile | 143/143/144/145 | 1275/1430/1477/2220 | 57.852/58.662/58.662/58.662 |
| B | 2048×2048 | DMA-BUF | 142/143/144/144 | 1265/1417/1439/2984 | 58.254/58.662/58.662/59.075 |

| K×N (M=1) | Max absolute error | Max relative L2 (both APIs, both sessions) |
|---|---:|---:|
| 512×512 | 0 | 0 |
| 1536×2048 | 1.44760132 | 0.000198638529 |
| 2048×2048 | 1.60482788 | 0.000195266224 |

## Preflight failure and corrected-run health

The initial INT8 probe used the previously documented 638,977-byte Buenos interpreter. It timed out waiting for completion; `dmesg -T` recorded **two unmapped reads** for `tpu_soc_probe`. No W8A16 calls ran in that attempt. Do not reproduce the fault. Builtin registration now rejects that exact SHA-256 on Malibu, including after container extraction. Host mock registration with the original image returned `FREETPU_ERR_UNSUPPORTED` before execution. This narrow guard does not validate other firmware versions. Supply the correct target image independently.

After cleanup and a new baseline, the Santafe run (20:39 UTC) logged four EdgeTPU power-up/down pairs, GXP boot/shutdown and the deliberate invalid core count. Comparing pre/post `su -c 'dmesg -T'` TPU, Santafe, GXP, IOMMU/SMMU and kernel fault lines: **0 new faults, panics, oops or lockups**. Temporary files removed, GPU health `wedged=false`, exclusive lease released. No reboot or log clearing.

| Sample | SoC °C | Skin °C | Battery °C | TPU zone °C |
|---|---:|---:|---:|---:|
| Before probes | 26 | 26.18 | 23.8 | unavailable |
| Between sessions | 46 | 26.23 | 23.8 | 32 |
| After cleanup | 46 | 26.34 | 23.8 | 33 |

## Reproduction

Host, Android NDK 27.3.13750724 (API 34), CMake/Ninja:

```sh
cmake -S . -B build/android -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-34 \
  -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON -DCMAKE_BUILD_TYPE=Release \
  -DFREETPU_WERROR=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build/android
```

`llvm-readelf -lWd` on all four executables in `build/android/libfreetpu`: all LOAD alignments `0x4000`, dependencies limited to libc/libdl/libm; `llvm-nm -u` found no dynamic loader calls. This verifies ELF alignment, not execution on a 16 KiB kernel.

On an exclusively held, authorized device with node access, stage the three executables below and set `DIVE` to the **device-local Santafe** interpreter (tested raw size 643,073 bytes, SHA-256 `837ddab95a2a5e0ed37e63aefec5c2eac2b282f3005ac295641096f926136567`). No image is distributed. Record thermal readings before, between and after, and compare kernel logs against the pre-probe baseline. In the staging directory:

```sh
set -e
unset FREETPU_TARGET
: "${DIVE:?supply the Santafe interpreter path}"
timeout 60 ./gxp_malibu_probe --strict --json
timeout 60 ./tpu_soc_probe --require-tpu-gemm --dive-interp "$DIVE"
timeout 60 ./malibu_w8a16_oracle "$DIVE"
timeout 60 ./malibu_w8a16_oracle "$DIVE"
```

Host verification: CMake/CTest root with `FREETPU_WERROR=ON` 10/10, standalone FreeTile 6/6 and AOT Guard 2/2, `python -m pytest -q tools/tests` 15/15. Optional external corpus checks skipped (not supplied).
