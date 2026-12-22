// SPDX-License-Identifier: Apache-2.0
// Unit tests for FreeTile ChipTarget::MALIBU_A0 planning, target profiles,
// and Aurora GXP topology constants.

#include "freetile/malibu_profile.hpp"
#include "freetile/mosaic_emitter.hpp"
#include "freetile/tile_ir.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#define CHECK_TRUE(cond, msg)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            return 1;                                                              \
        }                                                                          \
    } while (0)

int main() {
    using namespace freetile;

    const TargetProfile mp = target_profile(ChipTarget::MALIBU_A0);
    CHECK_TRUE(mp.target == ChipTarget::MALIBU_A0, "MALIBU_A0 enum identity");
    CHECK_TRUE(std::strcmp(mp.name, "malibu_a0") == 0, "MALIBU_A0 name");
    CHECK_TRUE(mp.mxu_m == 96 && mp.mxu_n == 128 && mp.lane_align == 64, "MALIBU_A0 geometry");
    CHECK_TRUE(mp.smem_bytes == 512ULL * 1024ULL, "MALIBU_A0 512 KiB shared memory");
    CHECK_TRUE(!mp.supports_mosaic && !mp.supports_s4_native && mp.supports_bf16,
               "MALIBU_A0 day-1 safe flags");
    CHECK_TRUE(mp.vmem_bytes == 4ULL * 1024ULL * 1024ULL, "MALIBU_A0 4 MiB SRAM residency knee");

    CHECK_TRUE(detect_chip_target("Pixel Tensor G6 malibu") == ChipTarget::MALIBU_A0,
               "detect malibu");
    CHECK_TRUE(detect_chip_target("santafe") == ChipTarget::MALIBU_A0, "detect santafe");
    CHECK_TRUE(detect_chip_target("tensor-g6") == ChipTarget::MALIBU_A0, "detect tensor-g6");

    const TargetProfile narrow = malibu_a0_target_profile();
    CHECK_TRUE(narrow.target == ChipTarget::MALIBU_A0, "malibu_a0_target_profile target");
    CHECK_TRUE(narrow.vmem_bytes == 655360u, "640 KiB per-tile narrow SRAM ceiling");
    CHECK_TRUE(narrow.mxu_m == mp.mxu_m && narrow.mxu_n == mp.mxu_n &&
                   narrow.smem_bytes == mp.smem_bytes,
               "both MALIBU_A0 target profiles agree");

    const MalibuHardwareProfile& hw = malibu_hardware_profile();
    CHECK_TRUE(malibu_tile_count(hw.tpu) == 16u && hw.tpu.cores_per_tile == 6u &&
                   hw.tpu.cells_per_core == 32u && hw.tpu.int8_macs_per_cell == 4u,
               "16 tiles x 6 cores x 32 cells x 4 MACs");
    CHECK_TRUE(malibu_int8_macs_per_cycle(hw.tpu) == 12288u, "12,288 INT8 MACs/cycle");
    CHECK_TRUE(mp.mxu_m * mp.mxu_n == 12288, "TargetProfile MXU area matches the MAC count");
    CHECK_TRUE(std::fabs(malibu_peak_int8_tops(hw.tpu, 1.0) * 1000.0 - 24.576) < 1e-9,
               "24.576 GOPS/MHz peak");
    CHECK_TRUE(std::fabs(malibu_peak_int8_tops(hw.tpu, hw.tpu.nominal_clock_mhz) -
                         static_cast<double>(hw.tpu.estimated_tops)) < 0.05,
               "27.5 TOPS at 1,120 MHz");
    CHECK_TRUE(std::fabs(malibu_peak_int8_tops(hw.tpu, static_cast<double>(hw.tpu.peak_clock_mhz)) -
                         31.6) < 0.05,
               "31.6 TOPS at 1,286.4 MHz");
    CHECK_TRUE(malibu_shared_memory_bytes(hw.tpu) == 524288u, "512 KiB shared memory");
    CHECK_TRUE(malibu_tile_count(hw.tpu) * hw.tpu.core_narrow_sram_bytes == 10485760u,
               "10 MiB total narrow SRAM");
    CHECK_TRUE(hw.tpu.elementwise_bytes_per_cycle == 16u && hw.tpu.int16x8_mac_rate_divisor == 2u &&
                   hw.tpu.half_float_mac_rate_divisor == 2u,
               "elementwise and reduced MAC rates");
    CHECK_TRUE(hw.tpu.sram_residency_knee_bytes == 4ULL * 1024ULL * 1024ULL,
               "4 MiB SRAM residency knee");
    CHECK_TRUE(hw.tpu.sustained_sweetspot_mhz == 1114u, "1114 MHz sustained sweetspot");
    CHECK_TRUE(hw.gxp.core_count == 2u && hw.gxp.max_freq_mhz == 1190u, "GXP 2 cores @ 1190 MHz");
    CHECK_TRUE(hw.gxp.dma_window_base == 0x02000000ULL &&
                   hw.gxp.dma_window_bytes == 0xC0000000ULL,
               "GXP 3.0 GiB DMA aperture");

    TileKernel mk;
    std::string reason;
    CHECK_TRUE(plan_quant_matmul_kernel(ChipTarget::MALIBU_A0, 1, 1024, 1024,
                                        QuantFormat::Q8_0, DType::BF16, DType::BF16, false,
                                        &mk, &reason),
               ("MALIBU_A0 plan_quant_matmul_kernel failed: " + reason).c_str());
    CHECK_TRUE(mk.target == ChipTarget::MALIBU_A0, "kernel carries MALIBU_A0 target");
    CHECK_TRUE(mk.preferred_lowering == LoweringTarget::FREETPU_DGC0_HOOK,
               "MALIBU_A0 selects FREETPU_DGC0_HOOK");
    CHECK_TRUE(!mk.operands.empty() && mk.operands[0].space == MemorySpace::SRAM,
               "MALIBU_A0 uses MemorySpace::SRAM");

    bool rejected_mosaic = false;
    try {
        (void)emit_mosaic_kernel(mk);
    } catch (const std::runtime_error&) {
        rejected_mosaic = true;
    }
    CHECK_TRUE(rejected_mosaic, "MALIBU_A0 cleanly rejects Mosaic emission");

    std::printf("PASS: all FreeTile MALIBU_A0 target & GXP profile tests succeeded!\n");
    return 0;
}
