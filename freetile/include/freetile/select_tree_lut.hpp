#pragma once
// SPDX-License-Identifier: Apache-2.0
// Branchless VREG select-tree LUT for 4-bit codebooks (freesilicon/freetpu#43).
//
// On Cloud TPU v5e/v6e, lowering a 16-entry codebook lookup as a dynamic
// memory `gather` hits a compiler cliff on non-power-of-2 MoE shapes
// (e.g. 2304x2304). This module replaces the gather with a 4-level
// branchless select tree over the 4 index bits:
//
//   level 0 (b0): 8 selects   s_i  = select(b0, T[2i+1], T[2i])
//   level 1 (b1): 4 selects
//   level 2 (b2): 2 selects
//   level 3 (b3): 1 select    -> T[idx]
//
// 15 selects total, zero dynamic gather, all operands are VREG-resident
// constants. The host reference below, the StableHLO emission, and the
// Python mirror (tools/select_tree_lut.py) implement the identical tree,
// so dequantization is bit-exact (0.0 max abs diff) vs direct table
// indexing by construction: every select picks a verbatim table entry.
//
// Narrower codebooks compose on the same primitive: a 2-bit table needs
// levels {b0,b1} (3 selects) and a 3-bit table levels {b0,b1,b2}
// (7 selects) — see select_tree_f32(). Grid codebooks (IQ2_XXS/IQ3_XXS
// style) apply the primitive per scalar sub-lookup.

#include "freetile/tile_ir.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace freetile {

enum class Codebook4 {
    IQ4_NL = 0,  // GGUF IQ4_NL (also the IQ4_XS table)
    IQ4_XS = 1,  // GGUF IQ4_XS (identical 16-entry table to IQ4_NL)
    NF4 = 2,     // NormalFloat4 (QLoRA)
    FP4_E2M1 = 3 // OCP FP4 E2M1, nibble = sign(1) exp(2) mantissa(1)
};

const char* codebook4_name(Codebook4 cb);

// 16-entry table as exact float values. IQ4 entries are the int8
// kvalues_iq4nl codebook widened to float (exact for |v| <= 127).
const std::array<float, 16>& codebook4_table_f32(Codebook4 cb);
extern const std::array<int8_t, 16> kValuesIq4Nl;

// --- Core branchless select tree (host scalar reference) ------------------

// Mask blend on integers: branchless by construction (no data-dependent
// branch, no indexed load; unsigned mask avoids C++17 signed shift/bit UB).
constexpr int32_t select_i32(uint32_t bit, int32_t on_true, int32_t on_false) {
    const uint32_t mask = 0u - (bit & 1u);
    return static_cast<int32_t>((static_cast<uint32_t>(on_true) & mask) |
                                (static_cast<uint32_t>(on_false) & ~mask));
}
constexpr float select_f32(uint32_t bit, float on_true, float on_false) {
    return (bit & 1u) ? on_true : on_false; // lowers to a single select/csel
}

// 4-bit select tree: 8 -> 4 -> 2 -> 1 selects. `idx` is masked to 4 bits.
constexpr float select_tree4_f32(uint32_t idx, const float* table16) {
    const uint32_t b0 = (idx >> 0) & 1u, b1 = (idx >> 1) & 1u;
    const uint32_t b2 = (idx >> 2) & 1u, b3 = (idx >> 3) & 1u;
    const float l0[8] = {select_f32(b0, table16[1], table16[0]),   select_f32(b0, table16[3], table16[2]),
                         select_f32(b0, table16[5], table16[4]),   select_f32(b0, table16[7], table16[6]),
                         select_f32(b0, table16[9], table16[8]),   select_f32(b0, table16[11], table16[10]),
                         select_f32(b0, table16[13], table16[12]), select_f32(b0, table16[15], table16[14])};
    const float l1[4] = {select_f32(b1, l0[1], l0[0]), select_f32(b1, l0[3], l0[2]),
                         select_f32(b1, l0[5], l0[4]), select_f32(b1, l0[7], l0[6])};
    const float l2[2] = {select_f32(b2, l1[1], l1[0]), select_f32(b2, l1[3], l1[2])};
    return select_f32(b3, l2[1], l2[0]);
}

constexpr int32_t select_tree4_i32(uint32_t idx, const int32_t* table16) {
    const uint32_t b0 = (idx >> 0) & 1u, b1 = (idx >> 1) & 1u;
    const uint32_t b2 = (idx >> 2) & 1u, b3 = (idx >> 3) & 1u;
    const int32_t l0[8] = {select_i32(b0, table16[1], table16[0]),   select_i32(b0, table16[3], table16[2]),
                           select_i32(b0, table16[5], table16[4]),   select_i32(b0, table16[7], table16[6]),
                           select_i32(b0, table16[9], table16[8]),   select_i32(b0, table16[11], table16[10]),
                           select_i32(b0, table16[13], table16[12]), select_i32(b0, table16[15], table16[14])};
    const int32_t l1[4] = {select_i32(b1, l0[1], l0[0]), select_i32(b1, l0[3], l0[2]),
                           select_i32(b1, l0[5], l0[4]), select_i32(b1, l0[7], l0[6])};
    const int32_t l2[2] = {select_i32(b2, l1[1], l1[0]), select_i32(b2, l1[3], l1[2])};
    return select_i32(b3, l2[1], l2[0]);
}

// Generic 1..4-bit tree over `table[0..2^bits)`. This is how 2/3-bit
// codebooks (IQ2/IQ3-style scalar sub-lookups) compose: same levels,
// truncated at `bits` (3 / 7 selects instead of 15).
float select_tree_f32(uint32_t idx, const float* table, uint32_t bits);

// Number of select ops in a `bits`-wide tree: 2^bits - 1.
// Hardened against shift UB for bits >= 32: saturates to UINT32_MAX.
constexpr uint32_t select_tree_select_count(uint32_t bits) {
    return bits >= 32u ? 0xFFFFFFFFu
                         : static_cast<uint32_t>((1ULL << bits) - 1ULL);
}

// --- GGUF block layouts (byte-identical to libopenbuenos) -----------------
#pragma pack(push, 1)
struct BlockIq4Nl { uint16_t d; uint8_t qs[16]; };                    // 18 B / 32
struct BlockIq4Xs { uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; }; // 136 B / 256
#pragma pack(pop)
static_assert(sizeof(BlockIq4Nl) == 18u, "BlockIq4Nl must be 18 bytes");
static_assert(sizeof(BlockIq4Xs) == 136u, "BlockIq4Xs must be 136 bytes");

float fp16_to_f32(uint16_t h);

// Dequantizers. `use_select_tree=true` resolves every nibble through the
// branchless tree; `false` is the direct-index reference. Both paths apply
// identical scale arithmetic, so outputs are bit-identical.
void dequant_iq4_nl_row(const void* blocks, uint32_t k, float* out, bool use_select_tree);
void dequant_iq4_xs_row(const void* blocks, uint32_t k, float* out, bool use_select_tree);

// Sequential nibble-packed NF4/FP4 row: byte i holds elements 2i (low
// nibble) and 2i+1 (high nibble); one float scale per 32 elements.
void dequant_codebook4_row(Codebook4 cb, const uint8_t* nibbles, const float* scales32,
                           uint32_t k, float* out, bool use_select_tree);

// Packed 18-byte / 32-weight codebook block (FP16 scale `d` + 16 split-nibble
// bytes, wire-compatible with BlockIq4Nl and packed NF4/FP4/BOF4 layouts).
using BlockCodebook4 = BlockIq4Nl;
void dequant_packed_codebook4_row(Codebook4 cb, const void* blocks, uint32_t k,
                                  float* out, bool use_select_tree);

// C[MxN] = A[MxK] @ dequant(W)^T with W as N IQ4_XS rows of width K.
// Accumulation is float, k-ascending, identical in both paths.
void iq4xs_dequant_matmul(const float* a_mk, const void* w_blocks_nk, float* c_mn,
                          uint32_t m, uint32_t k, uint32_t n, bool use_select_tree);

// --- Portable FreeTile `codebook_dequant` semantic IR op (freetpu#43) ------
// Exposes one backend-neutral codebook dequantization descriptor that lowers
// across Cloud TPU (branchless VREG select-tree), ARM SME2 (LUTI4), Qualcomm
// HVX (vlut), and PowerVR Volcanic compute (register select-tree).
enum class CodebookTargetBackend {
    CLOUD_TPU_SELECT_TREE = 0,
    ARM_SME2_LUTI4,
    QUALCOMM_HVX_VLUT,
    POWERVR_VOLCANIC_SELECT_TREE,
};

const char* codebook_backend_name(CodebookTargetBackend backend);

// Cloud TPU v5e 16 MiB VMEM gather-cliff threshold characterized in #43:
// weight tensors with <= 5.31M elements (e.g. 512^2, 1024^2, 2048^2, 2304^2)
// hit the severe XLA gather cliff, whereas >= 9.44M (3072^2+) cross the 16 MiB
// VMEM boundary and lower differently. Select-tree eliminates gather across all sizes.
constexpr size_t kV5eGatherCliffMaxElems = 5310000u;

struct CodebookDequantOp {
    QuantFormat format = QuantFormat::IQ4_XS;
    uint32_t index_bits = 4u;
    uint32_t select_ops = 15u;
    int64_t block_size = 32;
    int64_t rows = 0;
    int64_t cols = 0;
    CodebookTargetBackend backend = CodebookTargetBackend::CLOUD_TPU_SELECT_TREE;
    const char* target_primitive = "stablehlo.select_tree";
    size_t weight_elements = 0;
    size_t vmem_f32_bytes = 0;
    bool v5e_gather_cliff_zone = false;
};

CodebookDequantOp plan_codebook_dequant_op(QuantFormat fmt,
                                           int64_t rows,
                                           int64_t cols,
                                           CodebookTargetBackend backend = CodebookTargetBackend::CLOUD_TPU_SELECT_TREE);

// --- IR emission -----------------------------------------------------------
// Generic 1..4-bit StableHLO select-tree LUT emitter on tensor<dims x ui32>
// index SSA value `idx_ssa` over `table[0..2^bits)`. Emits exactly (2^bits - 1)
// stablehlo.select ops (3 for 2-bit IQ2_XXS, 7 for 3-bit IQ3_XXS, 15 for 4-bit
// IQ4_XS/IQ4_NL/NF4/FP4) and zero stablehlo.gather ops.
std::string emit_stablehlo_select_tree_lut(const std::string& idx_ssa,
                                           const std::vector<int64_t>& dims,
                                           const float* table,
                                           uint32_t bits,
                                           const char* label,
                                           int ssa_start,
                                           std::string* out_ssa,
                                           int* next_ssa = nullptr);

// Emits the 4-bit select tree as StableHLO MLIR ops on tensor<dims x ui32> index
// SSA value `idx_ssa` (e.g. "%arg0"), returning the MLIR text. The result
// SSA name is written to *out_ssa, and if `next_ssa` is non-null, the next
// unused SSA index is written to *next_ssa so callers can chain snippets in
// the same function. Contains exactly 15 stablehlo.select ops and zero
// gather ops. SSA numbering starts at `ssa_start`.
std::string emit_stablehlo_select_tree_lut4(const std::string& idx_ssa,
                                            const std::vector<int64_t>& dims, Codebook4 cb,
                                            int ssa_start, std::string* out_ssa,
                                            int* next_ssa = nullptr);

// Counts `"stablehlo.select"` / gather ops in emitted MLIR (test/CI helper).
size_t count_mlir_ops(const std::string& mlir, const std::string& needle);

} // namespace freetile
