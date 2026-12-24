// SPDX-License-Identifier: Apache-2.0
// Clean-room zero-dependency C++17 native GEMM planner, weight packer and stream builder for
// Tensor G5 (buenos_a0) and Tensor G6 (santafe_a0).
//
// Default: one core per tile and M = 1. The packets are bit-identical to the ones libfreetpu runs
// on hardware (test_buenos_parity).
//
// Experimental, opt-in with GemmStreamOptions::allow_unverified: M > 1 and up to every core in the
// tile. The shapes that ran on Tensor G6 are listed in docs/isa-gemm/tensor_g6_gemm_packets.md.
// Others are only checked on a host model.
//
//   M > 1: split rows. Every core receives every weight; 0x6c0 packets give each core its own
//          activation and output base.
//   M = 1: split output channels. Each core receives only its own 32-channel blocks through a
//          one-hot 0x440 core mask.
//
// The builder covers the GEMM body: weight infeed and receive, bias move, per-core bases, MAC.
// Activation infeed, type conversion, output drain, DMA and barriers stay with the caller.
//
// Builds cleanly under -std=c++17 -Wall -Wextra -Wpedantic -Werror -fno-exceptions -fno-rtti.

#pragma once

#include "freetile/edgetpu_gemm_packets.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace freetile {

constexpr uint32_t kGemmBlockChannels = 32u;  // output channels per core and pass
constexpr uint32_t kGemmWideRing = 12u;       // K steps per pass; wide memory holds two passes
constexpr size_t kGemmBiasHeaderBytes = 128u;

// Byte offset of weight [oc][ic] in the parameter buffer. `g` is 4 for INT8 activations and 2 for
// 16-bit ones. The stored byte is uint8(weight) ^ 0x80.
constexpr size_t santafe_weight_offset(uint32_t oc, uint32_t ic, uint32_t K, uint32_t g,
                                       bool has_bias) {
    const size_t header = has_bias ? kGemmBiasHeaderBytes : 0u;
    return (oc / 32u) * (header + size_t{32u} * K) + header + size_t{ic / g} * 32u * g +
           size_t{oc % 32u} * g + ic % g;
}

struct GemmBlockPlacement {
    uint32_t tile;
    uint32_t core;
    uint32_t iter;
};

// Inverse of block = (tile * cores + core) * iters + iter.
constexpr GemmBlockPlacement gemm_block_placement(uint32_t block, uint32_t cores, uint32_t iters) {
    return {block / iters / cores, block / iters % cores, block % iters};
}

// Packs row-major int8 weights [N, K] and optional int32 bias [N] for `santafe_weight_offset`.
// N is padded to a multiple of 32 with raw 0x00 bytes. K must be a multiple of `g`.
bool santafe_pack_weights(const int8_t* weights_nk, const int32_t* bias_n, uint32_t n, uint32_t k,
                          uint32_t g, bool has_bias, std::vector<uint8_t>* out,
                          std::string* err = nullptr);

enum class GemmPrecision : uint8_t {
    INT8,   // INT8 activations and output
    W8A16,  // FP16 activations, UINT8 -> BF16 weights, FP32 output
    // W8A16 with one-byte float weights, Tensor G6 only. Weight size and layout are the same.
    FP8_E5M2_A16,    // IEEE-style: infinities and NaNs
    FP8_E4M3FN_A16,  // no infinities, 0x7F and 0xFF are NaN
};

struct GemmStreamDesc {
    uint32_t m = 1u;
    uint32_t k = 0u;  // multiple of 16, more than one pass (INT8: k > 48, others: k > 24)
    uint32_t n = 0u;  // multiple of 32
    GemmPrecision precision = GemmPrecision::INT8;
    float scale = 1.0f;     // INT8: s_in * s_w / s_out. Zero points are 0.
    bool has_bias = false;  // INT8 on a single core only

    // 8, 4 or 2. Weights below 8 bits (INT8 and W8A16 precision) are staged in narrow memory and
    // widened by a 0x4c0. Tensor G6, M = 1, one core, N <= 512 and no bias only.
    uint32_t weight_bits = 8u;
    uint32_t weight_staging_base = 0u;  // narrow memory, k * 4 * weight_bits bytes per tile

    // Narrow-memory layout on every active tile. Activations: rows of k elements at
    // activation_base. Outputs: rows of (blocks on the tile * 32) elements at output_base. Rows are
    // padded to plan.rows_per_core * num_cores.
    uint32_t activation_base = 0u;
    uint32_t output_base = 0u;
    // 0x440 completions each tile counts before its first weight pass.
    uint32_t activation_receives = 0u;

    uint64_t weight_offset = 0u;  // start of this GEMM in the parameter stream
    uint32_t weight_channel_mask = 1u;
    uint32_t compute_seq = 0u;    // sequence ID of the first packet in GemmStream::compute
    uint32_t infeed_seq = 0u;     // sequence ID of the first packet in GemmStream::infeed

    // Last TensorOp issued before this stream, on any tile. When set, the MAC uses the delta form
    // unless it is longer than the full form.
    const TensorOpDesc* previous_tensor_op = nullptr;
};

struct GemmStreamOptions {
    uint32_t num_cores = 1u;
    bool allow_unverified = false;  // required for num_cores > 1 or m > 1
};

enum class GemmSplit : uint8_t { SINGLE_CORE, ROWS, CHANNELS };

struct GemmStreamPlan {
    GemmSplit split = GemmSplit::SINGLE_CORE;
    uint32_t num_cores = 1u;
    uint32_t core_mask = 1u;
    uint32_t rows_per_core = 1u;
    uint32_t tiles = 0u;
    uint32_t tile_mask = 0u;
    uint32_t blocks = 0u;           // n / 32
    uint32_t blocks_per_core = 0u;  // passes over K each core makes
    uint32_t last_tile_cores = 1u;  // CHANNELS: cores in use on the last tile
    uint32_t depth_group = 0u;      // g
    uint32_t steps = 0u;            // k / g
    uint32_t passes = 0u;           // ceil(steps / 12)
    uint32_t weight_bits = 8u;
    size_t block_bytes = 0u;
    size_t weight_bytes = 0u;
    // True only for the single-core Tensor G6 shapes that passed on a device.
    bool hardware_verified = false;
};

struct GemmPacket {
    uint32_t tag = 0u;
    std::vector<uint8_t> bytes;
};

struct GemmStream {
    GemmStreamPlan plan;
    TensorOpDesc mac;  // use as previous_tensor_op for the next GEMM (state of the last tile)
    std::vector<GemmPacket> compute;  // issue before the parameter DMA
    std::vector<GemmPacket> infeed;   // issue after the parameter 0x940
};

bool plan_gemm_stream(const EdgeTpuPacketProfile& profile, const GemmStreamDesc& desc,
                      const GemmStreamOptions& options, GemmStreamPlan* out,
                      std::string* err = nullptr);

// Offset of weight [oc][ic] in the buffer `build_gemm_stream` consumes. SINGLE_CORE and ROWS use
// santafe_weight_offset. CHANNELS keeps the block placement and interleaves the cores of a tile
// pass by pass, so in-order receives never wait for a core whose weights come later. Below 8 bits
// this is the byte that holds the weight, and weights with a lower `ic` take the lower bits.
size_t gemm_stream_weight_offset(const GemmStreamPlan& plan, uint32_t oc, uint32_t ic);

// Weights must fit plan.weight_bits. They are stored as weight + 2^(weight_bits - 1).
bool pack_gemm_stream_weights(const GemmStreamPlan& plan, const int8_t* weights_nk,
                              const int32_t* bias_n, std::vector<uint8_t>* out,
                              std::string* err = nullptr);

// FP8 weights: row-major codes [N, K], stored unchanged at the same offsets.
bool pack_gemm_stream_fp8_weights(const GemmStreamPlan& plan, const uint8_t* codes_nk,
                                  std::vector<uint8_t>* out, std::string* err = nullptr);

bool build_gemm_stream(const EdgeTpuPacketProfile& profile, const GemmStreamDesc& desc,
                       const GemmStreamOptions& options, GemmStream* out,
                       std::string* err = nullptr);

}  // namespace freetile
