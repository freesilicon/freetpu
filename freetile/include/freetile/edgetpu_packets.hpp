// SPDX-License-Identifier: Apache-2.0
// Clean-room zero-dependency C++17 Tensor G5 (buenos_a0) / Tensor G6 (santafe_a0)
// EdgeTPU packet encoders.
//
// Both generations share one field order; only field widths differ. The widths follow from
// EdgeTpuPacketProfile, so each packet has a single encoder:
//   - 0xa40 flexible DMA       (same fields; 502-bit compact form on G5, 696-bit extended on G6)
//   - 0x940 shared-memory pop  (323 bits on G5, 295 bits on G6)
//   - 0x9c0 ring outfeed       (423 bits on both)
//   - 0x640 spline table       (shared layout; core mask is cores_per_tile bits wide)
//
// Bit layouts: docs/isa-dma/dma_ttu_bitfields.md. The GEMM compute, ring infeed and tile DMA
// packets are in edgetpu_gemm_packets.hpp.
//
// Builds cleanly under -std=c++17 -Wall -Wextra -Wpedantic -Werror -fno-exceptions -fno-rtti.

#pragma once

#include "freetile/buenos_splines.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace freetile {

struct EdgeTpuPacketProfile {
    const char* name;
    uint32_t row_bytes;                  // shared-memory row and ring beat size
    uint32_t shared_memory_rows;         // sets the row-address field width
    uint32_t ring_channels;              // 0x9c0 channel-mask width
    uint32_t cores_per_tile;             // core-mask width
    uint32_t flexible_dma_packet_bytes;  // 64 (compact 0xa40) or 96 (extended 0xa40)
    uint32_t narrow_memory_bytes;        // per tile
    uint32_t sub_flag_bits;              // per-core index in a sync watcher
    uint32_t mesh_sync_watchers;         // 0x5c0
    uint32_t ring_sync_watchers;         // 0x400, 0x440, 0x480, 0x4c0, 0x500
    uint32_t copy_sync_watchers;         // 0x3c0, for each of source and destination
    uint32_t mesh_packet_bytes;          // 0x5c0 wire size; 17 flits on G6, more than its fields need
};

const EdgeTpuPacketProfile& buenos_a0_packet_profile();
const EdgeTpuPacketProfile& santafe_a0_packet_profile();

// Every encoder below replaces *out with the zero-padded little-endian packet (a multiple of
// 16 bytes), optionally reports the unpadded bit count, and returns false without touching
// *out when a value does not fit its field.

enum class FlexibleDmaKind : uint8_t {
    INPUT = 1,
    PARAMETER = 2,
    OUTPUT = 3,
};

struct FlexibleDmaDesc {
    uint32_t seq = 0;
    FlexibleDmaKind kind = FlexibleDmaKind::INPUT;
    // 64-bit DRAM base at bits [100:37]. Before the runtime patches the address
    // (PutBits bit offset 37, width 64) the field holds the DMA slot number.
    uint64_t dram_base_or_slot = 0;
    uint32_t bytes = 0;       // outputs must already be rounded up to a multiple of 4
    // Flag, then two SLC invalidation hints: [501:499] compact, [695:693] extended.
    uint8_t tail_flags = 0;
};

bool encode_flexible_dma(const EdgeTpuPacketProfile& profile,
                         const FlexibleDmaDesc& desc,
                         std::vector<uint8_t>* out,
                         size_t* out_bits = nullptr,
                         std::string* err = nullptr);

constexpr uint32_t kPopInputActivationRingBytes = 16u * 1024u;
constexpr uint32_t kPopInputParameterRingBytes = 128u * 1024u;
constexpr uint32_t kPopInputActivationSyncFlag = 2u;
constexpr uint32_t kPopInputParameterSyncFlag = 3u;

struct PopInputDesc {
    uint32_t seq = 0;
    bool is_activation = true;   // bit [32]; false for parameter streams
    uint64_t byte_offset = 0;    // stream start, row-aligned; wraps at twice the ring size
    uint64_t bytes = 0;
    uint32_t ring_bytes = kPopInputActivationRingBytes;
    uint32_t sync_flag = kPopInputActivationSyncFlag;
    uint32_t batch_m = 1;        // M; parameter streams use 1
};

bool encode_pop_input(const EdgeTpuPacketProfile& profile,
                      const PopInputDesc& desc,
                      std::vector<uint8_t>* out,
                      size_t* out_bits = nullptr,
                      std::string* err = nullptr);

struct RingOutfeedDesc {
    uint32_t seq = 0;
    uint32_t narrow_base = 0;    // raw 18-bit narrow-memory base field
    uint32_t bytes = 0;          // non-zero multiple of 4
    uint32_t channel_mask = 1;
};

bool encode_ring_outfeed(const EdgeTpuPacketProfile& profile,
                         const RingOutfeedDesc& desc,
                         std::vector<uint8_t>* out,
                         size_t* out_bits = nullptr,
                         std::string* err = nullptr);

struct SplineLoadDesc {
    uint16_t seq = 0;
    uint16_t tile_mask = 0xFFFFu;
    uint32_t degree = 4;      // 1..4
    uint32_t core_mask = 0;   // 0 selects every core in the tile
};

// Encodes 8 segments x 5 FP32 coefficients and the 7 thresholds between them.
bool encode_spline_load(const EdgeTpuPacketProfile& profile,
                        const SplineLoadDesc& desc,
                        const SplineTable0x640& table,
                        std::vector<uint8_t>* out,
                        size_t* out_bits = nullptr,
                        std::string* err = nullptr);

}  // namespace freetile
