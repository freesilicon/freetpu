// SPDX-License-Identifier: Apache-2.0
// Clean-room zero-dependency C++17 Tensor G5 (buenos_a0) / Tensor G6 (santafe_a0)
// GEMM packet encoders and decoders.
//
//   0x040 0x100 0x200 0x240  TensorOp, full and delta form (2,532 bits on G6, 2,524 on G5)
//   0x980                    RingInfeed                    (511 / 546)
//   0x5c0                    narrow memory to the mesh     (1,828 / 1,560)
//   0x400                    ring transmit                 (1,013 / 883)
//   0x440 0x480              ring receive                  (1,079 / 947)
//   0x4c0 0x500 0x3c0        narrow to wide, wide to narrow, narrow to narrow
//   0x700                    LoadTtu                       (596 / 594)
//   0x6c0                    TileLoadStore                 (126 / 124)
//
// Each packet has one field list that drives both directions. Bit positions and evidence:
// docs/isa-gemm/tensor_g6_gemm_packets.md. Fields whose meaning is unknown keep their Tensor G6 bit
// position in the name (mode_2200) and are preserved by a decode / encode round trip.
//
// Builds cleanly under -std=c++17 -Wall -Wextra -Wpedantic -Werror -fno-exceptions -fno-rtti.

#pragma once

#include "freetile/edgetpu_packets.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace freetile {

constexpr uint32_t kTilesPerCluster = 16u;
// Ring endpoint of the shared memory in a target mask; tiles are bits 0..15 in natural order.
constexpr uint32_t kRingSharedMemoryTarget = 1u << 16;
// Tile header base_register_enable bits: take the address base from a 0x6c0 register, per core.
constexpr uint32_t kActivationBaseRegisterEnable = 1u << 0;  // packet bit 68
constexpr uint32_t kOutputBaseRegisterEnable = 1u << 2;      // packet bit 70

// Ring position of a tile. Target masks are in ring order on the wire; the descriptors below use
// natural tile order and the codec converts.
constexpr uint32_t ring_position(uint32_t tile) {
    return ((tile / 4u) % 2u == 0u) ? tile : (tile / 4u) * 4u + 3u - tile % 4u;
}

struct TileHeader {
    uint32_t predicate = 0u;             // [4:0]
    bool flag = false;                   // [5]
    uint32_t tile_mask = 0u;             // [27:12], natural order
    uint32_t overwrite_info = 0u;        // [38:28]
    uint32_t seq = 0u;                   // [67:48]
    uint32_t base_register_enable = 0u;  // [75:68]
};

// `step` is the address change per iteration. The wire holds the residual stride: `step` minus
// the distance the inner address-affecting loops covered. The codec converts both ways.
struct TraversalLoop {
    int64_t step = 0;
    uint32_t trip = 0u;  // iterations - 1
    bool affects_address = false;
};

// Loops run innermost first. A packet with fewer than eight loops, no prologue or no byte counts
// rejects a descriptor that sets the missing fields.
struct Traversal {
    uint32_t base = 0u;
    std::array<TraversalLoop, 8> loops{};
    uint32_t ring_loop = 0u;
    uint32_t ring_size = 0u;
    bool unknown_flag = false;
    uint32_t last_trip = 0u;  // on the final pass of last_loop, loop 0 stops here
    uint32_t last_loop = 0u;
    uint32_t last_skip = 0u;  // address units skipped by the short pass
    bool prologue_enable = false;
    uint32_t prologue_loop = 0u;
    std::array<uint32_t, 4> prologue_address{};
    uint32_t prologue_bytes_m1 = 0u;
    uint32_t tail_mask = 0u;
    uint32_t tail_bytes_m1 = 0u;
    uint32_t beat_bytes_m1 = 0u;
};

struct SyncProduce {
    bool enable = false;
    uint32_t loop = 0u;
};

struct SyncWatcher {
    uint32_t flag = 0u;
    bool unknown_flag = false;  // not present in 0x980
    uint32_t loop = 0u;
    int32_t target = 0;
    uint32_t increment = 0u;
    bool enable = false;
    uint32_t sub_flag = 0u;     // core index; not present in 0x980
    bool destination = false;   // only in 0x5c0, 0x400, 0x440, 0x480, 0x4c0 and 0x500
};

enum class TensorOpcode : uint32_t {
    MAC = 0x040u,
    PARALLEL_DOT_PRODUCT = 0x100u,
    HIGH_BANDWIDTH_MAC = 0x200u,
    PARTIAL_SUM_ADD = 0x240u,
};

enum class OperandType : uint32_t { INT8 = 0, INT16, BF16, FP16, FP32, INT32 };
enum class OutputType : uint32_t { INT8 = 0, INT16, INT32, BF16, FP16, FP32 };

struct TensorOpDesc {
    TensorOpcode opcode = TensorOpcode::MAC;
    TileHeader header;
    std::array<uint32_t, 8> trips{};  // shared loop trips, iterations - 1
    uint32_t last_trip = 0u;
    uint32_t last_loop = 0u;
    Traversal activation;
    Traversal output;
    Traversal weight;
    Traversal accumulator;
    SyncProduce produce_output;
    SyncProduce produce_weight;
    SyncProduce produce_accumulator;
    SyncProduce produce_activation;
    std::array<SyncWatcher, 6> watchers{};
    bool mode_2200 = false;
    uint32_t mode_2201 = 0u;  // 7 bits
    uint32_t mode_2208 = 0u;  // 10 bits
    bool mode_2218 = false;
    bool mode_2219 = false;
    uint32_t mode_2220 = 0u;  // 2 bits
    bool mode_2222 = false;   // set when accumulator base is 0 in every known GEMM stream
    uint32_t mode_2223 = 0u;  // 3 bits
    bool mode_2226 = false;
    uint32_t core_mask = 0u;  // must not be zero
    uint32_t mode_2233 = 0u;  // 3 bits
    OperandType activation_type = OperandType::INT8;
    OperandType weight_type = OperandType::INT8;
    bool mode_2242 = false;
    uint32_t element_mode = 0u;  // 4 bits. G6 INT8: bit i drops K lane i of each group of 4
    bool mode_2247 = false;
    uint32_t weight_zero_point = 0u;      // +128 offset for INT8
    uint32_t activation_zero_point = 0u;  // +128 offset for INT8
    uint32_t mode_2280 = 0u;  // 6 bits
    uint32_t mode_2286 = 0u;  // 6 bits
    uint32_t mode_2292 = 0u;  // 6 bits
    bool mode_2298 = false;
    uint32_t gemm_loop_depth = 0u;      // [2301:2299], loops inside one output block (inferred)
    uint32_t reduction_loop_mask = 0u;  // [2309:2302], loops that sum over K (inferred)
    uint32_t active_cells_a_m1 = 0u;
    uint32_t active_cells_b_m1 = 0u;
    bool mode_2320 = false;
    bool activation_short_loop1 = false;
    bool weight_short_loop1 = false;
    bool mode_2323 = false;
    uint32_t mode_2324 = 0u;  // 32 bits
    uint32_t mode_2356 = 0u;  // 3 bits
    uint32_t mode_2359 = 0u;  // 3 bits
    uint32_t mode_2362 = 0u;  // 4 bits
    bool mode_2366 = false;
    uint32_t mode_2367 = 0u;  // 3 bits
    OutputType output_type = OutputType::INT8;
    uint32_t scale_bits = 0u;      // fp32 s_in * s_w / s_out
    uint32_t clamp_max_bits = 0u;  // fp32
    uint32_t clamp_min_bits = 0u;  // fp32
    uint32_t offset = 0u;          // 0x80000000 with float output
    uint32_t output_zero_point = 0u;
    bool has_bias = false;
    uint32_t mode_2529 = 0u;  // 3 bits
};

enum class InfeedKind : uint32_t { PARAMETER = 0, ACTIVATION = 1, SCALAR_CORE_MEMORY = 2 };

struct RingInfeedDesc {
    uint32_t seq = 0u;
    InfeedKind kind = InfeedKind::PARAMETER;
    Traversal shared_memory;  // rows of profile.row_bytes, five loops
    SyncProduce produce_a;
    SyncProduce produce_b;
    std::array<SyncWatcher, 2> watchers{};
    uint32_t constant_438 = 1u;  // 25 bits, 1 in every known stream
    uint32_t channel_mask = 0u;
    uint32_t target_mask = 0u;   // natural tile order | kRingSharedMemoryTarget
    uint32_t mode_486 = 0u;      // 12 bits, no effect seen on G6 weight streams
    // Weight unpack. Every mode writes 16-bit BF16 elements in stream order. With all of them off
    // the stream is copied unchanged, so it can carry BF16 weights itself.
    bool unpack_u8_to_bf16 = false;      // BF16(byte - unpack_zero_point)
    uint32_t unpack_zero_point = 0u;
    bool unpack_fp8_to_bf16 = false;     // G6: overrides the UINT8 unpack, ignores the zero point
    bool unpack_fp8_e4m3fn = false;      // G6: 0 E5M2, 1 E4M3FN. No effect without the bit above
    uint32_t mode_509 = 0u;              // 2 bits. G6: 1 and 2 change nothing, 3 hangs the stream
};

struct MeshTransferDesc {  // 0x5c0
    TileHeader header;
    Traversal source;
    Traversal destination;
    bool mode_761 = false;
    SyncProduce produce_source;
    SyncProduce produce_destination;
    std::array<SyncWatcher, 16> watchers{};
    bool mode_1794 = false;
    uint32_t mask_1795 = 0u;  // 34 on G6 and 18 on G5 in known streams
    bool mode_1827 = false;
};

struct RingTransmitDesc {  // 0x400
    TileHeader header;
    Traversal source;
    bool mode_477 = false;
    SyncProduce produce_a;
    SyncProduce produce_b;
    std::array<SyncWatcher, 8> watchers{};
    uint32_t channel_mask = 0u;
    uint32_t target_mask = 0u;  // natural tile order | kRingSharedMemoryTarget
};

struct RingReceiveDesc {
    uint32_t tag = 0x440u;  // or 0x480
    TileHeader header;
    Traversal destination;
    bool mode_477 = false;
    SyncProduce produce;
    std::array<SyncWatcher, 8> watchers{};
    uint32_t channel_mask = 0u;
    bool to_wide_memory = false;             // addresses then count 128 B rows
    std::array<uint32_t, 2> filter_a{};      // 4 bits each
    std::array<uint32_t, 3> filter_b{};      // 24 bits each
    uint32_t core_mask = 0u;
};

struct NarrowToWideDesc {  // 0x4c0
    TileHeader header;
    Traversal source;
    Traversal destination;
    bool mode_799 = false;
    SyncProduce produce;
    std::array<SyncWatcher, 8> watchers{};
    std::array<uint32_t, 7> cell_stride{};  // widths 4, 7, 7, 5, 4, 5, 5
    uint32_t cell_stride_tail = 0u;
    // Unpack, proven on G6. Source elements are 1 << source_bits_log2 bits wide, lowest bits first.
    //   conversion 1:                BF16(element - zero_point)
    //   conversion 0, 2 or 3:        the element as a byte, or with fp8_to_bf16 the element as an
    //                                FP8 code converted to BF16
    // The source beat must be destination beat * source width / destination width, or the packet
    // hangs.
    uint32_t conversion = 0u;        // 2 bits
    uint32_t zero_point = 0u;
    uint32_t source_bits_log2 = 0u;  // 2 bits: 1, 2, 4 or 8 bits. Known streams that copy use 3
    bool fp8_to_bf16 = false;
    bool fp8_e4m3fn = false;         // 0 E5M2, 1 E4M3FN. No effect without the bit above
    uint32_t core_mask = 0u;
};

struct WideToNarrowDesc {  // 0x500
    TileHeader header;
    Traversal source;
    Traversal destination;
    bool mode_689 = false;
    SyncProduce produce;
    std::array<SyncWatcher, 8> watchers{};
    bool mode_1206 = false;
    std::array<uint32_t, 7> cell_stride{};  // widths 4, 7, 7, 5, 4, 5, 5
    uint32_t core_mask = 0u;
};

struct NarrowCopyDesc {  // 0x3c0
    TileHeader header;
    Traversal source;
    Traversal destination;
    bool mode_671 = false;
    SyncProduce produce_source;
    SyncProduce produce_destination;
    std::array<SyncWatcher, 10> source_watchers{};
    std::array<SyncWatcher, 10> destination_watchers{};
    bool mode_1920 = false;
    uint32_t mode_1921 = 0u;  // 3 bits
    std::array<uint32_t, 2> fill_bytes{};
    uint32_t mode_1940 = 0u;  // 31 bits
};

struct LoadTtuDesc {  // 0x700
    TileHeader header;
    Traversal traversal;  // no ring, prologue or byte counts
    uint32_t core_mask = 0u;
};

struct TileLoadStoreDesc {  // 0x6c0
    static constexpr uint32_t kActivationBase = 0u;
    static constexpr uint32_t kOutputBase = 2u;

    uint32_t predicate = 0u;
    bool flag = false;
    uint32_t tile_mask = 0u;
    uint32_t seq = 0u;
    bool mode_48 = false;
    uint32_t address = 0u;    // 18 bits
    uint32_t mode_67 = 0u;    // 6 bits
    uint32_t register_index = 0u;
    bool register_write = true;
    uint32_t data = 0u;
    uint32_t mode_112 = 0u;   // 8 bits
    uint32_t core_mask = 0u;  // must not be zero
};

// Encoders replace *out with the packet zero-padded to its wire size and optionally report the
// unpadded bit count. They return false without touching *out when a value does not fit its
// field, a field does not exist in the packet, or an enum or core mask is not valid.
//
// Decoders require the exact wire size, zero padding, the packet's own opcode and valid enums, and
// return false without touching *out otherwise. TensorOp decoding accepts only the full form.
#define FREETILE_DECLARE_GEMM_PACKET(Desc)                                                        \
    bool encode_gemm_packet(const EdgeTpuPacketProfile& profile, const Desc& desc,                \
                            std::vector<uint8_t>* out, size_t* out_bits = nullptr,                \
                            std::string* err = nullptr);                                          \
    bool decode_gemm_packet(const EdgeTpuPacketProfile& profile, const uint8_t* data, size_t size, \
                            Desc* out, std::string* err = nullptr)

FREETILE_DECLARE_GEMM_PACKET(TensorOpDesc);
FREETILE_DECLARE_GEMM_PACKET(RingInfeedDesc);
FREETILE_DECLARE_GEMM_PACKET(MeshTransferDesc);
FREETILE_DECLARE_GEMM_PACKET(RingTransmitDesc);
FREETILE_DECLARE_GEMM_PACKET(RingReceiveDesc);
FREETILE_DECLARE_GEMM_PACKET(NarrowToWideDesc);
FREETILE_DECLARE_GEMM_PACKET(WideToNarrowDesc);
FREETILE_DECLARE_GEMM_PACKET(NarrowCopyDesc);
FREETILE_DECLARE_GEMM_PACKET(LoadTtuDesc);
FREETILE_DECLARE_GEMM_PACKET(TileLoadStoreDesc);

#undef FREETILE_DECLARE_GEMM_PACKET

// Delta form (bit 76 = 1): the header plus only the 25-bit slices of bits [77:] that differ from
// `previous`. The hardware applies them to the last TensorOp issued, whatever tiles it went to.
bool encode_tensor_op_delta(const EdgeTpuPacketProfile& profile,
                            const TensorOpDesc& previous,
                            const TensorOpDesc& desc,
                            std::vector<uint8_t>* out,
                            size_t* out_bits = nullptr,
                            std::string* err = nullptr);

bool decode_tensor_op_delta(const EdgeTpuPacketProfile& profile,
                            const TensorOpDesc& previous,
                            const uint8_t* data,
                            size_t size,
                            TensorOpDesc* out,
                            std::string* err = nullptr);

}  // namespace freetile
