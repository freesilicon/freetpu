// SPDX-License-Identifier: Apache-2.0
// Unit tests for the Tensor G5 / Tensor G6 GEMM packet codecs, weight packer and stream builder.
//
// Expected bit positions and reference words are written out here independently of the codecs.
// Streams run through a small sync-accurate model that follows the packets, moves the weight bytes
// and compares the accumulated products with a plain matrix multiply. test_buenos_parity.cpp
// additionally compares the codecs and the single-core builder with the packets libfreetpu emits.

#include "freetile/gemm_stream.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

using namespace freetile;

int g_checks = 0;

#define CHECK_TRUE(cond, msg)                                                      \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            return false;                                                          \
        }                                                                          \
    } while (0)

using Bytes = std::vector<uint8_t>;
using Words = std::vector<uint64_t>;

const EdgeTpuPacketProfile& g5() { return buenos_a0_packet_profile(); }
const EdgeTpuPacketProfile& g6() { return santafe_a0_packet_profile(); }

Bytes to_bytes(const Words& words) {
    Bytes out(words.size() * 8u, 0u);
    for (size_t i = 0u; i < out.size(); ++i) {
        out[i] = static_cast<uint8_t>(words[i / 8u] >> (8u * (i % 8u)));
    }
    return out;
}

uint64_t field(const Bytes& b, uint32_t lo, uint32_t width) {
    uint64_t v = 0u;
    for (uint32_t i = 0u; i < width; ++i) {
        v |= static_cast<uint64_t>((b[(lo + i) / 8u] >> ((lo + i) % 8u)) & 1u) << i;
    }
    return v;
}

uint32_t popcount(const Bytes& b) {
    uint32_t n = 0u;
    for (uint8_t v : b) {
        for (; v != 0u; v = static_cast<uint8_t>(v & (v - 1u))) {
            ++n;
        }
    }
    return n;
}

struct Rng {
    uint32_t x = 2463534242u;
    uint32_t next() {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        return x;
    }
};

// A descriptor that encodes on both profiles; used as the base of field and bit sweeps.
template <typename D>
D minimal() {
    return D{};
}
template <>
TensorOpDesc minimal<TensorOpDesc>() {
    TensorOpDesc d;
    d.core_mask = 1u;
    return d;
}
template <>
LoadTtuDesc minimal<LoadTtuDesc>() {
    LoadTtuDesc d;
    d.core_mask = 1u;
    return d;
}
template <>
TileLoadStoreDesc minimal<TileLoadStoreDesc>() {
    TileLoadStoreDesc d;
    d.core_mask = 1u;
    return d;
}

template <typename D>
bool reencodes(const EdgeTpuPacketProfile& p, const Bytes& packet) {
    D d;
    Bytes again;
    return decode_gemm_packet(p, packet.data(), packet.size(), &d) &&
           encode_gemm_packet(p, d, &again) && again == packet;
}

// ---------------------------------------------------------------------------------------------
// Packet codecs
// ---------------------------------------------------------------------------------------------

template <typename D>
bool check_size(uint32_t tag, size_t g6_bits, size_t g6_bytes, size_t g5_bits, size_t g5_bytes) {
    const struct {
        const EdgeTpuPacketProfile& p;
        size_t bits;
        size_t bytes;
    } cases[] = {{g6(), g6_bits, g6_bytes}, {g5(), g5_bits, g5_bytes}};
    for (const auto& c : cases) {
        Bytes out;
        size_t bits = 0u;
        CHECK_TRUE(encode_gemm_packet(c.p, minimal<D>(), &out, &bits), "minimal packet encodes");
        CHECK_TRUE(bits == c.bits, "packet bit count");
        CHECK_TRUE(out.size() == c.bytes, "packet wire size");
        CHECK_TRUE(field(out, 6u, 6u) == tag >> 6u, "opcode [11:6]");
    }
    return true;
}

bool test_packet_sizes() {
    return check_size<TensorOpDesc>(0x040u, 2532u, 320u, 2524u, 320u) &&
           check_size<RingInfeedDesc>(0x980u, 511u, 64u, 546u, 80u) &&
           check_size<MeshTransferDesc>(0x5C0u, 1828u, 272u, 1560u, 208u) &&
           check_size<RingTransmitDesc>(0x400u, 1013u, 128u, 883u, 112u) &&
           check_size<RingReceiveDesc>(0x440u, 1079u, 144u, 947u, 128u) &&
           check_size<NarrowToWideDesc>(0x4C0u, 1405u, 176u, 1269u, 160u) &&
           check_size<WideToNarrowDesc>(0x500u, 1250u, 160u, 1114u, 144u) &&
           check_size<NarrowCopyDesc>(0x3C0u, 1971u, 256u, 1707u, 224u) &&
           check_size<LoadTtuDesc>(0x700u, 596u, 80u, 594u, 80u) &&
           check_size<TileLoadStoreDesc>(0x6C0u, 126u, 16u, 124u, 16u);
}

const Words kInfeedInt8 = {
    0xe000808800030980ULL, 0x0007002000e004ffULL, 0x084001c008003801ULL, 0x0000007de2021200ULL,
    0x10fff18000000000ULL, 0x0400000200002301ULL, 0x0040000000000000ULL, 0x0000000000408000ULL};
const Words kInfeedW8A16 = {
    0xe00090000004e980ULL, 0x0007002000e004ffULL, 0x084001c008003801ULL, 0x00000040023ff200ULL,
    0x10fff18000000000ULL, 0x0400000200040101ULL, 0x0040000000000000ULL, 0x0404000000408000ULL};
const Words kReceiveWide = {
    0x0027000000001440ULL, 0x02c0000200000000ULL, 0xffa80000ffffd400ULL, 0x0001ffff500000ffULL,
    0x0210000300006220ULL, 0x0320000000031400ULL, 0x0fe2000fe0000200ULL, 0xfffffd84c000fe00ULL,
    0x000000011000000fULL, 0u, 0u, 0u, 0u, 0u, 0u, 0x0000000104000000ULL, 0x007e000000000000ULL, 0u};
const Words kLoadTtu = {
    0x000500000ffff700ULL, 0x0000020000200000ULL, 0x007ffffd4000002cULL, 0x00000fffffa80000ULL,
    0xa0000001fffff500ULL, 0xffd40000003ffffeULL, 0xfffffa80000007ffULL, 0x001fffff50000000ULL,
    0x0000000000008000ULL, 0x00000000000fc000ULL};
// 0x200 output conversion and the 0x040 MAC delta that follows it, INT8 64x64 with bias.
const Words kTensorFull = {
    0x001c000000003200ULL, 0x0000000000002000ULL, 0x0000000000000000ULL, 0x0000008000000000ULL,
    0xff00000100008000ULL, 0x0003fffe000001ffULL, 0xfff8000007fffc00ULL, 0x00001ffff000000fULL,
    0x00000c00003fffe0ULL, 0xe020000000000000ULL, 0x000040002000001fULL, 0xffff8000007fffc0ULL,
    0x000001ffff000000ULL, 0x07fffc000003fffeULL, 0xf000000ffff80000ULL, 0x0000000200001fffULL,
    0x00f0100000000000ULL, 0x0000000000000f00ULL, 0x0000000000000020ULL, 0u,
    0u, 0u, 0u, 0u,
    0x0000000010000000ULL, 0u, 0u, 0x0000001000000000ULL,
    0x0000009b40008400ULL, 0x0000000002000001ULL, 0u, 0u,
    0u, 0u, 0x0008500000000000ULL, 0x0000000080000070ULL,
    0x8000000000007bc0ULL, 0x08a3d707947ae140ULL, 0x000006011eb85010ULL, 0x0000000000800000ULL};
const Words kTensorDelta = {
    0x002a000000003040ULL, 0x002005800008d000ULL, 0x0008010500180004ULL, 0x0500000758000106ULL,
    0x0000800900000008ULL, 0x01fffa0b8000020aULL, 0xfffd200efa40000cULL, 0x007ffe902000000fULL,
    0x00000e13fe900011ULL, 0x0008101500030014ULL, 0x0010001700660416ULL, 0x0000001900000018ULL,
    0x0000001b0000001aULL, 0x0000001d0000001cULL, 0x0000001f0000001eULL, 0x0000002100000020ULL,
    0x0000002300000022ULL, 0x8000002700000024ULL, 0x0004002a7c0007a8ULL, 0x1fffea2c0000b02bULL,
    0x0007ffaeea00002dULL, 0x000003b0fff5002fULL, 0xfa80003203fffab1ULL, 0xfffd40340001ffb3ULL,
    0x00fffeb6400000b5ULL, 0x0c00063808080037ULL, 0x0058003b20200039ULL, 0xc00000430008003cULL,
    0x700031c500020044ULL, 0x0156084800001946ULL, 0x0100004a01000049ULL, 0x000000d60b000055ULL,
    0x4000005804000457ULL, 0xe000005b01ff81d9ULL, 0xf00000dddc18935cULL, 0x30c0005f00010bdeULL,
    0x0000000000000162ULL, 0u};

GemmStreamDesc int8_64x64_bias() {
    GemmStreamDesc d;
    d.k = 64u;
    d.n = 64u;
    d.scale = 0.02f * 0.01f / 0.05f;
    d.has_bias = true;
    d.activation_base = 256u;
    d.activation_receives = 2u;
    d.compute_seq = 39u;
    d.infeed_seq = 46u;
    return d;
}

bool test_reference_packets() {
    std::string err;
    GemmStream s;
    CHECK_TRUE(build_gemm_stream(g6(), int8_64x64_bias(), {}, &s, &err), err.c_str());
    CHECK_TRUE(s.infeed.size() == 3u && s.infeed[1].tag == 0x900u, "two infeeds and one fence");
    CHECK_TRUE(s.infeed[2].bytes == to_bytes(kInfeedInt8), "0x980 INT8 reference");
    CHECK_TRUE(reencodes<RingInfeedDesc>(g6(), s.infeed[2].bytes), "0x980 INT8 round trip");
    Bytes fence(96u, 0u);
    fence[1] = 0xF9u;  // tag 0x900, sequence ID 47
    fence[2] = 0x02u;
    fence[89] = 0x40u;
    CHECK_TRUE(s.infeed[1].bytes == fence, "ScalarFence between infeeds");
    CHECK_TRUE(s.compute.size() == 4u && s.compute[0].bytes == to_bytes(kReceiveWide),
               "0x440 wide receive reference");
    CHECK_TRUE(reencodes<RingReceiveDesc>(g6(), s.compute[0].bytes), "0x440 round trip");

    GemmStreamDesc w;
    w.k = 1024u;
    w.n = 1024u;
    w.precision = GemmPrecision::W8A16;
    w.scale = 0.01f;
    w.output_base = 2048u;
    w.activation_receives = 16u;
    w.infeed_seq = 0x4Eu - 2u;
    CHECK_TRUE(build_gemm_stream(g6(), w, {}, &s, &err), err.c_str());
    CHECK_TRUE(s.infeed[2].bytes == to_bytes(kInfeedW8A16), "0x980 W8A16 reference");

    MeshTransferDesc mesh;
    mesh.header.tile_mask = 0xFFFFu;
    mesh.header.seq = 24u;
    mesh.destination.base = 32u;
    mesh.destination.loops[0] = {4, 15u, true};
    mesh.destination.tail_bytes_m1 = 3u;
    mesh.destination.beat_bytes_m1 = 3u;
    mesh.produce_destination = {true, 1u};
    mesh.mask_1795 = 34u;
    Bytes out;
    CHECK_TRUE(encode_gemm_packet(g6(), mesh, &out, nullptr, &err), err.c_str());
    Words want(34u, 0u);
    want[0] = 0x001800000ffff5c0ULL;
    want[6] = 0x0200010000000000ULL;
    want[7] = 0x001fffc40000f000ULL;
    want[8] = 0xff1000003fff8800ULL;
    want[9] = 0x0000fffe2000007fULL;
    want[10] = 0x10u;
    want[11] = 0xc000006000060000ULL;
    want[28] = 0x110u;
    CHECK_TRUE(out == to_bytes(want), "0x5c0 reference, 17 flits");
    CHECK_TRUE(reencodes<MeshTransferDesc>(g6(), out), "0x5c0 round trip");

    LoadTtuDesc ttu;
    ttu.header.tile_mask = 0xFFFFu;
    ttu.header.seq = 5u;
    ttu.traversal.base = 0x100u;
    ttu.traversal.loops[0] = {4, 11u, true};
    ttu.core_mask = 0x3Fu;
    CHECK_TRUE(encode_gemm_packet(g6(), ttu, &out, nullptr, &err), err.c_str());
    CHECK_TRUE(out == to_bytes(kLoadTtu), "0x700 reference");
    CHECK_TRUE(reencodes<LoadTtuDesc>(g6(), out), "0x700 round trip");

    TileLoadStoreDesc ls;
    ls.tile_mask = 1u;
    ls.seq = 29u;
    ls.register_index = TileLoadStoreDesc::kOutputBase;
    ls.data = 32u;
    ls.core_mask = 1u << 1u;
    CHECK_TRUE(encode_gemm_packet(g6(), ls, &out, nullptr, &err), err.c_str());
    CHECK_TRUE(out == to_bytes({0x00000001d00016c0ULL, 0x0200000000208400ULL}), "0x6c0 G6 words");
    CHECK_TRUE(encode_gemm_packet(g5(), ls, &out, nullptr, &err), err.c_str());
    CHECK_TRUE(out == to_bytes({0x00000001d00016c0ULL, 0x0200000000208400ULL}), "0x6c0 G5 words");
    ls.core_mask = 1u << 5u;
    CHECK_TRUE(encode_gemm_packet(g6(), ls, &out) && field(out, 120u, 8u) == 0x20u, "0x6c0 core 5");
    CHECK_TRUE(!encode_gemm_packet(g5(), ls, &out), "0x6c0 G5 has no core 5");

    const Bytes full = to_bytes(kTensorFull);
    const Bytes delta = to_bytes(kTensorDelta);
    TensorOpDesc conv;
    TensorOpDesc mac;
    CHECK_TRUE(decode_gemm_packet(g6(), full.data(), full.size(), &conv, &err), err.c_str());
    CHECK_TRUE(conv.opcode == TensorOpcode::HIGH_BANDWIDTH_MAC && conv.element_mode == 14u &&
                   conv.core_mask == 1u && conv.output_zero_point == 128u,
               "0x200 fields");
    CHECK_TRUE(encode_gemm_packet(g6(), conv, &out) && out == full, "0x200 full reference");
    CHECK_TRUE(decode_tensor_op_delta(g6(), conv, delta.data(), delta.size(), &mac, &err), err.c_str());
    CHECK_TRUE(encode_tensor_op_delta(g6(), conv, mac, &out) && out == delta, "0x040 delta reference");
    CHECK_TRUE(mac.opcode == TensorOpcode::MAC && mac.activation.base == 256u && mac.has_bias &&
                   mac.weight.ring_size == 48u && mac.activation.loops[1].step == 64,
               "0x040 fields");

    GemmStreamDesc d = int8_64x64_bias();
    CHECK_TRUE(build_gemm_stream(g6(), d, {}, &s, &err), err.c_str());
    CHECK_TRUE(encode_gemm_packet(g6(), mac, &out) && s.compute[3].bytes == out,
               "built MAC equals the reference state in full form");
    d.previous_tensor_op = &conv;
    CHECK_TRUE(build_gemm_stream(g6(), d, {}, &s, &err), err.c_str());
    CHECK_TRUE(s.compute[3].bytes == delta, "built MAC delta");
    return true;
}

template <typename D, typename Set>
bool only_field(const EdgeTpuPacketProfile& p, D base, Set set, uint32_t lo, uint32_t width,
                uint64_t value) {
    Bytes before;
    Bytes after;
    if (!encode_gemm_packet(p, base, &before)) {
        return false;
    }
    set(base);
    if (!encode_gemm_packet(p, base, &after) || field(after, lo, width) != value) {
        return false;
    }
    for (uint32_t i = 0u; i < after.size() * 8u; ++i) {
        if ((i < lo || i >= lo + width) && field(before, i, 1u) != field(after, i, 1u)) {
            return false;
        }
    }
    return true;
}

bool test_field_positions() {
#define FIELD(Desc, stmt, g6_lo, g5_lo, width, value)                                             \
    do {                                                                                          \
        const auto set = [](Desc& d) { stmt; };                                                   \
        CHECK_TRUE(only_field(g6(), minimal<Desc>(), set, g6_lo, width, value), "G6 " #stmt);     \
        CHECK_TRUE(only_field(g5(), minimal<Desc>(), set, g5_lo, width, value), "G5 " #stmt);     \
    } while (0)

    FIELD(TensorOpDesc, d.header.tile_mask = 0x8001u, 12u, 12u, 16u, 0x8001u);
    FIELD(TensorOpDesc, d.header.seq = 0xFFFFFu, 48u, 48u, 20u, 0xFFFFFu);
    FIELD(TensorOpDesc, d.header.base_register_enable = 5u, 68u, 68u, 8u, 5u);
    FIELD(TensorOpDesc, d.trips[7] = 0x3FFFu, 175u, 175u, 14u, 0x3FFFu);
    FIELD(TensorOpDesc, d.last_trip = 0x2AAAu, 189u, 189u, 14u, 0x2AAAu);
    FIELD(TensorOpDesc, d.last_loop = 5u, 203u, 203u, 3u, 5u);
    FIELD(TensorOpDesc, d.activation.base = 0xABCDEu, 206u, 206u, 20u, 0xABCDEu);
    FIELD(TensorOpDesc, d.output.base = 0xABCDEu, 645u, 645u, 20u, 0xABCDEu);
    FIELD(TensorOpDesc, d.weight.base = 0xABCDEu, 1116u, 1116u, 20u, 0xABCDEu);
    FIELD(TensorOpDesc, d.accumulator.base = 0xABCu, 1539u, 1539u, 12u, 0xABCu);
    FIELD(TensorOpDesc, d.produce_output.enable = true, 1802u, 1802u, 1u, 1u);
    FIELD(TensorOpDesc, d.produce_activation.loop = 0xFu, 1818u, 1818u, 4u, 0xFu);
    FIELD(TensorOpDesc, d.watchers[0].flag = 0x1Fu, 1822u, 1822u, 5u, 0x1Fu);
    FIELD(TensorOpDesc, d.watchers[0].target = -1, 1831u, 1831u, 25u, 0x1FFFFFFu);
    FIELD(TensorOpDesc, d.core_mask = 9u, 2227u, 2221u, 4u, 9u);
    FIELD(TensorOpDesc, d.activation_type = OperandType::INT32, 2236u, 2228u, 3u, 5u);
    FIELD(TensorOpDesc, d.weight_type = OperandType::BF16, 2239u, 2231u, 3u, 2u);
    FIELD(TensorOpDesc, d.element_mode = 15u, 2243u, 2235u, 4u, 15u);
    FIELD(TensorOpDesc, d.weight_zero_point = 0xBEEFu, 2248u, 2240u, 16u, 0xBEEFu);
    FIELD(TensorOpDesc, d.activation_zero_point = 0xBEEFu, 2264u, 2256u, 16u, 0xBEEFu);
    FIELD(TensorOpDesc, d.active_cells_a_m1 = 31u, 2310u, 2302u, 5u, 31u);
    FIELD(TensorOpDesc, d.active_cells_b_m1 = 31u, 2315u, 2307u, 5u, 31u);
    FIELD(TensorOpDesc, d.activation_short_loop1 = true, 2321u, 2313u, 1u, 1u);
    FIELD(TensorOpDesc, d.weight_short_loop1 = true, 2322u, 2314u, 1u, 1u);
    FIELD(TensorOpDesc, d.output_type = OutputType::FP32, 2370u, 2362u, 3u, 5u);
    FIELD(TensorOpDesc, d.scale_bits = 0x89ABCDEFu, 2373u, 2365u, 32u, 0x89ABCDEFu);
    FIELD(TensorOpDesc, d.clamp_max_bits = 0x89ABCDEFu, 2406u, 2398u, 32u, 0x89ABCDEFu);
    FIELD(TensorOpDesc, d.clamp_min_bits = 0x89ABCDEFu, 2443u, 2435u, 32u, 0x89ABCDEFu);
    FIELD(TensorOpDesc, d.offset = 0x80000001u, 2480u, 2472u, 32u, 0x80000001u);
    FIELD(TensorOpDesc, d.output_zero_point = 0xBEEFu, 2512u, 2504u, 16u, 0xBEEFu);
    FIELD(TensorOpDesc, d.has_bias = true, 2528u, 2520u, 1u, 1u);

    FIELD(RingInfeedDesc, d.seq = 0xFFFFFu, 12u, 12u, 20u, 0xFFFFFu);
    FIELD(RingInfeedDesc, d.kind = InfeedKind::SCALAR_CORE_MEMORY, 32u, 32u, 2u, 2u);
    FIELD(RingInfeedDesc, d.shared_memory.base = 0x1FFFu, 34u, 34u, 13u, 0x1FFFu);
    FIELD(RingInfeedDesc, d.shared_memory.loops[0].trip = 0x1FFFu, 61u, 65u, 13u, 0x1FFFu);
    FIELD(RingInfeedDesc, d.shared_memory.loops[4].affects_address = true, 186u, 208u, 1u, 1u);
    FIELD(RingInfeedDesc, d.shared_memory.ring_loop = 7u, 187u, 209u, 3u, 7u);
    FIELD(RingInfeedDesc, d.shared_memory.ring_size = 0x1FFFu, 190u, 212u, 13u, 0x1FFFu);
    FIELD(RingInfeedDesc, d.shared_memory.last_trip = 0x1FFFu, 204u, 228u, 13u, 0x1FFFu);
    FIELD(RingInfeedDesc, d.shared_memory.last_loop = 7u, 217u, 243u, 3u, 7u);
    FIELD(RingInfeedDesc, d.shared_memory.last_skip = 0x1FFFu, 220u, 246u, 13u, 0x1FFFu);
    FIELD(RingInfeedDesc, d.shared_memory.tail_mask = 0x1Fu, 295u, 330u, 5u, 0x1Fu);
    FIELD(RingInfeedDesc, d.shared_memory.tail_bytes_m1 = 31u, 300u, 335u, 5u, 31u);
    FIELD(RingInfeedDesc, d.shared_memory.beat_bytes_m1 = 31u, 306u, 340u, 5u, 31u);
    FIELD(RingInfeedDesc, d.watchers[0].flag = 31u, 320u, 353u, 5u, 31u);
    FIELD(RingInfeedDesc, d.watchers[0].target = -2, 328u, 361u, 25u, 0x1FFFFFEu);
    FIELD(RingInfeedDesc, d.watchers[0].increment = 0x1FFFFFFu, 353u, 386u, 25u, 0x1FFFFFFu);
    FIELD(RingInfeedDesc, d.watchers[0].enable = true, 378u, 411u, 1u, 1u);
    FIELD(RingInfeedDesc, d.watchers[1].flag = 31u, 379u, 412u, 5u, 31u);
    FIELD(RingInfeedDesc, d.constant_438 = 0x1FFFFFFu, 438u, 471u, 25u, 0x1FFFFFFu);
    FIELD(RingInfeedDesc, d.channel_mask = 0x3Fu, 463u, 496u, 6u, 0x3Fu);
    FIELD(RingInfeedDesc, d.target_mask = kRingSharedMemoryTarget, 485u, 520u, 1u, 1u);
    FIELD(RingInfeedDesc, d.unpack_u8_to_bf16 = true, 498u, 533u, 1u, 1u);
    FIELD(RingInfeedDesc, d.unpack_zero_point = 0xFFu, 499u, 534u, 8u, 0xFFu);
    FIELD(RingInfeedDesc, d.unpack_fp8_to_bf16 = true, 507u, 542u, 1u, 1u);
    FIELD(RingInfeedDesc, d.unpack_fp8_e4m3fn = true, 508u, 543u, 1u, 1u);
    FIELD(RingInfeedDesc, d.mode_509 = 3u, 509u, 544u, 2u, 3u);

    FIELD(MeshTransferDesc, d.source.base = 0xFFFFFu, 77u, 77u, 20u, 0xFFFFFu);
    FIELD(MeshTransferDesc, d.destination.base = 0xFFFFFu, 419u, 419u, 20u, 0xFFFFFu);
    FIELD(MeshTransferDesc, d.mode_761 = true, 761u, 761u, 1u, 1u);
    FIELD(MeshTransferDesc, d.produce_destination.enable = true, 766u, 766u, 1u, 1u);
    FIELD(MeshTransferDesc, d.watchers[0].flag = 31u, 770u, 770u, 5u, 31u);
    FIELD(MeshTransferDesc, d.mode_1794 = true, 1794u, 1526u, 1u, 1u);
    FIELD(MeshTransferDesc, d.mask_1795 = 0xFFFFFFFFu, 1795u, 1527u, 32u, 0xFFFFFFFFu);
    FIELD(MeshTransferDesc, d.mode_1827 = true, 1827u, 1559u, 1u, 1u);

    FIELD(RingTransmitDesc, d.produce_a.enable = true, 478u, 478u, 1u, 1u);
    FIELD(RingTransmitDesc, d.produce_b.enable = true, 482u, 482u, 1u, 1u);
    FIELD(RingTransmitDesc, d.watchers[0].flag = 31u, 486u, 486u, 5u, 31u);
    FIELD(RingTransmitDesc, d.channel_mask = 0x3Fu, 990u, 858u, 6u, 0x3Fu);
    FIELD(RingTransmitDesc, d.target_mask = kRingSharedMemoryTarget, 1012u, 882u, 1u, 1u);

    FIELD(RingReceiveDesc, d.header.tile_mask = 1u, 12u, 12u, 16u, 1u);
    FIELD(RingReceiveDesc, d.produce.loop = 7u, 479u, 479u, 3u, 7u);
    FIELD(RingReceiveDesc, d.watchers[0].flag = 31u, 482u, 482u, 5u, 31u);
    FIELD(RingReceiveDesc, d.channel_mask = 0x3Fu, 986u, 854u, 6u, 0x3Fu);
    FIELD(RingReceiveDesc, d.to_wide_memory = true, 992u, 862u, 1u, 1u);
    FIELD(RingReceiveDesc, d.filter_a[0] = 0xFu, 993u, 863u, 4u, 0xFu);
    FIELD(RingReceiveDesc, d.core_mask = 0xFu, 1073u, 943u, 4u, 0xFu);

    FIELD(NarrowToWideDesc, d.destination.base = 0xFFFu, 566u, 566u, 12u, 0xFFFu);
    FIELD(NarrowToWideDesc, d.produce.enable = true, 800u, 800u, 1u, 1u);
    FIELD(NarrowToWideDesc, d.watchers[0].flag = 31u, 804u, 804u, 5u, 31u);
    FIELD(NarrowToWideDesc, d.core_mask = 0xFu, 1399u, 1265u, 4u, 0xFu);
    FIELD(NarrowToWideDesc, d.conversion = 3u, 1385u, 1251u, 2u, 3u);
    FIELD(NarrowToWideDesc, d.zero_point = 0xFFu, 1387u, 1253u, 8u, 0xFFu);
    FIELD(NarrowToWideDesc, d.source_bits_log2 = 3u, 1395u, 1261u, 2u, 3u);
    FIELD(NarrowToWideDesc, d.fp8_to_bf16 = true, 1397u, 1263u, 1u, 1u);
    FIELD(NarrowToWideDesc, d.fp8_e4m3fn = true, 1398u, 1264u, 1u, 1u);

    FIELD(WideToNarrowDesc, d.destination.base = 0x3FFFFu, 306u, 306u, 18u, 0x3FFFFu);
    FIELD(WideToNarrowDesc, d.produce.enable = true, 690u, 690u, 1u, 1u);
    FIELD(WideToNarrowDesc, d.watchers[0].flag = 31u, 694u, 694u, 5u, 31u);
    FIELD(WideToNarrowDesc, d.core_mask = 0xFu, 1244u, 1110u, 4u, 0xFu);

    FIELD(NarrowCopyDesc, d.destination.base = 0xFFFFFu, 374u, 374u, 20u, 0xFFFFFu);
    FIELD(NarrowCopyDesc, d.produce_source.enable = true, 672u, 672u, 1u, 1u);
    FIELD(NarrowCopyDesc, d.produce_destination.enable = true, 676u, 676u, 1u, 1u);
    FIELD(NarrowCopyDesc, d.source_watchers[0].flag = 31u, 680u, 680u, 5u, 31u);
    FIELD(NarrowCopyDesc, d.destination_watchers[0].flag = 31u, 1300u, 1168u, 5u, 31u);
    FIELD(NarrowCopyDesc, d.mode_1920 = true, 1920u, 1656u, 1u, 1u);
    FIELD(NarrowCopyDesc, d.fill_bytes[0] = 0xFFu, 1924u, 1660u, 8u, 0xFFu);
    FIELD(NarrowCopyDesc, d.fill_bytes[1] = 0xFFu, 1932u, 1668u, 8u, 0xFFu);

    FIELD(LoadTtuDesc, d.traversal.base = 0x3FFFFFFu, 77u, 77u, 26u, 0x3FFFFFFu);
    FIELD(LoadTtuDesc, d.traversal.loops[7].affects_address = true, 534u, 534u, 1u, 1u);
    FIELD(LoadTtuDesc, d.traversal.last_trip = 0x3FFFFFFu, 535u, 535u, 26u, 0x3FFFFFFu);
    FIELD(LoadTtuDesc, d.traversal.last_loop = 7u, 561u, 561u, 3u, 7u);
    FIELD(LoadTtuDesc, d.traversal.last_skip = 0x3FFFFFFu, 564u, 564u, 26u, 0x3FFFFFFu);
    FIELD(LoadTtuDesc, d.core_mask = 0xFu, 590u, 590u, 4u, 0xFu);

    FIELD(TileLoadStoreDesc, d.tile_mask = 0xFFFFu, 12u, 12u, 16u, 0xFFFFu);
    FIELD(TileLoadStoreDesc, d.seq = 0xFFFFFu, 28u, 28u, 20u, 0xFFFFFu);
    FIELD(TileLoadStoreDesc, d.address = 0x3FFFFu, 49u, 49u, 18u, 0x3FFFFu);
    FIELD(TileLoadStoreDesc, d.register_index = 0x3Fu, 73u, 73u, 6u, 0x3Fu);
    FIELD(TileLoadStoreDesc, d.register_write = false, 79u, 79u, 1u, 0u);
    FIELD(TileLoadStoreDesc, d.data = 0xFFFFFFFFu, 80u, 80u, 32u, 0xFFFFFFFFu);
    FIELD(TileLoadStoreDesc, d.core_mask = 0xFu, 120u, 120u, 4u, 0xFu);
#undef FIELD

    // Target masks are in ring order on the wire.
    constexpr uint32_t kSnake[16] = {0, 1, 2, 3, 7, 6, 5, 4, 8, 9, 10, 11, 15, 14, 13, 12};
    for (uint32_t t = 0u; t < 16u; ++t) {
        RingInfeedDesc in;
        in.target_mask = 1u << t;
        RingTransmitDesc tx;
        tx.target_mask = 1u << t;
        Bytes out;
        CHECK_TRUE(ring_position(t) == kSnake[t], "ring position");
        CHECK_TRUE(encode_gemm_packet(g6(), in, &out) && field(out, 469u, 17u) == 1u << kSnake[t],
                   "G6 0x980 target in ring order");
        CHECK_TRUE(encode_gemm_packet(g5(), in, &out) && field(out, 504u, 17u) == 1u << kSnake[t],
                   "G5 0x980 target in ring order");
        CHECK_TRUE(encode_gemm_packet(g6(), tx, &out) && field(out, 996u, 17u) == 1u << kSnake[t],
                   "G6 0x400 target in ring order");
    }

    // Strides are residual on the wire, including on unused loops.
    TensorOpDesc d = minimal<TensorOpDesc>();
    d.activation.loops[0] = {4, 11u, true};
    d.activation.loops[1] = {512, 0u, true};
    d.activation.loops[2] = {48, 10u, true};
    Bytes out;
    CHECK_TRUE(encode_gemm_packet(g6(), d, &out), "residual strides");
    const int64_t want[5] = {4, 468, 4, -524, -524};
    for (uint32_t i = 0u; i < 5u; ++i) {
        CHECK_TRUE(field(out, 226u + 41u * i, 21u) == (static_cast<uint64_t>(want[i]) & 0x1FFFFFu),
                   "residual stride value");
    }
    return true;
}

// Flips every bit of a packet. Each result must decode and re-encode to itself, or be rejected; and
// a rejected flip must be one the caller lists.
template <typename D, typename Rejected>
bool flip_every_bit(const EdgeTpuPacketProfile& p, const Bytes& base, Rejected may_reject) {
    CHECK_TRUE(reencodes<D>(p, base), "base packet round trip");
    for (uint32_t i = 0u; i < base.size() * 8u; ++i) {
        Bytes b = base;
        b[i / 8u] = static_cast<uint8_t>(b[i / 8u] ^ (1u << (i % 8u)));
        D d;
        std::string err;
        if (!decode_gemm_packet(p, b.data(), b.size(), &d, &err)) {
            const std::string label = "unexpected rejection of bit " + std::to_string(i) + ": " + err;
            CHECK_TRUE(!err.empty() && may_reject(i), label.c_str());
            continue;
        }
        Bytes again;
        CHECK_TRUE(encode_gemm_packet(p, d, &again) && again == b, "one-bit change round trip");
    }
    return true;
}

// Random packets reached by a chain of accepted bit flips.
template <typename D>
bool random_packets(const EdgeTpuPacketProfile& p, Rng* rng) {
    Bytes b;
    CHECK_TRUE(encode_gemm_packet(p, minimal<D>(), &b), "minimal packet");
    for (uint32_t round = 0u; round < 8u; ++round) {
        for (uint32_t i = 0u; i < b.size() * 8u; ++i) {
            if ((rng->next() >> 7u) % 2u == 0u) {
                continue;
            }
            b[i / 8u] = static_cast<uint8_t>(b[i / 8u] ^ (1u << (i % 8u)));
            D d;
            if (!decode_gemm_packet(p, b.data(), b.size(), &d)) {
                b[i / 8u] = static_cast<uint8_t>(b[i / 8u] ^ (1u << (i % 8u)));
            }
        }
        CHECK_TRUE(reencodes<D>(p, b), "random packet round trip");
    }
    CHECK_TRUE(popcount(b) > 32u, "random packet is populated");
    return true;
}

template <typename D>
bool sweep_packet(size_t g6_core_lo, size_t g5_core_lo, Rng* rng) {
    for (const EdgeTpuPacketProfile* p : {&g6(), &g5()}) {
        Bytes b;
        size_t bits = 0u;
        CHECK_TRUE(encode_gemm_packet(*p, minimal<D>(), &b, &bits), "minimal packet");
        const bool scalar = field(b, 6u, 6u) == 0x980u >> 6u;
        const bool no_delta = scalar || field(b, 6u, 6u) == 0x6C0u >> 6u;
        const size_t core_lo = p == &g6() ? g6_core_lo : g5_core_lo;
        const auto may_reject = [&](uint32_t i) {
            return (i < 12u && (scalar || i >= 6u)) || i >= bits ||          // opcode, padding
                   (!no_delta && ((i >= 39u && i < 48u) || i == 76u)) ||     // reserved, delta form
                   (core_lo != 0u && i == core_lo);                          // the only enabled core
        };
        if (!flip_every_bit<D>(*p, b, may_reject) || !random_packets<D>(*p, rng)) {
            return false;
        }
    }
    return true;
}

bool test_round_trips() {
    Rng rng;
    if (!sweep_packet<RingInfeedDesc>(0u, 0u, &rng) || !sweep_packet<MeshTransferDesc>(0u, 0u, &rng) ||
        !sweep_packet<RingTransmitDesc>(0u, 0u, &rng) || !sweep_packet<NarrowToWideDesc>(0u, 0u, &rng) ||
        !sweep_packet<WideToNarrowDesc>(0u, 0u, &rng) || !sweep_packet<NarrowCopyDesc>(0u, 0u, &rng) ||
        !sweep_packet<LoadTtuDesc>(590u, 590u, &rng) ||
        !sweep_packet<TileLoadStoreDesc>(120u, 120u, &rng) ||
        !random_packets<RingReceiveDesc>(g6(), &rng) || !random_packets<RingReceiveDesc>(g5(), &rng) ||
        !random_packets<TensorOpDesc>(g6(), &rng) || !random_packets<TensorOpDesc>(g5(), &rng)) {
        return false;
    }
    for (const EdgeTpuPacketProfile* p : {&g6(), &g5()}) {
        Bytes b;
        size_t bits = 0u;
        CHECK_TRUE(encode_gemm_packet(*p, RingReceiveDesc{}, &b, &bits), "0x440");
        // 0x440 <-> 0x480 is the only pair of opcode bits, so single flips of the opcode reject.
        if (!flip_every_bit<RingReceiveDesc>(*p, b, [&](uint32_t i) {
                return (i >= 6u && i < 12u) || (i >= 39u && i < 48u) || i == 76u || i >= bits;
            })) {
            return false;
        }
        const uint32_t shift = p == &g6() ? 0u : 8u;
        const uint32_t core_lo = p == &g6() ? 2227u : 2221u;
        CHECK_TRUE(encode_gemm_packet(*p, minimal<TensorOpDesc>(), &b, &bits), "0x040");
        if (!flip_every_bit<TensorOpDesc>(*p, b, [&](uint32_t i) {
                const uint32_t s = i + shift;
                return (i >= 6u && i < 12u) || (i >= 39u && i < 48u) || i == 76u || i >= bits ||
                       i == core_lo || s == 2405u ||
                       (s >= 2438u && s < 2443u) || (s >= 2475u && s < 2480u);
            })) {
            return false;
        }
    }
    return true;
}

bool test_delta_form() {
    Rng rng;
    for (const EdgeTpuPacketProfile* p : {&g6(), &g5()}) {
        const uint32_t registers = p == &g6() ? 99u : 98u;
        TensorOpDesc a = minimal<TensorOpDesc>();
        Bytes b;
        size_t bits = 0u;
        CHECK_TRUE(encode_tensor_op_delta(*p, a, a, &b, &bits) && b.size() == 16u && bits == 96u &&
                       field(b, 76u, 1u) == 1u && field(b, 77u, 7u) == 0u,
                   "identical state is an empty delta");

        TensorOpDesc c = a;
        c.opcode = TensorOpcode::HIGH_BANDWIDTH_MAC;
        c.header.seq = 77u;
        c.header.tile_mask = 0xF0u;
        c.trips[0] = 11u;          // register 0
        c.core_mask = 0xFu;
        c.scale_bits = 0x3F800000u;
        c.has_bias = true;         // last register
        CHECK_TRUE(encode_tensor_op_delta(*p, a, c, &b), "delta");
        const uint32_t n = static_cast<uint32_t>(field(b, 77u, 7u));
        CHECK_TRUE(n >= 4u && field(b, 84u, 12u) == 0u, "delta header");
        CHECK_TRUE(field(b, 0u, 12u) == 0x200u && field(b, 48u, 20u) == 77u, "delta keeps the header");
        CHECK_TRUE(field(b, 96u, 7u) == 0u && field(b, 103u, 25u) == 11u, "register 0 is bits [101:77]");
        CHECK_TRUE(field(b, 96u + 32u * (n - 1u), 7u) == registers - 1u, "last register");
        for (uint32_t i = 1u; i < n; ++i) {
            CHECK_TRUE(field(b, 96u + 32u * i, 7u) > field(b, 64u + 32u * i, 7u), "ascending");
        }
        TensorOpDesc back;
        Bytes full_c;
        Bytes full_back;
        CHECK_TRUE(decode_tensor_op_delta(*p, a, b.data(), b.size(), &back) &&
                       encode_gemm_packet(*p, c, &full_c) && encode_gemm_packet(*p, back, &full_back) &&
                       full_c == full_back,
                   "delta restores the full state");
        CHECK_TRUE(!decode_gemm_packet(*p, b.data(), b.size(), &back), "full decoder rejects a delta");
        CHECK_TRUE(!decode_tensor_op_delta(*p, a, full_c.data(), full_c.size(), &back),
                   "delta decoder rejects the full form");

        const auto rejects = [&](Bytes bad) {
            TensorOpDesc keep;
            keep.header.seq = 1234u;
            return !decode_tensor_op_delta(*p, a, bad.data(), bad.size(), &keep) &&
                   keep.header.seq == 1234u;
        };
        Bytes bad = b;
        bad[12] = static_cast<uint8_t>((bad[12] & 0x80u) | 0x7Fu);
        CHECK_TRUE(rejects(bad), "register index outside the packet");
        bad = b;
        std::swap_ranges(bad.begin() + 12, bad.begin() + 16, bad.begin() + 16);
        CHECK_TRUE(rejects(bad), "descending registers");
        bad = b;
        bad[11] = 1u;
        CHECK_TRUE(rejects(bad), "reserved delta header bit");
        bad = b;
        bad.resize(bad.size() + 16u, 0u);
        CHECK_TRUE(rejects(bad), "delta with an extra flit");
        bad = b;
        bad.resize(bad.size() - 16u);
        CHECK_TRUE(rejects(bad), "truncated delta");

        // Random pairs of states.
        for (uint32_t round = 0u; round < 16u; ++round) {
            TensorOpDesc x = minimal<TensorOpDesc>();
            for (auto& l : x.activation.loops) {
                l = {static_cast<int64_t>(rng.next() % 64u), rng.next() % 16u, rng.next() % 2u == 0u};
            }
            x.watchers[rng.next() % 6u].target = -static_cast<int32_t>(rng.next() % 5000u);
            x.clamp_min_bits = rng.next();
            CHECK_TRUE(encode_tensor_op_delta(*p, c, x, &b) &&
                           decode_tensor_op_delta(*p, c, b.data(), b.size(), &back) &&
                           encode_gemm_packet(*p, x, &full_c) &&
                           encode_gemm_packet(*p, back, &full_back) && full_c == full_back,
                       "random delta round trip");
        }
    }
    return true;
}

template <typename D, typename Set>
bool rejected(const EdgeTpuPacketProfile& p, Set set) {
    D d = minimal<D>();
    set(d);
    Bytes out(3u, 0xA5u);
    size_t bits = 99u;
    std::string err;
    return !encode_gemm_packet(p, d, &out, &bits, &err) && !err.empty() && bits == 99u &&
           out == Bytes(3u, 0xA5u);
}

bool test_rejections() {
#define REJECT(p, Desc, stmt) \
    CHECK_TRUE(rejected<Desc>(p, [](Desc& d) { stmt; }), "must reject " #stmt)
    REJECT(g6(), TensorOpDesc, d.core_mask = 0u);
    REJECT(g6(), TensorOpDesc, d.core_mask = 0x40u);
    REJECT(g5(), TensorOpDesc, d.core_mask = 0x10u);
    REJECT(g6(), TensorOpDesc, d.header.tile_mask = 0x10000u);
    REJECT(g6(), TensorOpDesc, d.header.seq = 1u << 20u);
    REJECT(g6(), TensorOpDesc, d.header.base_register_enable = 0x100u);
    REJECT(g6(), TensorOpDesc, d.trips[3] = 1u << 14u);
    REJECT(g6(), TensorOpDesc, d.activation.base = 1u << 20u);
    REJECT(g6(), TensorOpDesc, d.accumulator.base = 1u << 12u);
    REJECT(g6(), TensorOpDesc, d.activation.loops[0].step = 1 << 20);
    REJECT(g6(), TensorOpDesc, (d.activation.loops[0] = {1 << 19, 7u, true}));
    REJECT(g6(), TensorOpDesc, d.weight.tail_mask = 1u);
    REJECT(g6(), TensorOpDesc, d.activation.prologue_enable = true);
    REJECT(g6(), TensorOpDesc, d.element_mode = 16u);
    REJECT(g6(), RingInfeedDesc, d.mode_509 = 4u);
    REJECT(g6(), TensorOpDesc, d.activation_type = static_cast<OperandType>(6u));
    REJECT(g6(), TensorOpDesc, d.output_type = static_cast<OutputType>(7u));
    REJECT(g6(), TensorOpDesc, d.opcode = static_cast<TensorOpcode>(0x1000u));
    REJECT(g6(), TensorOpDesc, d.watchers[0].destination = true);
    REJECT(g6(), TensorOpDesc, d.watchers[0].target = 1 << 24);
    REJECT(g6(), TensorOpDesc, d.watchers[0].target = -(1 << 24) - 1);
    REJECT(g6(), TensorOpDesc, d.watchers[0].sub_flag = 8u);
    REJECT(g5(), TensorOpDesc, d.watchers[0].sub_flag = 4u);
    REJECT(g6(), RingInfeedDesc, d.shared_memory.base = 1u << 13u);
    REJECT(g5(), RingInfeedDesc, d.shared_memory.base = 1u << 15u);
    REJECT(g6(), RingInfeedDesc, d.shared_memory.loops[5].trip = 1u);
    REJECT(g6(), RingInfeedDesc, d.shared_memory.beat_bytes_m1 = 64u);
    REJECT(g5(), RingInfeedDesc, d.shared_memory.beat_bytes_m1 = 32u);
    REJECT(g6(), RingInfeedDesc, d.channel_mask = 0x40u);
    REJECT(g6(), RingInfeedDesc, d.target_mask = 1u << 17u);
    REJECT(g6(), RingInfeedDesc, d.kind = static_cast<InfeedKind>(3u));
    REJECT(g6(), RingInfeedDesc, d.watchers[0].sub_flag = 1u);
    REJECT(g6(), RingInfeedDesc, d.unpack_zero_point = 256u);
    REJECT(g5(), MeshTransferDesc, d.watchers[12].enable = true);
    REJECT(g5(), RingReceiveDesc, d.watchers[6].enable = true);
    REJECT(g5(), NarrowCopyDesc, d.source_watchers[8].enable = true);
    REJECT(g6(), RingReceiveDesc, d.tag = 0x4C0u);
    REJECT(g6(), RingReceiveDesc, d.core_mask = 0x40u);
    REJECT(g6(), RingReceiveDesc, d.destination.loops[4].step = 1);
    REJECT(g6(), NarrowToWideDesc, d.destination.base = 1u << 12u);
    REJECT(g6(), NarrowToWideDesc, d.source_bits_log2 = 4u);
    REJECT(g6(), WideToNarrowDesc, d.destination.beat_bytes_m1 = 1u);
    REJECT(g6(), LoadTtuDesc, d.core_mask = 0u);
    REJECT(g6(), LoadTtuDesc, d.traversal.ring_size = 1u);
    REJECT(g6(), TileLoadStoreDesc, d.core_mask = 0u);
    REJECT(g6(), TileLoadStoreDesc, d.core_mask = 0x40u);
    REJECT(g6(), TileLoadStoreDesc, d.register_index = 64u);
    REJECT(g6(), TileLoadStoreDesc, d.address = 1u << 18u);
#undef REJECT

    // Decoders: wrong size, wrong opcode, other chip, null arguments.
    Bytes b;
    RingInfeedDesc d;
    d.seq = 42u;
    CHECK_TRUE(encode_gemm_packet(g6(), RingInfeedDesc{}, &b), "0x980");
    CHECK_TRUE(!decode_gemm_packet(g5(), b.data(), b.size(), &d), "G6 packet is not a G5 packet");
    CHECK_TRUE(!decode_gemm_packet(g6(), b.data(), b.size() - 16u, &d), "short packet");
    CHECK_TRUE(!decode_gemm_packet(g6(), b.data(), 0u, &d), "empty packet");
    CHECK_TRUE(!decode_gemm_packet(g6(), nullptr, b.size(), &d), "null data");
    CHECK_TRUE(!decode_gemm_packet(g6(), b.data(), b.size(), static_cast<RingInfeedDesc*>(nullptr)),
               "null output");
    b.resize(b.size() + 16u, 0u);
    CHECK_TRUE(!decode_gemm_packet(g6(), b.data(), b.size(), &d), "long packet");
    CHECK_TRUE(d.seq == 42u, "failed decodes leave the output alone");
    CHECK_TRUE(encode_gemm_packet(g6(), TileLoadStoreDesc{minimal<TileLoadStoreDesc>()}, &b), "0x6c0");
    CHECK_TRUE(!decode_gemm_packet(g6(), b.data(), b.size(), &d), "wrong opcode");
    CHECK_TRUE(!encode_gemm_packet(g6(), RingInfeedDesc{}, nullptr), "null encoder output");
    MeshTransferDesc m;
    CHECK_TRUE(encode_gemm_packet(g6(), MeshTransferDesc{}, &b), "0x5c0");
    CHECK_TRUE(!decode_gemm_packet(g6(), b.data(), 240u, &m), "0x5c0 needs all 17 flits");
    return true;
}

// ---------------------------------------------------------------------------------------------
// Weight packing
// ---------------------------------------------------------------------------------------------

std::vector<int8_t> random_i8(size_t count, uint32_t seed) {
    std::vector<int8_t> v(count);
    Rng rng;
    rng.x ^= seed * 2654435761u;
    for (int8_t& x : v) {
        x = static_cast<int8_t>(static_cast<int32_t>(rng.next() >> 9u) % 256 - 128);
    }
    return v;
}

bool test_weight_packing() {
    static_assert(santafe_weight_offset(0u, 0u, 64u, 4u, true) == 128u, "bias header");
    static_assert(santafe_weight_offset(33u, 5u, 64u, 4u, false) == 2048u + 128u + 4u + 1u, "offset");

    for (uint32_t g : {2u, 4u}) {
        for (bool bias : {false, true}) {
            const uint32_t n = 96u;
            const uint32_t k = 48u;
            const std::vector<int8_t> w = random_i8(size_t{n} * k, g);
            std::vector<int32_t> b(n);
            for (uint32_t i = 0u; i < n; ++i) {
                b[i] = static_cast<int32_t>(i * 7919u) - 300000;
            }
            // Independent form: reshape to [N/32, 32, K/g, g], permute (0, 2, 1, 3).
            Bytes want;
            for (uint32_t block = 0u; block < n / 32u; ++block) {
                for (uint32_t i = 0u; bias && i < 128u; ++i) {
                    want.push_back(static_cast<uint8_t>(
                        static_cast<uint32_t>(b[block * 32u + i / 4u]) >> (8u * (i % 4u))));
                }
                for (uint32_t step = 0u; step < k / g; ++step) {
                    for (uint32_t cell = 0u; cell < 32u; ++cell) {
                        for (uint32_t depth = 0u; depth < g; ++depth) {
                            const int8_t v = w[(size_t{block} * 32u + cell) * k + step * g + depth];
                            want.push_back(static_cast<uint8_t>(static_cast<uint8_t>(v) ^ 0x80u));
                        }
                    }
                }
            }
            Bytes got;
            CHECK_TRUE(santafe_pack_weights(w.data(), b.data(), n, k, g, bias, &got), "pack");
            CHECK_TRUE(got == want, "packing equals the reshape and permute");
        }
    }

    const std::vector<int8_t> w(40u * 16u, 1);
    Bytes got;
    CHECK_TRUE(santafe_pack_weights(w.data(), nullptr, 40u, 16u, 4u, false, &got), "padded pack");
    CHECK_TRUE(got.size() == 2u * 32u * 16u, "N rounds up to 32");
    CHECK_TRUE(got[santafe_weight_offset(39u, 15u, 16u, 4u, false)] == 0x81u, "last real channel");
    CHECK_TRUE(got[santafe_weight_offset(40u, 0u, 16u, 4u, false)] == 0x00u, "padding is raw 0x00");
    CHECK_TRUE(!santafe_pack_weights(nullptr, nullptr, 32u, 16u, 4u, false, &got) &&
                   !santafe_pack_weights(w.data(), nullptr, 32u, 18u, 4u, false, &got) &&
                   !santafe_pack_weights(w.data(), nullptr, 32u, 16u, 3u, false, &got) &&
                   !santafe_pack_weights(w.data(), nullptr, 0u, 16u, 4u, false, &got) &&
                   !santafe_pack_weights(w.data(), nullptr, 32u, 16u, 4u, false, nullptr),
               "invalid packing arguments");

    // block = (tile * C + core) * I + iter.
    for (uint32_t cores = 1u; cores <= 6u; ++cores) {
        for (uint32_t iters = 1u; iters <= 3u; ++iters) {
            uint32_t block = 0u;
            for (uint32_t tile = 0u; tile < 4u; ++tile) {
                for (uint32_t core = 0u; core < cores; ++core) {
                    for (uint32_t iter = 0u; iter < iters; ++iter, ++block) {
                        const GemmBlockPlacement at = gemm_block_placement(block, cores, iters);
                        CHECK_TRUE(at.tile == tile && at.core == core && at.iter == iter, "placement");
                    }
                }
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// Planner
// ---------------------------------------------------------------------------------------------

GemmStreamDesc shape(uint32_t m, uint32_t k, uint32_t n,
                     GemmPrecision precision = GemmPrecision::INT8) {
    GemmStreamDesc d;
    d.m = m;
    d.k = k;
    d.n = n;
    d.precision = precision;
    d.output_base = 384u * 1024u;
    return d;
}

GemmStreamOptions cores(uint32_t n) {
    GemmStreamOptions o;
    o.num_cores = n;
    o.allow_unverified = true;
    return o;
}

bool test_planner() {
    GemmStreamPlan plan;
    std::string err;
    const auto ok = [&](const GemmStreamDesc& d, const GemmStreamOptions& o,
                        const EdgeTpuPacketProfile& p) {
        err.clear();
        return plan_gemm_stream(p, d, o, &plan, &err);
    };
    const auto no = [&](const GemmStreamDesc& d, const GemmStreamOptions& o,
                        const EdgeTpuPacketProfile& p) {
        plan.tiles = 1234u;
        return !ok(d, o, p) && !err.empty() && plan.tiles == 1234u;
    };

    // Defaults: one core, hardware-verified shapes flagged, everything else not.
    CHECK_TRUE(ok(shape(1u, 512u, 512u), {}, g6()) && plan.hardware_verified && plan.core_mask == 1u &&
                   plan.split == GemmSplit::SINGLE_CORE && plan.tiles == 16u && plan.passes == 11u,
               "512x512 single core");
    CHECK_TRUE(ok(shape(1u, 1536u, 2048u, GemmPrecision::W8A16), {}, g6()) && plan.hardware_verified &&
                   plan.blocks_per_core == 4u,
               "W8A16 1536x2048 single core");
    CHECK_TRUE(ok(shape(1u, 512u, 1024u), {}, g6()) && !plan.hardware_verified, "unproven shape");
    CHECK_TRUE(ok(shape(1u, 512u, 512u), {}, g5()) && !plan.hardware_verified, "G5 is not claimed");
    CHECK_TRUE(ok(shape(1u, 512u, 512u), cores(1u), g6()) && plan.hardware_verified, "opt-in, 1 core");

    // Multi-core and M > 1 fail closed without the opt-in and are never marked verified.
    GemmStreamOptions no_opt_in;
    for (uint32_t c = 2u; c <= 6u; ++c) {
        no_opt_in.num_cores = c;
        CHECK_TRUE(no(shape(1u, 512u, 512u), no_opt_in, g6()), "multi-core needs the opt-in");
        CHECK_TRUE(no(shape(64u, 512u, 512u), no_opt_in, g6()), "multi-core prefill needs the opt-in");
    }
    CHECK_TRUE(no(shape(8u, 512u, 512u), {}, g6()), "M > 1 needs the opt-in");
    for (uint32_t bad : {0u, 7u, 32u, 0xFFFFFFFFu}) {
        CHECK_TRUE(no(shape(1u, 512u, 512u), cores(bad), g6()), "core count out of range");
    }
    CHECK_TRUE(no(shape(1u, 512u, 512u), cores(5u), g5()), "G5 has four cores");

    CHECK_TRUE(ok(shape(64u, 512u, 512u), cores(6u), g6()) && plan.split == GemmSplit::ROWS &&
                   plan.core_mask == 0x3Fu && plan.rows_per_core == 11u && plan.tiles == 16u &&
                   !plan.hardware_verified,
               "six-core prefill");
    CHECK_TRUE(ok(shape(1u, 512u, 3072u), cores(6u), g6()) && plan.split == GemmSplit::CHANNELS &&
                   plan.core_mask == 0x3Fu && plan.tiles == 16u && plan.blocks_per_core == 1u &&
                   plan.last_tile_cores == 6u && !plan.hardware_verified,
               "six-core decode, even split");
    CHECK_TRUE(ok(shape(1u, 512u, 2048u), cores(6u), g6()) && plan.tiles == 11u &&
                   plan.last_tile_cores == 4u && plan.blocks_per_core == 1u,
               "six-core decode, uneven last tile");
    CHECK_TRUE(ok(shape(1u, 512u, 64u), cores(6u), g6()) && plan.num_cores == 2u &&
                   plan.core_mask == 3u && plan.tiles == 1u,
               "fewer blocks than cores");

    // Shapes.
    CHECK_TRUE(no(shape(0u, 512u, 512u), {}, g6()) && no(shape(1u, 0u, 512u), {}, g6()) &&
                   no(shape(1u, 512u, 0u), {}, g6()) && no(shape(1u, 520u, 512u), {}, g6()) &&
                   no(shape(1u, 512u, 48u), {}, g6()) && no(shape(1u, 48u, 32u), {}, g6()),
               "invalid shapes");
    CHECK_TRUE(no(shape(0xFFFFFFFFu, 512u, 512u), cores(6u), g6()) &&
                   no(shape(1u, 0xFFFFFFF0u, 512u), {}, g6()) &&
                   no(shape(1u, 512u, 0xFFFFFFE0u), {}, g6()),
               "huge shapes");
    CHECK_TRUE(no(shape(4u, 512u, 512u), cores(6u), g6()), "fewer rows than cores");
    CHECK_TRUE(no(shape(8u, 512u, 512u), cores(5u), g6()), "a core would get no rows");
    CHECK_TRUE(no(shape(64u, 512u, 512u), cores(1u), g6()), "64 accumulator rows on one core");
    CHECK_TRUE(no(shape(1u, 512u, 32u), cores(6u), g6()), "one block cannot be split");

    // Memory, scale, bias, alignment.
    GemmStreamDesc d = shape(1u, 512u, 512u);
    d.output_base = 256u;
    CHECK_TRUE(no(d, {}, g6()), "overlapping regions");
    d.output_base = 512u;
    CHECK_TRUE(ok(d, {}, g6()), "adjacent regions");
    d.output_base = 640u * 1024u - 32u;
    CHECK_TRUE(ok(d, {}, g6()), "end of G6 narrow memory");
    d.output_base = 640u * 1024u;
    CHECK_TRUE(no(d, {}, g6()) && ok(d, {}, g5()), "G5 has more narrow memory");
    d.output_base = 0xFFFFFFE0u;
    CHECK_TRUE(no(d, {}, g6()), "narrow address wrap");
    d = shape(1u, 512u, 512u);
    d.activation_base = 4u;
    CHECK_TRUE(no(d, {}, g6()), "activation alignment");
    d = shape(1u, 512u, 512u);
    d.weight_offset = 32u;
    CHECK_TRUE(no(d, {}, g6()) && ok(d, {}, g5()), "weight row alignment");
    d.weight_offset = 1ULL << 40u;
    CHECK_TRUE(no(d, {}, g6()), "weight stream too long");
    d = shape(1u, 512u, 512u);
    d.has_bias = true;
    CHECK_TRUE(ok(d, {}, g6()) && plan.block_bytes == 128u + 32u * 512u, "bias, one core");
    CHECK_TRUE(no(d, cores(6u), g6()), "bias, six cores");
    d.precision = GemmPrecision::W8A16;
    CHECK_TRUE(no(d, {}, g6()), "bias, W8A16");
    d = shape(1u, 512u, 512u);
    d.weight_channel_mask = 0u;
    CHECK_TRUE(no(d, {}, g6()), "no ring channel");
    d.weight_channel_mask = 0x40u;
    GemmStream s;
    CHECK_TRUE(ok(d, {}, g6()) && !build_gemm_stream(g6(), d, {}, &s, &err) && s.compute.empty(),
               "ring channel out of range fails in the encoder");
    for (uint32_t bits : {0x00000000u, 0xBF800000u, 0x7F800000u, 0x7FC00000u}) {
        d = shape(1u, 512u, 512u);
        std::memcpy(&d.scale, &bits, sizeof(bits));
        CHECK_TRUE(no(d, {}, g6()), "scale must be finite and positive");
    }
    CHECK_TRUE(!plan_gemm_stream(g6(), shape(1u, 512u, 512u), {}, nullptr, &err) &&
                   !build_gemm_stream(g6(), shape(1u, 512u, 512u), {}, nullptr, &err),
               "null output");
    return true;
}

// ---------------------------------------------------------------------------------------------
// Stream model
// ---------------------------------------------------------------------------------------------

constexpr size_t kWideRowBytes = 128u;

// 128 B rows of wide memory: [tile][core][row]. They keep their contents between calls.
using WideMemory = std::array<std::array<std::array<Bytes, 64>, 6>, 16>;

// Every address a traversal visits, in order.
std::vector<int64_t> walk(const Traversal& t) {
    std::vector<int64_t> out;
    std::array<uint32_t, 8> i{};
    for (;;) {
        const bool last = t.last_loop != 0u && i[t.last_loop] == t.loops[t.last_loop].trip;
        const uint32_t limit = last ? t.last_trip : t.loops[0].trip;
        for (i[0] = 0u; i[0] <= limit; ++i[0]) {
            int64_t a = t.base;
            for (uint32_t l = 0u; l < 8u; ++l) {
                a += t.loops[l].affects_address ? t.loops[l].step * i[l] : 0;
            }
            out.push_back(a);
        }
        i[0] = 0u;
        uint32_t l = 1u;
        while (l < 8u && i[l] == t.loops[l].trip) {
            i[l++] = 0u;
        }
        if (l == 8u) {
            return out;
        }
        ++i[l];
    }
}

struct Receive {
    RingReceiveDesc desc;
    std::vector<int64_t> rows;       // wide rows inside one ring pass
    std::vector<uint32_t> pass_rows;  // rows in each loop-1 pass
};

struct ModelInput {
    const EdgeTpuPacketProfile* profile;
    GemmStreamDesc desc;
    GemmStream stream;
    Bytes weights;
    std::vector<int32_t> activations;  // [m][k]
};

// Runs a stream on a per-tile model: tile DMA packets execute in issue order, a pass waits for its
// sync targets, and wide memory holds two passes and the bias row. The bias move runs as soon as its
// wait allows. Returns the [m][n] sums, or false on a stall, unwritten memory, a doubly written
// output or inconsistent traversals.
bool run_model(const ModelInput& in, std::vector<int64_t>* sums, std::string* why,
               WideMemory* memory = nullptr) {
    std::vector<WideMemory> scratch(memory == nullptr ? 1u : 0u);
    WideMemory& wide_memory = memory == nullptr ? scratch[0] : *memory;
    const EdgeTpuPacketProfile& p = *in.profile;
    const GemmStreamDesc& d = in.desc;
    const GemmStreamPlan& plan = in.stream.plan;
    const uint32_t g = plan.depth_group;
    const uint32_t ab = 4u / g;
    const uint32_t ob = d.precision == GemmPrecision::INT8 ? 1u : 4u;
    const auto fail = [&](const char* msg) {
        *why = msg;
        return false;
    };

    std::vector<RingInfeedDesc> infeeds;
    std::vector<Receive> receives;
    std::vector<TensorOpDesc> macs;
    std::vector<WideToNarrowDesc> bias_moves;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> bases;  // (register, core)
    std::vector<GemmPacket> packets = in.stream.compute;
    packets.insert(packets.end(), in.stream.infeed.begin(), in.stream.infeed.end());
    for (const GemmPacket& pkt : packets) {
        const uint8_t* b = pkt.bytes.data();
        const size_t size = pkt.bytes.size();
        if (pkt.tag == 0x980u) {
            infeeds.emplace_back();
            if (!decode_gemm_packet(p, b, size, &infeeds.back(), why)) return false;
        } else if (pkt.tag == 0x440u) {
            Receive r;
            if (!decode_gemm_packet(p, b, size, &r.desc, why)) return false;
            r.rows = walk(r.desc.destination);
            const Traversal& t = r.desc.destination;
            for (uint32_t i2 = 0u; i2 <= t.loops[2].trip; ++i2) {
                for (uint32_t i1 = 0u; i1 <= t.loops[1].trip; ++i1) {
                    const bool last = t.last_loop == 1u && i1 == t.loops[1].trip;
                    r.pass_rows.push_back((last ? t.last_trip : t.loops[0].trip) + 1u);
                }
            }
            receives.push_back(std::move(r));
        } else if (pkt.tag == 0x040u) {
            macs.emplace_back();
            if (!decode_gemm_packet(p, b, size, &macs.back(), why)) return false;
        } else if (pkt.tag == 0x500u) {
            bias_moves.emplace_back();
            if (!decode_gemm_packet(p, b, size, &bias_moves.back(), why)) return false;
        } else if (pkt.tag == 0x6C0u) {
            TileLoadStoreDesc s;
            if (!decode_gemm_packet(p, b, size, &s, why)) return false;
            for (uint32_t c = 0u; c < p.cores_per_tile; ++c) {
                if ((s.core_mask >> c) & 1u) bases[{s.register_index, c}] = s.data;
            }
        }
    }

    sums->assign(size_t{d.m} * d.n, 0);
    std::vector<uint8_t> written(sums->size(), 0u);
    uint32_t mac_tiles = 0u;
    for (uint32_t tile = 0u; tile < plan.tiles; ++tile) {
        // Ring stream addressed to this tile.
        Bytes ring;
        for (const RingInfeedDesc& f : infeeds) {
            if (f.target_mask != 1u << tile) continue;
            const uint64_t first = static_cast<uint64_t>(f.watchers[0].target - 1) * p.row_bytes -
                                   d.weight_offset;
            const uint64_t rows = walk(f.shared_memory).size();
            if (first + rows * p.row_bytes > in.weights.size()) return fail("infeed past the weights");
            ring.insert(ring.end(), in.weights.begin() + static_cast<std::ptrdiff_t>(first),
                        in.weights.begin() + static_cast<std::ptrdiff_t>(first + rows * p.row_bytes));
        }
        const TensorOpDesc* mac = nullptr;
        for (const TensorOpDesc& op : macs) {
            if ((op.header.tile_mask >> tile) & 1u) {
                if (mac != nullptr) return fail("tile has two MACs");
                mac = &op;
            }
        }
        if (mac == nullptr) return fail("tile has no MAC");
        mac_tiles |= 1u << tile;

        const std::vector<int64_t> act = walk(mac->activation);
        const std::vector<int64_t> wgt = walk(mac->weight);
        const std::vector<int64_t> acc = walk(mac->accumulator);
        const std::vector<int64_t> res = walk(mac->output);
        const uint32_t pass_loop = mac->watchers[0].loop;
        const uint32_t row_count = pass_loop == 2u ? mac->trips[1] + 1u : 1u;
        const uint32_t pass_count = mac->trips[pass_loop] + 1u;
        const uint32_t iter_count = mac->trips[pass_loop + 1u] + 1u;
        if (act.size() != wgt.size() || act.size() != acc.size() ||
            act.size() != size_t{plan.steps} * row_count * iter_count ||
            res.size() != size_t{row_count} * iter_count) {
            return fail("MAC traversals disagree on the beat count");
        }

        if (bias_moves.size() != (mac->has_bias ? 1u : 0u) ||
            mac->watchers[1].enable != mac->has_bias) {
            return fail("bias move and MAC disagree");
        }

        // Per core, 24 weight rows and the bias row, each with the bytes last written.
        std::array<std::array<Bytes, 64>, 6>& wide = wide_memory[tile];
        std::vector<std::vector<int32_t>> bias(p.cores_per_tile);  // moved so far, 32 per block
        uint32_t bias_moved = 0u;
        std::vector<uint32_t> released(p.cores_per_tile, 0u);
        std::vector<std::map<int64_t, std::vector<int64_t>>> accumulators(p.cores_per_tile);
        uint32_t received = d.activation_receives;
        size_t ring_pos = 0u;
        size_t packet = 0u;
        size_t packet_pass = 0u;
        size_t packet_row = 0u;
        uint32_t mac_pass = 0u;
        size_t beat = 0u;
        const uint32_t expand = 4u / g;  // UINT8 -> BF16 doubles the bytes on the ring
        while (mac_pass < pass_count * iter_count) {
            bool progress = false;
            if (mac->has_bias && bias_moved < iter_count) {
                const WideToNarrowDesc& b = bias_moves[0];
                const int64_t block = bias_moved;
                if (static_cast<int64_t>(received) >=
                        b.watchers[0].target + int64_t{b.watchers[0].increment} * block &&
                    static_cast<int64_t>(mac_pass / pass_count) >=
                        b.watchers[1].target + int64_t{b.watchers[1].increment} * block) {
                    for (uint32_t c = 0u; c < p.cores_per_tile; ++c) {
                        if (((mac->core_mask >> c) & 1u) == 0u) continue;
                        const Bytes& row = wide[c][b.source.base];
                        if (row.size() != kWideRowBytes) return fail("bias move read an unwritten row");
                        for (uint32_t cell = 0u; cell < 32u; ++cell) {
                            bias[c].push_back(static_cast<int32_t>(field(row, cell * 32u, 32u)));
                        }
                    }
                    ++bias_moved;
                    progress = true;
                }
            }
            while (packet < receives.size() &&
                   receives[packet].desc.header.tile_mask != 1u << tile) {
                ++packet;
            }
            if (packet < receives.size()) {
                const Receive& r = receives[packet];
                bool ready = r.desc.to_wide_memory && r.desc.produce.enable;
                for (const SyncWatcher& w : r.desc.watchers) {
                    ready = ready && (!w.enable ||
                                      static_cast<int64_t>(released[w.sub_flag]) >=
                                          w.target + static_cast<int64_t>(w.increment) *
                                                         static_cast<int64_t>(packet_pass));
                }
                if (ready) {
                    const uint32_t passes = r.desc.destination.loops[1].trip + 1u;
                    if (r.desc.destination.prologue_enable && packet_pass % passes == 0u) {
                        if (ring_pos + kWideRowBytes > ring.size()) return fail("no bias row");
                        for (uint32_t c = 0u; c < p.cores_per_tile; ++c) {
                            if ((r.desc.core_mask >> c) & 1u) {
                                wide[c][r.desc.destination.prologue_address[0]].assign(
                                    ring.begin() + static_cast<std::ptrdiff_t>(ring_pos),
                                    ring.begin() + static_cast<std::ptrdiff_t>(ring_pos + kWideRowBytes));
                            }
                        }
                        ring_pos += kWideRowBytes;
                    }
                    const uint32_t bank = static_cast<uint32_t>(packet_pass % 2u) * 12u;
                    for (uint32_t i = 0u; i < r.pass_rows[packet_pass]; ++i) {
                        const size_t bytes = kWideRowBytes / expand;
                        const size_t row = (static_cast<size_t>(r.rows[packet_row++]) + bank) % 24u;
                        if (ring_pos + bytes > ring.size()) return fail("ring stream is too short");
                        for (uint32_t c = 0u; c < p.cores_per_tile; ++c) {
                            if ((r.desc.core_mask >> c) & 1u) {
                                wide[c][row].assign(
                                    ring.begin() + static_cast<std::ptrdiff_t>(ring_pos),
                                    ring.begin() + static_cast<std::ptrdiff_t>(ring_pos + bytes));
                            }
                        }
                        ring_pos += bytes;
                    }
                    ++received;
                    if (++packet_pass == r.pass_rows.size()) {
                        ++packet;
                        packet_pass = 0u;
                        packet_row = 0u;
                    }
                    progress = true;
                }
            }
            const SyncWatcher& w = mac->watchers[0];
            const SyncWatcher& bias_ready = mac->watchers[1];
            if (static_cast<int64_t>(received) >=
                    w.target + static_cast<int64_t>(w.increment) * mac_pass &&
                (!mac->has_bias ||
                 static_cast<int64_t>(bias_moved) >=
                     bias_ready.target + int64_t{bias_ready.increment} * (mac_pass / pass_count))) {
                const uint32_t pass = mac_pass % pass_count;
                const uint32_t steps = pass + 1u == pass_count && mac->last_loop != 0u
                                           ? mac->last_trip + 1u
                                           : mac->trips[0] + 1u;
                for (uint32_t row = 0u; row < row_count; ++row) {
                    for (uint32_t s = 0u; s < steps; ++s, ++beat) {
                        for (uint32_t c = 0u; c < p.cores_per_tile; ++c) {
                            if (((mac->core_mask >> c) & 1u) == 0u) continue;
                            const size_t wide_row =
                                static_cast<size_t>(wgt[beat]) / 4u + (mac_pass % 2u) * 12u;
                            const Bytes& cells = wide[c][wide_row % 24u];
                            if (cells.empty()) return fail("MAC read an unwritten wide row");
                            const bool reg = (mac->header.base_register_enable & 1u) != 0u;
                            const int64_t addr = act[beat] + (reg ? bases[{0u, c}] : 0u) -
                                                 static_cast<int64_t>(d.activation_base);
                            const uint64_t element = static_cast<uint64_t>(addr) / ab;
                            if (addr < 0 || element >= uint64_t{plan.num_cores} *
                                                           plan.rows_per_core * d.k) {
                                return fail("activation address out of range");
                            }
                            auto& sum = accumulators[c][acc[beat]];
                            if (sum.empty() && mac->has_bias) {
                                const auto first = bias[c].begin() + 32 * (mac_pass / pass_count);
                                sum.assign(first, first + 32);
                            }
                            sum.resize(32u, 0);
                            for (uint32_t cell = 0u; cell < 32u; ++cell) {
                                for (uint32_t e = 0u; e < g; ++e) {
                                    // Rows past M are padding.
                                    const int64_t a = element + e < in.activations.size()
                                                          ? in.activations[element + e]
                                                          : 0;
                                    sum[cell] += a * (static_cast<int64_t>(cells[cell * g + e]) - 128);
                                }
                            }
                        }
                    }
                }
                for (uint32_t c = 0u; c < p.cores_per_tile; ++c) {
                    released[c] += (mac->core_mask >> c) & 1u;
                }
                ++mac_pass;
                if (pass + 1u == pass_count) {
                    const uint32_t iter = mac_pass / pass_count - 1u;
                    for (uint32_t c = 0u; c < p.cores_per_tile; ++c) {
                        if (((mac->core_mask >> c) & 1u) == 0u) continue;
                        const bool reg = (mac->header.base_register_enable & 4u) != 0u;
                        if (accumulators[c].size() != row_count) return fail("accumulator count");
                        uint32_t row = 0u;
                        for (const auto& kv : accumulators[c]) {
                            const int64_t addr = res[size_t{iter} * row_count + row++] +
                                                 (reg ? bases[{2u, c}] : 0u) -
                                                 static_cast<int64_t>(d.output_base);
                            // Narrow output rows hold every channel this tile computes.
                            const uint32_t split = plan.split == GemmSplit::CHANNELS ? c : 0u;
                            const uint64_t row_channels = uint64_t{plan.blocks_per_core} * 32u;
                            const uint64_t at = static_cast<uint64_t>(addr) / ob;
                            const uint64_t out_row = at / row_channels - split;
                            const uint64_t tile_blocks =
                                uint64_t{plan.blocks_per_core} *
                                (plan.split == GemmSplit::CHANNELS ? plan.num_cores : 1u);
                            const uint64_t oc =
                                (tile * tile_blocks + split * plan.blocks_per_core) * 32u +
                                at % row_channels;
                            if (out_row >= d.m) continue;  // padding row
                            for (uint32_t cell = 0u; cell < 32u; ++cell) {
                                const size_t i = static_cast<size_t>(out_row * d.n + oc + cell);
                                if (i >= sums->size() || written[i] != 0u) {
                                    return fail("output written twice or out of range");
                                }
                                written[i] = 1u;
                                (*sums)[i] = kv.second[cell];
                            }
                        }
                        accumulators[c].clear();
                    }
                }
                progress = true;
            }
            if (!progress) return fail("stream stalls");
        }
        if (ring_pos != ring.size()) return fail("ring bytes left over");
    }
    if (mac_tiles != plan.tile_mask) return fail("MAC tile mask");
    return std::find(written.begin(), written.end(), uint8_t{0}) == written.end()
               ? true
               : fail("output not written");
}

int32_t test_bias(uint32_t channel, uint32_t call) {
    return static_cast<int32_t>((channel * 7919u + call * 104729u) % 200001u) * 2 - 200001;  // odd
}

// `call` changes the bias only.
bool prepare(const EdgeTpuPacketProfile& p, const GemmStreamDesc& d, const GemmStreamOptions& o,
             ModelInput* in, std::vector<int64_t>* want, std::string* err, uint32_t call = 0u) {
    in->profile = &p;
    in->desc = d;
    if (!build_gemm_stream(p, d, o, &in->stream, err)) {
        return false;
    }
    const std::vector<int8_t> w = random_i8(size_t{d.n} * d.k, d.n + d.k);
    const std::vector<int8_t> a = random_i8(size_t{d.m} * d.k, d.m + 99u);
    std::vector<int32_t> bias(d.n);
    for (uint32_t n = 0u; n < d.n; ++n) {
        bias[n] = d.has_bias ? test_bias(n, call) : 0;
    }
    in->activations.assign(a.begin(), a.end());
    if (!pack_gemm_stream_weights(in->stream.plan, w.data(), d.has_bias ? bias.data() : nullptr,
                                  &in->weights, err)) {
        return false;
    }
    want->assign(size_t{d.m} * d.n, 0);
    for (uint32_t m = 0u; m < d.m; ++m) {
        for (uint32_t n = 0u; n < d.n; ++n) {
            int64_t sum = bias[n];
            for (uint32_t k = 0u; k < d.k; ++k) {
                sum += static_cast<int64_t>(a[size_t{m} * d.k + k]) * w[size_t{n} * d.k + k];
            }
            (*want)[size_t{m} * d.n + n] = sum;
        }
    }
    return true;
}

bool check_stream(const EdgeTpuPacketProfile& p, const GemmStreamDesc& d, uint32_t num_cores) {
    ModelInput in;
    std::vector<int64_t> want;
    std::vector<int64_t> got;
    std::string err;
    char label[96];
    std::snprintf(label, sizeof(label), "%s %ux%ux%u cores=%u: ", p.name, d.m, d.k, d.n, num_cores);
    GemmStreamOptions o = cores(num_cores);
    o.allow_unverified = num_cores > 1u || d.m > 1u;
    CHECK_TRUE(prepare(p, d, o, &in, &want, &err), (label + err).c_str());
    CHECK_TRUE(run_model(in, &got, &err), (label + err).c_str());
    CHECK_TRUE(got == want, (std::string(label) + "wrong product").c_str());

    // Structure.
    const GemmStreamPlan& plan = in.stream.plan;
    std::array<uint32_t, 4> count{};  // 0x440, 0x6c0, 0x040, 0x980
    uint32_t seq = d.compute_seq;
    uint32_t queued = 0u;         // tiles with a receive before the first infeed
    uint32_t receive_masks = 0u;  // cores of the one-hot receives
    const auto check_one_hot = [&](const GemmPacket& pkt) {
        RingReceiveDesc r;
        CHECK_TRUE(decode_gemm_packet(p, pkt.bytes.data(), pkt.bytes.size(), &r), "0x440");
        CHECK_TRUE(r.core_mask != 0u && (r.core_mask & (r.core_mask - 1u)) == 0u, "one-hot core");
        CHECK_TRUE(r.watchers[0].sub_flag < 6u && r.core_mask == 1u << r.watchers[0].sub_flag,
                   "receive watches its own core");
        receive_masks |= r.core_mask;
        return true;
    };
    for (const GemmPacket& pkt : in.stream.compute) {
        const uint32_t lo = pkt.tag == 0x6C0u ? 28u : 48u;
        CHECK_TRUE(field(pkt.bytes, lo, 20u) == seq++, "compute sequence IDs are consecutive");
        count[0] += pkt.tag == 0x440u ? 1u : 0u;
        count[1] += pkt.tag == 0x6C0u ? 1u : 0u;
        count[2] += pkt.tag == 0x040u ? 1u : 0u;
        if (pkt.tag == 0x440u) {
            queued |= static_cast<uint32_t>(field(pkt.bytes, 12u, 16u));
            if (plan.split == GemmSplit::CHANNELS && !check_one_hot(pkt)) return false;
        }
    }
    seq = d.infeed_seq;
    for (const GemmPacket& pkt : in.stream.infeed) {
        const uint32_t lo = pkt.tag == 0x440u ? 48u : 12u;
        CHECK_TRUE(field(pkt.bytes, lo, 20u) == seq++, "infeed sequence IDs are consecutive");
        count[3] += pkt.tag == 0x980u ? 1u : 0u;
        if (pkt.tag == 0x440u && !check_one_hot(pkt)) return false;
    }
    CHECK_TRUE(count[3] == plan.tiles, "one infeed per tile");
    CHECK_TRUE(count[0] == plan.tiles && queued == plan.tile_mask,
               "every infeed finds a queued receive");
    const uint32_t enables = in.stream.mac.header.base_register_enable;
    if (plan.split == GemmSplit::CHANNELS) {
        CHECK_TRUE(receive_masks == plan.core_mask, "one-hot receives cover the cores");
        CHECK_TRUE(count[1] == 2u * plan.num_cores && enables == 5u, "per-core bases");
        CHECK_TRUE(count[2] == (plan.last_tile_cores == plan.num_cores || plan.tiles == 1u ? 1u : 2u),
                   "one MAC per distinct core count");
    } else {
        CHECK_TRUE(receive_masks == 0u, "weights are broadcast");
        CHECK_TRUE(count[1] == (plan.split == GemmSplit::ROWS ? 2u * plan.num_cores : 0u), "0x6c0 count");
        CHECK_TRUE(enables == (plan.split == GemmSplit::ROWS ? 5u : 0u), "header bits 68 and 70");
        CHECK_TRUE(count[2] == 1u && in.stream.mac.core_mask == plan.core_mask, "MAC core mask");
        for (const GemmPacket& pkt : in.stream.compute) {
            if (pkt.tag == 0x440u) {
                CHECK_TRUE(field(pkt.bytes, p.cores_per_tile == 6u ? 1073u : 943u, p.cores_per_tile) ==
                               (1u << p.cores_per_tile) - 1u,
                           "weights are broadcast to every core");
            }
        }
    }
    return true;
}

bool test_streams() {
    using P = GemmPrecision;
    // Single core.
    for (uint32_t kn : {64u, 128u, 512u}) {
        if (!check_stream(g6(), shape(1u, kn, kn), 1u)) return false;
    }
    if (!check_stream(g6(), int8_64x64_bias(), 1u) || !check_stream(g6(), shape(1u, 96u, 1024u), 1u) ||
        !check_stream(g6(), shape(1u, 512u, 1536u, P::W8A16), 1u) ||
        !check_stream(g6(), shape(1u, 1536u, 512u, P::W8A16), 1u) ||
        !check_stream(g5(), shape(1u, 512u, 512u), 1u)) {
        return false;
    }
    for (uint32_t c = 1u; c <= 6u; ++c) {
        // Prefill: weights broadcast, rows split. K = 96 has a full last pass, the others a short
        // one. For most core counts the last core also has padding rows.
        for (uint32_t k : {64u, 96u, 512u}) {
            if (!check_stream(g6(), shape(c < 6u ? 13u : 16u, k, 64u), c)) return false;
        }
        if (!check_stream(g6(), shape(c * 2u, 128u, 1024u), c) ||
            !check_stream(g6(), shape(c * 3u, 256u, 64u, P::W8A16), c)) {
            return false;
        }
        // Decode: channels split.
        if (c > 1u && (!check_stream(g6(), shape(1u, 96u, 192u), c) ||
                       !check_stream(g6(), shape(1u, 512u, 512u), c) ||
                       !check_stream(g6(), shape(1u, 128u, 4096u), c) ||
                       !check_stream(g6(), shape(1u, 512u, 1024u, P::W8A16), c))) {
            return false;
        }
    }
    GemmStreamDesc offset = shape(1u, 128u, 384u);
    offset.weight_offset = 5u * 1024u * 1024u + 64u;
    offset.activation_receives = 7u;
    offset.compute_seq = 100u;
    offset.infeed_seq = 5000u;
    return check_stream(g6(), shape(6u, 64u, 64u), 6u) &&  // one row per core
           check_stream(g6(), shape(1u, 64u, 192u), 6u) &&  // one tile
           check_stream(g6(), shape(64u, 512u, 512u), 6u) &&
           check_stream(g6(), shape(1u, 512u, 3072u), 6u) &&
           check_stream(g6(), shape(1u, 512u, 2048u), 6u) && check_stream(g6(), offset, 6u) &&
           check_stream(g5(), shape(16u, 512u, 256u), 4u) &&
           check_stream(g5(), shape(1u, 512u, 2048u), 4u);
}

// An FP8 stream is the W8A16 stream with other unpack bits in 0x980, and codes go to the same offsets.
bool test_fp8_streams() {
    using P = GemmPrecision;
    std::string err;
    for (uint32_t c : {1u, 6u}) {
        GemmStreamDesc d = shape(1u, 512u, 1024u, P::W8A16);
        GemmStream base;
        CHECK_TRUE(build_gemm_stream(g6(), d, cores(c), &base, &err), err.c_str());
        for (P p : {P::FP8_E5M2_A16, P::FP8_E4M3FN_A16}) {
            d.precision = p;
            GemmStream s;
            CHECK_TRUE(build_gemm_stream(g6(), d, cores(c), &s, &err), err.c_str());
            CHECK_TRUE(s.compute.size() == base.compute.size() && s.infeed.size() == base.infeed.size(),
                       "same packet count");
            for (size_t i = 0u; i < s.compute.size(); ++i) {
                CHECK_TRUE(s.compute[i].bytes == base.compute[i].bytes, "same compute packets");
            }
            for (size_t i = 0u; i < s.infeed.size(); ++i) {
                Bytes want = base.infeed[i].bytes;
                if (s.infeed[i].tag == 0x980u) {
                    // [498] = 0, [506:499] = 0, [507] = 1, [508] = E4M3FN, [510:509] = 0.
                    CHECK_TRUE(field(want, 498u, 13u) == (1u | (128u << 1u)), "UINT8 unpack");
                    CHECK_TRUE(field(s.infeed[i].bytes, 498u, 13u) ==
                                   (p == P::FP8_E4M3FN_A16 ? 0x600u : 0x200u),
                               "FP8 unpack");
                    for (uint32_t bit = 498u; bit < 511u; ++bit) {
                        const uint32_t v = static_cast<uint32_t>(field(s.infeed[i].bytes, bit, 1u));
                        want[bit / 8u] = static_cast<uint8_t>(
                            (want[bit / 8u] & ~(1u << (bit % 8u))) | (v << (bit % 8u)));
                    }
                }
                CHECK_TRUE(s.infeed[i].bytes == want, "only the unpack bits differ");
            }

            Bytes codes(size_t{d.n} * d.k);
            for (size_t i = 0u; i < codes.size(); ++i) {
                codes[i] = static_cast<uint8_t>((i * 2654435761u) >> 13u);
            }
            Bytes packed;
            CHECK_TRUE(pack_gemm_stream_fp8_weights(s.plan, codes.data(), &packed, &err), err.c_str());
            CHECK_TRUE(packed.size() == s.plan.weight_bytes, "one byte per weight");
            for (uint32_t oc = 0u; oc < d.n; ++oc) {
                for (uint32_t ic = 0u; ic < d.k; ++ic) {
                    CHECK_TRUE(packed[gemm_stream_weight_offset(s.plan, oc, ic)] ==
                                   codes[size_t{oc} * d.k + ic],
                               "codes are stored unchanged");
                }
            }
            CHECK_TRUE(!pack_gemm_stream_fp8_weights(s.plan, nullptr, &packed) &&
                           !pack_gemm_stream_fp8_weights(s.plan, codes.data(), nullptr),
                       "null packing arguments");
        }
    }
    GemmStreamPlan plan;
    CHECK_TRUE(plan_gemm_stream(g6(), shape(1u, 512u, 512u, P::FP8_E5M2_A16), {}, &plan) &&
                   plan.hardware_verified,
               "FP8 512x512 ran on Tensor G6");
    CHECK_TRUE(plan_gemm_stream(g6(), shape(1u, 1536u, 512u, P::FP8_E4M3FN_A16), {}, &plan) &&
                   plan.hardware_verified,
               "FP8 1536x512 ran on Tensor G6");
    CHECK_TRUE(plan_gemm_stream(g6(), shape(1u, 1024u, 1024u, P::FP8_E5M2_A16), {}, &plan) &&
                   !plan.hardware_verified,
               "other FP8 shapes are not claimed");
    CHECK_TRUE(!plan_gemm_stream(g5(), shape(1u, 512u, 512u, P::FP8_E4M3FN_A16), {}, &plan, &err),
               "FP8 is not claimed for G5");
    Bytes packed;
    const Bytes codes(512u * 512u);
    CHECK_TRUE(plan_gemm_stream(g6(), shape(1u, 512u, 512u), {}, &plan) &&
                   !pack_gemm_stream_fp8_weights(plan, codes.data(), &packed, &err),
               "FP8 codes do not fit an INT8 plan");
    for (uint32_t bits : {4u, 2u}) {
        GemmStreamDesc sub = shape(1u, 512u, 512u, P::W8A16);
        sub.weight_bits = bits;
        sub.output_base = 0x1000u;
        sub.weight_staging_base = 0x4000u;
        sub.activation_receives = 16u;
        CHECK_TRUE(plan_gemm_stream(g6(), sub, {}, &plan, &err) &&
                       !pack_gemm_stream_fp8_weights(plan, codes.data(), &packed, &err),
                   "FP8 codes reject sub-byte weight plans");
    }
    return true;
}

// Weights below 8 bits: a narrow staging receive per tile, one 0x4c0 that widens them, and a MAC that
// waits for the 0x4c0.
bool test_sub_byte_streams() {
    using P = GemmPrecision;
    std::string err;
    for (P p : {P::W8A16, P::INT8}) {
        for (uint32_t bits : {4u, 2u}) {
            for (uint32_t k : {512u, 1536u}) {
                GemmStreamDesc d = shape(1u, k, 512u, p);
                d.weight_bits = bits;
                d.output_base = 0x1000u;
                d.weight_staging_base = 0x4000u;
                d.activation_receives = 16u;
                GemmStream s;
                CHECK_TRUE(build_gemm_stream(g6(), d, {}, &s, &err), err.c_str());
                const uint32_t group = p == P::INT8 ? 4u : 2u;
                const uint32_t beat = 4u * group * bits;  // bytes of 32 channels at one K step
                const uint32_t steps = k / group;
                const uint32_t passes = (steps + 11u) / 12u;
                const uint32_t short_steps = steps % 12u;
                CHECK_TRUE(s.plan.weight_bytes == size_t{k} * 512u * bits / 8u, "packed size");
                CHECK_TRUE(s.plan.hardware_verified == (p == P::W8A16 || k == 512u),
                           "only shapes that ran are claimed");

                uint32_t receives = 0u;
                uint32_t widens = 0u;
                for (const GemmPacket& packet : s.compute) {
                    if (packet.tag == 0x440u) {
                        RingReceiveDesc r;
                        CHECK_TRUE(decode_gemm_packet(g6(), packet.bytes.data(), packet.bytes.size(),
                                                      &r, &err), err.c_str());
                        CHECK_TRUE(widens == 0u && !r.to_wide_memory && r.core_mask == 1u &&
                                       r.destination.base == 0x4000u,
                                   "one core receives into narrow memory before the 0x4c0");
                        CHECK_TRUE(r.destination.loops[0].trip == 12u * beat / 64u - 1u &&
                                       r.destination.loops[1].step == 12 * int64_t{beat} &&
                                       r.destination.loops[1].trip == passes - 1u,
                                   "12 steps per pass");
                        CHECK_TRUE(short_steps == 0u ||
                                       r.destination.last_trip == short_steps * beat / 64u - 1u,
                                   "short last receive");
                        for (const SyncWatcher& w : r.watchers) {
                            CHECK_TRUE(!w.enable, "narrow memory holds the whole stream");
                        }
                        ++receives;
                    } else if (packet.tag == 0x4C0u) {
                        NarrowToWideDesc w;
                        CHECK_TRUE(decode_gemm_packet(g6(), packet.bytes.data(), packet.bytes.size(),
                                                      &w, &err), err.c_str());
                        CHECK_TRUE(w.header.tile_mask == 0xFFFFu && w.core_mask == 0x3Fu,
                                   "every tile, every core");
                        CHECK_TRUE(w.source.beat_bytes_m1 == beat - 1u &&
                                       w.destination.beat_bytes_m1 == 127u,
                                   "a source beat fills one wide row");
                        CHECK_TRUE(w.source_bits_log2 == (bits == 4u ? 2u : 1u) && !w.fp8_to_bf16,
                                   "source width");
                        CHECK_TRUE(p == P::INT8 ? w.conversion == 0u
                                                : w.conversion == 1u && w.zero_point == 1u << (bits - 1u),
                                   "bytes for INT8, BF16 minus the zero point otherwise");
                        CHECK_TRUE(w.destination.ring_loop == 1u && w.destination.ring_size == 12u,
                                   "12-row ring");
                        CHECK_TRUE(w.watchers[0].flag == 14u && w.watchers[0].target == 17 &&
                                       w.watchers[1].flag == 1u && !w.watchers[1].unknown_flag &&
                                       w.watchers[1].target == -1 && w.watchers[1].destination,
                                   "waits for a pass to arrive and for the MAC to free the ring");
                        ++widens;
                    } else if (packet.tag == 0x980u) {
                        CHECK_TRUE(false, "infeed in the compute section");
                    }
                }
                CHECK_TRUE(receives == 16u && widens == 1u, "one receive per tile, one 0x4c0");
                CHECK_TRUE(s.mac.watchers[0].flag == 13u && s.mac.watchers[0].target == 1,
                           "the MAC waits for the 0x4c0");
                CHECK_TRUE(p != P::INT8 || s.mac.weight_zero_point == 1u << (bits - 1u),
                           "INT8 zero point");
                for (const GemmPacket& packet : s.infeed) {
                    if (packet.tag == 0x980u) {
                        CHECK_TRUE(field(packet.bytes, 498u, 13u) == 0u, "the infeed does not unpack");
                    }
                }

                std::vector<int8_t> w(size_t{k} * 512u);
                const int32_t half = 1 << (bits - 1u);
                for (size_t i = 0u; i < w.size(); ++i) {
                    w[i] = static_cast<int8_t>(
                        static_cast<int32_t>(((i * 2654435761u) >> 13u) % (1u << bits)) - half);
                }
                Bytes packed;
                CHECK_TRUE(pack_gemm_stream_weights(s.plan, w.data(), nullptr, &packed, &err), err.c_str());
                CHECK_TRUE(packed.size() == s.plan.weight_bytes, "packed weights fill the stream");
                for (uint32_t n = 0u; n < 512u; ++n) {
                    for (uint32_t c = 0u; c < k; ++c) {
                        // The order that was read back from the device, with elements packed LSB first.
                        const size_t e = size_t{n / 32u} * 32u * k +
                                         size_t{c / group} * 32u * group + (n % 32u) * group + c % group;
                        const int32_t got = (packed[e * bits / 8u] >> (e * bits % 8u)) &
                                            ((1 << bits) - 1);
                        CHECK_TRUE(got - half == w[size_t{n} * k + c], "weight bit position");
                        CHECK_TRUE(gemm_stream_weight_offset(s.plan, n, c) == e * bits / 8u,
                                   "weight byte offset");
                    }
                }
                w[7] = static_cast<int8_t>(half);
                CHECK_TRUE(!pack_gemm_stream_weights(s.plan, w.data(), nullptr, &packed, &err),
                           "a weight that does not fit is rejected");
                CHECK_TRUE(!pack_gemm_stream_weights(s.plan, nullptr, nullptr, &packed, &err), "null weights");
            }
        }
    }

    GemmStreamDesc ok = shape(1u, 512u, 512u, P::W8A16);
    ok.weight_bits = 4u;
    ok.output_base = 0x1000u;
    ok.weight_staging_base = 0x4000u;
    GemmStreamPlan plan;
    CHECK_TRUE(plan_gemm_stream(g6(), ok, {}, &plan, &err), err.c_str());
    CHECK_TRUE(!plan_gemm_stream(g5(), ok, {}, &plan, &err), "not claimed for G5");
    CHECK_TRUE(!plan_gemm_stream(g6(), ok, cores(2u), &plan, &err), "one core only");
    const auto rejects = [&](GemmStreamDesc d) { return !plan_gemm_stream(g6(), d, {}, &plan, &err); };
    GemmStreamDesc bad = ok;
    bad.weight_bits = 3u;
    CHECK_TRUE(rejects(bad), "3-bit weights");
    bad = ok;
    bad.n = 1024u;
    CHECK_TRUE(rejects(bad), "one output block per tile");
    bad = ok;
    bad.precision = P::FP8_E5M2_A16;
    CHECK_TRUE(rejects(bad), "FP8 codes are 8 bits");
    bad = ok;
    bad.weight_staging_base = 0x4020u;
    CHECK_TRUE(rejects(bad), "staging alignment");
    bad = ok;
    bad.weight_staging_base = 0u;
    CHECK_TRUE(rejects(bad), "staging over the activations");
    return true;
}

// The bias changes on every call and wide memory keeps the previous one, so a bias move that does not
// wait for the first weight pass returns a stale bias.
bool test_changing_bias() {
    for (uint32_t k : {64u, 128u, 256u, 512u}) {
        for (uint32_t n : {k, 1024u}) {  // one block per core, then several
            GemmStreamDesc d = shape(1u, k, n);
            d.has_bias = true;
            d.activation_receives = k / 32u;  // one broadcast per K tile
            char label[64];
            std::snprintf(label, sizeof(label), "bias 1x%ux%u: ", k, n);
            const auto msg = [&label](const std::string& what) { return label + what; };

            std::vector<WideMemory> memory(2u);
            std::vector<int64_t> previous;
            for (uint32_t call = 0u; call < 4u; ++call) {
                ModelInput in;
                std::vector<int64_t> want;
                std::vector<int64_t> got;
                std::string err;
                CHECK_TRUE(prepare(g6(), d, {}, &in, &want, &err, call), msg(err).c_str());
                CHECK_TRUE(want != previous, msg("the bias must change").c_str());
                CHECK_TRUE(run_model(in, &got, &err, &memory[0]), msg(err).c_str());
                CHECK_TRUE(got == want, msg("wrong product or stale bias").c_str());
                CHECK_TRUE(!in.stream.plan.hardware_verified, msg("no bias stream has run").c_str());

                // The bias move waits for the same receive as the first MAC pass of each block.
                WideToNarrowDesc move;
                GemmPacket& pkt = in.stream.compute[in.stream.compute.size() - 2u];
                CHECK_TRUE(pkt.tag == 0x500u && decode_gemm_packet(g6(), pkt.bytes.data(),
                                                                   pkt.bytes.size(), &move, &err),
                           msg(err).c_str());
                const SyncWatcher& mac = in.stream.mac.watchers[0];
                CHECK_TRUE(move.watchers[0].flag == mac.flag &&
                               move.watchers[0].target == static_cast<int32_t>(k / 32u + 1u) &&
                               move.watchers[0].target == mac.target &&
                               move.watchers[0].increment == mac.increment * in.stream.plan.passes,
                           msg("bias wait").c_str());

                // Control: a wait of 3, right only for the two broadcasts of K = 64.
                move.watchers[0].target = 3;
                CHECK_TRUE(encode_gemm_packet(g6(), move, &pkt.bytes), msg("0x500").c_str());
                const bool ran = run_model(in, &got, &err, &memory[1]);
                if (k == 64u) {
                    CHECK_TRUE(ran && got == want, msg("3 is right for K = 64").c_str());
                } else if (call == 0u) {
                    CHECK_TRUE(!ran && err == "bias move read an unwritten row", msg(err).c_str());
                    // Give the broken stream valid contents to go stale.
                    memory[1] = memory[0];
                } else {
                    CHECK_TRUE(ran && got != want, msg("a wait of 3 must read a stale bias").c_str());
                    CHECK_TRUE(n != k || got == previous, msg("bias of the previous call").c_str());
                }
                previous = want;
            }
        }
    }
    return true;
}

// A delta changes the last TensorOp issued, not the last one on its tiles. Tensor G6 hangs if the MAC
// of a last tile with one core leaves out the registers in which it differs from the MAC before it.
bool test_uneven_split_deltas() {
    std::string err;
    for (uint32_t c = 2u; c <= 6u; ++c) {
        for (uint32_t blocks = c + 1u; blocks < 2u * c; ++blocks) {
            GemmStreamDesc d = shape(1u, 512u, 32u * blocks);
            GemmStream want;
            CHECK_TRUE(build_gemm_stream(g6(), d, cores(c), &want, &err), err.c_str());
            TensorOpDesc issued = minimal<TensorOpDesc>();
            issued.watchers[0].increment = 1u;
            d.previous_tensor_op = &issued;
            GemmStream got;
            CHECK_TRUE(build_gemm_stream(g6(), d, cores(c), &got, &err), err.c_str());
            CHECK_TRUE(got.compute.size() == want.compute.size(), "same packets");
            TensorOpDesc state = issued;
            uint32_t macs = 0u;
            for (size_t i = 0u; i < got.compute.size(); ++i) {
                const Bytes& b = got.compute[i].bytes;
                if (got.compute[i].tag != 0x040u) {
                    continue;
                }
                TensorOpDesc full;
                Bytes a;
                Bytes e;
                CHECK_TRUE(decode_gemm_packet(g6(), want.compute[i].bytes.data(),
                                              want.compute[i].bytes.size(), &full, &err) &&
                               decode_tensor_op_delta(g6(), state, b.data(), b.size(), &state, &err),
                           err.c_str());
                CHECK_TRUE(encode_gemm_packet(g6(), full, &e) && encode_gemm_packet(g6(), state, &a) &&
                               a == e,
                           "delta chain gives the full MAC");
                ++macs;
            }
            CHECK_TRUE(macs == 2u, "one MAC for full tiles, one for the last");
            CHECK_TRUE(state.core_mask == (1u << (blocks - c)) - 1u &&
                           state.watchers[0].increment == blocks - c,
                       "cores of the last tile");
        }
    }
    return true;
}

// The model must notice the mistakes it exists to catch.
bool test_model_controls() {
    std::vector<int64_t> want;
    std::vector<int64_t> got;
    std::string err;
    const auto edit_mac = [](ModelInput* in, uint32_t target, uint32_t increment, uint32_t mask) {
        for (GemmPacket& pkt : in->stream.compute) {
            TensorOpDesc op;
            if (pkt.tag == 0x040u && decode_gemm_packet(*in->profile, pkt.bytes.data(),
                                                        pkt.bytes.size(), &op)) {
                op.watchers[0].target = static_cast<int32_t>(target);
                op.watchers[0].increment = increment;
                op.core_mask = mask;
                encode_gemm_packet(*in->profile, op, &pkt.bytes);
            }
        }
    };
    ModelInput in;
    const GemmStreamDesc d = shape(1u, 512u, 3072u);
    CHECK_TRUE(prepare(g6(), d, cores(6u), &in, &want, &err), err.c_str());
    CHECK_TRUE(run_model(in, &got, &err) && got == want, "decode baseline");

    // Waiting for one receive instead of six reads weights that have not arrived.
    ModelInput bad = in;
    edit_mac(&bad, 1u, 1u, 0x3Fu);
    CHECK_TRUE(!run_model(bad, &got, &err) || got != want, "early MAC is detected");
    // Waiting for a whole core at a time never finishes.
    bad = in;
    edit_mac(&bad, 66u, 66u, 0x3Fu);
    CHECK_TRUE(!run_model(bad, &got, &err) && err == "stream stalls", "deadlock is detected");
    bad = in;
    edit_mac(&bad, 6u, 6u, 0x1Fu);
    CHECK_TRUE(!run_model(bad, &got, &err), "a missing core is detected");
    // The contiguous single-core layout is wrong for the channel split.
    bad = in;
    const std::vector<int8_t> w = random_i8(size_t{d.n} * d.k, d.n + d.k);
    CHECK_TRUE(santafe_pack_weights(w.data(), nullptr, d.n, d.k, 4u, false, &bad.weights), "pack");
    CHECK_TRUE(bad.weights.size() == in.weights.size() && run_model(bad, &got, &err) && got != want,
               "wrong packing order is detected");

    // Every core runs in lockstep in the model, so it cannot see a missing wide-memory watcher.
    // Check the list itself.
    CHECK_TRUE(prepare(g6(), shape(64u, 512u, 512u), cores(6u), &in, &want, &err), err.c_str());
    RingReceiveDesc r;
    CHECK_TRUE(decode_gemm_packet(g6(), in.stream.compute[0].bytes.data(),
                                  in.stream.compute[0].bytes.size(), &r, &err),
               err.c_str());
    for (uint32_t c = 0u; c < 8u; ++c) {
        CHECK_TRUE(r.watchers[c].enable == (c < 6u) && r.watchers[c].sub_flag == (c < 6u ? c : 0u),
                   "one wide-memory watcher per core");
    }
    bad = in;
    for (GemmPacket& pkt : bad.stream.compute) {
        TileLoadStoreDesc s;
        if (pkt.tag == 0x6C0u && decode_gemm_packet(g6(), pkt.bytes.data(), pkt.bytes.size(), &s)) {
            s.data = s.register_index == TileLoadStoreDesc::kActivationBase ? 0u : d.output_base;
            encode_gemm_packet(g6(), s, &pkt.bytes);
        }
    }
    CHECK_TRUE(!run_model(bad, &got, &err), "shared per-core bases are detected");
    return true;
}

}  // namespace

int main() {
    if (!test_packet_sizes() || !test_reference_packets() || !test_field_positions() ||
        !test_round_trips() || !test_delta_form() || !test_rejections() || !test_weight_packing() ||
        !test_planner() || !test_streams() || !test_fp8_streams() || !test_sub_byte_streams() || !test_changing_bias() || !test_uneven_split_deltas() ||
        !test_model_controls()) {
        return 1;
    }
    std::printf("PASS: EdgeTPU GEMM packets, weight packing and streams (%d checks)\n", g_checks);
    return 0;
}
