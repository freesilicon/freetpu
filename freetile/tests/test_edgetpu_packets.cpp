// SPDX-License-Identifier: Apache-2.0
// Bit-exact unit tests for the Tensor G5 / Tensor G6 EdgeTPU packet encoders.
//
// Expected G5 words come from the formulas in docs/isa-dma/dma_ttu_bitfields.md, written out
// here independently of the encoder. test_buenos_parity.cpp additionally compares both profiles
// with the packets libfreetpu emits.

#include "freetile/buenos_splines.hpp"
#include "freetile/edgetpu_packets.hpp"
#include "freetile/malibu_profile.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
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

using Words = std::vector<uint64_t>;

Words to_words(const std::vector<uint8_t>& bytes) {
    Words out(bytes.size() / 8u, 0u);
    for (size_t i = 0; i < bytes.size(); ++i) {
        out[i / 8u] |= static_cast<uint64_t>(bytes[i]) << (8u * (i % 8u));
    }
    return out;
}

uint64_t field(const Words& w, uint32_t lo, uint32_t width) {
    uint64_t v = 0u;
    for (uint32_t i = 0u; i < width; ++i) {
        v |= ((w[(lo + i) / 64u] >> ((lo + i) % 64u)) & 1u) << i;
    }
    return v;
}

bool same(const char* label, const Words& got, const Words& want) {
    if (got == want) {
        return true;
    }
    std::fprintf(stderr, "%s mismatch (%zu vs %zu words)\n", label, got.size(), want.size());
    for (size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
        std::fprintf(stderr, "  w%zu got=%016llx want=%016llx\n", i,
                     static_cast<unsigned long long>(got[i]),
                     static_cast<unsigned long long>(want[i]));
    }
    return false;
}

bool test_flexible_dma() {
    struct Case {
        uint32_t seq;
        FlexibleDmaKind kind;
        uint32_t slot;
        uint32_t bytes;
    };
    const Case cases[] = {
        {9u, FlexibleDmaKind::INPUT, 0u, 1u},        {9u, FlexibleDmaKind::INPUT, 1u, 5u},
        {9u, FlexibleDmaKind::INPUT, 0u, 16u},       {11u, FlexibleDmaKind::PARAMETER, 1u, 320u},
        {12u, FlexibleDmaKind::OUTPUT, 3u, 98304u},  {20u, FlexibleDmaKind::OUTPUT, 2u, 262144u},
        {7u, FlexibleDmaKind::PARAMETER, 1u, 16640u},
    };
    for (const Case& c : cases) {
        const uint64_t n = c.bytes - 1u;
        const uint64_t tag = (static_cast<uint64_t>(c.slot) << 5) | static_cast<uint64_t>(c.kind);
        const Words g5 = {0xA40u | (static_cast<uint64_t>(c.seq) << 12) | (tag << 32),
                          0x0000002000000000ULL, 0u, 0u, 0u, 0x0000020000000000ULL,
                          0x0000800000000000ULL | (n << 51), (n >> 13) | (n << 19)};
        FlexibleDmaDesc d;
        d.seq = c.seq;
        d.kind = c.kind;
        d.dram_base_or_slot = c.slot;
        d.bytes = c.bytes;
        std::vector<uint8_t> out;
        size_t bits = 0u;
        CHECK_TRUE(encode_flexible_dma(buenos_a0_packet_profile(), d, &out, &bits), "G5 0xa40");
        CHECK_TRUE(bits == 502u && same("G5 0xa40", to_words(out), g5), "G5 0xa40 words");

        Words g6 = g5;
        g6.resize(12u, 0u);
        CHECK_TRUE(encode_flexible_dma(santafe_a0_packet_profile(), d, &out, &bits), "G6 0xa40");
        CHECK_TRUE(bits == 696u && same("G6 0xa40", to_words(out), g6), "G6 0xa40 words");
    }

    // The 64-bit DRAM base is at bits [100:37]; [359:296] is a loop counter and stays zero.
    const EdgeTpuPacketProfile* profiles[] = {&buenos_a0_packet_profile(),
                                              &santafe_a0_packet_profile()};
    for (const EdgeTpuPacketProfile* p : profiles) {
        FlexibleDmaDesc d;
        d.bytes = 4096u;
        std::vector<uint8_t> zero;
        std::vector<uint8_t> based;
        CHECK_TRUE(encode_flexible_dma(*p, d, &zero), "0xa40 zero base");
        d.dram_base_or_slot = 0x123456789ABCDEF0ULL;
        CHECK_TRUE(encode_flexible_dma(*p, d, &based), "0xa40 patched base");
        const Words w = to_words(based);
        CHECK_TRUE(field(w, 37u, 64u) == 0x123456789ABCDEF0ULL, "DRAM base at [100:37]");
        CHECK_TRUE(field(w, 296u, 64u) == 0u, "[359:296] untouched by the DRAM base");
        Words cleared = w;
        cleared[0] &= (1ULL << 37) - 1u;
        cleared[1] &= ~((1ULL << 37) - 1u);
        CHECK_TRUE(cleared == to_words(zero), "DRAM base changes no other field");

        const uint32_t tail_bit = (p->flexible_dma_packet_bytes == 96u) ? 693u : 499u;
        d.tail_flags = 5u;
        CHECK_TRUE(encode_flexible_dma(*p, d, &based), "0xa40 tail flags");
        CHECK_TRUE(field(to_words(based), tail_bit, 3u) == 5u, "0xa40 tail flag position");
        d.tail_flags = 8u;
        CHECK_TRUE(!encode_flexible_dma(*p, d, &based), "0xa40 rejects a 4-bit tail");
    }

    FlexibleDmaDesc bad;
    std::vector<uint8_t> out = {42u};
    std::string err;
    CHECK_TRUE(!encode_flexible_dma(buenos_a0_packet_profile(), bad, &out, nullptr, &err) &&
                   !err.empty() && out.size() == 1u,
               "0xa40 rejects an empty transfer and leaves the output alone");
    bad.kind = FlexibleDmaKind::OUTPUT;
    bad.bytes = 5u;
    CHECK_TRUE(!encode_flexible_dma(buenos_a0_packet_profile(), bad, &out), "0xa40 output align");
    return true;
}

// Documented G5 0x940 activation-stream words.
Words g5_pop_input_words(uint32_t seq, uint32_t m, uint64_t bytes, uint64_t offset) {
    uint64_t dims_lo = 0u;
    uint64_t dims_hi = 0u;
    uint64_t w3 = 0x10010800u;
    const uint64_t rows = (bytes + 31u) / 32u;
    if (bytes > 32u) {
        const uint64_t d1 = (bytes + 16383u) / 16384u - 1u;
        dims_lo = 0x7F0081FFULL | ((0x7F008000ULL | d1) << 31) | (0x7F008000ULL << 62);
        dims_hi = (0x7F008000ULL >> 2) | (0x7F008000ULL << 29);
        if (bytes < 16384u) {
            w3 |= ((0x400u - 2u * rows) << 52) | (1ULL << 50) | ((rows - 1u) << 35);
        }
    }
    const int64_t target = 4 * static_cast<int64_t>(m) + static_cast<int64_t>(offset / 32u) - 1024;
    return {0x0001000100000940ULL | (static_cast<uint64_t>(seq) << 12) | (((offset % 32768u) / 32u) << 33),
            dims_lo, dims_hi, w3,
            0x0210ULL | ((static_cast<uint64_t>(target) & 0x1FFFFFFULL) << 16) | (1ULL << 41), 4u};
}

bool test_pop_input_g5() {
    for (uint32_t m = 1u; m <= 8u; ++m) {
        for (uint64_t bytes : {1ULL, 32ULL, 33ULL, 64ULL, 4128ULL, 16352ULL, 16384ULL, 32768ULL,
                               65536ULL, 98304ULL, 131072ULL, 262144ULL}) {
            for (uint64_t offset : {0ULL, 32ULL, 4096ULL, 32768ULL}) {
                PopInputDesc d;
                d.seq = 8u;
                d.batch_m = m;
                d.bytes = bytes;
                d.byte_offset = offset;
                std::vector<uint8_t> out;
                size_t bits = 0u;
                CHECK_TRUE(encode_pop_input(buenos_a0_packet_profile(), d, &out, &bits), "G5 0x940");
                CHECK_TRUE(bits == 323u, "G5 0x940 is 323 bits");
                CHECK_TRUE(same("G5 0x940", to_words(out), g5_pop_input_words(8u, m, bytes, offset)),
                           "G5 0x940 words");
            }
        }
    }

    // Published literals: FC M=1 default sync word, and the second operand at the 32 KiB wrap.
    PopInputDesc d;
    d.seq = 8u;
    d.bytes = 16384u;
    std::vector<uint8_t> out;
    CHECK_TRUE(encode_pop_input(buenos_a0_packet_profile(), d, &out), "G5 0x940 default");
    CHECK_TRUE(to_words(out)[4] == 0x000003FFFC040210ULL, "sign-extended 4*M - 1024");
    d.byte_offset = 32768u;
    CHECK_TRUE(encode_pop_input(buenos_a0_packet_profile(), d, &out), "G5 0x940 second bank");
    CHECK_TRUE(to_words(out)[4] == 0x0000020000040210ULL, "non-negative target at 32 KiB");

    // Parameter stream: 128 KiB ring, 16,640 B.
    PopInputDesc par;
    par.is_activation = false;
    par.bytes = 16640u;
    par.ring_bytes = kPopInputParameterRingBytes;
    par.sync_flag = kPopInputParameterSyncFlag;
    CHECK_TRUE(encode_pop_input(buenos_a0_packet_profile(), par, &out), "G5 0x940 parameter");
    CHECK_TRUE(same("G5 0x940 parameter", to_words(out),
                    {0x0001000000000940ULL, 0x3C00400078008FFFULL, 0x0F0010001E002000ULL,
                     0x0000000080010800ULL | ((0x1000ULL - 1040u) << 52) | (1ULL << 50) |
                         (519ULL << 35),
                     0x000003FFE0040311ULL, 4u}),
               "G5 0x940 parameter words");
    return true;
}

bool test_pop_input_g6() {
    const EdgeTpuPacketProfile& p = santafe_a0_packet_profile();
    PopInputDesc d;
    d.seq = 8u;
    d.bytes = 16384u;
    std::vector<uint8_t> out;
    size_t bits = 0u;
    CHECK_TRUE(encode_pop_input(p, d, &out, &bits), "G6 0x940");
    CHECK_TRUE(bits == 295u, "G6 0x940 is 295 bits");
    CHECK_TRUE(same("G6 0x940 M=1 16 KiB", to_words(out),
                    {0xF000400100008940ULL, 0x8003F010007E020FULL, 0x042000FC04001F80ULL,
                     0xE040210000000020ULL, 0x0000004000003FFFULL, 0u}),
               "G6 0x940 reference vector");

    d.bytes = 40960u;  // 2 full 16 KiB passes and one 8 KiB pass
    d.byte_offset = 32768u + 128u;
    d.batch_m = 3u;
    CHECK_TRUE(encode_pop_input(p, d, &out), "G6 0x940 partial pass");
    const Words w = to_words(out);
    CHECK_TRUE(field(w, 32u, 1u) == 1u && field(w, 33u, 13u) == 2u, "base row wraps at 32 KiB");
    CHECK_TRUE(field(w, 46u, 14u) == 1u && field(w, 60u, 13u) == 255u, "loop 0");
    CHECK_TRUE(field(w, 73u, 14u) == 0x3F01u && field(w, 87u, 13u) == 2u,
               "loop 1 residual stride is -255");
    for (uint32_t i = 2u; i < 5u; ++i) {
        CHECK_TRUE(field(w, 46u + 27u * i, 14u) == 0x3F01u && field(w, 60u + 27u * i, 13u) == 0u,
                   "unused loops carry the residual stride");
    }
    CHECK_TRUE(field(w, 181u, 5u) == 1u, "affects_address [185:181]");
    CHECK_TRUE(field(w, 189u, 13u) == 256u, "ring rows [201:189]");
    CHECK_TRUE(field(w, 203u, 13u) == 127u && field(w, 216u, 3u) == 1u && field(w, 219u, 13u) == 128u,
               "short final pass");
    CHECK_TRUE(field(w, 236u, 5u) == 2u, "sync flag [240:236]");
    CHECK_TRUE(field(w, 244u, 25u) == 12u + 514u - 512u, "sync target [268:244]");
    CHECK_TRUE(field(w, 294u, 1u) == 1u, "final flag [294]");

    d.byte_offset = 32u;
    CHECK_TRUE(!encode_pop_input(p, d, &out), "G6 0x940 needs 64 B row alignment");
    d.byte_offset = 0u;
    d.sync_flag = 32u;
    CHECK_TRUE(!encode_pop_input(p, d, &out), "5-bit sync flag range");
    d.sync_flag = 2u;
    d.ring_bytes = 512u * 1024u;
    CHECK_TRUE(!encode_pop_input(p, d, &out), "ring must fit the 13-bit row field");
    d.ring_bytes = 0u;
    CHECK_TRUE(!encode_pop_input(p, d, &out), "zero ring rejected");
    return true;
}

bool test_ring_outfeed() {
    for (uint32_t bytes : {4u, 20u, 32u, 52u, 64u, 68u, 4128u, 98304u, 262144u}) {
        RingOutfeedDesc d;
        d.seq = 10u;
        d.bytes = bytes;
        std::vector<uint8_t> out;
        size_t bits = 0u;

        const bool multi5 = bytes > 32u;
        CHECK_TRUE(encode_ring_outfeed(buenos_a0_packet_profile(), d, &out, &bits), "G5 0x9c0");
        CHECK_TRUE(bits == 423u, "G5 0x9c0 is 423 bits");
        CHECK_TRUE(same("G5 0x9c0", to_words(out),
                        {0xA9C0ULL | (multi5 ? 0u : (1ULL << 50)), ((bytes + 31u) / 32u - 1u) << 5,
                         0u, 0u,
                         (multi5 ? (1ULL << 45) : 0u) | (0xCULL << 48) |
                             (static_cast<uint64_t>((bytes - 1u) % 32u) << 50) |
                             (static_cast<uint64_t>(std::min(bytes, 32u) - 1u) << 55),
                         0u, (static_cast<uint64_t>(bytes) << 15) | 0x4040u, 0u}),
                   "G5 0x9c0 words");

        const bool multi6 = bytes > 64u;
        CHECK_TRUE(encode_ring_outfeed(santafe_a0_packet_profile(), d, &out, &bits), "G6 0x9c0");
        CHECK_TRUE(bits == 423u, "G6 0x9c0 is 423 bits");
        const Words w = to_words(out);
        CHECK_TRUE(field(w, 50u, 19u) == (multi6 ? 0u : 1u), "loop 0 stride");
        CHECK_TRUE(field(w, 69u, 18u) == (bytes + 63u) / 64u - 1u, "64 B beat count");
        CHECK_TRUE(field(w, 301u, 3u) == (multi6 ? 1u : 0u), "multi-beat loop");
        CHECK_TRUE(field(w, 306u, 6u) == (bytes - 1u) % 64u, "tail [311:306]");
        CHECK_TRUE(field(w, 312u, 6u) == std::min(bytes, 64u) - 1u, "first [317:312]");
        CHECK_TRUE(field(w, 392u, 6u) == 1u && field(w, 398u, 1u) == 1u, "channel mask [397:392]");
        CHECK_TRUE(field(w, 399u, 24u) == bytes, "byte count [422:399]");
    }

    RingOutfeedDesc d;
    d.seq = 10u;
    d.bytes = 64u;
    std::vector<uint8_t> out;
    CHECK_TRUE(encode_ring_outfeed(santafe_a0_packet_profile(), d, &out), "G6 0x9c0 64 B");
    CHECK_TRUE(same("G6 0x9c0 64 B", to_words(out),
                    {0x000400000000A9C0ULL, 0u, 0u, 0u, 0x3FFC000000000000ULL, 0u, 0x204100ULL, 0u}),
               "G6 0x9c0 reference vector");
    d.narrow_base = 0x3FFFFu;
    d.channel_mask = 0x3Fu;
    CHECK_TRUE(encode_ring_outfeed(santafe_a0_packet_profile(), d, &out), "G6 0x9c0 field limits");
    CHECK_TRUE(field(to_words(out), 32u, 18u) == 0x3FFFFu, "narrow base [49:32]");
    d.channel_mask = 0x40u;
    CHECK_TRUE(!encode_ring_outfeed(santafe_a0_packet_profile(), d, &out), "G6 has 6 channels");
    CHECK_TRUE(encode_ring_outfeed(buenos_a0_packet_profile(), d, &out), "G5 has 8 channels");
    d.bytes = 6u;
    CHECK_TRUE(!encode_ring_outfeed(buenos_a0_packet_profile(), d, &out), "0x9c0 output align");
    return true;
}

bool test_spline_load() {
    const SplineTable0x640& table = buenos_spline_silu();
    SplineLoadDesc d;
    d.seq = 36u;
    std::vector<uint8_t> g5;
    std::vector<uint8_t> g6;
    size_t bits5 = 0u;
    size_t bits6 = 0u;
    CHECK_TRUE(encode_spline_load(buenos_a0_packet_profile(), d, table, &g5, &bits5), "G5 0x640");
    CHECK_TRUE(encode_spline_load(santafe_a0_packet_profile(), d, table, &g6, &bits6), "G6 0x640");
    CHECK_TRUE(g5.size() == 208u && g6.size() == 208u, "0x640 is 208 bytes on the wire");
    CHECK_TRUE(bits5 == 1595u && bits6 == 1597u, "0x640 bit counts for 4 and 6 cores");

    SplinePacket0x640 ref;
    uint8_t ref_bytes[kOp640PacketBytes];
    CHECK_TRUE(make_op640_packet(table, &ref, 0xFFFFu, 36u) && encode_op640_packet(ref, ref_bytes),
               "documented G5 codec");
    CHECK_TRUE(std::memcmp(g5.data(), ref_bytes, sizeof(ref_bytes)) == 0, "G5 0x640 bit-exact");

    const Words w5 = to_words(g5);
    const Words w6 = to_words(g6);
    CHECK_TRUE(field(w5, 1580u, 64u) == 0x7804u, "G5 tail 0x7804");
    CHECK_TRUE(field(w6, 0u, 12u) == 0x640u && field(w6, 12u, 16u) == 0xFFFFu &&
                   field(w6, 48u, 16u) == 36u,
               "0x640 header");
    for (uint32_t s = 0u; s < 8u; ++s) {
        for (uint32_t j = 0u; j < 5u; ++j) {
            uint32_t want = 0u;
            std::memcpy(&want, &table.coeffs[s][j], 4u);
            CHECK_TRUE(field(w6, 76u + 160u * s + 32u * j, 32u) == want, "coefficient position");
        }
    }
    for (uint32_t i = 0u; i < 7u; ++i) {
        uint32_t want = 0u;
        std::memcpy(&want, &table.breakpoints[i], 4u);
        CHECK_TRUE(field(w6, 1356u + 32u * i, 32u) == want, "threshold position");
    }
    CHECK_TRUE(field(w6, 1580u, 3u) == 4u && field(w6, 1583u, 8u) == 0u, "degree [1582:1580]");
    CHECK_TRUE(field(w6, 1591u, 6u) == 0x3Fu && field(w6, 1597u, 64u) == 0u, "core mask [1596:1591]");

    d.degree = 1u;
    CHECK_TRUE(encode_spline_load(buenos_a0_packet_profile(), d, table, &g5), "degree 1");
    CHECK_TRUE(field(to_words(g5), 1580u, 64u) == 0x7801u, "G5 tail 0x7801");
    d.core_mask = 0x20u;
    CHECK_TRUE(encode_spline_load(santafe_a0_packet_profile(), d, table, &g6), "G6 core 5");
    CHECK_TRUE(field(to_words(g6), 1591u, 6u) == 0x20u, "single-core mask");
    CHECK_TRUE(!encode_spline_load(buenos_a0_packet_profile(), d, table, &g5), "G5 has 4 cores");
    d.core_mask = 0u;
    d.degree = 5u;
    CHECK_TRUE(!encode_spline_load(santafe_a0_packet_profile(), d, table, &g6), "degree limit");
    return true;
}

bool test_profile_consistency() {
    const MalibuTpuProfile& tpu = malibu_hardware_profile().tpu;
    const EdgeTpuPacketProfile& p = santafe_a0_packet_profile();
    CHECK_TRUE(p.row_bytes == tpu.shared_memory_row_bytes &&
                   p.shared_memory_rows == tpu.shared_memory_rows &&
                   p.cores_per_tile == tpu.cores_per_tile,
               "packet profile matches the hardware profile");
    CHECK_TRUE(buenos_a0_packet_profile().row_bytes * buenos_a0_packet_profile().shared_memory_rows ==
                   1048576u,
               "G5 shared memory is 1 MiB");
    return true;
}

}  // namespace

int main() {
    if (!test_flexible_dma() || !test_pop_input_g5() || !test_pop_input_g6() ||
        !test_ring_outfeed() || !test_spline_load() || !test_profile_consistency()) {
        return 1;
    }
    std::printf("PASS: EdgeTPU packet encoders (%d checks)\n", g_checks);
    return 0;
}
