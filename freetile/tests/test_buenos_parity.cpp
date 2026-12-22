// SPDX-License-Identifier: Apache-2.0
#include "freetile/buenos_emitter.hpp"
#include "freetile/edgetpu_packets.hpp"
#include "freetile/gemm_stream.hpp"
#include "freetile/tile_ir.hpp"

#include "freetpu_internal.h"
#include "freetpu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

#define CHECK_TRUE(cond, msg)                                                                  \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));             \
            return 1;                                                                          \
        }                                                                                      \
    } while (0)

std::vector<uint8_t> make_dummy_dive_interp(size_t size = 4096u) {
    std::vector<uint8_t> img(size, 0u);
    img[0] = 0x7fu;
    img[1] = 'E';
    img[2] = 'L';
    img[3] = 'F';
    for (size_t i = 4; i < size; ++i) {
        img[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xffu);
    }
    return img;
}

std::vector<int8_t> make_weights(uint32_t n, uint32_t k, uint32_t seed) {
    std::vector<int8_t> w(static_cast<size_t>(n) * static_cast<size_t>(k));
    uint32_t x = seed * 2654435761u + 17u;
    for (size_t i = 0; i < w.size(); ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        w[i] = static_cast<int8_t>(static_cast<int32_t>(x % 255u) - 127);
    }
    return w;
}

std::vector<int32_t> make_bias(uint32_t n, uint32_t seed) {
    std::vector<int32_t> b(n);
    uint32_t x = seed * 1597334677u + 31u;
    for (uint32_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        b[i] = static_cast<int32_t>(x % 1024u) - 512;
    }
    return b;
}

// Compares the packet at chunk[off] with `packet`.
bool chunk_has(const std::vector<uint8_t>& chunk, size_t off, const std::vector<uint8_t>& packet) {
    return off + packet.size() <= chunk.size() &&
           std::memcmp(chunk.data() + off, packet.data(), packet.size()) == 0;
}

uint32_t packet_seq(const std::vector<uint8_t>& chunk, size_t off) {
    uint32_t w = 0u;
    if (off + sizeof(w) <= chunk.size()) {
        std::memcpy(&w, chunk.data() + off, sizeof(w));
    }
    return w >> 12;
}

// Re-encodes every shared-memory, DRAM and ring-outfeed packet of a 7-chunk GEMM and compares
// it with what libfreetpu emitted for the same target.
bool check_gemm_packets(const freetile::EdgeTpuPacketProfile& prof,
                        const std::array<std::vector<uint8_t>, 7>& chunks,
                        uint32_t m, uint32_t in_bytes, uint32_t param_bytes, uint32_t out_bytes,
                        uint32_t* compared, std::string* err) {
    std::vector<uint8_t> pkt;
    const auto match = [&](size_t chunk, size_t off, const char* what) {
        if (chunk_has(chunks[chunk], off, pkt)) {
            ++*compared;
            return true;
        }
        *err = std::string(prof.name) + " " + what + " differs from libfreetpu";
        return false;
    };

    freetile::PopInputDesc in;
    in.seq = packet_seq(chunks[1], 32u);
    in.batch_m = m;
    in.bytes = in_bytes;
    if (!freetile::encode_pop_input(prof, in, &pkt, nullptr, err) || !match(1u, 32u, "input 0x940")) {
        return false;
    }

    freetile::PopInputDesc par;
    par.seq = packet_seq(chunks[5], 0u);
    par.is_activation = false;
    par.bytes = param_bytes;
    par.ring_bytes = freetile::kPopInputParameterRingBytes;
    par.sync_flag = freetile::kPopInputParameterSyncFlag;
    if (!freetile::encode_pop_input(prof, par, &pkt, nullptr, err) ||
        !match(5u, 0u, "parameter 0x940")) {
        return false;
    }

    const struct {
        size_t chunk;
        freetile::FlexibleDmaKind kind;
        uint64_t slot;
        uint32_t bytes;
        const char* what;
    } dmas[] = {
        {2u, freetile::FlexibleDmaKind::INPUT, 0u, in_bytes, "input 0xa40"},
        {4u, freetile::FlexibleDmaKind::PARAMETER, 1u, param_bytes, "parameter 0xa40"},
        {6u, freetile::FlexibleDmaKind::OUTPUT, 2u, out_bytes, "output 0xa40"},
    };
    for (const auto& d : dmas) {
        freetile::FlexibleDmaDesc dma;
        dma.seq = packet_seq(chunks[d.chunk], 0u);
        dma.kind = d.kind;
        dma.dram_base_or_slot = d.slot;
        dma.bytes = d.bytes;
        if (!freetile::encode_flexible_dma(prof, dma, &pkt, nullptr, err) ||
            !match(d.chunk, 0u, d.what)) {
            return false;
        }
    }

    // Tensor G6 places a 96-byte 0x900 barrier between the output 0xa40 and the 0x9c0.
    const size_t outfeed_off = prof.flexible_dma_packet_bytes == 96u ? 192u : 64u;
    freetile::RingOutfeedDesc of;
    of.seq = packet_seq(chunks[6], outfeed_off);
    of.bytes = out_bytes;
    return freetile::encode_ring_outfeed(prof, of, &pkt, nullptr, err) &&
           match(6u, outfeed_off, "0x9c0");
}

struct GemmPacketRef {
    uint32_t chunk;
    uint32_t tag;
    std::vector<uint8_t> bytes;
    freetile::TensorOpDesc tensor;  // decoded state for TensorOp packets
};

struct GemmParityStats {
    uint32_t roundtrip = 0u;
    uint32_t built = 0u;
};

template <typename Desc>
bool roundtrip_packet(const freetile::EdgeTpuPacketProfile& prof, const std::vector<uint8_t>& bytes,
                      std::string* err) {
    Desc desc;
    std::vector<uint8_t> again;
    return freetile::decode_gemm_packet(prof, bytes.data(), bytes.size(), &desc, err) &&
           freetile::encode_gemm_packet(prof, desc, &again, nullptr, err) && again == bytes;
}

// Splits chunks 3, 5 and 6 into packets and checks that every GEMM packet survives a decode /
// encode round trip. TensorOp deltas are resolved against the last TensorOp on the same tiles.
bool roundtrip_chunks(const freetile::EdgeTpuPacketProfile& prof, const ob::GemmSynthResult& parts,
                      std::vector<GemmPacketRef>* packets, GemmParityStats* stats, std::string* err) {
    const bool g6 = prof.cores_per_tile == 6u;
    std::array<freetile::TensorOpDesc, 16> state;
    for (uint32_t c : {3u, 5u, 6u}) {
        const std::vector<uint8_t>& chunk = parts.chunks[c];
        for (size_t off = 0u; off < chunk.size();) {
            GemmPacketRef ref;
            ref.chunk = c;
            ref.tag = (chunk[off] | (static_cast<uint32_t>(chunk[off + 1u]) << 8u)) & 0xFC0u;
            const bool tensor = ref.tag == 0x040u || ref.tag == 0x100u || ref.tag == 0x200u ||
                                ref.tag == 0x240u;
            const bool delta = tensor && (chunk[off + 9u] & 0x10u) != 0u;
            size_t flits = 0u;
            switch (ref.tag) {
                case 0x040u: case 0x100u: case 0x200u: case 0x240u:
                    flits = 20u;
                    if (delta) {
                        const uint32_t n = (chunk[off + 9u] >> 5u) | ((chunk[off + 10u] & 0xFu) << 3u);
                        flits = (12u + 4u * n + 15u) / 16u;
                    }
                    break;
                case 0x3C0u: flits = g6 ? 16u : 14u; break;
                case 0x400u: flits = g6 ? 8u : 7u; break;
                case 0x440u: case 0x480u: flits = g6 ? 9u : 8u; break;
                case 0x4C0u: flits = g6 ? 11u : 10u; break;
                case 0x500u: flits = g6 ? 10u : 9u; break;
                case 0x5C0u: flits = g6 ? 17u : 13u; break;
                case 0x640u: flits = 13u; break;
                case 0x680u: flits = 2u; break;
                case 0x6C0u: flits = 1u; break;
                case 0x900u: flits = g6 ? 6u : 5u; break;
                case 0x940u: flits = 3u; break;
                case 0x980u: flits = g6 ? 4u : 5u; break;
                case 0x9C0u: flits = 4u; break;
                case 0xA40u: flits = g6 ? 6u : 4u; break;
                default: break;
            }
            if (flits == 0u || off + flits * 16u > chunk.size()) {
                *err = "unknown packet in chunk " + std::to_string(c);
                return false;
            }
            ref.bytes.assign(chunk.begin() + static_cast<std::ptrdiff_t>(off),
                             chunk.begin() + static_cast<std::ptrdiff_t>(off + flits * 16u));
            off += flits * 16u;

            bool ok = true;
            bool counted = true;
            if (tensor) {
                const uint32_t mask = packet_seq(ref.bytes, 0u) & 0xFFFFu;  // bits [27:12]
                uint32_t first = 0u;
                while (first < 15u && ((mask >> first) & 1u) == 0u) {
                    ++first;
                }
                std::vector<uint8_t> again;
                if (delta) {
                    ok = freetile::decode_tensor_op_delta(prof, state[first], ref.bytes.data(),
                                                          ref.bytes.size(), &ref.tensor, err) &&
                         freetile::encode_tensor_op_delta(prof, state[first], ref.tensor, &again,
                                                          nullptr, err) &&
                         again == ref.bytes;
                } else {
                    ok = freetile::decode_gemm_packet(prof, ref.bytes.data(), ref.bytes.size(),
                                                      &ref.tensor, err) &&
                         freetile::encode_gemm_packet(prof, ref.tensor, &again, nullptr, err) &&
                         again == ref.bytes;
                }
                for (uint32_t t = 0u; t < 16u; ++t) {
                    if (((mask >> t) & 1u) != 0u) {
                        state[t] = ref.tensor;
                    }
                }
            } else if (ref.tag == 0x980u) {
                ok = roundtrip_packet<freetile::RingInfeedDesc>(prof, ref.bytes, err);
            } else if (ref.tag == 0x5C0u) {
                ok = roundtrip_packet<freetile::MeshTransferDesc>(prof, ref.bytes, err);
            } else if (ref.tag == 0x400u) {
                ok = roundtrip_packet<freetile::RingTransmitDesc>(prof, ref.bytes, err);
            } else if (ref.tag == 0x440u || ref.tag == 0x480u) {
                ok = roundtrip_packet<freetile::RingReceiveDesc>(prof, ref.bytes, err);
            } else if (ref.tag == 0x4C0u) {
                ok = roundtrip_packet<freetile::NarrowToWideDesc>(prof, ref.bytes, err);
            } else if (ref.tag == 0x500u) {
                ok = roundtrip_packet<freetile::WideToNarrowDesc>(prof, ref.bytes, err);
            } else if (ref.tag == 0x3C0u) {
                ok = roundtrip_packet<freetile::NarrowCopyDesc>(prof, ref.bytes, err);
            } else if (ref.tag == 0x6C0u) {
                ok = roundtrip_packet<freetile::TileLoadStoreDesc>(prof, ref.bytes, err);
            } else {
                counted = false;  // fences, splines and DMA
            }
            if (!ok) {
                char tag[16];
                std::snprintf(tag, sizeof(tag), "0x%03x", ref.tag);
                *err = std::string(prof.name) + " " + tag + " round trip differs: " + *err;
                return false;
            }
            stats->roundtrip += counted ? 1u : 0u;
            packets->push_back(std::move(ref));
        }
    }
    return true;
}

// Rebuilds the GEMM body of a libfreetpu stream. Placement (bases, receive count, sequence IDs,
// ring channels) is a builder input and comes from the reference; every other bit is computed.
bool check_native_gemm(const freetile::EdgeTpuPacketProfile& prof, const ob::GemmSynthResult& parts,
                       uint32_t m, uint32_t k, uint32_t n, freetile::GemmPrecision precision,
                       bool bias, const std::vector<int8_t>& weights,
                       const std::vector<int32_t>& bias_n, GemmParityStats* stats,
                       std::string* err) {
    std::vector<GemmPacketRef> ref;
    if (!roundtrip_chunks(prof, parts, &ref, stats, err)) {
        return false;
    }
    size_t mac = 0u;
    size_t infeed = ref.size();
    for (size_t i = 0u; i < ref.size(); ++i) {
        if (ref[i].chunk == 3u) {
            mac = i;
        } else if (ref[i].chunk == 5u && ref[i].tag == 0x980u) {
            infeed = std::min(infeed, i);
        }
    }
    size_t previous = mac;
    while (previous > 0u) {
        --previous;
        if ((ref[previous].tag == 0x200u || ref[previous].tag == 0x240u) &&
            (ref[previous].tensor.header.tile_mask & 1u) != 0u) {
            break;
        }
    }
    const size_t compute_count = std::min(n / 32u, 16u) + (bias ? 2u : 1u);
    if (ref[mac].tag != 0x040u || infeed == ref.size() || mac + 1u < compute_count) {
        *err = "reference stream has an unexpected structure";
        return false;
    }
    const size_t first = mac + 1u - compute_count;
    freetile::RingReceiveDesc receive;
    freetile::RingInfeedDesc feed;
    if (!freetile::decode_gemm_packet(prof, ref[first].bytes.data(), ref[first].bytes.size(), &receive,
                                      err) ||
        !freetile::decode_gemm_packet(prof, ref[infeed].bytes.data(), ref[infeed].bytes.size(), &feed,
                                      err)) {
        return false;
    }

    freetile::GemmStreamDesc desc;
    desc.m = m;
    desc.k = k;
    desc.n = n;
    desc.precision = precision;
    desc.scale = precision == freetile::GemmPrecision::INT8 ? 0.02f * 0.01f / 0.05f : 0.01f;
    desc.has_bias = bias;
    desc.activation_base = ref[mac].tensor.activation.base;
    desc.output_base = ref[mac].tensor.output.base;
    desc.activation_receives = static_cast<uint32_t>(ref[mac].tensor.watchers[0].target - 1);
    desc.weight_channel_mask = receive.channel_mask;
    desc.compute_seq = receive.header.seq;
    desc.infeed_seq = feed.seq;
    desc.previous_tensor_op = &ref[previous].tensor;
    freetile::GemmStreamOptions options;
    options.allow_unverified = m > 1u;

    freetile::GemmStream stream;
    if (!freetile::build_gemm_stream(prof, desc, options, &stream, err)) {
        return false;
    }
    if (stream.plan.split != freetile::GemmSplit::SINGLE_CORE ||
        stream.compute.size() != compute_count) {
        *err = "unexpected single-core plan";
        return false;
    }
    const auto match = [&](const std::vector<freetile::GemmPacket>& got, size_t at, const char* what) {
        for (size_t i = 0u; i < got.size(); ++i) {
            if (at + i >= ref.size() || got[i].tag != ref[at + i].tag ||
                got[i].bytes != ref[at + i].bytes) {
                char tag[16];
                std::snprintf(tag, sizeof(tag), "0x%03x", got[i].tag);
                *err = std::string(prof.name) + " " + what + " packet " + std::to_string(i) + " (" +
                       tag + ") differs from libfreetpu";
                return false;
            }
            ++stats->built;
        }
        return true;
    };
    if (!match(stream.compute, first, "compute") || !match(stream.infeed, infeed, "infeed")) {
        return false;
    }
    std::vector<uint8_t> packed;
    if (!freetile::pack_gemm_stream_weights(stream.plan, weights.data(),
                                            bias ? bias_n.data() : nullptr, &packed, err)) {
        return false;
    }
    if (packed != parts.ext2_params) {
        *err = "packed weights differ from libfreetpu";
        return false;
    }
    return true;
}

// The M > 1 multi-core builder follows this Tensor G5 stream: one MAC on all four cores, weights
// broadcast, one wide-memory watcher per core and per-core 0x6c0 bases with zero packet bases.
bool check_four_core_reference(const std::vector<GemmPacketRef>& packets, std::string* err) {
    uint32_t base_writes = 0u;
    uint32_t wide_receives = 0u;
    uint32_t macs = 0u;
    for (const GemmPacketRef& p : packets) {
        if (p.tag == 0x6C0u) {
            ++base_writes;
        } else if (p.tag == 0x440u) {
            freetile::RingReceiveDesc r;
            if (!freetile::decode_gemm_packet(freetile::buenos_a0_packet_profile(), p.bytes.data(),
                                              p.bytes.size(), &r, err)) {
                return false;
            }
            if (!r.to_wide_memory) {
                continue;
            }
            ++wide_receives;
            for (uint32_t core = 0u; core < 4u; ++core) {
                if (!r.watchers[core].enable || r.watchers[core].sub_flag != core ||
                    r.watchers[core].flag != 1u || r.watchers[core].unknown_flag != (core == 0u)) {
                    *err = "wide receive does not watch every core";
                    return false;
                }
            }
        } else if (p.tag == 0x040u) {
            ++macs;
            if (p.tensor.core_mask != 0xFu || p.tensor.header.base_register_enable != 5u ||
                p.tensor.activation.base != 0u || p.tensor.output.base != 0u) {
                *err = "four-core MAC has an unexpected shape";
                return false;
            }
        }
    }
    if (base_writes == 0u || wide_receives == 0u || macs == 0u) {
        *err = "four-core reference stream is missing packets";
        return false;
    }
    return true;
}

// The M > 1 stages of a Tensor G6 core split against the Tensor G5 stream of the same shape. For an odd M
// both convert all rows on one core. Fields are compared in Tensor G5 encoding.
bool check_row_loops(const std::vector<GemmPacketRef>& g6, const std::vector<GemmPacketRef>& g5,
                     uint32_t* compared, std::string* err) {
    const freetile::EdgeTpuPacketProfile& p6 = freetile::santafe_a0_packet_profile();
    const freetile::EdgeTpuPacketProfile& p5 = freetile::buenos_a0_packet_profile();
    const auto conversions = [](const std::vector<GemmPacketRef>& packets) {
        std::vector<freetile::TensorOpDesc> out;
        for (const GemmPacketRef& p : packets) {
            if (p.tag == 0x200u) {
                out.push_back(p.tensor);
                out.back().header.seq = 0u;
            }
        }
        return out;
    };
    // The gather of the broadcast activations: the last narrow receive before the weights.
    const auto gather = [err](const freetile::EdgeTpuPacketProfile& profile,
                              const std::vector<GemmPacketRef>& packets, freetile::RingReceiveDesc* out) {
        for (const GemmPacketRef& p : packets) {
            freetile::RingReceiveDesc r;
            if (p.tag != 0x440u) continue;
            if (!freetile::decode_gemm_packet(profile, p.bytes.data(), p.bytes.size(), &r, err)) return false;
            if (r.to_wide_memory) break;
            *out = r;
        }
        out->header.seq = 0u;
        out->channel_mask = 1u;
        return true;
    };
    const std::vector<freetile::TensorOpDesc> a = conversions(g6);
    const std::vector<freetile::TensorOpDesc> b = conversions(g5);
    freetile::RingReceiveDesc ga;
    freetile::RingReceiveDesc gb;
    if (a.size() != 2u || b.size() != 2u || !gather(p6, g6, &ga) || !gather(p5, g5, &gb)) {
        *err = "row stages are missing: " + *err;
        return false;
    }
    std::vector<uint8_t> x;
    std::vector<uint8_t> y;
    for (size_t i = 0u; i < 2u; ++i, ++*compared) {
        if (!freetile::encode_gemm_packet(p5, a[i], &x, nullptr, err) ||
            !freetile::encode_gemm_packet(p5, b[i], &y, nullptr, err) || x != y) {
            *err = "0x200 row loop differs from Tensor G5 " + *err;
            return false;
        }
    }
    if (!freetile::encode_gemm_packet(p5, ga, &x, nullptr, err) ||
        !freetile::encode_gemm_packet(p5, gb, &y, nullptr, err) || x != y) {
        *err = "0x440 gather loop differs from Tensor G5 " + *err;
        return false;
    }
    ++*compared;
    return true;
}

uint32_t to_ob_act(freetile::EpilogueActivation act) {
    switch (act) {
        case freetile::EpilogueActivation::NONE: return FREETPU_ACT_NONE;
        case freetile::EpilogueActivation::RELU: return FREETPU_ACT_RELU;
        case freetile::EpilogueActivation::RELU6: return FREETPU_ACT_RELU6;
        case freetile::EpilogueActivation::SILU: return FREETPU_ACT_SILU;
        case freetile::EpilogueActivation::GELU: return FREETPU_ACT_GELU;
    }
    return FREETPU_ACT_NONE;
}

bool compare_bytes(const char* label,
                   const std::vector<uint8_t>& actual,
                   const std::vector<uint8_t>& expected,
                   std::string* err) {
    if (actual.size() != expected.size()) {
        *err = std::string(label) + " size mismatch: actual=" + std::to_string(actual.size()) +
               " expected=" + std::to_string(expected.size());
        return false;
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                          "%s byte mismatch at offset 0x%zx: actual=0x%02x expected=0x%02x",
                          label, i, actual[i], expected[i]);
            *err = buf;
            return false;
        }
    }
    return true;
}

bool verify_dgc0_inspector_parity(const std::vector<uint8_t>& dgc0, std::string* err) {
    ob::ParsedDgc0 freetpu_parsed;
    std::string freetpu_err;
    if (ob::parse_dgc0_buffer(dgc0.data(), dgc0.size(), &freetpu_parsed, &freetpu_err) != FREETPU_OK) {
        *err = "ob::parse_dgc0_buffer failed: " + freetpu_err;
        return false;
    }
    freetile::BuenosDgc0Summary ft_parsed;
    std::string ft_err;
    if (!freetile::inspect_buenos_dgc0(dgc0.data(), dgc0.size(), &ft_parsed, &ft_err)) {
        *err = "inspect_buenos_dgc0 failed: " + ft_err;
        return false;
    }
    if (ft_parsed.input_sizes != freetpu_parsed.input_sizes ||
        ft_parsed.output_sizes != freetpu_parsed.output_sizes ||
        ft_parsed.ext0_offset != freetpu_parsed.ext_dive_vm_ir.offset ||
        ft_parsed.ext0_size != freetpu_parsed.ext_dive_vm_ir.size ||
        ft_parsed.ext1_offset != freetpu_parsed.ext_dive_image.offset ||
        ft_parsed.ext1_size != freetpu_parsed.ext_dive_image.size ||
        ft_parsed.has_params != freetpu_parsed.has_params ||
        ft_parsed.ext2_offset != freetpu_parsed.ext_params.offset ||
        ft_parsed.ext2_size != freetpu_parsed.ext_params.size ||
        ft_parsed.dive_scratch_size != freetpu_parsed.dive_scratch_size ||
        ft_parsed.compiler_cl != freetpu_parsed.compiler_cl ||
        ft_parsed.exec_field_14 != freetpu_parsed.exec_field_14 ||
        ft_parsed.cluster_id != freetpu_parsed.cluster_id) {
        *err = "inspect_buenos_dgc0 summary diverged from ob::parse_dgc0_buffer";
        return false;
    }
    return true;
}

struct W8A8Case {
    uint32_t m;
    uint32_t k;
    uint32_t n;
    float s_in;
    int32_t zp_in;
    float s_w;
    float s_out;
    int32_t zp_out;
    freetile::EpilogueActivation act;
    bool with_bias;
};

bool verify_w8a8_case(const W8A8Case& tc,
                      const std::vector<uint8_t>& dummy_interp,
                      uint32_t seed,
                      std::string* err) {
    const auto weights = make_weights(tc.n, tc.k, seed);
    std::vector<int32_t> bias;
    if (tc.with_bias) {
        bias = make_bias(tc.n, seed + 1000u);
    }

    // Plan and emit via FreeTile zero-dep buenos emitter.
    freetile::TileKernel kernel;
    std::string plan_err;
    if (!freetile::plan_buenos_matmul_kernel(
            tc.m, tc.k, tc.n, freetile::QuantFormat::Q8_0,
            freetile::DType::S8, freetile::DType::S8, tc.act, &kernel, &plan_err)) {
        *err = "plan_buenos_matmul_kernel failed: " + plan_err;
        return false;
    }

    freetile::BuenosEmitOptions opts;
    opts.mode = freetile::BuenosKernelMode::W8A8_INT8;
    opts.s_in = tc.s_in;
    opts.zp_in = tc.zp_in;
    opts.s_w = tc.s_w;
    opts.zp_w = 0;
    opts.s_out = tc.s_out;
    opts.zp_out = tc.zp_out;
    opts.weights_nk = weights.data();
    opts.bias_n = tc.with_bias ? bias.data() : nullptr;
    opts.dive_interp = dummy_interp.data();
    opts.dive_interp_size = dummy_interp.size();

    const freetile::BuenosEmitResult ft_res = freetile::emit_buenos_kernel(kernel, opts);

    // Emit reference via libfreetpu.
    freetpu_gemm_desc_t desc{};
    desc.m_dim = tc.m;
    desc.k_dim = tc.k;
    desc.n_dim = tc.n;
    desc.weights_nk = weights.data();
    desc.bias_n = tc.with_bias ? bias.data() : nullptr;
    desc.s_in = tc.s_in;
    desc.zp_in = tc.zp_in;
    desc.s_w = tc.s_w;
    desc.zp_w = 0;
    desc.s_out = tc.s_out;
    desc.zp_out = tc.zp_out;
    desc.activation = to_ob_act(tc.act);

    ob::GemmSynthResult freetpu_parts;
    std::string freetpu_err;
    if (ob::synthesize_gemm_parts(desc, &freetpu_parts, &freetpu_err) != FREETPU_OK) {
        *err = "ob::synthesize_gemm_parts failed: " + freetpu_err;
        return false;
    }
    std::vector<uint8_t> freetpu_dgc0;
    if (ob::build_dgc0_from_parts(desc, freetpu_parts, dummy_interp.data(), dummy_interp.size(),
                                  &freetpu_dgc0, &freetpu_err) != FREETPU_OK) {
        *err = "ob::build_dgc0_from_parts failed: " + freetpu_err;
        return false;
    }

    if (ft_res.exec_field_14 != freetpu_parts.exec_field_14) {
        *err = "exec_field_14 mismatch";
        return false;
    }
    if (ft_res.dive_scratch_size != freetpu_parts.dive_scratch_size) {
        *err = "dive_scratch_size mismatch";
        return false;
    }
    for (int ci = 0; ci < 7; ++ci) {
        const std::string tag = "chunk[" + std::to_string(ci) + "]";
        if (!compare_bytes(tag.c_str(), ft_res.chunks[ci], freetpu_parts.chunks[ci], err)) {
            return false;
        }
    }
    if (!compare_bytes("ext0_dive", ft_res.ext0_dive, freetpu_parts.ext0_dive, err)) return false;
    if (!compare_bytes("ext2_params", ft_res.ext2_params, freetpu_parts.ext2_params, err)) return false;
    if (!compare_bytes("dgc0", ft_res.dgc0, freetpu_dgc0, err)) return false;
    if (!verify_dgc0_inspector_parity(ft_res.dgc0, err)) return false;
    return true;
}

}  // namespace

int main() {
    const std::vector<uint8_t> dummy_interp = make_dummy_dive_interp(4096u);

    // -------------------------------------------------------------------------
    // 1. 81-shape W8A8 multi-tile offline parity suite (Sweep 1 + Batch 0 +
    //    Phase 4 multi-tile, non-mult-of-4 edges, weight-streaming K > 64,
    //    asymmetric zp, PoT & non-PoT scales, NONE/RELU/RELU6, bias/no-bias).
    // -------------------------------------------------------------------------
    const std::vector<W8A8Case> matrix_81 = {
        // Sweep 1 core & quantization/activation variants (30 cases)
        {1, 16, 16, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 16, 16, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, false},
        {1, 16, 16, 0.03125f, -12, 0.015625f, 0.0625f, 5, freetile::EpilogueActivation::NONE, true},
        {1, 16, 16, 0.03125f, 17, 0.015625f, 0.0625f, -33, freetile::EpilogueActivation::NONE, false},
        {1, 16, 16, 0.03125f, 0, 0.015625f, 0.015625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 16, 16, 0.03125f, 0, 0.015625f, 0.00390625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 16, 16, 0.03125f, 0, 0.015625f, 0.05f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 16, 16, 0.03125f, -7, 0.015625f, 0.03f, 11, freetile::EpilogueActivation::NONE, true},
        {1, 16, 16, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::RELU, true},
        {1, 16, 16, 0.03125f, -9, 0.015625f, 0.0625f, -128, freetile::EpilogueActivation::RELU, true},
        {1, 16, 16, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::RELU6, true},
        {1, 16, 16, 0.03125f, 4, 0.015625f, 0.05f, -100, freetile::EpilogueActivation::RELU6, true},
        {1, 16, 8, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 16, 20, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 32, 16, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 32, 20, 0.03125f, -5, 0.015625f, 0.03f, 8, freetile::EpilogueActivation::RELU, true},
        {1, 64, 16, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 64, 20, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::RELU6, false},
        {2, 16, 16, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {2, 32, 8, 0.03125f, 3, 0.015625f, 0.05f, -15, freetile::EpilogueActivation::NONE, true},
        {2, 64, 20, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::RELU, true},
        {3, 16, 16, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {3, 32, 20, 0.03125f, -10, 0.015625f, 0.0625f, 10, freetile::EpilogueActivation::NONE, true},
        {4, 16, 16, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {4, 16, 16, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::RELU, false},
        {4, 32, 16, 0.03125f, 0, 0.015625f, 0.03f, -20, freetile::EpilogueActivation::RELU6, true},
        {4, 64, 8, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {8, 16, 16, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {8, 32, 20, 0.03125f, -3, 0.015625f, 0.0625f, 2, freetile::EpilogueActivation::NONE, true},
        {8, 64, 16, 0.03125f, 0, 0.015625f, 0.05f, 0, freetile::EpilogueActivation::RELU, true},

        // Batch 0 & small edge/non-mult-of-4 shapes (20 cases)
        {1, 16, 32, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 64, 64, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 128, 64, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {4, 32, 32, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 4, 4, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 5, 5, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 7, 13, 0.03125f, -2, 0.015625f, 0.0625f, 3, freetile::EpilogueActivation::NONE, true},
        {1, 17, 16, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 16, 17, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 19, 23, 0.03125f, 0, 0.015625f, 0.03f, -5, freetile::EpilogueActivation::RELU, false},
        {1, 24, 24, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 31, 31, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 33, 33, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 48, 48, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 63, 63, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 65, 32, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 32, 65, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {2, 17, 19, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {3, 25, 29, 0.03125f, 1, 0.015625f, 0.05f, -4, freetile::EpilogueActivation::RELU6, true},
        {5, 16, 16, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},

        // Phase 4 multi-tile M/K/N sweeps, weight-streaming K > 64, large M/K/N (31 cases)
        {6, 48, 48, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {7, 32, 32, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {9, 16, 32, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {10, 32, 32, 0.03125f, -6, 0.015625f, 0.0625f, 6, freetile::EpilogueActivation::NONE, true},
        {12, 64, 32, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::RELU, true},
        {15, 32, 48, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, false},
        {16, 16, 16, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {16, 32, 64, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {16, 64, 64, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {16, 128, 32, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {17, 32, 16, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {24, 64, 32, 0.03125f, 0, 0.015625f, 0.03f, -12, freetile::EpilogueActivation::RELU6, true},
        {31, 32, 16, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {32, 32, 32, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {32, 64, 32, 0.03125f, -4, 0.015625f, 0.0625f, 4, freetile::EpilogueActivation::NONE, true},
        {32, 128, 32, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {33, 64, 16, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {48, 16, 16, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {48, 32, 32, 0.03125f, 0, 0.015625f, 0.05f, 0, freetile::EpilogueActivation::RELU, true},
        {64, 16, 16, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {64, 32, 16, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, false},
        {64, 32, 32, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {64, 24, 24, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 80, 32, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 96, 64, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 192, 64, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 256, 64, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 256, 128, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {1, 512, 64, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
        {4, 128, 64, 0.03125f, -8, 0.015625f, 0.0625f, 12, freetile::EpilogueActivation::RELU, true},
        {8, 256, 64, 0.03125f, 0, 0.015625f, 0.0625f, 0, freetile::EpilogueActivation::NONE, true},
    };
    CHECK_TRUE(matrix_81.size() == 81u, "81-shape parity matrix must have exactly 81 entries");

    for (size_t i = 0; i < matrix_81.size(); ++i) {
        std::string err;
        if (!verify_w8a8_case(matrix_81[i], dummy_interp, static_cast<uint32_t>(i + 1u), &err)) {
            std::fprintf(stderr, "FAIL 81-shape[%zu] (%ux%ux%u): %s\n",
                         i, matrix_81[i].m, matrix_81[i].k, matrix_81[i].n, err.c_str());
            return 1;
        }
    }
    std::printf("PASS [1/7]: 81/81 W8A8 multi-tile shapes bit-exact vs libfreetpu (0 byte diffs)\n");

    // -------------------------------------------------------------------------
    // 2. 14+ M=1 large-tile (lt_1x*) shapes (16-core & 9-core, bias & no-bias).
    // -------------------------------------------------------------------------
    const std::vector<std::pair<uint32_t, uint32_t>> lt_1x_shapes = {
        {512, 512},   {512, 1024},  {512, 2048},  {576, 576},   {576, 1536},
        {1024, 512},  {1024, 1024}, {1024, 1536}, {1024, 2048}, {1536, 576},
        {1536, 1024}, {1536, 1536}, {2048, 512},  {2048, 1024}, {2048, 2048},
    };
    for (size_t i = 0; i < lt_1x_shapes.size(); ++i) {
        const W8A8Case tc{
            1u, lt_1x_shapes[i].first, lt_1x_shapes[i].second,
            0.03125f, (i % 3u == 0u) ? -5 : 0, 0.015625f,
            (i % 2u == 0u) ? 0.0625f : 0.05f, (i % 3u == 1u) ? 7 : 0,
            (i % 4u == 0u) ? freetile::EpilogueActivation::RELU : freetile::EpilogueActivation::NONE,
            (i % 2u == 0u)};
        std::string err;
        if (!verify_w8a8_case(tc, dummy_interp, static_cast<uint32_t>(200u + i), &err)) {
            std::fprintf(stderr, "FAIL lt_1x[%zu] (1x%ux%u): %s\n",
                         i, tc.k, tc.n, err.c_str());
            return 1;
        }
    }
    std::printf("PASS [2/7]: %zu/%zu lt_1x* shapes bit-exact vs libfreetpu (0 byte diffs)\n",
                lt_1x_shapes.size(), lt_1x_shapes.size());

    // -------------------------------------------------------------------------
    // 3. 11 M=64 batched prefill large-tile (lt_64x*) shapes.
    // -------------------------------------------------------------------------
    const std::vector<std::pair<uint32_t, uint32_t>> lt_64x_shapes = {
        {512, 128},  {512, 512},  {512, 1024}, {576, 576},   {576, 1536},
        {1024, 512}, {1024, 1024}, {1024, 1536}, {1536, 512}, {1536, 576},
        {1536, 1536},
    };
    for (size_t i = 0; i < lt_64x_shapes.size(); ++i) {
        const W8A8Case tc{
            64u, lt_64x_shapes[i].first, lt_64x_shapes[i].second,
            0.03125f, (i % 2u == 0u) ? 0 : -4, 0.015625f,
            0.0625f, (i % 3u == 0u) ? 9 : 0,
            (i % 3u == 1u) ? freetile::EpilogueActivation::RELU6 : freetile::EpilogueActivation::NONE,
            (i % 2u == 0u)};
        std::string err;
        if (!verify_w8a8_case(tc, dummy_interp, static_cast<uint32_t>(300u + i), &err)) {
            std::fprintf(stderr, "FAIL lt_64x[%zu] (64x%ux%u): %s\n",
                         i, tc.k, tc.n, err.c_str());
            return 1;
        }
    }
    std::printf("PASS [3/7]: %zu/%zu lt_64x* batched prefill shapes bit-exact vs libfreetpu (0 byte diffs)\n",
                lt_64x_shapes.size(), lt_64x_shapes.size());

    // -------------------------------------------------------------------------
    // 4. All 16 W8A16_PT_1X (BF16/FP16 act + INT8 weights -> FP32) shapes.
    // -------------------------------------------------------------------------
    const uint32_t w8a16_dims[4] = {512u, 1024u, 1536u, 2048u};
    size_t w8a16_count = 0;
    for (uint32_t ki = 0; ki < 4u; ++ki) {
        for (uint32_t ni = 0; ni < 4u; ++ni) {
            const uint32_t k = w8a16_dims[ki];
            const uint32_t n = w8a16_dims[ni];
            const float pt_scale = ((ki + ni) % 2u == 0u) ? 1.0f : 0.015625f;
            const auto weights = make_weights(n, k, static_cast<uint32_t>(400u + w8a16_count));

            // Exercise both plan_buenos_matmul_kernel (BF16->F32) and plan_quant_matmul_kernel (Q8_0 BF16->BF16).
            freetile::TileKernel kernel;
            std::string plan_err;
            if (k == 1024u && n == 1024u) {
                CHECK_TRUE(freetile::plan_quant_matmul_kernel(
                               freetile::ChipTarget::BUENOS_A0, 1, k, n, freetile::QuantFormat::Q8_0,
                               freetile::DType::BF16, freetile::DType::BF16, false, &kernel, &plan_err),
                           ("plan_quant_matmul_kernel BUENOS_A0 failed: " + plan_err).c_str());
            } else {
                const freetile::DType act_dt = (ki % 2u == 0u) ? freetile::DType::BF16 : freetile::DType::F16;
                CHECK_TRUE(freetile::plan_buenos_matmul_kernel(
                               1, k, n, freetile::QuantFormat::Q8_0, act_dt, freetile::DType::F32,
                               freetile::EpilogueActivation::NONE, &kernel, &plan_err),
                           ("plan_buenos_matmul_kernel W8A16 failed: " + plan_err).c_str());
            }

            freetile::BuenosEmitOptions opts;
            opts.mode = freetile::BuenosKernelMode::AUTO;
            opts.w8a16_pt_scale = pt_scale;
            opts.weights_nk = weights.data();
            opts.dive_interp = dummy_interp.data();
            opts.dive_interp_size = dummy_interp.size();

            const freetile::BuenosEmitResult ft_res = freetile::emit_buenos_kernel(kernel, opts);
            CHECK_TRUE(ft_res.resolved_mode == freetile::BuenosKernelMode::W8A16_PT_1X,
                       "AUTO mode resolves BF16/FP16 1xKxN to W8A16_PT_1X");

            ob::GemmSynthResult freetpu_parts;
            std::vector<uint8_t> freetpu_dgc0;
            std::string freetpu_err;
            CHECK_TRUE(ob::synthesize_w8a16_pt_1x_parts(k, n, pt_scale, weights.data(), &freetpu_parts, &freetpu_err) == FREETPU_OK,
                       ("ob::synthesize_w8a16_pt_1x_parts failed: " + freetpu_err).c_str());
            CHECK_TRUE(ob::build_dgc0_w8a16_pt_1x(k, n, pt_scale, weights.data(),
                                                  dummy_interp.data(), dummy_interp.size(),
                                                  &freetpu_dgc0, &freetpu_err) == FREETPU_OK,
                       ("ob::build_dgc0_w8a16_pt_1x failed: " + freetpu_err).c_str());

            std::string cmp_err;
            CHECK_TRUE(ft_res.exec_field_14 == freetpu_parts.exec_field_14, "W8A16 exec_field_14 parity");
            CHECK_TRUE(ft_res.dive_scratch_size == freetpu_parts.dive_scratch_size, "W8A16 dive_scratch_size parity");
            for (int ci = 0; ci < 7; ++ci) {
                const std::string tag = "w8a16 chunk[" + std::to_string(ci) + "]";
                CHECK_TRUE(compare_bytes(tag.c_str(), ft_res.chunks[ci], freetpu_parts.chunks[ci], &cmp_err),
                           cmp_err.c_str());
            }
            CHECK_TRUE(compare_bytes("w8a16 ext0_dive", ft_res.ext0_dive, freetpu_parts.ext0_dive, &cmp_err),
                       cmp_err.c_str());
            CHECK_TRUE(compare_bytes("w8a16 ext2_params", ft_res.ext2_params, freetpu_parts.ext2_params, &cmp_err),
                       cmp_err.c_str());
            CHECK_TRUE(compare_bytes("w8a16 dgc0", ft_res.dgc0, freetpu_dgc0, &cmp_err), cmp_err.c_str());
            CHECK_TRUE(verify_dgc0_inspector_parity(ft_res.dgc0, &cmp_err), cmp_err.c_str());
            ++w8a16_count;
        }
    }
    std::printf("PASS [4/7]: %zu/%zu W8A16/BF16 shapes bit-exact vs libfreetpu (0 byte diffs)\n",
                w8a16_count, w8a16_count);

    // -------------------------------------------------------------------------
    // 5. Mode-A zero-overhead (+0 B) fused SiLU & GELU epilogues (standard,
    //    decoupled asymmetric zp, lt_1x*, lt_64x*) + 256-codeword Horner parity.
    // -------------------------------------------------------------------------
    struct FusionCase {
        uint32_t m;
        uint32_t k;
        uint32_t n;
        freetile::EpilogueActivation act;
        float s_out;
        int32_t zp_out;
        float s_mid;
        int32_t zp_mid;
    };
    const std::vector<FusionCase> fusion_cases = {
        {1, 16, 16, freetile::EpilogueActivation::SILU, 0.0625f, 0, 0.0f, 0},
        {1, 16, 16, freetile::EpilogueActivation::GELU, 0.0625f, 0, 0.0f, 0},
        {4, 32, 32, freetile::EpilogueActivation::SILU, 0.05f, -112, 0.0f, 0},
        {4, 32, 32, freetile::EpilogueActivation::GELU, 0.04f, -116, 0.0f, 0},
        {1, 16, 16, freetile::EpilogueActivation::SILU, 0.03125f, -112, 0.0625f, 0},
        {1, 16, 16, freetile::EpilogueActivation::GELU, 0.03125f, -116, 0.0625f, 8},
        {1, 576, 1536, freetile::EpilogueActivation::SILU, 0.0625f, 0, 0.0f, 0},
        {1, 1024, 1024, freetile::EpilogueActivation::GELU, 0.0625f, -64, 0.0f, 0},
        {64, 576, 576, freetile::EpilogueActivation::SILU, 0.0625f, 0, 0.0f, 0},
        {64, 576, 576, freetile::EpilogueActivation::GELU, 0.05f, -100, 0.0f, 0},
    };
    uint8_t all_u_mid[256];
    for (int i = 0; i < 256; ++i) all_u_mid[i] = static_cast<uint8_t>(i);

    for (size_t i = 0; i < fusion_cases.size(); ++i) {
        const auto& fc = fusion_cases[i];
        const auto weights = make_weights(fc.n, fc.k, static_cast<uint32_t>(500u + i));
        const auto bias = make_bias(fc.n, static_cast<uint32_t>(600u + i));

        freetile::TileKernel kernel;
        std::string plan_err;
        CHECK_TRUE(freetile::plan_buenos_matmul_kernel(
                       fc.m, fc.k, fc.n, freetile::QuantFormat::Q8_0,
                       freetile::DType::S8, freetile::DType::S8, fc.act, &kernel, &plan_err),
                   ("plan_buenos_matmul_kernel fusion failed: " + plan_err).c_str());

        freetile::BuenosEmitOptions opts;
        opts.mode = freetile::BuenosKernelMode::W8A8_INT8;
        opts.s_in = 0.03125f;
        opts.zp_in = 0;
        opts.s_w = 0.015625f;
        opts.zp_w = 0;
        opts.s_out = fc.s_out;
        opts.zp_out = fc.zp_out;
        opts.s_mid = fc.s_mid;
        opts.zp_mid = fc.zp_mid;
        opts.weights_nk = weights.data();
        opts.bias_n = bias.data();
        opts.dive_interp = dummy_interp.data();
        opts.dive_interp_size = dummy_interp.size();

        const freetile::BuenosEmitResult ft_res = freetile::emit_buenos_kernel(kernel, opts);
        const float lsb_bound = (fc.s_out >= 0.0625f) ? 0.035f : 0.25f;
        if (!(ft_res.mode_a_max_lsb_err >= 0.0f && ft_res.mode_a_max_lsb_err < lsb_bound)) {
            std::fprintf(stderr, "FAIL fusion[%zu] (%ux%ux%u s_out=%g zp_out=%d): mode_a_max_lsb_err=%g (bound=%g)\n",
                         i, fc.m, fc.k, fc.n, fc.s_out, fc.zp_out, ft_res.mode_a_max_lsb_err, lsb_bound);
            return 1;
        }

        // Compare against libfreetpu. For decoupled (s_mid > 0), synthesize base NONE
        // with (s_mid, zp_mid) and apply ob::apply_mode_a_fusion_c5 identically.
        freetpu_gemm_desc_t desc{};
        desc.m_dim = fc.m;
        desc.k_dim = fc.k;
        desc.n_dim = fc.n;
        desc.weights_nk = weights.data();
        desc.bias_n = bias.data();
        desc.s_in = 0.03125f;
        desc.zp_in = 0;
        desc.s_w = 0.015625f;
        desc.zp_w = 0;
        desc.s_out = (fc.s_mid > 0.0f) ? fc.s_mid : fc.s_out;
        desc.zp_out = (fc.s_mid > 0.0f) ? fc.zp_mid : fc.zp_out;
        desc.activation = (fc.s_mid > 0.0f) ? static_cast<uint32_t>(FREETPU_ACT_NONE) : to_ob_act(fc.act);

        ob::GemmSynthResult freetpu_parts;
        std::string freetpu_err;
        CHECK_TRUE(ob::synthesize_gemm_parts(desc, &freetpu_parts, &freetpu_err) == FREETPU_OK,
                   ("ob::synthesize_gemm_parts fusion failed: " + freetpu_err).c_str());

        if (fc.s_mid > 0.0f) {
            float freetpu_err_lsb = 0.0f;
            CHECK_TRUE(ob::apply_mode_a_fusion_c5(&freetpu_parts.chunks[5], to_ob_act(fc.act),
                                                  fc.s_mid, fc.zp_mid, fc.s_out, fc.zp_out,
                                                  &freetpu_err_lsb, &freetpu_err) == FREETPU_OK,
                       ("ob::apply_mode_a_fusion_c5 failed: " + freetpu_err).c_str());
            // Rebuild ext0_dive? In decoupled test verify chunk[5] & simulator parity directly.
            std::string cmp_err;
            CHECK_TRUE(compare_bytes("decoupled fusion chunk[5]", ft_res.chunks[5], freetpu_parts.chunks[5], &cmp_err),
                       cmp_err.c_str());
            CHECK_TRUE(std::fabs(ft_res.mode_a_max_lsb_err - freetpu_err_lsb) < 1e-6f,
                       "decoupled mode_a_max_lsb_err exact match");
        } else {
            std::vector<uint8_t> freetpu_dgc0;
            CHECK_TRUE(ob::build_dgc0_from_parts(desc, freetpu_parts, dummy_interp.data(), dummy_interp.size(),
                                                 &freetpu_dgc0, &freetpu_err) == FREETPU_OK,
                       ("ob::build_dgc0_from_parts fusion failed: " + freetpu_err).c_str());
            std::string cmp_err;
            for (int ci = 0; ci < 7; ++ci) {
                const std::string tag = "fusion chunk[" + std::to_string(ci) + "]";
                CHECK_TRUE(compare_bytes(tag.c_str(), ft_res.chunks[ci], freetpu_parts.chunks[ci], &cmp_err),
                           cmp_err.c_str());
            }
            CHECK_TRUE(compare_bytes("fusion ext0_dive", ft_res.ext0_dive, freetpu_parts.ext0_dive, &cmp_err),
                       cmp_err.c_str());
            CHECK_TRUE(compare_bytes("fusion dgc0", ft_res.dgc0, freetpu_dgc0, &cmp_err), cmp_err.c_str());
        }

        // 256-codeword exact Horner simulator parity.
        int8_t ft_sim[256];
        int8_t freetpu_sim[256];
        std::string sim_err;
        CHECK_TRUE(freetile::buenos_simulate_c5_mode_a_fused(ft_res.chunks[5], all_u_mid, 256, ft_sim, &sim_err),
                   ("buenos_simulate_c5_mode_a_fused failed: " + sim_err).c_str());
        CHECK_TRUE(ob::simulate_c5_mode_a_fused(freetpu_parts.chunks[5], all_u_mid, 256, freetpu_sim, &freetpu_err) == FREETPU_OK,
                   ("ob::simulate_c5_mode_a_fused failed: " + freetpu_err).c_str());
        CHECK_TRUE(std::memcmp(ft_sim, freetpu_sim, 256) == 0,
                   "256-codeword Horner simulator matches libfreetpu byte-for-byte");
    }
    std::printf("PASS [5/7]: %zu/%zu Mode-A fused SiLU/GELU epilogues + 256-codeword Horner parity bit-exact\n",
                fusion_cases.size(), fusion_cases.size());

    // -------------------------------------------------------------------------
    // 6. W8A8_DYN_WEIGHTS 2-input 0-param DGC0 bit-exact parity.
    // -------------------------------------------------------------------------
    const std::vector<std::array<uint32_t, 3>> dyn_shapes = {
        {1u, 16u, 16u}, {4u, 32u, 32u}, {8u, 64u, 64u}, {1u, 1024u, 1024u}, {64u, 576u, 576u},
    };
    for (size_t i = 0; i < dyn_shapes.size(); ++i) {
        const uint32_t m = dyn_shapes[i][0];
        const uint32_t k = dyn_shapes[i][1];
        const uint32_t n = dyn_shapes[i][2];
        freetile::TileKernel kernel;
        std::string plan_err;
        CHECK_TRUE(freetile::plan_buenos_matmul_kernel(
                       m, k, n, freetile::QuantFormat::Q8_0,
                       freetile::DType::S8, freetile::DType::S8,
                       freetile::EpilogueActivation::NONE, &kernel, &plan_err),
                   ("plan_buenos_matmul_kernel dyn failed: " + plan_err).c_str());

        freetile::BuenosEmitOptions opts;
        opts.mode = freetile::BuenosKernelMode::W8A8_DYN_WEIGHTS;
        opts.s_in = 0.03125f;
        opts.s_w = 0.015625f;
        opts.s_out = 0.0625f;
        opts.dive_interp = dummy_interp.data();
        opts.dive_interp_size = dummy_interp.size();
        const freetile::BuenosEmitResult ft_res = freetile::emit_buenos_kernel(kernel, opts);

        freetpu_gemm_desc_t desc{};
        desc.m_dim = m;
        desc.k_dim = k;
        desc.n_dim = n;
        desc.s_in = 0.03125f;
        desc.s_w = 0.015625f;
        desc.s_out = 0.0625f;
        desc.activation = FREETPU_ACT_NONE;
        std::vector<uint8_t> freetpu_dgc0;
        uint32_t freetpu_ext2_bytes = 0;
        std::string freetpu_err;
        CHECK_TRUE(ob::build_dgc0_dyn_weights(desc, dummy_interp.data(), dummy_interp.size(),
                                              &freetpu_dgc0, &freetpu_ext2_bytes, &freetpu_err) == FREETPU_OK,
                   ("ob::build_dgc0_dyn_weights failed: " + freetpu_err).c_str());

        std::string cmp_err;
        CHECK_TRUE(ft_res.ext2_bytes == freetpu_ext2_bytes, "dyn_weights ext2_bytes parity");
        CHECK_TRUE(ft_res.ext2_params.empty(), "dyn_weights has empty embedded ext2_params");
        CHECK_TRUE(compare_bytes("dyn_weights dgc0", ft_res.dgc0, freetpu_dgc0, &cmp_err), cmp_err.c_str());
        CHECK_TRUE(verify_dgc0_inspector_parity(ft_res.dgc0, &cmp_err), cmp_err.c_str());
    }
    std::printf("PASS [6/7]: %zu/%zu W8A8_DYN_WEIGHTS 2-input DGC0 executables bit-exact vs libfreetpu\n",
                dyn_shapes.size(), dyn_shapes.size());

    // -------------------------------------------------------------------------
    // 7. Pre-packed params, weight-packing helpers & error handling parity.
    // -------------------------------------------------------------------------
    {
        const auto w = make_weights(32, 64, 777u);
        const auto b = make_bias(32, 778u);
        const auto ft_p = freetile::buenos_pack_ext2(32, 64, w.data(), b.data(), true);
        const auto freetpu_p = ob::pack_ext2_for_tile(32, 64, w.data(), b.data());
        std::string cmp_err;
        CHECK_TRUE(compare_bytes("pack_ext2", ft_p, freetpu_p, &cmp_err), cmp_err.c_str());

        const auto w64 = make_weights(576, 576, 779u);
        const auto b64 = make_bias(576, 780u);
        const auto ft_p64 = freetile::buenos_pack_ext2_lt_64x(576, 576, w64.data(), b64.data());
        const auto freetpu_p64 = ob::pack_ext2_for_lt_64x(576, 576, w64.data(), b64.data());
        CHECK_TRUE(compare_bytes("pack_ext2_lt_64x", ft_p64, freetpu_p64, &cmp_err), cmp_err.c_str());

        const auto w16 = make_weights(512, 512, 781u);
        const auto ft_w16 = freetile::buenos_pack_w8a16_ext2(512, 512, w16.data());
        const auto freetpu_w16 = ob::pack_w8a16_ext2(512, 512, w16.data());
        CHECK_TRUE(compare_bytes("pack_w8a16_ext2", ft_w16, freetpu_w16, &cmp_err), cmp_err.c_str());

        // Pre-packed ext[2] passed directly via opts.packed_params produces identical DGC0.
        freetile::TileKernel k_pre;
        CHECK_TRUE(freetile::plan_buenos_matmul_kernel(
                       4, 64, 32, freetile::QuantFormat::Q8_0,
                       freetile::DType::S8, freetile::DType::S8,
                       freetile::EpilogueActivation::NONE, &k_pre),
                   "plan pre-packed kernel");
        freetile::BuenosEmitOptions o_raw;
        o_raw.weights_nk = w.data();
        o_raw.bias_n = b.data();
        o_raw.dive_interp = dummy_interp.data();
        o_raw.dive_interp_size = dummy_interp.size();
        const auto r_raw = freetile::emit_buenos_kernel(k_pre, o_raw);

        freetile::BuenosEmitOptions o_pre;
        o_pre.packed_params = ft_p.data();
        o_pre.packed_params_bytes = ft_p.size();
        o_pre.dive_interp = dummy_interp.data();
        o_pre.dive_interp_size = dummy_interp.size();
        const auto r_pre = freetile::emit_buenos_kernel(k_pre, o_pre);
        CHECK_TRUE(compare_bytes("prepacked dgc0", r_pre.dgc0, r_raw.dgc0, &cmp_err), cmp_err.c_str());

        // Out-of-envelope shapes must be cleanly rejected identically to libfreetpu.
        const std::array<std::array<uint32_t, 3>, 4> bad_shapes = {{
            {24u, 64u, 48u},
            {48u, 64u, 32u},
            {4u, 128u, 128u},
            {17u, 32u, 12u},
        }};
        for (const auto& bs : bad_shapes) {
            freetile::TileKernel bad_k;
            std::string bad_r;
            CHECK_TRUE(!freetile::plan_buenos_matmul_kernel(
                           bs[0], bs[1], bs[2], freetile::QuantFormat::Q8_0,
                           freetile::DType::S8, freetile::DType::S8,
                           freetile::EpilogueActivation::NONE, &bad_k, &bad_r),
                       "Out-of-envelope shape rejected by plan_buenos_matmul_kernel");
            freetpu_gemm_desc_t bad_desc{};
            bad_desc.m_dim = bs[0];
            bad_desc.k_dim = bs[1];
            bad_desc.n_dim = bs[2];
            bad_desc.s_in = 0.03125f;
            bad_desc.s_w = 0.015625f;
            bad_desc.s_out = 0.0625f;
            ob::GemmSynthResult bad_ob;
            std::string bad_ob_err;
            CHECK_TRUE(ob::synthesize_gemm_parts(bad_desc, &bad_ob, &bad_ob_err) != FREETPU_OK,
                       "Out-of-envelope shape rejected identically by libfreetpu");
        }
    }
    std::printf("PASS [7/12]: weight packers, pre-packed ext[2], and shape rejection parity verified\n");

    // -------------------------------------------------------------------------
    // 8. All 6 silicon-proven 11-chunk chained SwiGLU shapes with distinct
    //    non-PoT scales: 0 byte diffs on all 11 chunks, ext[0], ext[2], DGC0,
    //    ob::freetile_try_emit_swiglu_dgc0 bridge, and exact Horner simulator.
    // -------------------------------------------------------------------------
    {
        struct SwigluCase {
            uint32_t m;
            uint32_t k;
            uint32_t h;
            uint32_t n;
            bool with_bias;
            float s_in;
            float s_wg;
            float s_gate;
            float s_wu;
            float s_up;
            float s_silu;
            float s_prod;
            float s_wd;
            float s_out;
        };
        const std::vector<SwigluCase> swiglu_cases = {
            {1u,  576u,  512u,  576u, true,  0.037f, 0.019f, 0.061f, 0.023f, 0.071f, 0.053f, 0.089f, 0.017f, 0.043f},
            {1u,  576u, 1536u,  576u, true,  0.029f, 0.013f, 0.047f, 0.017f, 0.059f, 0.041f, 0.073f, 0.011f, 0.031f},
            {1u, 1536u,  512u, 1536u, false, 0.033f, 0.021f, 0.067f, 0.019f, 0.079f, 0.067f, 0.097f, 0.023f, 0.057f},
            {1u, 1536u, 1024u, 1536u, true,  0.027f, 0.015f, 0.055f, 0.013f, 0.063f, 0.049f, 0.083f, 0.019f, 0.047f},
            {64u, 576u,  512u,  576u, true,  0.031f, 0.017f, 0.059f, 0.021f, 0.069f, 0.059f, 0.091f, 0.015f, 0.039f},
            {64u, 1536u, 512u, 1536u, false, 0.023f, 0.011f, 0.043f, 0.015f, 0.051f, 0.043f, 0.079f, 0.013f, 0.037f},
        };
        CHECK_TRUE(swiglu_cases.size() == 6u, "SwiGLU parity suite covers all 6 silicon-proven shapes");

        for (size_t i = 0u; i < swiglu_cases.size(); ++i) {
            const auto& sc = swiglu_cases[i];
            CHECK_TRUE(freetile::is_buenos_swiglu_shape(sc.m, sc.k, sc.h, sc.n),
                       "is_buenos_swiglu_shape accepts proven shape");
            CHECK_TRUE(ob::is_swiglu_shape(sc.m, sc.k, sc.h, sc.n),
                       "ob::is_swiglu_shape accepts proven shape");

            const auto wg = make_weights(sc.h, sc.k, static_cast<uint32_t>(800u + 10u * i));
            const auto wu = make_weights(sc.h, sc.k, static_cast<uint32_t>(801u + 10u * i));
            const auto wd = make_weights(sc.n, sc.h, static_cast<uint32_t>(802u + 10u * i));
            const auto bg = sc.with_bias ? make_bias(sc.h, static_cast<uint32_t>(803u + 10u * i)) : std::vector<int32_t>{};
            const auto bu = sc.with_bias ? make_bias(sc.h, static_cast<uint32_t>(804u + 10u * i)) : std::vector<int32_t>{};
            const auto bd = sc.with_bias ? make_bias(sc.n, static_cast<uint32_t>(805u + 10u * i)) : std::vector<int32_t>{};

            freetile::BuenosSwigluDesc ft_desc{};
            ft_desc.m_dim = sc.m;
            ft_desc.k_dim = sc.k;
            ft_desc.h_dim = sc.h;
            ft_desc.n_dim = sc.n;
            ft_desc.wg_hk = wg.data();
            ft_desc.bg_h = sc.with_bias ? bg.data() : nullptr;
            ft_desc.wu_hk = wu.data();
            ft_desc.bu_h = sc.with_bias ? bu.data() : nullptr;
            ft_desc.wd_nh = wd.data();
            ft_desc.bd_n = sc.with_bias ? bd.data() : nullptr;
            ft_desc.s_in = sc.s_in;
            ft_desc.s_wg = sc.s_wg;
            ft_desc.s_gate = sc.s_gate;
            ft_desc.s_wu = sc.s_wu;
            ft_desc.s_up = sc.s_up;
            ft_desc.s_silu = sc.s_silu;
            ft_desc.s_prod = sc.s_prod;
            ft_desc.s_wd = sc.s_wd;
            ft_desc.s_out = sc.s_out;
            ft_desc.dive_interp = dummy_interp.data();
            ft_desc.dive_interp_size = dummy_interp.size();

            freetile::BuenosSwigluResult ft_res{};
            std::string ft_err;
            CHECK_TRUE(freetile::try_emit_buenos_swiglu(ft_desc, &ft_res, &ft_err),
                       ("try_emit_buenos_swiglu failed: " + ft_err).c_str());

            // Also verify throwing wrapper returns bit-identical DGC0.
            const freetile::BuenosSwigluResult ft_throw_res = freetile::emit_buenos_swiglu(ft_desc);
            std::string cmp_err;
            CHECK_TRUE(compare_bytes("swiglu throw wrapper dgc0", ft_throw_res.dgc0, ft_res.dgc0, &cmp_err),
                       cmp_err.c_str());

            // Legacy freetpu_gemm_emitter oracle.
            freetpu_swiglu_int8_desc_t freetpu_desc{};
            freetpu_desc.m_dim = sc.m;
            freetpu_desc.k_dim = sc.k;
            freetpu_desc.h_dim = sc.h;
            freetpu_desc.n_dim = sc.n;
            freetpu_desc.wg_hk = wg.data();
            freetpu_desc.bg_h = sc.with_bias ? bg.data() : nullptr;
            freetpu_desc.wu_hk = wu.data();
            freetpu_desc.bu_h = sc.with_bias ? bu.data() : nullptr;
            freetpu_desc.wd_nh = wd.data();
            freetpu_desc.bd_n = sc.with_bias ? bd.data() : nullptr;
            freetpu_desc.s_in = sc.s_in;
            freetpu_desc.s_wg = sc.s_wg;
            freetpu_desc.s_gate = sc.s_gate;
            freetpu_desc.s_wu = sc.s_wu;
            freetpu_desc.s_up = sc.s_up;
            freetpu_desc.s_silu = sc.s_silu;
            freetpu_desc.s_prod = sc.s_prod;
            freetpu_desc.s_wd = sc.s_wd;
            freetpu_desc.s_out = sc.s_out;

            ob::SwigluSynthResult freetpu_parts{};
            std::vector<uint8_t> freetpu_dgc0;
            std::string freetpu_err;
            CHECK_TRUE(ob::build_swiglu_dgc0(freetpu_desc, dummy_interp.data(), dummy_interp.size(),
                                             &freetpu_dgc0, &freetpu_parts, &freetpu_err) == FREETPU_OK,
                       ("ob::build_swiglu_dgc0 failed: " + freetpu_err).c_str());

            CHECK_TRUE(ft_res.exec_field_14 == freetpu_parts.exec_field_14, "SwiGLU exec_field_14 parity");
            CHECK_TRUE(ft_res.dive_scratch_size == freetpu_parts.dive_scratch_size, "SwiGLU dive_scratch_size parity");
            CHECK_TRUE(ft_res.ext2_bytes == freetpu_parts.ext2_params.size(), "SwiGLU ext2_bytes parity");
            for (int ci = 0; ci < 11; ++ci) {
                const std::string tag = "swiglu[" + std::to_string(i) + "] chunk[" + std::to_string(ci) + "]";
                CHECK_TRUE(compare_bytes(tag.c_str(), ft_res.chunks[ci], freetpu_parts.chunks[ci], &cmp_err),
                           cmp_err.c_str());
            }
            CHECK_TRUE(compare_bytes("swiglu ext0_dive", ft_res.ext0_dive, freetpu_parts.ext0_dive, &cmp_err),
                       cmp_err.c_str());
            CHECK_TRUE(compare_bytes("swiglu ext2_params", ft_res.ext2_params, freetpu_parts.ext2_params, &cmp_err),
                       cmp_err.c_str());
            CHECK_TRUE(compare_bytes("swiglu dgc0", ft_res.dgc0, freetpu_dgc0, &cmp_err), cmp_err.c_str());
            CHECK_TRUE(verify_dgc0_inspector_parity(ft_res.dgc0, &cmp_err), cmp_err.c_str());

            // Bridge parity via libfreetpu/src/freetpu_freetile_bridge.cpp (0 byte diffs vs legacy).
            std::vector<uint8_t> bridge_dgc0;
            std::string bridge_err;
            CHECK_TRUE(ob::freetile_try_emit_swiglu_dgc0(freetpu_desc, dummy_interp.data(), dummy_interp.size(),
                                                         &bridge_dgc0, &bridge_err) == FREETPU_OK,
                       ("ob::freetile_try_emit_swiglu_dgc0 failed: " + bridge_err).c_str());
            CHECK_TRUE(compare_bytes("swiglu bridge dgc0", bridge_dgc0, freetpu_dgc0, &cmp_err), cmp_err.c_str());

            // Exact FP32-RNE Horner SwiGLU simulator parity (0 byte diffs vs ob::simulate_swiglu_hw_exact).
            const auto x_in = make_weights(sc.m, sc.k, static_cast<uint32_t>(900u + i));
            std::vector<int8_t> ft_y(static_cast<size_t>(sc.m) * sc.n, 0);
            std::vector<int8_t> freetpu_y(static_cast<size_t>(sc.m) * sc.n, 0);
            CHECK_TRUE(freetile::buenos_simulate_swiglu_exact(x_in.data(), ft_desc, ft_y.data(), &ft_err),
                       ("buenos_simulate_swiglu_exact failed: " + ft_err).c_str());
            ob::simulate_swiglu_hw_exact(x_in.data(), freetpu_desc, freetpu_y.data());
            CHECK_TRUE(ft_y == freetpu_y, "SwiGLU exact Horner simulator matches libfreetpu byte-for-byte");
        }

        // Negative validation checks (bad shape, non-positive / NaN scale).
        freetile::BuenosSwigluDesc bad_sw{};
        bad_sw.m_dim = 1u;
        bad_sw.k_dim = 512u;
        bad_sw.h_dim = 512u;
        bad_sw.n_dim = 512u;
        bad_sw.s_in = bad_sw.s_wg = bad_sw.s_gate = bad_sw.s_wu = bad_sw.s_up =
            bad_sw.s_silu = bad_sw.s_prod = bad_sw.s_wd = bad_sw.s_out = 0.05f;
        freetile::BuenosSwigluResult bad_res{};
        std::string bad_err;
        CHECK_TRUE(!freetile::try_emit_buenos_swiglu(bad_sw, &bad_res, &bad_err),
                   "Unsupported SwiGLU shape rejected cleanly");
        bad_sw.k_dim = 576u;
        bad_sw.n_dim = 576u;
        bad_sw.s_silu = std::numeric_limits<float>::quiet_NaN();
        CHECK_TRUE(!freetile::try_emit_buenos_swiglu(bad_sw, &bad_res, &bad_err),
                   "NaN SwiGLU scale rejected cleanly");
    }
    std::printf("PASS [8/13]: 6/6 11-chunk chained SwiGLU shapes + bridge + Horner simulator bit-exact (0 byte diffs)\n");

    // -------------------------------------------------------------------------
    // 9. Extended W8A16(FP16) emitter: M=1 K=576 / N=576 (SmolLM2-135M) AND
    //    M=64 batched prefill W8A16_PT_64X (64x576x576, 64x1536x1536, etc.).
    //    Verifies exact [N/32, K/2, 32, 2] w^0x80 pack parity vs libfreetpu,
    //    DIVE dt=7 FP32 I/O sizes, 0x980 u32[16]=0x2020_0000, CSR 0x56=0x26,
    //    Core-0 narrow SRAM <= 786,432 B, silicon_verified=false flag, and
    //    ob::freetile_try_emit_w8a16_64x_dgc0 bridge.
    // -------------------------------------------------------------------------
    {
        auto contains_u32_le = [](const std::vector<uint8_t>& buf, uint32_t needle) -> bool {
            for (size_t i = 0u; i + 4u <= buf.size(); i += 4u) {
                uint32_t v = 0u;
                std::memcpy(&v, buf.data() + i, 4u);
                if (v == needle) return true;
            }
            return false;
        };

        // 9a. M=1 K=576 / N=576 W8A16_PT_1X shapes (SmolLM2-135M).
        const std::vector<std::pair<uint32_t, uint32_t>> w8a16_576_shapes = {
            {576u, 576u}, {576u, 512u}, {576u, 1536u}, {1536u, 576u}, {576u, 2048u},
        };
        for (size_t i = 0u; i < w8a16_576_shapes.size(); ++i) {
            const uint32_t k = w8a16_576_shapes[i].first;
            const uint32_t n = w8a16_576_shapes[i].second;
            const auto weights = make_weights(n, k, static_cast<uint32_t>(1000u + i));

            freetile::TileKernel kern;
            std::string plan_err;
            CHECK_TRUE(freetile::plan_buenos_matmul_kernel(
                           1, k, n, freetile::QuantFormat::Q8_0,
                           freetile::DType::F16, freetile::DType::F32,
                           freetile::EpilogueActivation::NONE, &kern, &plan_err),
                       ("plan W8A16 K=576 failed: " + plan_err).c_str());

            freetile::BuenosEmitOptions opts;
            opts.mode = freetile::BuenosKernelMode::AUTO;
            opts.w8a16_pt_scale = 1.0f;
            opts.weights_nk = weights.data();
            opts.dive_interp = dummy_interp.data();
            opts.dive_interp_size = dummy_interp.size();

            const freetile::BuenosEmitResult res = freetile::emit_buenos_kernel(kern, opts);
            CHECK_TRUE(res.resolved_mode == freetile::BuenosKernelMode::W8A16_PT_1X,
                       "AUTO selects W8A16_PT_1X for M=1 K=576/N=576");
            CHECK_TRUE(!res.silicon_verified,
                       "K=576/N=576 W8A16_PT_1X marked silicon_verified=false until live rango proof");
            CHECK_TRUE(res.ext2_bytes == n * k, "W8A16 K=576 ext2_bytes == N*K (no scales tail)");

            // Exact [N/32, K/2, 32, 2] w^0x80 weight pack parity vs libfreetpu.
            const auto freetpu_w16 = ob::pack_w8a16_ext2(n, k, weights.data());
            std::string cmp_err;
            CHECK_TRUE(compare_bytes("w8a16 576 ext2 pack", res.ext2_params, freetpu_w16, &cmp_err), cmp_err.c_str());
            // Verify HibDma 1:2 u8->FP16 marker (0x2020_0000) in chunk[5].
            CHECK_TRUE(contains_u32_le(res.chunks[5], 0x20200000u),
                       "W8A16 K=576 chunk[5] contains 0x980 u32[16]=0x2020_0000");
            // Verify DGC0 container + DIVE dt=7 FP32 I/O sizes match ob::parse_dgc0_buffer.
            CHECK_TRUE(!res.dgc0.empty() && (res.dgc0.size() % 64u) == 0u, "W8A16 K=576 DGC0 64B aligned");
            CHECK_TRUE(verify_dgc0_inspector_parity(res.dgc0, &cmp_err), cmp_err.c_str());
            freetile::BuenosDgc0Summary sum{};
            CHECK_TRUE(freetile::inspect_buenos_dgc0(res.dgc0.data(), res.dgc0.size(), &sum, &cmp_err),
                       cmp_err.c_str());
            CHECK_TRUE(sum.input_sizes.size() == 1u && sum.input_sizes[0] == static_cast<uint64_t>(4u * k),
                       "W8A16 K=576 FP32 input size == 4*K");
            CHECK_TRUE(sum.output_sizes.size() == 1u && sum.output_sizes[0] == static_cast<uint64_t>(4u * n),
                       "W8A16 K=576 FP32 output size == 4*N");
            CHECK_TRUE(sum.has_params && sum.ext2_size == static_cast<uint64_t>(n) * k,
                       "W8A16 K=576 DGC0 ext2_size == N*K");

            // Bridge emits identical DGC0 for K=576 via freetile_try_emit_w8a16_dgc0.
            std::vector<uint8_t> br_dgc0;
            std::string br_err;
            CHECK_TRUE(ob::freetile_try_emit_w8a16_dgc0(
                           k, n, 1.0f, weights.data(), dummy_interp.data(), dummy_interp.size(),
                           &br_dgc0, &br_err) == FREETPU_OK,
                       ("ob::freetile_try_emit_w8a16_dgc0 K=576 failed: " + br_err).c_str());
            CHECK_TRUE(compare_bytes("w8a16 576 bridge dgc0", br_dgc0, res.dgc0, &cmp_err), cmp_err.c_str());
        }

        // 9b. M=64 batched prefill W8A16_PT_64X shapes (7-chunk PT, FP32 accum, zero FP16 mid overflow).
        const std::vector<std::pair<uint32_t, uint32_t>> w8a16_64x_shapes = {
            {512u, 512u}, {576u, 576u}, {576u, 1536u}, {1024u, 1024u}, {1536u, 576u}, {1536u, 1536u},
        };
        constexpr uint32_t kBuenosNarrowSramBytes = 786432u;  // 768 KiB
        for (size_t i = 0u; i < w8a16_64x_shapes.size(); ++i) {
            const uint32_t k = w8a16_64x_shapes[i].first;
            const uint32_t n = w8a16_64x_shapes[i].second;
            const uint32_t core0_sram = 128u * k + 256u * n;
            CHECK_TRUE(core0_sram <= kBuenosNarrowSramBytes,
                       "W8A16_PT_64X Core-0 narrow SRAM fits within 768 KiB ceiling");
            const auto weights = make_weights(n, k, static_cast<uint32_t>(1100u + i));

            freetile::TileKernel kern;
            std::string plan_err;
            CHECK_TRUE(freetile::plan_buenos_matmul_kernel(
                           64, k, n, freetile::QuantFormat::Q8_0,
                           freetile::DType::F16, freetile::DType::F32,
                           freetile::EpilogueActivation::NONE, &kern, &plan_err),
                       ("plan W8A16_PT_64X failed: " + plan_err).c_str());

            freetile::BuenosEmitOptions opts;
            opts.mode = freetile::BuenosKernelMode::AUTO;
            opts.w8a16_pt_scale = 1.0f;
            opts.weights_nk = weights.data();
            opts.dive_interp = dummy_interp.data();
            opts.dive_interp_size = dummy_interp.size();

            const freetile::BuenosEmitResult res = freetile::emit_buenos_kernel(kern, opts);
            CHECK_TRUE(res.resolved_mode == freetile::BuenosKernelMode::W8A16_PT_64X,
                       "AUTO selects W8A16_PT_64X for M=64 FP16->FP32");
            CHECK_TRUE(std::strcmp(freetile::buenos_kernel_mode_name(res.resolved_mode), "w8a16_pt_64x") == 0,
                       "buenos_kernel_mode_name(W8A16_PT_64X) == w8a16_pt_64x");
            CHECK_TRUE(!res.silicon_verified,
                       "W8A16_PT_64X marked silicon_verified=false until live rango proof");
            CHECK_TRUE(res.ext2_bytes == n * k, "W8A16_PT_64X ext2_bytes == N*K (7-chunk PT, no scales tail)");

            // Exact [N/32, K/2, 32, 2] w^0x80 weight pack parity vs libfreetpu.
            const auto freetpu_w16 = ob::pack_w8a16_ext2(n, k, weights.data());
            std::string cmp_err;
            CHECK_TRUE(compare_bytes("w8a16 64x ext2 pack", res.ext2_params, freetpu_w16, &cmp_err), cmp_err.c_str());
            // Verify CSR 0x56 = 0x26 encoded as ((0x26 << 7) | 0x56) = 0x1356 in chunk[3].
            CHECK_TRUE(contains_u32_le(res.chunks[3], (0x26u << 7u) | 0x56u),
                       "W8A16_PT_64X chunk[3] encodes CSR 0x56=0x26 (FP32 accum, zero FP16 mid)");
            // Verify HibDma 1:2 u8->FP16 marker (0x2020_0000) in chunk[5].
            CHECK_TRUE(contains_u32_le(res.chunks[5], 0x20200000u),
                       "W8A16_PT_64X chunk[5] contains 0x980 u32[16]=0x2020_0000");
            // Verify DGC0 container + DIVE dt=7 FP32 I/O sizes match ob::parse_dgc0_buffer.
            CHECK_TRUE(!res.dgc0.empty() && (res.dgc0.size() % 64u) == 0u, "W8A16_PT_64X DGC0 64B aligned");
            CHECK_TRUE(verify_dgc0_inspector_parity(res.dgc0, &cmp_err), cmp_err.c_str());
            freetile::BuenosDgc0Summary sum{};
            CHECK_TRUE(freetile::inspect_buenos_dgc0(res.dgc0.data(), res.dgc0.size(), &sum, &cmp_err),
                       cmp_err.c_str());
            CHECK_TRUE(sum.input_sizes.size() == 1u && sum.input_sizes[0] == static_cast<uint64_t>(256u * k),
                       "W8A16_PT_64X FP32 input size == 64*K*4");
            CHECK_TRUE(sum.output_sizes.size() == 1u && sum.output_sizes[0] == static_cast<uint64_t>(256u * n),
                       "W8A16_PT_64X FP32 output size == 64*N*4");
            CHECK_TRUE(sum.has_params && sum.ext2_size == static_cast<uint64_t>(n) * k,
                       "W8A16_PT_64X DGC0 ext2_size == N*K");

            // Bridge emits identical DGC0 for M=64 via freetile_try_emit_w8a16_64x_dgc0.
            std::vector<uint8_t> br_dgc0;
            std::string br_err;
            CHECK_TRUE(ob::freetile_try_emit_w8a16_64x_dgc0(
                           k, n, 1.0f, weights.data(), dummy_interp.data(), dummy_interp.size(),
                           &br_dgc0, &br_err) == FREETPU_OK,
                       ("ob::freetile_try_emit_w8a16_64x_dgc0 failed: " + br_err).c_str());
            CHECK_TRUE(compare_bytes("w8a16 64x bridge dgc0", br_dgc0, res.dgc0, &cmp_err), cmp_err.c_str());
        }

        // M=64 with K=2048 or N=2048 must be rejected (exceeds Core-0 narrow SRAM headroom).
        CHECK_TRUE(!freetile::is_buenos_w8a16_64x_shape(64u, 2048u, 2048u),
                   "W8A16_PT_64X rejects 64x2048x2048 (768 KiB SRAM ceiling guard)");
    }
    std::printf("PASS [9/13]: W8A16 K=576/N=576 (5 shapes) + W8A16_PT_64X (6 shapes) structural/DIVE/pack parity verified\n");

    // -------------------------------------------------------------------------
    // 10. Selective Mixed-Precision Auto Policy (buenos_should_prefer_w8a16).
    // -------------------------------------------------------------------------
    {
        freetile::BuenosW8A16PolicyDecision dec{};

        // Bulk middle-layer Q_PROJ M=1 stays W8A8 (retains 27.96 GB/s fast decode).
        freetile::BuenosW8A16PolicyInput q_mid{};
        q_mid.m = 1u; q_mid.k = 1536u; q_mid.n = 1536u;
        q_mid.role = freetile::BuenosProjectionRole::Q_PROJ;
        q_mid.layer_index = 12; q_mid.total_layers = 28;
        q_mid.weight_quant = freetile::QuantFormat::Q4_K;
        q_mid.act_crest_factor = 6.5f;
        CHECK_TRUE(!freetile::buenos_should_prefer_w8a16(q_mid, &dec),
                   "Middle-layer Q4_K Q_PROJ keeps W8A8 fast decode");
        CHECK_TRUE(dec.recommended_mode == freetile::BuenosKernelMode::W8A8_INT8,
                   "Middle-layer Q_PROJ recommends W8A8_INT8");

        // lm_head -> W8A16_PT_1X.
        freetile::BuenosW8A16PolicyInput lm_head = q_mid;
        lm_head.role = freetile::BuenosProjectionRole::LM_HEAD;
        lm_head.layer_index = -1;
        CHECK_TRUE(freetile::buenos_should_prefer_w8a16(lm_head, &dec),
                   "lm_head routes to W8A16");
        CHECK_TRUE(dec.recommended_mode == freetile::BuenosKernelMode::W8A16_PT_1X &&
                   std::strcmp(dec.reason, "lm_head") == 0,
                   "lm_head policy reason & mode");

        // down_proj (M=64 prefill, last layer) -> W8A16_PT_64X.
        freetile::BuenosW8A16PolicyInput down_64 = q_mid;
        down_64.m = 64u;
        down_64.role = freetile::BuenosProjectionRole::DOWN_PROJ;
        down_64.layer_index = 27; down_64.total_layers = 28;
        CHECK_TRUE(freetile::buenos_should_prefer_w8a16(down_64, &dec),
                   "M=64 down_proj routes to W8A16_PT_64X");
        CHECK_TRUE(dec.recommended_mode == freetile::BuenosKernelMode::W8A16_PT_64X &&
                   std::strcmp(dec.reason, "down_proj_early_or_late") == 0,
                   "M=64 late down_proj reason & mode");

        // Layer 0 and Layer 1 early-layer guard (K=576 SmolLM2).
        freetile::BuenosW8A16PolicyInput l0 = q_mid;
        l0.k = 576u; l0.n = 576u; l0.layer_index = 0;
        CHECK_TRUE(freetile::buenos_should_prefer_w8a16(l0, &dec) &&
                   std::strcmp(dec.reason, "early_layer_0_1") == 0,
                   "Layer 0 SmolLM2 K=576 routes to W8A16");
        l0.layer_index = 1;
        CHECK_TRUE(freetile::buenos_should_prefer_w8a16(l0, &dec) &&
                   std::strcmp(dec.reason, "early_layer_0_1") == 0,
                   "Layer 1 SmolLM2 K=576 routes to W8A16");

        // Q6_K sensitive tensor (e.g. v_proj in Q4_K_M GGUF).
        freetile::BuenosW8A16PolicyInput q6k = q_mid;
        q6k.role = freetile::BuenosProjectionRole::V_PROJ;
        q6k.weight_quant = freetile::QuantFormat::Q6_K;
        CHECK_TRUE(freetile::buenos_should_prefer_w8a16(q6k, &dec) &&
                   std::strcmp(dec.reason, "q6_k_sensitive_tensor") == 0,
                   "Q6_K tensor routes to W8A16");

        // Outlier crest guard (Qwen2.5 36.7x activation sink) + FP16 prescale flag (> 32768).
        freetile::BuenosW8A16PolicyInput crest = q_mid;
        crest.act_crest_factor = 36.7f;
        crest.act_absmax = 40000.0f;
        CHECK_TRUE(freetile::buenos_should_prefer_w8a16(crest, &dec) &&
                   std::strcmp(dec.reason, "outlier_crest_guard") == 0 &&
                   dec.needs_fp16_prescale,
                   "Outlier crest >= 16.0 routes to W8A16 and flags FP16 prescale > 32768");

        // Unsupported shape or fused activation never routes to W8A16.
        freetile::BuenosW8A16PolicyInput bad_act = lm_head;
        bad_act.activation = freetile::EpilogueActivation::SILU;
        CHECK_TRUE(!freetile::buenos_should_prefer_w8a16(bad_act, &dec),
                   "Fused activation stays on W8A8 Mode-A");
        freetile::BuenosW8A16PolicyInput bad_sh = lm_head;
        bad_sh.m = 8u; bad_sh.k = 64u; bad_sh.n = 64u;
        CHECK_TRUE(!freetile::buenos_should_prefer_w8a16(bad_sh, &dec),
                   "Unsupported W8A16 shape stays on W8A8");
    }
    std::printf("PASS [10/13]: buenos_should_prefer_w8a16 selective mixed-precision policy verified\n");

    // -------------------------------------------------------------------------
    // 11. Profile-parameterized packet encoders vs. libfreetpu (Tensor G5 + Tensor G6)
    // -------------------------------------------------------------------------
    {
        uint32_t compared = 0u;
        std::string pkt_err;
        const struct {
            freetpu_target_t target;
            uint32_t m, k, n;
        } int8_cases[] = {
            {FREETPU_TARGET_BUENOS_A0, 1u, 32u, 32u},   {FREETPU_TARGET_BUENOS_A0, 1u, 64u, 64u},
            {FREETPU_TARGET_BUENOS_A0, 4u, 128u, 64u},  {FREETPU_TARGET_BUENOS_A0, 8u, 64u, 32u},
            {FREETPU_TARGET_MALIBU, 1u, 64u, 64u},      {FREETPU_TARGET_MALIBU, 1u, 128u, 128u},
            {FREETPU_TARGET_MALIBU, 1u, 512u, 512u},
        };
        for (const auto& tc : int8_cases) {
            const std::vector<int8_t> w = make_weights(tc.n, tc.k, 7u);
            freetpu_gemm_desc_t desc{};
            desc.m_dim = tc.m;
            desc.k_dim = tc.k;
            desc.n_dim = tc.n;
            desc.s_in = 0.02f;
            desc.s_w = 0.01f;
            desc.s_out = 0.05f;
            desc.weights_nk = w.data();
            ob::GemmSynthResult parts;
            CHECK_TRUE(ob::synthesize_gemm_parts(desc, &parts, &pkt_err, tc.target) == FREETPU_OK,
                       ("packet parity INT8 synthesis: " + pkt_err).c_str());
            const bool g6 = tc.target == FREETPU_TARGET_MALIBU;
            CHECK_TRUE(check_gemm_packets(g6 ? freetile::santafe_a0_packet_profile()
                                             : freetile::buenos_a0_packet_profile(),
                                          parts.chunks, tc.m, tc.m * tc.k,
                                          static_cast<uint32_t>(parts.ext2_params.size()),
                                          tc.m * tc.n, &compared, &pkt_err),
                       (pkt_err + " for INT8 " + std::to_string(tc.m) + "x" + std::to_string(tc.k) +
                        "x" + std::to_string(tc.n)).c_str());
        }
        for (uint32_t k : {512u, 1024u, 1536u, 2048u}) {
            for (uint32_t n : {512u, 1024u, 1536u, 2048u}) {
                const std::vector<int8_t> w = make_weights(n, k, 11u);
                ob::GemmSynthResult parts;
                CHECK_TRUE(ob::synthesize_w8a16_pt_1x_parts(k, n, 0.01f, w.data(), &parts, &pkt_err,
                                                            FREETPU_TARGET_MALIBU) == FREETPU_OK,
                           ("packet parity W8A16 synthesis: " + pkt_err).c_str());
                CHECK_TRUE(check_gemm_packets(freetile::santafe_a0_packet_profile(), parts.chunks, 1u,
                                              4u * k, n * k, 4u * n, &compared, &pkt_err),
                           (pkt_err + " for W8A16 1x" + std::to_string(k) + "x" +
                            std::to_string(n)).c_str());
            }
        }
        CHECK_TRUE(compared == 23u * 6u, "every packet of every case was compared");
        std::printf("PASS [11/13]: %u packets bit-exact vs libfreetpu (Tensor G5 + Tensor G6)\n",
                    compared);
    }

    // -------------------------------------------------------------------------
    // 12. GEMM packet codecs and native GEMM stream builder vs. libfreetpu
    // -------------------------------------------------------------------------
    {
        GemmParityStats stats;
        std::string err;
        const auto int8_parts = [&err](freetpu_target_t target, uint32_t m, uint32_t k, uint32_t n,
                                       bool bias, ob::GemmSynthResult* parts) {
            const std::vector<int8_t> w = make_weights(n, k, 7u);
            const std::vector<int32_t> b(n, 5);
            freetpu_gemm_desc_t desc{};
            desc.m_dim = m;
            desc.k_dim = k;
            desc.n_dim = n;
            desc.s_in = 0.02f;
            desc.s_w = 0.01f;
            desc.s_out = 0.05f;
            desc.weights_nk = w.data();
            desc.bias_n = bias ? b.data() : nullptr;
            return ob::synthesize_gemm_parts(desc, parts, &err, target) == FREETPU_OK;
        };
        for (bool bias : {false, true}) {
            for (uint32_t kn : {64u, 128u, 512u}) {
                ob::GemmSynthResult parts;
                CHECK_TRUE(int8_parts(FREETPU_TARGET_MALIBU, 1u, kn, kn, bias, &parts), err.c_str());
                CHECK_TRUE(check_native_gemm(freetile::santafe_a0_packet_profile(), parts, 1u, kn, kn,
                                             freetile::GemmPrecision::INT8, bias,
                                             make_weights(kn, kn, 7u), std::vector<int32_t>(kn, 5),
                                             &stats, &err),
                           (err + " for G6 INT8 K=N=" + std::to_string(kn)).c_str());
            }
            // Tensor G5 covers the M > 1 loop nest that Tensor G6 streams do not exercise yet. The
            // libfreetpu runtime caps K at 64 there, and its shared pass count is fixed at 2.
            for (uint32_t m : {1u, 3u, 4u, 8u}) {
                for (uint32_t k : {64u, 128u, 512u}) {
                    if (m > 1u && k > 64u) {
                        continue;
                    }
                    for (uint32_t n : {32u, 64u}) {
                        ob::GemmSynthResult parts;
                        CHECK_TRUE(int8_parts(FREETPU_TARGET_BUENOS_A0, m, k, n, bias, &parts),
                                   err.c_str());
                        CHECK_TRUE(check_native_gemm(freetile::buenos_a0_packet_profile(), parts, m, k,
                                                     n, freetile::GemmPrecision::INT8, bias,
                                                     make_weights(n, k, 7u), std::vector<int32_t>(n, 5),
                                                     &stats, &err),
                                   (err + " for G5 INT8 " + std::to_string(m) + "x" +
                                    std::to_string(k) + "x" + std::to_string(n)).c_str());
                    }
                }
            }
        }
        for (uint32_t k : {512u, 1024u, 1536u, 2048u}) {
            for (uint32_t n : {512u, 1024u, 1536u, 2048u}) {
                const std::vector<int8_t> w = make_weights(n, k, 11u);
                ob::GemmSynthResult parts;
                CHECK_TRUE(ob::synthesize_w8a16_pt_1x_parts(k, n, 0.01f, w.data(), &parts, &err,
                                                            FREETPU_TARGET_MALIBU) == FREETPU_OK,
                           err.c_str());
                CHECK_TRUE(check_native_gemm(freetile::santafe_a0_packet_profile(), parts, 1u, k, n,
                                             freetile::GemmPrecision::W8A16, false, w, {}, &stats,
                                             &err),
                           (err + " for G6 W8A16 1x" + std::to_string(k) + "x" + std::to_string(n))
                               .c_str());
            }
        }
        // Four-core G5 MACs: codec round trip only, the builder has a different tile split.
        {
            ob::GemmSynthResult parts;
            CHECK_TRUE(int8_parts(FREETPU_TARGET_BUENOS_A0, 64u, 512u, 512u, false, &parts),
                       err.c_str());
            std::vector<GemmPacketRef> packets;
            CHECK_TRUE(roundtrip_chunks(freetile::buenos_a0_packet_profile(), parts, &packets, &stats,
                                        &err),
                       (err + " for G5 INT8 64x512x512").c_str());
            CHECK_TRUE(check_four_core_reference(packets, &err), err.c_str());
        }
        std::printf("PASS [12/13]: %u GEMM packets decode and re-encode bit-exact, %u built "
                    "bit-exact vs libfreetpu\n",
                    stats.roundtrip, stats.built);
    }

    // -------------------------------------------------------------------------
    // 13. Tensor G6 core splits (FREETPU_GEMM_CORES)
    // -------------------------------------------------------------------------
    {
        std::string err;
        uint32_t encoded = 0u;
        uint32_t programs = 0u;
        GemmParityStats stats;
        const auto int8_parts = [&err](freetpu_target_t target, uint32_t m, uint32_t k, uint32_t n,
                                       uint32_t cores, ob::GemmSynthResult* parts) {
            const std::vector<int8_t> w = make_weights(n, k, 7u);
            freetpu_gemm_desc_t desc{};
            desc.m_dim = m;
            desc.k_dim = k;
            desc.n_dim = n;
            desc.s_in = 0.02f;
            desc.s_w = 0.01f;
            desc.s_out = 0.05f;
            desc.weights_nk = w.data();
            return ob::synthesize_gemm_parts(desc, parts, &err, target, cores) == FREETPU_OK;
        };
        // Shared-memory and DMA packets follow the encoders, every other packet its codec.
        const auto check_split = [&](const ob::GemmSynthResult& parts, uint32_t m, uint32_t in_bytes,
                                     uint32_t out_bytes) {
            std::vector<GemmPacketRef> packets;
            ++programs;
            if (parts.split_cores < 2u) {
                err = "no core split";
                return false;
            }
            return check_gemm_packets(freetile::santafe_a0_packet_profile(), parts.chunks, m, in_bytes,
                                      static_cast<uint32_t>(parts.ext2_params.size()), out_bytes,
                                      &encoded, &err) &&
                   roundtrip_chunks(freetile::santafe_a0_packet_profile(), parts, &packets, &stats, &err);
        };
        for (uint32_t cores = 2u; cores <= 6u; ++cores) {
            const struct {
                uint32_t m, k, n;
            } shapes[] = {{cores, 64u, 64u}, {1u, 64u, 96u},   {1u, 64u, 64u * cores},
                          {1u, 128u, 128u},  {1u, 128u, 160u}, {1u, 512u, 512u},
                          {1u, 512u, 2048u}};
            for (const auto& s : shapes) {
                ob::GemmSynthResult parts;
                CHECK_TRUE(int8_parts(FREETPU_TARGET_MALIBU, s.m, s.k, s.n, cores, &parts) &&
                               check_split(parts, s.m, s.m * s.k, s.m * s.n),
                           (err + " for INT8 " + std::to_string(s.m) + "x" + std::to_string(s.k) + "x" +
                            std::to_string(s.n) + " cores=" + std::to_string(cores)).c_str());
            }
            for (uint32_t n : {512u, 2048u}) {
                const std::vector<int8_t> w = make_weights(n, 1024u, 11u);
                ob::GemmSynthResult parts;
                CHECK_TRUE(ob::synthesize_w8a16_pt_1x_parts(1024u, n, 0.01f, w.data(), &parts, &err,
                                                            FREETPU_TARGET_MALIBU, cores) == FREETPU_OK &&
                               check_split(parts, 1u, 4096u, 4u * n),
                           (err + " for W8A16 1x1024x" + std::to_string(n) +
                            " cores=" + std::to_string(cores)).c_str());
            }
        }
        CHECK_TRUE(encoded == 6u * programs, "every shared-memory and DMA packet was compared");

        uint32_t loops = 0u;
        for (uint32_t m : {3u, 5u}) {
            ob::GemmSynthResult g6;
            ob::GemmSynthResult g5;
            std::vector<GemmPacketRef> p6;
            std::vector<GemmPacketRef> p5;
            CHECK_TRUE(int8_parts(FREETPU_TARGET_MALIBU, m, 64u, 64u, 6u, &g6) &&
                           int8_parts(FREETPU_TARGET_BUENOS_A0, m, 64u, 64u, 1u, &g5) &&
                           roundtrip_chunks(freetile::santafe_a0_packet_profile(), g6, &p6, &stats, &err) &&
                           roundtrip_chunks(freetile::buenos_a0_packet_profile(), g5, &p5, &stats, &err) &&
                           check_row_loops(p6, p5, &loops, &err),
                       (err + " for M=" + std::to_string(m)).c_str());
        }
        std::printf("PASS [13/13]: %u core-split programs match the packet encoders, %u row loops match "
                    "Tensor G5\n",
                    programs, loops);
    }
    std::printf("PASS: ALL freetile BUENOS_A0 bit-exact parity checks succeeded!\n");
    return 0;
}
