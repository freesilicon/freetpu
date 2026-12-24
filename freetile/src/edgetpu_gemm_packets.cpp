// SPDX-License-Identifier: Apache-2.0
// Clean-room zero-dependency C++17 Tensor G5 (buenos_a0) / Tensor G6 (santafe_a0)
// GEMM packet encoders and decoders.

#include "freetile/edgetpu_gemm_packets.hpp"

#include "bit_codec.hpp"

#include <algorithm>
#include <type_traits>
#include <utility>

namespace freetile {

namespace {

using detail::BitReader;
using detail::BitWriter;
using detail::ceil_div;
using detail::kFlitBytes;
using detail::log2_u32;
using detail::set_err;

constexpr uint32_t kDeltaBit = 76u;
constexpr uint32_t kDeltaBodyBit = 77u;
constexpr uint32_t kDeltaRegisterBits = 25u;
constexpr uint32_t kDeltaCountBits = 7u;
constexpr uint32_t kDeltaReservedBits = 12u;

// Both field sinks take the fields in wire order. `absent` covers descriptor fields the packet
// does not carry: they must hold their default when encoding and are reset when decoding.
class Encoder {
public:
    static constexpr bool kDecoding = false;

    template <typename T>
    void u(uint32_t width, const T& v) { w.put(width, static_cast<uint64_t>(v)); }
    template <typename T>
    void s(uint32_t width, const T& v) { w.put_signed(width, static_cast<int64_t>(v)); }
    void constant(uint32_t width, uint64_t v) { w.put(width, v); }
    template <typename T>
    void absent(const T& v) {
        if (v != T{}) {
            w.fail();
        }
    }
    void require(bool ok) {
        if (!ok) {
            w.fail();
        }
    }

    BitWriter w;
};

class Decoder {
public:
    static constexpr bool kDecoding = true;

    Decoder(const uint8_t* data, size_t size) : r(data, size) {}

    template <typename T>
    void u(uint32_t width, T& v) { v = static_cast<T>(r.get(width)); }
    template <typename T>
    void s(uint32_t width, T& v) { v = static_cast<T>(r.get_signed(width)); }
    void constant(uint32_t width, uint64_t v) { require(r.get(width) == v); }
    template <typename T>
    void absent(T& v) { v = T{}; }
    void require(bool ok) {
        if (!ok) {
            r.fail();
        }
    }

    BitReader r;
};

template <typename IO, typename H>
void tile_header(IO& io, H& h, uint32_t tag) {
    io.u(5u, h.predicate);
    io.u(1u, h.flag);
    io.constant(6u, tag >> 6u);
    io.u(16u, h.tile_mask);
    io.u(11u, h.overwrite_info);
    io.constant(9u, 0u);
    io.u(20u, h.seq);
    io.u(8u, h.base_register_enable);
    io.constant(1u, 0u);  // delta form
}

struct TraversalShape {
    uint32_t loops;
    uint32_t address_bits;
    uint32_t loop_bits;
    bool ring = true;
    bool prologue = false;
    uint32_t prologue_byte_bits = 0u;
    uint32_t tail_mask_bits = 0u;
    uint32_t byte_bits = 0u;
};

template <typename IO, typename T>
void traversal(IO& io, T& t, const TraversalShape& shape) {
    const uint32_t a = shape.address_bits;
    const uint32_t l = shape.loop_bits;
    io.u(a, t.base);
    // Modulo-2^64 arithmetic keeps the step <-> residual stride conversion exact for any packet.
    uint64_t covered = 0u;
    if constexpr (IO::kDecoding) {
        std::array<int64_t, 8> stride{};
        for (uint32_t i = 0u; i < shape.loops; ++i) {
            io.s(a + 1u, stride[i]);
            io.u(a, t.loops[i].trip);
        }
        for (uint32_t i = 0u; i < shape.loops; ++i) {
            io.u(1u, t.loops[i].affects_address);
            const uint64_t step = static_cast<uint64_t>(stride[i]) + covered;
            t.loops[i].step = static_cast<int64_t>(step);
            covered += t.loops[i].affects_address ? step * t.loops[i].trip : 0u;
        }
    } else {
        for (uint32_t i = 0u; i < shape.loops; ++i) {
            const uint64_t step = static_cast<uint64_t>(t.loops[i].step);
            io.s(a + 1u, static_cast<int64_t>(step - covered));
            io.u(a, t.loops[i].trip);
            covered += t.loops[i].affects_address ? step * t.loops[i].trip : 0u;
        }
        for (uint32_t i = 0u; i < shape.loops; ++i) {
            io.u(1u, t.loops[i].affects_address);
        }
    }
    for (uint32_t i = shape.loops; i < t.loops.size(); ++i) {
        io.absent(t.loops[i].step);
        io.absent(t.loops[i].trip);
        io.absent(t.loops[i].affects_address);
    }
    if (shape.ring) {
        io.u(l, t.ring_loop);
        io.u(a, t.ring_size);
        io.u(1u, t.unknown_flag);
    } else {
        io.absent(t.ring_loop);
        io.absent(t.ring_size);
        io.absent(t.unknown_flag);
    }
    io.u(a, t.last_trip);
    io.u(l, t.last_loop);
    io.u(a, t.last_skip);
    if (shape.prologue) {
        io.u(1u, t.prologue_enable);
        io.u(l, t.prologue_loop);
        for (auto& v : t.prologue_address) {
            io.u(a, v);
        }
    } else {
        io.absent(t.prologue_enable);
        io.absent(t.prologue_loop);
        for (auto& v : t.prologue_address) {
            io.absent(v);
        }
    }
    if (shape.prologue_byte_bits != 0u) {
        io.u(shape.prologue_byte_bits, t.prologue_bytes_m1);
    } else {
        io.absent(t.prologue_bytes_m1);
    }
    if (shape.byte_bits != 0u) {
        io.u(shape.tail_mask_bits, t.tail_mask);
        io.u(shape.byte_bits, t.tail_bytes_m1);
        io.u(shape.byte_bits, t.beat_bytes_m1);
    } else {
        io.absent(t.tail_mask);
        io.absent(t.tail_bytes_m1);
        io.absent(t.beat_bytes_m1);
    }
}

template <typename IO, typename P>
void produce(IO& io, P& p, uint32_t loop_bits) {
    io.u(1u, p.enable);
    io.u(loop_bits, p.loop);
}

struct WatcherShape {
    uint32_t count;
    uint32_t loop_bits;
    uint32_t sub_flag_bits;  // 0: neither the sub-flag nor the unknown flag exists
    bool side = false;
};

template <typename IO, typename W>
void watchers(IO& io, W& list, const WatcherShape& shape) {
    for (uint32_t i = 0u; i < list.size(); ++i) {
        auto& w = list[i];
        if (i >= shape.count) {
            io.absent(w.flag);
            io.absent(w.unknown_flag);
            io.absent(w.loop);
            io.absent(w.target);
            io.absent(w.increment);
            io.absent(w.enable);
            io.absent(w.sub_flag);
            io.absent(w.destination);
            continue;
        }
        const bool core_indexed = shape.sub_flag_bits != 0u;
        io.u(5u, w.flag);
        if (core_indexed) {
            io.u(1u, w.unknown_flag);
        } else {
            io.absent(w.unknown_flag);
        }
        io.u(shape.loop_bits, w.loop);
        io.s(25u, w.target);
        io.u(25u, w.increment);
        io.u(1u, w.enable);
        if (core_indexed) {
            io.u(shape.sub_flag_bits, w.sub_flag);
        } else {
            io.absent(w.sub_flag);
        }
        if (shape.side) {
            io.u(1u, w.destination);
        } else {
            io.absent(w.destination);
        }
    }
}

// Tile order <-> ring order; the mapping is its own inverse.
uint32_t reorder_targets(uint32_t mask) {
    uint32_t out = mask & ~0xFFFFu;
    for (uint32_t t = 0u; t < kTilesPerCluster; ++t) {
        out |= ((mask >> t) & 1u) << ring_position(t);
    }
    return out;
}

template <typename IO, typename T>
void target_mask(IO& io, T& mask) {
    if constexpr (IO::kDecoding) {
        io.u(17u, mask);
        mask = reorder_targets(mask);
    } else {
        io.u(17u, reorder_targets(mask));
    }
}

template <typename IO, typename A>
void cell_stride(IO& io, A& fields) {
    constexpr uint32_t kWidths[7] = {4u, 7u, 7u, 5u, 4u, 5u, 5u};
    for (size_t i = 0u; i < 7u; ++i) {
        io.u(kWidths[i], fields[i]);
    }
}

// ---------------------------------------------------------------------------------------------
// Field lists
// ---------------------------------------------------------------------------------------------

template <typename IO, typename D>
void tensor_op(IO& io, const EdgeTpuPacketProfile& p, D& d) {
    tile_header(io, d.header, static_cast<uint32_t>(d.opcode));
    for (auto& trip : d.trips) {
        io.u(14u, trip);
    }
    io.u(14u, d.last_trip);
    io.u(3u, d.last_loop);
    traversal(io, d.activation, {8u, 20u, 3u, true, false, 0u, 8u, 4u});
    traversal(io, d.output, {8u, 20u, 3u, true, false, 0u, 8u, 20u});
    traversal(io, d.weight, {8u, 20u, 3u});
    traversal(io, d.accumulator, {8u, 12u, 3u});
    produce(io, d.produce_output, 4u);
    produce(io, d.produce_weight, 4u);
    produce(io, d.produce_accumulator, 4u);
    produce(io, d.produce_activation, 4u);
    watchers(io, d.watchers, {6u, 3u, p.sub_flag_bits});
    io.u(1u, d.mode_2200);
    io.u(7u, d.mode_2201);
    io.u(10u, d.mode_2208);
    io.u(1u, d.mode_2218);
    io.u(1u, d.mode_2219);
    io.u(2u, d.mode_2220);
    io.u(1u, d.mode_2222);
    io.u(3u, d.mode_2223);
    io.u(1u, d.mode_2226);
    io.u(p.cores_per_tile, d.core_mask);
    io.require(d.core_mask != 0u);
    io.u(3u, d.mode_2233);
    io.u(3u, d.activation_type);
    io.require(d.activation_type <= OperandType::INT32);
    io.u(3u, d.weight_type);
    io.require(d.weight_type <= OperandType::INT32);
    io.u(1u, d.mode_2242);
    io.u(4u, d.element_mode);
    io.u(1u, d.mode_2247);
    io.u(16u, d.weight_zero_point);
    io.u(16u, d.activation_zero_point);
    io.u(6u, d.mode_2280);
    io.u(6u, d.mode_2286);
    io.u(6u, d.mode_2292);
    io.u(1u, d.mode_2298);
    io.u(3u, d.gemm_loop_depth);
    io.u(8u, d.reduction_loop_mask);
    io.u(5u, d.active_cells_a_m1);
    io.u(5u, d.active_cells_b_m1);
    io.u(1u, d.mode_2320);
    io.u(1u, d.activation_short_loop1);
    io.u(1u, d.weight_short_loop1);
    io.u(1u, d.mode_2323);
    io.u(32u, d.mode_2324);
    io.u(3u, d.mode_2356);
    io.u(3u, d.mode_2359);
    io.u(4u, d.mode_2362);
    io.u(1u, d.mode_2366);
    io.u(3u, d.mode_2367);
    io.u(3u, d.output_type);
    io.require(d.output_type <= OutputType::FP32);
    io.u(32u, d.scale_bits);
    io.constant(1u, 0u);
    io.u(32u, d.clamp_max_bits);
    io.constant(5u, 0u);
    io.u(32u, d.clamp_min_bits);
    io.constant(5u, 0u);
    io.u(32u, d.offset);
    io.u(16u, d.output_zero_point);
    io.u(1u, d.has_bias);
    io.u(3u, d.mode_2529);
}

template <typename IO, typename D>
void fields(IO& io, const EdgeTpuPacketProfile& p, D& d, const TensorOpDesc*) {
    tensor_op(io, p, d);
}

template <typename IO, typename D>
void fields(IO& io, const EdgeTpuPacketProfile& p, D& d, const RingInfeedDesc*) {
    io.constant(12u, 0x980u);
    io.u(20u, d.seq);
    io.u(2u, d.kind);
    io.require(d.kind <= InfeedKind::SCALAR_CORE_MEMORY);
    const uint32_t beat_bits = log2_u32(p.row_bytes);
    traversal(io, d.shared_memory,
              {5u, log2_u32(p.shared_memory_rows), 3u, true, true, beat_bits, 5u, beat_bits});
    produce(io, d.produce_a, 3u);
    produce(io, d.produce_b, 3u);
    watchers(io, d.watchers, {2u, 3u, 0u});
    io.u(25u, d.constant_438);
    io.u(p.ring_channels, d.channel_mask);
    target_mask(io, d.target_mask);
    io.u(12u, d.mode_486);
    io.u(1u, d.unpack_u8_to_bf16);
    io.u(8u, d.unpack_zero_point);
    io.u(1u, d.unpack_fp8_to_bf16);
    io.u(1u, d.unpack_fp8_e4m3fn);
    io.u(2u, d.mode_509);
}

template <typename IO, typename D>
void fields(IO& io, const EdgeTpuPacketProfile& p, D& d, const MeshTransferDesc*) {
    tile_header(io, d.header, 0x5C0u);
    traversal(io, d.source, {5u, 20u, 3u, true, false, 0u, 5u, 20u});
    traversal(io, d.destination, {5u, 20u, 3u, true, false, 0u, 5u, 20u});
    io.u(1u, d.mode_761);
    produce(io, d.produce_source, 3u);
    produce(io, d.produce_destination, 3u);
    watchers(io, d.watchers, {p.mesh_sync_watchers, 3u, p.sub_flag_bits, true});
    io.u(1u, d.mode_1794);
    io.u(32u, d.mask_1795);
    io.u(1u, d.mode_1827);
}

template <typename IO, typename D>
void fields(IO& io, const EdgeTpuPacketProfile& p, D& d, const RingTransmitDesc*) {
    tile_header(io, d.header, 0x400u);
    traversal(io, d.source, {4u, 20u, 2u, true, true, 20u, 4u, 20u});
    io.u(1u, d.mode_477);
    produce(io, d.produce_a, 3u);
    produce(io, d.produce_b, 3u);
    watchers(io, d.watchers, {p.ring_sync_watchers, 2u, p.sub_flag_bits, true});
    io.u(p.ring_channels, d.channel_mask);
    target_mask(io, d.target_mask);
}

template <typename IO, typename D>
void fields(IO& io, const EdgeTpuPacketProfile& p, D& d, const RingReceiveDesc*) {
    io.require(d.tag == 0x440u || d.tag == 0x480u);
    tile_header(io, d.header, d.tag);
    traversal(io, d.destination, {4u, 20u, 2u, true, true, 20u, 4u, 20u});
    io.u(1u, d.mode_477);
    produce(io, d.produce, 3u);
    watchers(io, d.watchers, {p.ring_sync_watchers, 2u, p.sub_flag_bits, true});
    io.u(p.ring_channels, d.channel_mask);
    io.u(1u, d.to_wide_memory);
    for (auto& v : d.filter_a) {
        io.u(4u, v);
    }
    for (auto& v : d.filter_b) {
        io.u(24u, v);
    }
    io.u(p.cores_per_tile, d.core_mask);
}

template <typename IO, typename D>
void fields(IO& io, const EdgeTpuPacketProfile& p, D& d, const NarrowToWideDesc*) {
    tile_header(io, d.header, 0x4C0u);
    traversal(io, d.source, {6u, 20u, 3u, true, true, 20u, 6u, 20u});
    traversal(io, d.destination, {4u, 12u, 2u, true, true, 7u, 4u, 7u});
    io.u(1u, d.mode_799);
    produce(io, d.produce, 3u);
    watchers(io, d.watchers, {p.ring_sync_watchers, 3u, p.sub_flag_bits, true});
    cell_stride(io, d.cell_stride);
    io.u(32u, d.cell_stride_tail);
    io.u(2u, d.conversion);
    io.u(8u, d.zero_point);
    io.u(2u, d.source_bits_log2);
    io.u(1u, d.fp8_to_bf16);
    io.u(1u, d.fp8_e4m3fn);
    io.u(p.cores_per_tile, d.core_mask);
}

template <typename IO, typename D>
void fields(IO& io, const EdgeTpuPacketProfile& p, D& d, const WideToNarrowDesc*) {
    tile_header(io, d.header, 0x500u);
    traversal(io, d.source, {4u, 18u, 2u});
    traversal(io, d.destination, {6u, 18u, 3u, true, true});
    io.u(1u, d.mode_689);
    produce(io, d.produce, 3u);
    watchers(io, d.watchers, {p.ring_sync_watchers, 3u, p.sub_flag_bits, true});
    io.u(1u, d.mode_1206);
    cell_stride(io, d.cell_stride);
    io.u(p.cores_per_tile, d.core_mask);
}

template <typename IO, typename D>
void fields(IO& io, const EdgeTpuPacketProfile& p, D& d, const NarrowCopyDesc*) {
    tile_header(io, d.header, 0x3C0u);
    traversal(io, d.source, {4u, 20u, 2u, true, false, 0u, 4u, 20u});
    traversal(io, d.destination, {4u, 20u, 2u, true, false, 0u, 4u, 20u});
    io.u(1u, d.mode_671);
    produce(io, d.produce_source, 3u);
    produce(io, d.produce_destination, 3u);
    watchers(io, d.source_watchers, {p.copy_sync_watchers, 2u, p.sub_flag_bits});
    watchers(io, d.destination_watchers, {p.copy_sync_watchers, 2u, p.sub_flag_bits});
    io.u(1u, d.mode_1920);
    io.u(3u, d.mode_1921);
    for (auto& v : d.fill_bytes) {
        io.u(8u, v);
    }
    io.u(31u, d.mode_1940);
}

template <typename IO, typename D>
void fields(IO& io, const EdgeTpuPacketProfile& p, D& d, const LoadTtuDesc*) {
    tile_header(io, d.header, 0x700u);
    traversal(io, d.traversal, {8u, 26u, 3u, false});
    io.u(p.cores_per_tile, d.core_mask);
    io.require(d.core_mask != 0u);
}

template <typename IO, typename D>
void fields(IO& io, const EdgeTpuPacketProfile& p, D& d, const TileLoadStoreDesc*) {
    io.u(5u, d.predicate);
    io.u(1u, d.flag);
    io.constant(6u, 0x6C0u >> 6u);
    io.u(16u, d.tile_mask);
    io.u(20u, d.seq);
    io.u(1u, d.mode_48);
    io.u(18u, d.address);
    io.u(6u, d.mode_67);
    io.u(6u, d.register_index);
    io.u(1u, d.register_write);
    io.u(32u, d.data);
    io.u(8u, d.mode_112);
    io.u(p.cores_per_tile, d.core_mask);
    io.require(d.core_mask != 0u);
}

// ---------------------------------------------------------------------------------------------
// Drivers
// ---------------------------------------------------------------------------------------------

template <typename D>
size_t minimum_wire_bytes(const EdgeTpuPacketProfile& p) {
    return std::is_same<D, MeshTransferDesc>::value ? p.mesh_packet_bytes : 0u;
}

uint32_t packet_tag(const uint8_t* data) {
    return (static_cast<uint32_t>(data[0]) | (static_cast<uint32_t>(data[1]) << 8u)) & 0xFC0u;
}

template <typename D>
bool select_opcode(D*, uint32_t) {
    return true;
}

bool select_opcode(TensorOpDesc* d, uint32_t tag) {
    d->opcode = static_cast<TensorOpcode>(tag);
    return tag == 0x040u || tag == 0x100u || tag == 0x200u || tag == 0x240u;
}

bool select_opcode(RingReceiveDesc* d, uint32_t tag) {
    d->tag = tag;
    return true;
}

template <typename D>
bool encode(const EdgeTpuPacketProfile& p, const D& desc, std::vector<uint8_t>* out,
            size_t* out_bits, std::string* err) {
    if (out == nullptr) {
        return set_err(err, "out must not be null");
    }
    Encoder io;
    fields(io, p, desc, static_cast<const D*>(nullptr));
    return io.w.finish(minimum_wire_bytes<D>(p), out, out_bits, err);
}

template <typename D>
bool decode(const EdgeTpuPacketProfile& p, const uint8_t* data, size_t size, D* out,
            std::string* err) {
    if (data == nullptr || out == nullptr) {
        return set_err(err, "data and out must not be null");
    }
    if (size < kFlitBytes) {
        return set_err(err, "packet is shorter than one flit");
    }
    D desc;
    if (!select_opcode(&desc, packet_tag(data))) {
        return set_err(err, "unexpected packet opcode");
    }
    Decoder io(data, size);
    fields(io, p, desc, static_cast<const D*>(nullptr));
    const size_t field_bytes = ceil_div(ceil_div(io.r.position(), 8u), kFlitBytes) * kFlitBytes;
    if (size != std::max(field_bytes, minimum_wire_bytes<D>(p))) {
        return set_err(err, "packet has the wrong wire size");
    }
    while (io.r.position() < size * 8u) {
        io.constant(1u, 0u);
    }
    if (!io.r.ok()) {
        return set_err(err, "packet has a wrong opcode, a non-zero reserved bit or an invalid field");
    }
    *out = desc;
    return true;
}

uint32_t bits_at(const std::vector<uint8_t>& bytes, size_t lo, uint32_t width) {
    uint32_t v = 0u;
    for (uint32_t i = 0u; i < width && (lo + i) / 8u < bytes.size(); ++i) {
        v |= static_cast<uint32_t>((bytes[(lo + i) / 8u] >> ((lo + i) % 8u)) & 1u) << i;
    }
    return v;
}

void set_bits_at(std::vector<uint8_t>* bytes, size_t lo, uint32_t width, uint32_t value) {
    for (uint32_t i = 0u; i < width; ++i) {
        uint8_t& b = (*bytes)[(lo + i) / 8u];
        const uint32_t bit = 1u << ((lo + i) % 8u);
        b = static_cast<uint8_t>(((value >> i) & 1u) != 0u ? (b | bit) : (b & ~bit));
    }
}

}  // namespace

#define FREETILE_DEFINE_GEMM_PACKET(Desc)                                                          \
    bool encode_gemm_packet(const EdgeTpuPacketProfile& profile, const Desc& desc,                 \
                            std::vector<uint8_t>* out, size_t* out_bits, std::string* err) {       \
        return encode(profile, desc, out, out_bits, err);                                          \
    }                                                                                              \
    bool decode_gemm_packet(const EdgeTpuPacketProfile& profile, const uint8_t* data, size_t size, \
                            Desc* out, std::string* err) {                                         \
        return decode(profile, data, size, out, err);                                              \
    }

FREETILE_DEFINE_GEMM_PACKET(TensorOpDesc)
FREETILE_DEFINE_GEMM_PACKET(RingInfeedDesc)
FREETILE_DEFINE_GEMM_PACKET(MeshTransferDesc)
FREETILE_DEFINE_GEMM_PACKET(RingTransmitDesc)
FREETILE_DEFINE_GEMM_PACKET(RingReceiveDesc)
FREETILE_DEFINE_GEMM_PACKET(NarrowToWideDesc)
FREETILE_DEFINE_GEMM_PACKET(WideToNarrowDesc)
FREETILE_DEFINE_GEMM_PACKET(NarrowCopyDesc)
FREETILE_DEFINE_GEMM_PACKET(LoadTtuDesc)
FREETILE_DEFINE_GEMM_PACKET(TileLoadStoreDesc)

#undef FREETILE_DEFINE_GEMM_PACKET

bool encode_tensor_op_delta(const EdgeTpuPacketProfile& profile,
                            const TensorOpDesc& previous,
                            const TensorOpDesc& desc,
                            std::vector<uint8_t>* out,
                            size_t* out_bits,
                            std::string* err) {
    if (out == nullptr) {
        return set_err(err, "out must not be null");
    }
    std::vector<uint8_t> before;
    std::vector<uint8_t> after;
    size_t bits = 0u;
    if (!encode(profile, previous, &before, nullptr, err) ||
        !encode(profile, desc, &after, &bits, err)) {
        return false;
    }
    std::vector<uint32_t> entries;
    const uint32_t registers =
        static_cast<uint32_t>(ceil_div(bits - kDeltaBodyBit, kDeltaRegisterBits));
    for (uint32_t r = 0u; r < registers; ++r) {
        const size_t lo = kDeltaBodyBit + size_t{kDeltaRegisterBits} * r;
        const uint32_t value = bits_at(after, lo, kDeltaRegisterBits);
        if (value != bits_at(before, lo, kDeltaRegisterBits)) {
            entries.push_back((value << 7u) | r);
        }
    }
    BitWriter w;
    for (uint32_t i = 0u; i < kDeltaBit; ++i) {
        w.put(1u, bits_at(after, i, 1u));
    }
    w.put(1u, 1u);
    w.put(kDeltaCountBits, entries.size());
    w.reserved(kDeltaReservedBits);
    for (uint32_t e : entries) {
        w.put(32u, e);
    }
    return w.finish(0u, out, out_bits, err);
}

bool decode_tensor_op_delta(const EdgeTpuPacketProfile& profile,
                            const TensorOpDesc& previous,
                            const uint8_t* data,
                            size_t size,
                            TensorOpDesc* out,
                            std::string* err) {
    if (data == nullptr || out == nullptr) {
        return set_err(err, "data and out must not be null");
    }
    if (size < kFlitBytes) {
        return set_err(err, "packet is shorter than one flit");
    }
    std::vector<uint8_t> image;
    size_t bits = 0u;
    if (!encode(profile, previous, &image, &bits, err)) {
        return false;
    }
    const uint32_t registers =
        static_cast<uint32_t>(ceil_div(bits - kDeltaBodyBit, kDeltaRegisterBits));
    BitReader r(data, size);
    for (uint32_t i = 0u; i < kDeltaBit; ++i) {
        set_bits_at(&image, i, 1u, static_cast<uint32_t>(r.get(1u)));
    }
    if (r.get(1u) != 1u) {
        return set_err(err, "TensorOp packet is not in delta form");
    }
    const uint32_t count = static_cast<uint32_t>(r.get(kDeltaCountBits));
    const size_t used_bytes = 12u + size_t{4} * count;
    if (r.get(kDeltaReservedBits) != 0u || size != ceil_div(used_bytes, kFlitBytes) * kFlitBytes) {
        return set_err(err, "delta packet has the wrong size or a non-zero reserved bit");
    }
    uint32_t next = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t index = static_cast<uint32_t>(r.get(7u));
        const uint32_t value = static_cast<uint32_t>(r.get(kDeltaRegisterBits));
        if (index < next || index >= registers) {
            return set_err(err, "delta registers must be ascending and inside the packet");
        }
        next = index + 1u;
        set_bits_at(&image, kDeltaBodyBit + size_t{kDeltaRegisterBits} * index, kDeltaRegisterBits,
                    value);
    }
    while (r.position() < size * 8u) {
        if (r.get(1u) != 0u) {
            return set_err(err, "delta packet padding is not zero");
        }
    }
    return decode(profile, image.data(), image.size(), out, err);
}

}  // namespace freetile
