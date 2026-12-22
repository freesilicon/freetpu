// SPDX-License-Identifier: Apache-2.0
// Clean-room zero-dependency C++17 Tensor G5 (buenos_a0) / Tensor G6 (santafe_a0)
// EdgeTPU packet encoders.

#include "freetile/edgetpu_packets.hpp"

#include <algorithm>
#include <utility>

namespace freetile {

namespace {

constexpr uint32_t kFlitBytes = 16u;
constexpr uint32_t kSeqBits = 20u;
constexpr uint32_t kPopInputLoops = 5u;
constexpr uint32_t kOutfeedLoops = 5u;
constexpr uint32_t kFlexibleDmaLoops = 4u;
constexpr uint32_t kFlexibleDmaExtendedBytes = 96u;
constexpr uint32_t kSplineDegreeBit = 1580u;
constexpr uint32_t kSplineCoreMaskBit = 1591u;

constexpr EdgeTpuPacketProfile kBuenosA0{"buenos_a0", 32u, 32768u, 8u, 4u, 64u};
constexpr EdgeTpuPacketProfile kSantafeA0{"santafe_a0", 64u, 8192u, 6u, 6u, 96u};

bool set_err(std::string* err, const char* msg) {
    if (err != nullptr) {
        *err = msg;
    }
    return false;
}

constexpr uint32_t log2_u32(uint32_t v) {
    uint32_t n = 0u;
    while (v > 1u) {
        v >>= 1u;
        ++n;
    }
    return n;
}

constexpr uint64_t ceil_div(uint64_t a, uint64_t b) {
    return a / b + ((a % b != 0u) ? 1u : 0u);
}

// Appends fields LSB-first in wire order and latches any value that does not fit.
class BitWriter {
public:
    void put(uint32_t width, uint64_t value) {
        if (width < 64u && (value >> width) != 0u) {
            ok_ = false;
        }
        for (uint32_t i = 0u; i < width; ++i, ++bits_) {
            if ((bits_ & 7u) == 0u) {
                bytes_.push_back(0u);
            }
            if (i < 64u && ((value >> i) & 1u) != 0u) {
                bytes_.back() = static_cast<uint8_t>(bytes_.back() | (1u << (bits_ & 7u)));
            }
        }
    }

    void put_signed(uint32_t width, int64_t value) {
        const int64_t bound = int64_t{1} << (width - 1u);
        if (value < -bound || value >= bound) {
            ok_ = false;
        }
        put(width, static_cast<uint64_t>(value) & ((uint64_t{1} << width) - 1u));
    }

    void reserved(uint32_t width) { put(width, 0u); }

    // predicate [4:0] and flag [5] are zero; opcode [11:6]; sequence ID [31:12].
    void scalar_header(uint32_t tag, uint32_t seq) {
        put(12u, tag);
        put(kSeqBits, seq);
    }

    bool finish(size_t packet_bytes,
                std::vector<uint8_t>* out,
                size_t* out_bits,
                std::string* err) {
        if (!ok_) {
            return set_err(err, "packet field value out of range");
        }
        if (out_bits != nullptr) {
            *out_bits = bits_;
        }
        bytes_.resize(std::max<size_t>(packet_bytes, ceil_div(bytes_.size(), kFlitBytes) * kFlitBytes),
                      0u);
        *out = std::move(bytes_);
        return true;
    }

private:
    std::vector<uint8_t> bytes_;
    size_t bits_ = 0u;
    bool ok_ = true;
};

// One traversal loop: `trip` extra iterations, each advancing the address by `step`.
struct TtuLoop {
    uint64_t trip = 0u;
    uint32_t step = 0u;
    bool affects_address = false;
};

// Loops are emitted innermost first as (stride, trip). Hardware strides are residual: the
// distance the inner address-affecting loops already covered is subtracted.
void put_ttu_loops(BitWriter* w, const TtuLoop* loops, uint32_t count,
                   uint32_t stride_bits, uint32_t trip_bits) {
    int64_t covered = 0;
    for (uint32_t i = 0u; i < count; ++i) {
        const int64_t step = loops[i].affects_address ? static_cast<int64_t>(loops[i].step) : 0;
        w->put_signed(stride_bits, step - covered);
        w->put(trip_bits, loops[i].trip);
        covered += step * static_cast<int64_t>(loops[i].trip);
    }
    for (uint32_t i = 0u; i < count; ++i) {
        w->put(1u, loops[i].affects_address ? 1u : 0u);
    }
}

}  // namespace

const EdgeTpuPacketProfile& buenos_a0_packet_profile() {
    return kBuenosA0;
}

const EdgeTpuPacketProfile& santafe_a0_packet_profile() {
    return kSantafeA0;
}

bool encode_flexible_dma(const EdgeTpuPacketProfile& profile,
                         const FlexibleDmaDesc& desc,
                         std::vector<uint8_t>* out,
                         size_t* out_bits,
                         std::string* err) {
    if (out == nullptr) {
        return set_err(err, "out must not be null");
    }
    if (desc.bytes == 0u) {
        return set_err(err, "flexible DMA transfer must not be empty");
    }
    if (desc.kind == FlexibleDmaKind::OUTPUT && (desc.bytes % 4u) != 0u) {
        return set_err(err, "flexible DMA output size must be a multiple of 4");
    }

    BitWriter w;
    w.scalar_header(0xA40u, desc.seq);
    w.put(3u, static_cast<uint64_t>(desc.kind));  // [34:32]
    w.reserved(2u);                               // [36:35]
    w.put(64u, desc.dram_base_or_slot);           // [100:37]
    TtuLoop loops[kFlexibleDmaLoops];
    loops[0] = {0u, 1u, true};
    put_ttu_loops(&w, loops, kFlexibleDmaLoops, 33u, 32u);  // [360:101], mask [364:361]
    w.reserved(66u);                                        // [430:365]
    w.put(4u, 1u);                                          // [434:431]
    w.put(32u, desc.bytes - 1u);                            // [466:435] producer
    w.put(32u, desc.bytes - 1u);                            // [498:467] consumer
    if (profile.flexible_dma_packet_bytes == kFlexibleDmaExtendedBytes) {
        w.reserved(194u);  // [692:499] decompression block, disabled
    }
    w.put(3u, desc.tail_flags);
    return w.finish(profile.flexible_dma_packet_bytes, out, out_bits, err);
}

bool encode_pop_input(const EdgeTpuPacketProfile& profile,
                      const PopInputDesc& desc,
                      std::vector<uint8_t>* out,
                      size_t* out_bits,
                      std::string* err) {
    if (out == nullptr) {
        return set_err(err, "out must not be null");
    }
    const uint64_t row = profile.row_bytes;
    if (desc.bytes == 0u) {
        return set_err(err, "pop input stream must not be empty");
    }
    if ((desc.byte_offset % row) != 0u) {
        return set_err(err, "pop input offset must be row-aligned");
    }
    if (desc.ring_bytes == 0u || (desc.ring_bytes % row) != 0u) {
        return set_err(err, "pop input ring size must be a non-zero multiple of the row size");
    }

    const uint64_t rows = ceil_div(desc.bytes, row);
    const uint64_t ring_rows = desc.ring_bytes / row;
    const uint64_t base_row = desc.byte_offset / row;
    const uint64_t last_pass_rows = rows % ring_rows;
    const bool partial_last_pass = rows > 1u && last_pass_rows != 0u;

    TtuLoop loops[kPopInputLoops];
    loops[0] = {(rows > 1u) ? ring_rows - 1u : 0u, 1u, true};  // rows within one ring pass
    loops[1] = {ceil_div(rows, ring_rows) - 1u, 0u, false};    // ring passes

    const uint32_t row_bits = log2_u32(profile.shared_memory_rows);
    BitWriter w;
    w.scalar_header(0x940u, desc.seq);
    w.put(1u, desc.is_activation ? 1u : 0u);
    w.put(row_bits, base_row % (2u * ring_rows));
    put_ttu_loops(&w, loops, kPopInputLoops, row_bits + 1u, row_bits);
    w.put(3u, 1u);
    w.put(row_bits, ring_rows);
    w.reserved(1u);
    // The final pass may be short: loop 1 selects an alternate loop-0 limit, and the skipped
    // rows are added back so the ring address stays aligned.
    w.put(row_bits, partial_last_pass ? last_pass_rows - 1u : 0u);
    w.put(3u, partial_last_pass ? 1u : 0u);
    w.put(row_bits, partial_last_pass ? ring_rows - last_pass_rows : 0u);
    w.put(4u, 1u);
    w.put(5u, desc.sync_flag);
    w.reserved(3u);
    w.put_signed(25u, 4 * static_cast<int64_t>(desc.batch_m) + static_cast<int64_t>(base_row) -
                          2 * static_cast<int64_t>(ring_rows));
    w.put(1u, 1u);  // sync block present
    w.reserved(24u);
    w.put(1u, 1u);
    return w.finish(0u, out, out_bits, err);
}

bool encode_ring_outfeed(const EdgeTpuPacketProfile& profile,
                         const RingOutfeedDesc& desc,
                         std::vector<uint8_t>* out,
                         size_t* out_bits,
                         std::string* err) {
    if (out == nullptr) {
        return set_err(err, "out must not be null");
    }
    if (desc.bytes == 0u || (desc.bytes % 4u) != 0u) {
        return set_err(err, "ring outfeed size must be a non-zero multiple of 4");
    }

    const uint32_t row = profile.row_bytes;
    const uint32_t beat_bits = log2_u32(row);
    const uint64_t beats = ceil_div(desc.bytes, row);

    BitWriter w;
    w.scalar_header(0x9C0u, desc.seq);
    w.put(18u, desc.narrow_base);  // [49:32]
    // Loop 0 counts beats without advancing the narrow address; a single beat encodes stride 1.
    w.put(19u, (beats == 1u) ? 1u : 0u);
    w.put(18u, beats - 1u);
    w.reserved((kOutfeedLoops - 1u) * 37u);
    w.reserved(kOutfeedLoops);              // [239:235] affects-address mask
    w.reserved(61u);                        // [300:240]
    w.put(3u, (beats > 1u) ? 1u : 0u);      // [303:301]
    w.reserved(2u);                         // [305:304]
    w.put(beat_bits, (desc.bytes - 1u) % row);               // last beat bytes - 1
    w.put(beat_bits, std::min<uint32_t>(desc.bytes, row) - 1u);  // first beat bytes - 1
    w.reserved(74u);
    w.put(profile.ring_channels, desc.channel_mask);  // ends at [397]
    w.put(1u, 1u);                                    // [398]
    w.put(24u, desc.bytes);                           // [422:399]
    return w.finish(0u, out, out_bits, err);
}

bool encode_spline_load(const EdgeTpuPacketProfile& profile,
                        const SplineLoadDesc& desc,
                        const SplineTable0x640& table,
                        std::vector<uint8_t>* out,
                        size_t* out_bits,
                        std::string* err) {
    if (out == nullptr) {
        return set_err(err, "out must not be null");
    }
    if (desc.degree == 0u || desc.degree >= kOp640CoeffsPerSegment) {
        return set_err(err, "spline degree must be 1..4");
    }
    const uint32_t all_cores = (1u << profile.cores_per_tile) - 1u;
    const uint32_t core_mask = (desc.core_mask == 0u) ? all_cores : desc.core_mask;
    if ((core_mask & ~all_cores) != 0u) {
        return set_err(err, "spline core mask selects a core the target does not have");
    }

    const uint64_t tail = desc.degree |
                          (static_cast<uint64_t>(core_mask) << (kSplineCoreMaskBit - kSplineDegreeBit));
    SplinePacket0x640 pkt;
    if (!make_op640_packet(table, &pkt, desc.tile_mask, desc.seq, 0u, tail, err)) {
        return false;
    }
    std::vector<uint8_t> bytes(kOp640PacketBytes, 0u);
    if (!encode_op640_packet(pkt, bytes.data(), err)) {
        return false;
    }
    if (out_bits != nullptr) {
        *out_bits = kSplineCoreMaskBit + profile.cores_per_tile;
    }
    *out = std::move(bytes);
    return true;
}

}  // namespace freetile
