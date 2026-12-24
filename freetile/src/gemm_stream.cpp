// SPDX-License-Identifier: Apache-2.0
// Clean-room zero-dependency C++17 native GEMM planner, weight packer and stream builder.

#include "freetile/gemm_stream.hpp"

#include "bit_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace freetile {

namespace {

using detail::ceil_div;
using detail::set_err;

constexpr uint32_t kParameterRingBytes = 128u * 1024u;
constexpr uint32_t kWideRowBytes = 128u;
constexpr uint32_t kWideRows = 64u;
constexpr uint32_t kFirstAccumulatorRow = 2u * kGemmWideRing;
constexpr uint32_t kAccumulatorUnitsPerRow = 4u;
constexpr uint32_t kAccumulatorRing = 4u;
constexpr uint32_t kNarrowAlign = 32u;
constexpr uint32_t kActivationBeatBytes = 4u;

constexpr uint32_t kFenceKindBit = 718u;
constexpr size_t kFenceBytes = 96u;

constexpr uint32_t kParameterInfeedFlag = 1u;
constexpr uint32_t kWideReleaseFlag = 1u;
constexpr uint32_t kBiasReadyFlag = 12u;
constexpr uint32_t kNarrowToWideFlag = 13u;
constexpr uint32_t kReceiveFlag = 14u;

constexpr uint32_t kNarrowReceiveBeatBytes = 64u;

uint32_t float_bits(float v) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

bool is_fp8(GemmPrecision p) {
    return p == GemmPrecision::FP8_E5M2_A16 || p == GemmPrecision::FP8_E4M3FN_A16;
}

uint32_t activation_bytes(GemmPrecision p) { return p == GemmPrecision::INT8 ? 1u : 2u; }
uint32_t output_block_bytes(GemmPrecision p) { return p == GemmPrecision::INT8 ? 32u : 128u; }

bool is_hardware_verified(const EdgeTpuPacketProfile& profile, const GemmStreamDesc& d) {
    // libfreetpu adds the bias on the host, so no stream with a 0x500 has run on Tensor G6.
    if (d.has_bias || std::strcmp(profile.name, santafe_a0_packet_profile().name) != 0) {
        return false;
    }
    if (d.precision == GemmPrecision::INT8) {
        if (d.weight_bits != 8u) {
            return d.k == 512u && d.n == 512u;
        }
        return d.k == d.n && (d.k == 64u || d.k == 128u || d.k == 512u);
    }
    if (d.weight_bits != 8u) {
        return d.n == 512u && (d.k == 512u || d.k == 1024u || d.k == 1536u || d.k == 2048u);
    }
    if (is_fp8(d.precision)) {
        return (d.k == 512u && (d.n == 512u || d.n == 1536u)) || (d.k == 1536u && d.n == 512u);
    }
    return (d.k == d.n && (d.k == 512u || d.k == 1024u || d.k == 1536u || d.k == 2048u)) ||
           (d.k == 1536u && d.n == 2048u) || (d.k == 2048u && d.n == 1536u);
}

struct Region {
    uint64_t begin;
    uint64_t end;
};

Region activation_region(const GemmStreamDesc& d, const GemmStreamPlan& plan) {
    const uint64_t rows = d.m == 1u ? 1u : uint64_t{plan.num_cores} * plan.rows_per_core;
    return {d.activation_base, d.activation_base + rows * d.k * activation_bytes(d.precision)};
}

uint64_t output_row_bytes(const GemmStreamDesc& d, const GemmStreamPlan& plan) {
    return uint64_t{plan.blocks_per_core} * output_block_bytes(d.precision);
}

Region output_region(const GemmStreamDesc& d, const GemmStreamPlan& plan) {
    const uint64_t rows = uint64_t{plan.num_cores} * plan.rows_per_core;
    return {d.output_base, d.output_base + rows * output_row_bytes(d, plan)};
}

// Makes the last pass of `loop` stop loop 0 after `count` of `full` iterations.
void set_short_pass(Traversal* t, uint32_t loop, uint32_t count, uint32_t full, uint32_t step) {
    t->last_trip = count - 1u;
    t->last_loop = loop;
    t->last_skip = (full - count) * step;
}

class StreamBuilder {
public:
    StreamBuilder(const EdgeTpuPacketProfile& profile, const GemmStreamDesc& desc,
                  const GemmStreamPlan& plan, std::string* err)
        : p_(profile), d_(desc), plan_(plan), err_(err) {
        if (d_.previous_tensor_op != nullptr) {
            issued_ = *d_.previous_tensor_op;
        }
    }

    bool build(GemmStream* out) {
        uint32_t seq = d_.compute_seq;
        if (plan_.split == GemmSplit::CHANNELS) {
            // Every infeed that has run found a receive queued on its tile, so queue the first one
            // here. The rest follow their infeed: they block until the MAC frees wide memory, so
            // the MAC must already be queued.
            for (uint32_t t = 0u; t < plan_.tiles; ++t) {
                emit(&out->compute, channel_split_receive(t, 0u, 0u, seq++));
            }
            for (uint32_t core = 0u; core < plan_.num_cores; ++core) {
                emit_core_bases(&out->compute, core, &seq);
            }
            emit_channel_split_macs(&out->compute, &seq, &out->mac);
        } else {
            for (uint32_t t = 0u; t < plan_.tiles; ++t) {
                emit(&out->compute, plan_.weight_bits == 8u ? weight_receive(t, seq++)
                                                            : staged_weight_receive(t, seq++));
            }
            if (plan_.weight_bits != 8u) {
                emit(&out->compute, widen_weights(seq++));
            }
            if (d_.has_bias) {
                emit(&out->compute, bias_move(seq++));
            }
            if (plan_.split == GemmSplit::ROWS) {
                for (uint32_t core = 0u; core < plan_.num_cores; ++core) {
                    emit_core_bases(&out->compute, core, &seq);
                }
            }
            out->mac = mac(plan_.tile_mask, plan_.core_mask, 1u, seq++);
            emit_mac(&out->compute, out->mac);
        }

        seq = d_.infeed_seq;
        for (uint32_t t = 0u; t < plan_.tiles; ++t) {
            if (t != 0u && p_.row_bytes == 64u) {
                emit_infeed_fence(&out->infeed, seq++);
            }
            emit(&out->infeed, weight_infeed(t, seq++));
            if (plan_.split == GemmSplit::CHANNELS) {
                emit_channel_split_receives(&out->infeed, t, &seq);
            }
        }
        return ok_;
    }

private:
    uint32_t cores_on_tile(uint32_t tile) const {
        return tile + 1u == plan_.tiles ? plan_.last_tile_cores : plan_.num_cores;
    }

    // Tiles before the last hold the same number of blocks.
    size_t tile_stream_bytes(uint32_t tile) const {
        const uint32_t cores = plan_.split == GemmSplit::CHANNELS ? cores_on_tile(tile) : 1u;
        return size_t{cores} * plan_.blocks_per_core * plan_.block_bytes;
    }

    uint32_t last_pass_steps() const { return plan_.steps % kGemmWideRing; }
    uint32_t steps_in_pass(uint32_t pass) const {
        return std::min(kGemmWideRing, plan_.steps - pass * kGemmWideRing);
    }

    uint32_t bias_row() const {
        return kFirstAccumulatorRow + (d_.m > 1u ? plan_.rows_per_core : 0u);
    }

    template <typename Desc>
    void emit(std::vector<GemmPacket>* section, const Desc& desc) {
        GemmPacket pkt;
        if (ok_ && encode_gemm_packet(p_, desc, &pkt.bytes, nullptr, err_)) {
            push(section, std::move(pkt));
        } else {
            ok_ = false;
        }
    }

    void push(std::vector<GemmPacket>* section, GemmPacket pkt) {
        pkt.tag = (pkt.bytes[0] | (static_cast<uint32_t>(pkt.bytes[1]) << 8u)) & 0xFC0u;
        section->push_back(std::move(pkt));
    }

    // A delta changes the last TensorOp issued, even if that one went to other tiles.
    void emit_mac(std::vector<GemmPacket>* section, const TensorOpDesc& op) {
        GemmPacket full;
        GemmPacket delta;
        if (!ok_ || !encode_gemm_packet(p_, op, &full.bytes, nullptr, err_)) {
            ok_ = false;
            return;
        }
        if (d_.previous_tensor_op != nullptr) {
            if (!encode_tensor_op_delta(p_, issued_, op, &delta.bytes, nullptr, err_)) {
                ok_ = false;
                return;
            }
            if (delta.bytes.size() <= full.bytes.size()) {
                full = std::move(delta);
            }
        }
        issued_ = op;
        push(section, std::move(full));
    }

    // Fixed ScalarFence between two parameter infeeds.
    void emit_infeed_fence(std::vector<GemmPacket>* section, uint32_t seq) {
        detail::BitWriter w;
        w.scalar_header(0x900u, seq);
        w.reserved(kFenceKindBit - 32u);
        w.put(1u, 1u);
        GemmPacket pkt;
        if (ok_ && w.finish(kFenceBytes, &pkt.bytes, nullptr, err_)) {
            push(section, std::move(pkt));
        } else {
            ok_ = false;
        }
    }

    RingInfeedDesc weight_infeed(uint32_t tile, uint32_t seq) const {
        const uint32_t ring_rows = kParameterRingBytes / p_.row_bytes;
        const uint64_t offset = d_.weight_offset + tile * tile_stream_bytes(0u);
        const uint64_t base_row = offset / p_.row_bytes;
        const uint64_t rows = tile_stream_bytes(tile) / p_.row_bytes;

        RingInfeedDesc f;
        f.seq = seq;
        Traversal& sm = f.shared_memory;
        sm.base = static_cast<uint32_t>(base_row % (2u * ring_rows));
        sm.loops[0] = {1, ring_rows - 1u, true};
        sm.loops[1] = {0, static_cast<uint32_t>(ceil_div(rows, ring_rows) - 1u), false};
        sm.ring_loop = 1u;
        sm.ring_size = ring_rows;
        if (rows % ring_rows != 0u) {
            set_short_pass(&sm, 1u, static_cast<uint32_t>(rows % ring_rows), ring_rows, 1u);
        }
        sm.tail_mask = 3u;
        sm.tail_bytes_m1 = p_.row_bytes - 1u;
        sm.beat_bytes_m1 = p_.row_bytes - 1u;
        f.produce_b.enable = true;
        f.watchers[0].flag = kParameterInfeedFlag;
        f.watchers[0].target = static_cast<int32_t>(1u + base_row);
        f.watchers[0].increment = 1u;
        f.watchers[0].enable = true;
        f.channel_mask = d_.weight_channel_mask;
        f.target_mask = 1u << tile;
        if (d_.precision == GemmPrecision::W8A16 && plan_.weight_bits == 8u) {
            f.unpack_u8_to_bf16 = true;
            f.unpack_zero_point = 128u;
        } else if (is_fp8(d_.precision)) {
            f.unpack_fp8_to_bf16 = true;
            f.unpack_fp8_e4m3fn = d_.precision == GemmPrecision::FP8_E4M3FN_A16;
        }
        return f;
    }

    // Fields common to every weight receive: 128 B wide rows into the 12-row ring.
    RingReceiveDesc wide_receive(uint32_t tile, uint32_t core_mask, uint32_t seq) const {
        RingReceiveDesc r;
        r.header.tile_mask = 1u << tile;
        r.header.seq = seq;
        r.destination.ring_loop = 1u;
        r.destination.ring_size = kGemmWideRing;
        r.destination.tail_mask = 1u;
        r.destination.tail_bytes_m1 = kWideRowBytes - 1u;
        r.destination.beat_bytes_m1 = kWideRowBytes - 1u;
        r.produce = {true, 1u};
        r.channel_mask = d_.weight_channel_mask;
        r.to_wide_memory = true;
        r.core_mask = core_mask;
        return r;
    }

    // Waits until `core` has released the pass that occupied the same half of wide memory.
    static SyncWatcher wide_release_watcher(uint32_t core, uint32_t pass) {
        SyncWatcher w;
        w.flag = kWideReleaseFlag;
        w.unknown_flag = core == 0u;
        w.loop = 1u;
        w.target = static_cast<int32_t>(pass) - 1;
        w.increment = 1u;
        w.enable = true;
        w.sub_flag = core;
        w.destination = true;
        return w;
    }

    // One packet for the tile's whole stream, broadcast to every core. Each core that runs the
    // MAC must have released its copy before a pass is overwritten.
    RingReceiveDesc weight_receive(uint32_t tile, uint32_t seq) const {
        RingReceiveDesc r = wide_receive(tile, (1u << p_.cores_per_tile) - 1u, seq);
        Traversal& dst = r.destination;
        dst.loops[0] = {1, kGemmWideRing - 1u, true};
        dst.loops[1] = {0, plan_.passes - 1u, false};
        dst.loops[2] = {0, plan_.blocks_per_core - 1u, false};
        if (last_pass_steps() != 0u) {
            set_short_pass(&dst, 1u, last_pass_steps(), kGemmWideRing, 1u);
        }
        if (d_.has_bias) {
            dst.prologue_enable = true;
            dst.prologue_loop = 2u;
            dst.prologue_address = {bias_row(), 0u, bias_row() + 1u, 1u};
            dst.prologue_bytes_m1 = kWideRowBytes - 1u;
        }
        for (uint32_t core = 0u; core < plan_.num_cores; ++core) {
            r.watchers[core] = wide_release_watcher(core, 0u);
        }
        return r;
    }

    // Bytes of one K step before widening. A step fills one 128 B wide row.
    uint32_t staged_step_bytes() const {
        return kGemmBlockChannels * plan_.depth_group * plan_.weight_bits / 8u;
    }

    // Weights below 8 bits: the packed stream goes to narrow memory, one completion per pass.
    RingReceiveDesc staged_weight_receive(uint32_t tile, uint32_t seq) const {
        const uint32_t pass_bytes = kGemmWideRing * staged_step_bytes();
        const uint32_t pass_beats = pass_bytes / kNarrowReceiveBeatBytes;
        RingReceiveDesc r;
        r.header.tile_mask = 1u << tile;
        r.header.seq = seq;
        Traversal& dst = r.destination;
        dst.base = d_.weight_staging_base;
        dst.loops[0] = {kNarrowReceiveBeatBytes, pass_beats - 1u, true};
        dst.loops[1] = {pass_bytes, plan_.passes - 1u, true};
        if (last_pass_steps() != 0u) {
            set_short_pass(&dst, 1u,
                           last_pass_steps() * staged_step_bytes() / kNarrowReceiveBeatBytes,
                           pass_beats, kNarrowReceiveBeatBytes);
        }
        dst.tail_mask = 1u;
        dst.tail_bytes_m1 = kNarrowReceiveBeatBytes - 1u;
        dst.beat_bytes_m1 = kNarrowReceiveBeatBytes - 1u;
        r.produce = {true, 1u};
        r.channel_mask = d_.weight_channel_mask;
        r.core_mask = 1u;
        return r;
    }

    // Widens each staged pass into the ring the MAC reads: bytes for INT8, else BF16.
    NarrowToWideDesc widen_weights(uint32_t seq) const {
        const uint32_t beat = staged_step_bytes();
        NarrowToWideDesc w;
        w.header.tile_mask = plan_.tile_mask;
        w.header.seq = seq;
        Traversal& src = w.source;
        src.base = d_.weight_staging_base;
        src.loops[0] = {beat, kGemmWideRing - 1u, true};
        src.loops[1] = {int64_t{kGemmWideRing} * beat, plan_.passes - 1u, true};
        src.tail_mask = 1u;
        src.tail_bytes_m1 = beat - 1u;
        src.beat_bytes_m1 = beat - 1u;
        Traversal& dst = w.destination;
        dst.loops[0] = {1, kGemmWideRing - 1u, true};
        dst.loops[1] = {0, plan_.passes - 1u, false};
        dst.ring_loop = 1u;
        dst.ring_size = kGemmWideRing;
        dst.tail_mask = 1u;
        dst.tail_bytes_m1 = kWideRowBytes - 1u;
        dst.beat_bytes_m1 = kWideRowBytes - 1u;
        if (last_pass_steps() != 0u) {
            set_short_pass(&src, 1u, last_pass_steps(), kGemmWideRing, beat);
            set_short_pass(&dst, 1u, last_pass_steps(), kGemmWideRing, 1u);
        }
        w.produce = {true, 1u};
        w.watchers[0].flag = kReceiveFlag;
        w.watchers[0].loop = 1u;
        w.watchers[0].target = static_cast<int32_t>(d_.activation_receives) + 1;
        w.watchers[0].increment = 1u;
        w.watchers[0].enable = true;
        w.watchers[1] = wide_release_watcher(0u, 0u);
        w.watchers[1].unknown_flag = false;  // 0x440 needs this bit set, 0x4c0 hangs with it
        w.cell_stride[3] = kGemmBlockChannels - 1u;
        if (d_.precision != GemmPrecision::INT8) {
            w.conversion = 1u;
            w.zero_point = 1u << (plan_.weight_bits - 1u);
        }
        w.source_bits_log2 = plan_.weight_bits == 4u ? 2u : 1u;
        w.core_mask = (1u << p_.cores_per_tile) - 1u;
        return w;
    }

    // One pass for one core. `pass` counts over all iterations.
    RingReceiveDesc channel_split_receive(uint32_t tile, uint32_t pass, uint32_t core,
                                          uint32_t seq) const {
        RingReceiveDesc r = wide_receive(tile, 1u << core, seq);
        r.destination.base = (pass % 2u) * kGemmWideRing;
        r.destination.loops[0] = {1, steps_in_pass(pass % plan_.passes) - 1u, true};
        r.watchers[0] = wide_release_watcher(core, pass);
        return r;
    }

    // One packet per (iteration, pass, core) after the first, in the order of the interleaved
    // weight stream.
    void emit_channel_split_receives(std::vector<GemmPacket>* section, uint32_t tile,
                                     uint32_t* seq) {
        for (uint32_t pass = 0u; pass < plan_.blocks_per_core * plan_.passes; ++pass) {
            for (uint32_t core = 0u; core < cores_on_tile(tile); ++core) {
                if (pass != 0u || core != 0u) {
                    emit(section, channel_split_receive(tile, pass, core, (*seq)++));
                }
            }
        }
    }

    // Moves the bias row of each block from wide memory to the accumulator input.
    WideToNarrowDesc bias_move(uint32_t seq) const {
        const uint32_t beats = p_.cores_per_tile == 4u ? 8u : 4u;
        WideToNarrowDesc b;
        b.header.tile_mask = plan_.tile_mask;
        b.header.seq = seq;
        b.source.base = bias_row();
        b.source.loops[0] = {1, 0u, true};
        b.source.loops[1].trip = plan_.blocks_per_core - 1u;
        b.source.ring_loop = 1u;
        b.source.ring_size = 1u;
        b.destination.base = 2u * beats;
        b.destination.loops[0] = {1, beats - 1u, true};
        b.destination.loops[1] = {2 * static_cast<int64_t>(beats), 0u, true};
        b.destination.loops[2].trip = plan_.blocks_per_core - 1u;
        b.destination.ring_loop = 2u;
        b.destination.ring_size = beats;
        b.produce = {true, 2u};
        // Same count as the MAC: the bias row arrives with the first weight pass of its block.
        b.watchers[0].flag = kReceiveFlag;
        b.watchers[0].loop = 1u;
        b.watchers[0].target = static_cast<int32_t>(d_.activation_receives) + 1;
        b.watchers[0].increment = plan_.passes;
        b.watchers[0].enable = true;
        b.watchers[1].unknown_flag = true;
        b.watchers[1].loop = 2u;
        b.watchers[1].target = -1;
        b.watchers[1].increment = 1u;
        b.watchers[1].enable = true;
        b.watchers[1].destination = true;
        b.mode_1206 = true;
        b.cell_stride[0] = 4u;
        b.cell_stride[1] = 8u;
        return b;
    }

    void emit_core_bases(std::vector<GemmPacket>* section, uint32_t core, uint32_t* seq) {
        const uint64_t rows = uint64_t{core} * plan_.rows_per_core;
        const uint64_t activation =
            d_.activation_base +
            (plan_.split == GemmSplit::ROWS ? rows * d_.k * activation_bytes(d_.precision) : 0u);
        const uint64_t output = d_.output_base + rows * output_row_bytes(d_, plan_);
        const struct {
            uint32_t index;
            uint64_t address;
        } writes[2] = {{TileLoadStoreDesc::kActivationBase, activation},
                       {TileLoadStoreDesc::kOutputBase, output}};
        for (const auto& write : writes) {
            TileLoadStoreDesc s;
            s.tile_mask = plan_.tile_mask;
            s.seq = (*seq)++;
            s.register_index = write.index;
            s.data = static_cast<uint32_t>(write.address);
            s.core_mask = 1u << core;
            emit(section, s);
        }
    }

    // Tiles whose core count differs need their own MAC packet.
    void emit_channel_split_macs(std::vector<GemmPacket>* section, uint32_t* seq,
                                 TensorOpDesc* last) {
        const uint32_t last_tile = 1u << (plan_.tiles - 1u);
        const bool uneven = plan_.last_tile_cores != plan_.num_cores;
        const uint32_t full_tiles = uneven ? plan_.tile_mask & ~last_tile : plan_.tile_mask;
        if (full_tiles != 0u) {
            *last = mac(full_tiles, plan_.core_mask, plan_.num_cores, (*seq)++);
            emit_mac(section, *last);
        }
        if (uneven) {
            *last = mac(last_tile, (1u << plan_.last_tile_cores) - 1u, plan_.last_tile_cores,
                        (*seq)++);
            emit_mac(section, *last);
        }
    }

    // `receives_per_pass`: 0x440 completions that deliver one pass to every enabled core.
    TensorOpDesc mac(uint32_t tile_mask, uint32_t core_mask, uint32_t receives_per_pass,
                     uint32_t seq) const {
        const bool int8 = d_.precision == GemmPrecision::INT8;
        const bool rows = d_.m > 1u;
        const uint32_t pass_loop = rows ? 2u : 1u;
        const uint32_t iter_loop = pass_loop + 1u;
        const uint32_t row_trip = plan_.rows_per_core - 1u;
        const uint32_t pass_trip = plan_.passes - 1u;
        const uint32_t iter_trip = plan_.blocks_per_core - 1u;
        const uint32_t short_steps = last_pass_steps();
        const bool core_bases = plan_.split != GemmSplit::SINGLE_CORE;

        TensorOpDesc op;
        op.opcode = TensorOpcode::MAC;
        op.header.tile_mask = tile_mask;
        op.header.seq = seq;
        if (core_bases) {
            op.header.base_register_enable =
                kActivationBaseRegisterEnable | kOutputBaseRegisterEnable;
        }
        op.trips[0] = kGemmWideRing - 1u;
        op.trips[pass_loop] = pass_trip;
        op.trips[iter_loop] = iter_trip;
        if (rows) {
            op.trips[1] = row_trip;
        }
        if (short_steps != 0u) {
            op.last_trip = short_steps - 1u;
            op.last_loop = pass_loop;
        }

        // Activations: 4 B per step, broadcast to all cells. The row loop is present, with one
        // iteration, whenever the last pass is short.
        Traversal& act = op.activation;
        const int64_t pass_bytes = int64_t{kGemmWideRing} * kActivationBeatBytes;
        const uint32_t act_pass_loop = (rows || short_steps != 0u) ? 2u : 1u;
        act.base = core_bases ? 0u : d_.activation_base;
        act.loops[0] = {kActivationBeatBytes, kGemmWideRing - 1u, true};
        if (act_pass_loop == 2u) {
            act.loops[1] = {int64_t{d_.k} * activation_bytes(d_.precision), row_trip, true};
        }
        act.loops[act_pass_loop] = {pass_bytes, pass_trip, true};
        act.loops[act_pass_loop + 1u].trip = iter_trip;
        if (short_steps != 0u) {
            set_short_pass(&act, act_pass_loop, short_steps, kGemmWideRing, kActivationBeatBytes);
        }
        act.tail_mask = 1u << pass_loop;
        act.tail_bytes_m1 = kActivationBeatBytes - 1u;
        act.beat_bytes_m1 = kActivationBeatBytes - 1u;

        // Outputs: one 32-channel beat per row and block.
        Traversal& out = op.output;
        const uint32_t beat = output_block_bytes(d_.precision);
        out.base = core_bases ? 0u : d_.output_base;
        if (rows) {
            out.loops[0] = {static_cast<int64_t>(output_row_bytes(d_, plan_)), row_trip, true};
            if (iter_trip != 0u) {
                out.loops[1] = {beat, iter_trip, true};
            }
        } else if (iter_trip != 0u) {
            out.loops[0] = {beat, iter_trip, true};
        } else {
            out.loops[0] = {1, 0u, false};
        }
        out.tail_bytes_m1 = beat - 1u;
        out.beat_bytes_m1 = beat - 1u;

        // Weights: the 12 rows of a pass are read again for every activation row.
        Traversal& wgt = op.weight;
        wgt.loops[0] = {kActivationBeatBytes, kGemmWideRing - 1u, true};
        wgt.ring_loop = pass_loop;
        wgt.ring_size = kGemmWideRing * kActivationBeatBytes;
        if (short_steps != 0u) {
            set_short_pass(&wgt, pass_loop, short_steps, kGemmWideRing, kActivationBeatBytes);
        }

        // Accumulators: one per activation row.
        Traversal& acc = op.accumulator;
        const bool accumulator_at_zero = int8 && !rows;
        acc.base = accumulator_at_zero ? 0u : kFirstAccumulatorRow * kAccumulatorUnitsPerRow;
        acc.loops[0].trip = kGemmWideRing - 1u;
        for (uint32_t i = 1u; i <= iter_loop; ++i) {
            wgt.loops[i].trip = op.trips[i];
            acc.loops[i].trip = op.trips[i];
        }
        if (rows) {
            acc.loops[1].step = kAccumulatorUnitsPerRow;
            acc.loops[1].affects_address = true;
        } else if (iter_trip != 0u) {
            acc.ring_loop = iter_loop;
            acc.ring_size = kAccumulatorRing;
        }
        acc.last_trip = op.last_trip;
        acc.last_loop = op.last_loop;

        op.produce_output = {true, (!rows && iter_trip != 0u) ? 0u : 1u};
        op.produce_weight = {true, pass_loop};
        op.watchers[0].flag = kReceiveFlag;
        op.watchers[0].loop = pass_loop;
        op.watchers[0].target = static_cast<int32_t>(d_.activation_receives + receives_per_pass);
        op.watchers[0].increment = receives_per_pass;
        op.watchers[0].enable = true;
        if (plan_.weight_bits != 8u) {
            op.watchers[0].flag = kNarrowToWideFlag;
            op.watchers[0].target = 1;
        }
        if (d_.has_bias) {
            op.watchers[1].flag = kBiasReadyFlag;
            op.watchers[1].unknown_flag = true;
            op.watchers[1].loop = iter_loop;
            op.watchers[1].target = 1;
            op.watchers[1].increment = 1u;
            op.watchers[1].enable = true;
        }

        op.mode_2219 = true;
        op.mode_2220 = 1u;
        op.mode_2222 = accumulator_at_zero;
        op.core_mask = core_mask;
        op.gemm_loop_depth = iter_loop;
        op.reduction_loop_mask = 1u | (1u << pass_loop);
        op.active_cells_a_m1 = kGemmBlockChannels - 1u;
        op.active_cells_b_m1 = kGemmBlockChannels - 1u;
        op.scale_bits = float_bits(d_.scale);
        op.has_bias = d_.has_bias;
        if (int8) {
            op.weight_zero_point = 1u << (plan_.weight_bits - 1u);
            op.activation_zero_point = 128u;
            op.output_zero_point = 128u;
            op.clamp_max_bits = float_bits(127.0f);
            op.clamp_min_bits = float_bits(-128.0f);
        } else {
            op.activation_type = OperandType::FP16;
            op.weight_type = OperandType::BF16;
            op.output_type = OutputType::FP32;
            op.clamp_max_bits = 0x7F800000u;
            op.clamp_min_bits = 0xFF800000u;
            op.offset = 0x80000000u;
        }
        return op;
    }

    const EdgeTpuPacketProfile& p_;
    const GemmStreamDesc& d_;
    const GemmStreamPlan& plan_;
    TensorOpDesc issued_;
    std::string* err_;
    bool ok_ = true;
};

}  // namespace

bool santafe_pack_weights(const int8_t* weights_nk, const int32_t* bias_n, uint32_t n, uint32_t k,
                          uint32_t g, bool has_bias, std::vector<uint8_t>* out, std::string* err) {
    if (weights_nk == nullptr || out == nullptr) {
        return set_err(err, "weights and out must not be null");
    }
    if (n == 0u || k == 0u || (g != 2u && g != 4u) || k % g != 0u) {
        return set_err(err, "weight packing needs N > 0, g of 2 or 4 and K a multiple of g");
    }
    const size_t header = has_bias ? kGemmBiasHeaderBytes : 0u;
    const size_t block_bytes = header + size_t{32u} * k;
    std::vector<uint8_t> packed(ceil_div(n, kGemmBlockChannels) * block_bytes, 0u);
    for (uint32_t oc = 0u; oc < n; ++oc) {
        if (has_bias && bias_n != nullptr) {
            const uint32_t bias = static_cast<uint32_t>(bias_n[oc]);
            uint8_t* dst = packed.data() + (oc / 32u) * block_bytes + (oc % 32u) * 4u;
            for (uint32_t b = 0u; b < 4u; ++b) {
                dst[b] = static_cast<uint8_t>(bias >> (8u * b));
            }
        }
        for (uint32_t ic = 0u; ic < k; ++ic) {
            packed[santafe_weight_offset(oc, ic, k, g, has_bias)] =
                static_cast<uint8_t>(static_cast<uint8_t>(weights_nk[size_t{oc} * k + ic]) ^ 0x80u);
        }
    }
    *out = std::move(packed);
    return true;
}

bool plan_gemm_stream(const EdgeTpuPacketProfile& profile, const GemmStreamDesc& desc,
                      const GemmStreamOptions& options, GemmStreamPlan* out, std::string* err) {
    if (out == nullptr) {
        return set_err(err, "out must not be null");
    }
    if (desc.m == 0u || desc.k == 0u || desc.n == 0u || desc.k % 16u != 0u || desc.n % 32u != 0u) {
        return set_err(err, "GEMM needs M > 0, K a multiple of 16 and N a multiple of 32");
    }
    if (desc.k > (1u << 16u) || desc.n > (1u << 20u) || desc.m > (1u << 16u)) {
        return set_err(err, "GEMM dimension is too large");
    }
    if (!std::isfinite(desc.scale) || desc.scale <= 0.0f) {
        return set_err(err, "GEMM scale must be finite and positive");
    }
    if (options.num_cores == 0u || options.num_cores > profile.cores_per_tile) {
        return set_err(err, "num_cores must be between 1 and the cores in a tile");
    }
    if ((options.num_cores > 1u || desc.m > 1u) && !options.allow_unverified) {
        return set_err(err, "multi-core and M > 1 streams are not hardware-verified; "
                            "set allow_unverified to build them");
    }
    if (desc.has_bias && (options.num_cores > 1u || desc.precision != GemmPrecision::INT8)) {
        return set_err(err, "bias is supported for INT8 on one core only");
    }
    if (is_fp8(desc.precision) &&
        std::strcmp(profile.name, santafe_a0_packet_profile().name) != 0) {
        return set_err(err, "FP8 weights are only known to work on Tensor G6");
    }
    if (desc.weight_channel_mask == 0u) {
        return set_err(err, "weight channel mask must not be zero");
    }

    if (desc.weight_bits != 8u) {
        if (desc.weight_bits != 4u && desc.weight_bits != 2u) {
            return set_err(err, "weight_bits must be 8, 4 or 2");
        }
        if (std::strcmp(profile.name, santafe_a0_packet_profile().name) != 0) {
            return set_err(err, "4-bit and 2-bit weights are only known to work on Tensor G6");
        }
        if (is_fp8(desc.precision) || options.num_cores > 1u || desc.m > 1u || desc.has_bias ||
            desc.n > kTilesPerCluster * kGemmBlockChannels) {
            return set_err(err, "4-bit and 2-bit weights need M = 1, one core, N <= 512, no bias "
                                "and INT8 or W8A16 precision");
        }
    }

    GemmStreamPlan plan;
    plan.weight_bits = desc.weight_bits;
    plan.depth_group = desc.precision == GemmPrecision::INT8 ? 4u : 2u;
    plan.steps = desc.k / plan.depth_group;
    plan.passes = static_cast<uint32_t>(ceil_div(plan.steps, kGemmWideRing));
    if (plan.passes < 2u) {
        return set_err(err, "K is too small: the GEMM needs more than one 12-step pass");
    }
    plan.num_cores = options.num_cores;
    plan.blocks = desc.n / kGemmBlockChannels;
    if (desc.m > 1u) {
        plan.rows_per_core = static_cast<uint32_t>(ceil_div(desc.m, plan.num_cores));
        if (uint64_t{plan.num_cores - 1u} * plan.rows_per_core >= desc.m) {
            return set_err(err, "num_cores leaves a core without rows");
        }
        if (kFirstAccumulatorRow + plan.rows_per_core + (desc.has_bias ? 1u : 0u) > kWideRows) {
            return set_err(err, "too many rows per core for the accumulators");
        }
    }
    if (plan.num_cores > 1u) {
        plan.split = desc.m > 1u ? GemmSplit::ROWS : GemmSplit::CHANNELS;
    }

    // Fewest iterations that fit 16 tiles, without a core that has fewer blocks than the others.
    const uint32_t split_cores = plan.split == GemmSplit::CHANNELS ? plan.num_cores : 1u;
    plan.blocks_per_core =
        static_cast<uint32_t>(ceil_div(plan.blocks, kTilesPerCluster * split_cores));
    while (plan.blocks % plan.blocks_per_core != 0u) {
        ++plan.blocks_per_core;
    }
    uint32_t slots = plan.blocks / plan.blocks_per_core;
    if (plan.split == GemmSplit::CHANNELS) {
        plan.num_cores = std::min(plan.num_cores, slots);
        if (plan.num_cores == 1u) {
            return set_err(err, "N is too small to split across cores");
        }
        plan.tiles = static_cast<uint32_t>(ceil_div(slots, plan.num_cores));
        plan.last_tile_cores = slots - (plan.tiles - 1u) * plan.num_cores;
    } else {
        plan.tiles = slots;
        plan.last_tile_cores = plan.num_cores;
    }
    plan.tile_mask = (1u << plan.tiles) - 1u;
    plan.core_mask = (1u << plan.num_cores) - 1u;
    plan.block_bytes = (desc.has_bias ? kGemmBiasHeaderBytes : 0u) +
                       size_t{4u} * desc.weight_bits * desc.k;
    plan.weight_bytes = plan.blocks * plan.block_bytes;

    if (desc.weight_offset % profile.row_bytes != 0u) {
        return set_err(err, "weight offset must be aligned to a shared-memory row");
    }
    if ((desc.weight_offset + plan.weight_bytes) / profile.row_bytes >= (1u << 24u)) {
        return set_err(err, "weight stream is too long for the sync target");
    }
    if (desc.activation_base % kNarrowAlign != 0u || desc.output_base % kNarrowAlign != 0u) {
        return set_err(err, "narrow-memory bases must be 32-byte aligned");
    }
    if (desc.activation_receives >= (1u << 23u)) {
        return set_err(err, "activation receive count is too large");
    }
    const Region act = activation_region(desc, plan);
    const Region res = output_region(desc, plan);
    if (act.end > profile.narrow_memory_bytes || res.end > profile.narrow_memory_bytes) {
        return set_err(err, "activations and outputs do not fit in narrow memory");
    }
    if (act.begin < res.end && res.begin < act.end) {
        return set_err(err, "activation and output regions overlap");
    }

    if (plan.weight_bits != 8u) {
        const Region staging = {desc.weight_staging_base,
                                uint64_t{desc.weight_staging_base} + plan.block_bytes};
        if (desc.weight_staging_base % kNarrowReceiveBeatBytes != 0u) {
            return set_err(err, "weight staging base must be 64-byte aligned");
        }
        if (staging.end > profile.narrow_memory_bytes) {
            return set_err(err, "staged weights do not fit in narrow memory");
        }
        if ((staging.begin < act.end && act.begin < staging.end) ||
            (staging.begin < res.end && res.begin < staging.end)) {
            return set_err(err, "staged weights overlap the activations or outputs");
        }
    }

    plan.hardware_verified =
        options.num_cores == 1u && desc.m == 1u && is_hardware_verified(profile, desc);
    *out = plan;
    return true;
}

size_t gemm_stream_weight_offset(const GemmStreamPlan& plan, uint32_t oc, uint32_t ic) {
    const uint32_t g = plan.depth_group;
    const uint32_t k = plan.steps * g;
    if (plan.weight_bits != 8u) {
        return santafe_weight_offset(oc, ic, k, g, false) * plan.weight_bits / 8u;
    }
    if (plan.split != GemmSplit::CHANNELS) {
        return santafe_weight_offset(oc, ic, k, g, plan.block_bytes != size_t{32u} * k);
    }
    const GemmBlockPlacement at =
        gemm_block_placement(oc / kGemmBlockChannels, plan.num_cores, plan.blocks_per_core);
    const uint32_t cores = at.tile + 1u == plan.tiles ? plan.last_tile_cores : plan.num_cores;
    const uint32_t step = ic / g;
    const uint32_t pass = step / kGemmWideRing;
    const uint32_t rows = std::min(kGemmWideRing, plan.steps - pass * kGemmWideRing);
    const size_t row = size_t{at.tile} * plan.num_cores * plan.blocks_per_core * plan.steps +
                       size_t{at.iter} * cores * plan.steps +
                       size_t{pass} * cores * kGemmWideRing + size_t{at.core} * rows +
                       step % kGemmWideRing;
    return row * 32u * g + size_t{oc % kGemmBlockChannels} * g + ic % g;
}

namespace {

bool pack_sub_byte_weights(const GemmStreamPlan& plan, const int8_t* weights_nk, uint32_t n,
                           uint32_t k, std::vector<uint8_t>* out, std::string* err) {
    if (weights_nk == nullptr) {
        return set_err(err, "weights must not be null");
    }
    const int32_t half = 1 << (plan.weight_bits - 1u);
    std::vector<uint8_t> packed(plan.weight_bytes, 0u);
    for (uint32_t oc = 0u; oc < n; ++oc) {
        for (uint32_t ic = 0u; ic < k; ++ic) {
            const int32_t w = weights_nk[size_t{oc} * k + ic];
            if (w < -half || w >= half) {
                return set_err(err, "a weight does not fit weight_bits");
            }
            const size_t element = santafe_weight_offset(oc, ic, k, plan.depth_group, false);
            const uint32_t shift = static_cast<uint32_t>(element * plan.weight_bits % 8u);
            packed[element * plan.weight_bits / 8u] |= static_cast<uint8_t>((w + half) << shift);
        }
    }
    *out = std::move(packed);
    return true;
}

}  // namespace

bool pack_gemm_stream_weights(const GemmStreamPlan& plan, const int8_t* weights_nk,
                              const int32_t* bias_n, std::vector<uint8_t>* out,
                              std::string* err) {
    if (out == nullptr) {
        return set_err(err, "out must not be null");
    }
    const uint32_t n = plan.blocks * kGemmBlockChannels;
    const uint32_t k = plan.steps * plan.depth_group;
    if (plan.weight_bits != 8u) {
        return pack_sub_byte_weights(plan, weights_nk, n, k, out, err);
    }
    const bool has_bias = plan.block_bytes != size_t{32u} * k;
    std::vector<uint8_t> packed;
    if (!santafe_pack_weights(weights_nk, bias_n, n, k, plan.depth_group, has_bias, &packed, err)) {
        return false;
    }
    if (plan.split == GemmSplit::CHANNELS) {
        const size_t row_bytes = size_t{32u} * plan.depth_group;
        std::vector<uint8_t> interleaved(packed.size(), 0u);
        for (uint32_t block = 0u; block < plan.blocks; ++block) {
            for (uint32_t step = 0u; step < plan.steps; ++step) {
                const uint32_t oc = block * kGemmBlockChannels;
                const uint32_t ic = step * plan.depth_group;
                std::memcpy(interleaved.data() + gemm_stream_weight_offset(plan, oc, ic),
                            packed.data() +
                                santafe_weight_offset(oc, ic, k, plan.depth_group, has_bias),
                            row_bytes);
            }
        }
        packed = std::move(interleaved);
    }
    *out = std::move(packed);
    return true;
}

bool pack_gemm_stream_fp8_weights(const GemmStreamPlan& plan, const uint8_t* codes_nk,
                                  std::vector<uint8_t>* out, std::string* err) {
    if (codes_nk == nullptr || out == nullptr) {
        return set_err(err, "codes and out must not be null");
    }
    if (plan.depth_group != 2u) {
        return set_err(err, "FP8 weights need a plan with 16-bit activations");
    }
    if (plan.weight_bits != 8u) {
        return set_err(err, "FP8 weights require an 8-bit weight plan");
    }
    const uint32_t n = plan.blocks * kGemmBlockChannels;
    const uint32_t k = plan.steps * plan.depth_group;
    std::vector<uint8_t> packed(size_t{n} * k);
    for (uint32_t oc = 0u; oc < n; ++oc) {
        for (uint32_t ic = 0u; ic < k; ++ic) {
            packed[gemm_stream_weight_offset(plan, oc, ic)] = codes_nk[size_t{oc} * k + ic];
        }
    }
    *out = std::move(packed);
    return true;
}

bool build_gemm_stream(const EdgeTpuPacketProfile& profile, const GemmStreamDesc& desc,
                       const GemmStreamOptions& options, GemmStream* out, std::string* err) {
    if (out == nullptr) {
        return set_err(err, "out must not be null");
    }
    GemmStream stream;
    if (!plan_gemm_stream(profile, desc, options, &stream.plan, err) ||
        !StreamBuilder(profile, desc, stream.plan, err).build(&stream)) {
        return false;
    }
    *out = std::move(stream);
    return true;
}

}  // namespace freetile
