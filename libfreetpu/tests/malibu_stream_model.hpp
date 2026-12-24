// SPDX-License-Identifier: Apache-2.0
// Host model of a Tensor G6 (santafe_a0) GEMM program: all seven instruction chunks, the tile
// engines, sync flags, narrow and wide memory, and the DRAM streams.
//
// The scalar core and the tile engines run in an order picked by a seed, so a missing wait shows up
// on some seed as a wrong result, a stale read or a stall. Memory remembers which call wrote it.
//
// The rules follow docs/isa-gemm/tensor_g6_gemm_packets.md and were calibrated on streams that ran on
// Tensor G6. This is a model: it cannot show that the hardware follows them.

#pragma once

#include "freetile/edgetpu_gemm_packets.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace malibu_model {

using Bytes = std::vector<uint8_t>;
using Chunks = std::array<Bytes, 7>;

constexpr uint32_t kTiles = 16u;
constexpr uint32_t kCores = 6u;
constexpr uint32_t kChannels = 6u;
constexpr size_t kFlitBytes = 64u;     // ring beat and shared-memory row
constexpr size_t kWideRowBytes = 128u;
constexpr uint32_t kWideRows = 64u;
// Output bursts (0x400) one tile can hold before the scalar core fences the first. On Tensor G6 two run
// on any number of tiles. Three hang with four tiles, and four hang with one or two.
constexpr uint32_t kMaxUnfencedDrains = 2u;

struct Program {
  const Chunks* chunks = nullptr;
  const uint8_t* input = nullptr;
  size_t input_bytes = 0u;
  const uint8_t* params = nullptr;
  size_t param_bytes = 0u;
  uint32_t narrow_reservation = 0u;  // Executable field 14, bytes over all 16 tiles
};

struct Instr {
  uint32_t tag = 0u;
  uint32_t chunk = 0u;
  uint32_t tile_mask = 0u;
  Bytes raw;
  freetile::TensorOpDesc op;
  freetile::RingInfeedDesc infeed;
  freetile::RingReceiveDesc receive;
  freetile::RingTransmitDesc transmit;
  freetile::MeshTransferDesc mesh;
  freetile::NarrowToWideDesc to_wide;
  freetile::WideToNarrowDesc to_narrow;
  freetile::NarrowCopyDesc copy;
  freetile::TileLoadStoreDesc load;
};

inline uint64_t bits(const Bytes& b, size_t lo, uint32_t width) {
  uint64_t v = 0u;
  for (uint32_t i = 0u; i < width; ++i) {
    v |= static_cast<uint64_t>((b[(lo + i) / 8u] >> ((lo + i) % 8u)) & 1u) << i;
  }
  return v;
}

inline bool is_tensor_op(uint32_t tag) {
  return tag == 0x040u || tag == 0x100u || tag == 0x200u || tag == 0x240u;
}

// Splits the chunks into packets and decodes them. TensorOp deltas resolve against the last TensorOp
// issued, whatever tiles it went to. Sequence IDs must be consecutive over the whole program.
inline bool parse(const Chunks& chunks, std::vector<Instr>* out, std::string* err) {
  const freetile::EdgeTpuPacketProfile& p = freetile::santafe_a0_packet_profile();
  freetile::TensorOpDesc issued;
  out->clear();
  for (uint32_t c = 0u; c < chunks.size(); ++c) {
    const Bytes& chunk = chunks[c];
    for (size_t off = 0u; off < chunk.size();) {
      Instr in;
      in.chunk = c;
      in.tag = (chunk[off] | (static_cast<uint32_t>(chunk[off + 1u]) << 8u)) & 0xFC0u;
      const bool delta = is_tensor_op(in.tag) && (chunk[off + 9u] & 0x10u) != 0u;
      size_t flits = 0u;
      uint32_t seq_lo = 48u;
      switch (in.tag) {
        case 0x040u: case 0x100u: case 0x200u: case 0x240u:
          flits = 20u;
          if (delta) {
            const uint32_t n = (chunk[off + 9u] >> 5u) | ((chunk[off + 10u] & 0xFu) << 3u);
            flits = (12u + 4u * n + 15u) / 16u;
          }
          break;
        case 0x3C0u: flits = 16u; break;
        case 0x400u: flits = 8u; break;
        case 0x440u: flits = 9u; break;
        case 0x4C0u: flits = 11u; break;
        case 0x500u: flits = 10u; break;
        case 0x5C0u: flits = 17u; break;
        case 0x640u: flits = 13u; break;
        case 0x680u: flits = 2u; seq_lo = 28u; break;
        case 0x6C0u: flits = 1u; seq_lo = 28u; break;
        case 0x900u: flits = 6u; seq_lo = 12u; break;
        case 0x940u: flits = 3u; seq_lo = 12u; break;
        case 0x980u: flits = 4u; seq_lo = 12u; break;
        case 0x9C0u: flits = 4u; seq_lo = 12u; break;
        case 0xA40u: flits = 6u; seq_lo = 12u; break;
        default: break;
      }
      if (flits == 0u || off + flits * 16u > chunk.size()) {
        *err = "unknown packet in chunk " + std::to_string(c);
        return false;
      }
      in.raw.assign(chunk.begin() + static_cast<std::ptrdiff_t>(off),
                    chunk.begin() + static_cast<std::ptrdiff_t>(off + flits * 16u));
      off += flits * 16u;
      const bool last = c + 1u == chunks.size() && off == chunk.size();
      if (!last && bits(in.raw, seq_lo, 16u) != out->size()) {
        *err = "sequence IDs are not consecutive at packet " + std::to_string(out->size());
        return false;
      }
      in.tile_mask = static_cast<uint32_t>(bits(in.raw, 12u, 16u));

      const uint8_t* b = in.raw.data();
      const size_t size = in.raw.size();
      bool ok = true;
      if (is_tensor_op(in.tag)) {
        ok = delta ? freetile::decode_tensor_op_delta(p, issued, b, size, &in.op, err)
                   : freetile::decode_gemm_packet(p, b, size, &in.op, err);
        issued = in.op;
      } else if (in.tag == 0x980u) {
        ok = freetile::decode_gemm_packet(p, b, size, &in.infeed, err);
      } else if (in.tag == 0x440u) {
        ok = freetile::decode_gemm_packet(p, b, size, &in.receive, err);
      } else if (in.tag == 0x400u) {
        ok = freetile::decode_gemm_packet(p, b, size, &in.transmit, err);
      } else if (in.tag == 0x5C0u) {
        ok = freetile::decode_gemm_packet(p, b, size, &in.mesh, err);
      } else if (in.tag == 0x4C0u) {
        ok = freetile::decode_gemm_packet(p, b, size, &in.to_wide, err);
      } else if (in.tag == 0x500u) {
        ok = freetile::decode_gemm_packet(p, b, size, &in.to_narrow, err);
      } else if (in.tag == 0x3C0u) {
        ok = freetile::decode_gemm_packet(p, b, size, &in.copy, err);
      } else if (in.tag == 0x6C0u) {
        ok = freetile::decode_gemm_packet(p, b, size, &in.load, err);
      }
      if (!ok) return false;
      out->push_back(std::move(in));
    }
  }
  return true;
}

// Addresses a traversal visits, split into steps that end with each iteration of loop `level`. A ring
// is two buffers of ring_size units that alternate with ring_loop.
inline std::vector<std::vector<int64_t>> walk(const freetile::Traversal& t, uint32_t level) {
  std::vector<std::vector<int64_t>> steps(1u);
  std::array<uint32_t, 8> i{};
  uint32_t ring_pass = 0u;
  for (;;) {
    const bool short_pass = t.last_loop != 0u && i[t.last_loop] == t.loops[t.last_loop].trip;
    const uint32_t limit = short_pass ? t.last_trip : t.loops[0].trip;
    for (i[0] = 0u; i[0] <= limit; ++i[0]) {
      int64_t a = t.base;
      if (t.ring_loop != 0u) a += static_cast<int64_t>(t.ring_size) * (ring_pass % 2u);
      for (uint32_t l = 0u; l < 8u; ++l) {
        a += t.loops[l].affects_address ? t.loops[l].step * i[l] : 0;
      }
      if (level == 0u && !steps.back().empty()) steps.emplace_back();
      steps.back().push_back(a);
    }
    i[0] = 0u;
    uint32_t l = 1u;
    while (l < 8u && i[l] == t.loops[l].trip) {
      i[l++] = 0u;
    }
    if (l == 8u) return steps;
    ++i[l];
    if (l >= level) steps.emplace_back();
    if (l >= t.ring_loop) ++ring_pass;
  }
}

inline float bits_to_float(uint32_t v) {
  float f = 0.0f;
  std::memcpy(&f, &v, sizeof(f));
  return f;
}

inline uint16_t float_to_half(float f) {
  uint32_t v = 0u;
  std::memcpy(&v, &f, sizeof(v));
  const uint32_t sign = (v >> 16u) & 0x8000u;
  const float a = std::fabs(f);
  if (a == 0.0f) return static_cast<uint16_t>(sign);
  if (!(a < 65520.0f)) return static_cast<uint16_t>(sign | 0x7C00u);
  int exp = 0;
  (void)std::frexp(a, &exp);
  const int e = std::max(exp - 1, -14);
  const uint32_t mant = static_cast<uint32_t>(std::nearbyint(std::ldexp(a, 10 - e)));
  // A mantissa that rounds up to 2048 carries into the exponent.
  return static_cast<uint16_t>(
      sign | (mant < 1024u ? mant : (static_cast<uint32_t>(e + 15) << 10u) + (mant - 1024u)));
}

inline float half_to_float(uint16_t h) {
  const uint32_t e = (h >> 10u) & 0x1Fu;
  const uint32_t m = h & 0x3FFu;
  const float a = e == 0u ? std::ldexp(static_cast<float>(m), -24)
                          : std::ldexp(static_cast<float>(1024u + m), static_cast<int>(e) - 25);
  return (h & 0x8000u) != 0u ? -a : a;
}

class Device {
 public:
  Device() : tiles_(kTiles) {
    for (Tile& t : tiles_) {
      t.narrow.resize(kNarrowBytes);
      for (auto& core : t.wide) {
        for (Row& row : core) row.data.assign(kWideRowBytes, 0u);
      }
    }
  }

  // Changes the decoded program before it runs, for negative controls.
  std::function<void(std::vector<Instr>*)> edit;

  // Runs one program. Tile memory and sync flags keep their state from one call to the next.
  bool run(const Program& program, uint32_t seed, Bytes* output, std::string* err) {
    if (failed_) {  // the last program was cut off
      for (Tile& t : tiles_) {
        for (auto& flag : t.flags) flag.fill(0u);
        t.notified = t.to_notify = 0u;
      }
    }
    program_ = program;
    err_ = err;
    failed_ = true;
    ++call_;
    rng_ = seed * 2654435761u + 88172645u;
    pc_ = 0u;
    output_.clear();
    output_bytes_ = 0u;
    arrivals_ = 0u;
    drains_.clear();
    fenced_ = 0u;
    input_dma_ = param_dma_ = false;
    infeed_pending_.clear();
    strict_infeed_fence_ = (seed & 1u) != 0u;
    if (!parse(*program.chunks, &code_, err)) return false;
    if (edit) edit(&code_);
    failed_ = false;
    reserved_ = program.narrow_reservation / kTiles;
    if (reserved_ > kNarrowBytes) return fail("narrow memory reservation exceeds the model");
    for (Tile& t : tiles_) {
      t.queue.clear();
      t.head = 0u;
      for (auto& fifo : t.ring) fifo.clear();
      t.macs = 0u;
    }
    // Fixed random priorities for the scalar core and each engine, with some noise.
    std::array<uint32_t, kEngines + 1u> priority{};
    for (uint32_t& v : priority) v = next() % 1024u;

    for (;;) {
      bool done = pc_ == code_.size();
      bool progress = false;
      std::array<uint32_t, kEngines + 1u> order{};
      for (uint32_t i = 0u; i < order.size(); ++i) order[i] = i;
      const uint32_t noise = next();
      std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return priority[a] + ((noise >> (a * 3u)) & 7u) * 64u <
               priority[b] + ((noise >> (b * 3u)) & 7u) * 64u;
      });
      const uint32_t first = next() % kTiles;
      for (uint32_t unit : order) {
        if (unit == kEngines) {
          progress = pc_ < code_.size() && scalar_step();
        } else {
          for (uint32_t k = 0u; k < kTiles && !progress; ++k) {
            progress = tile_step((first + k) % kTiles, static_cast<Engine>(unit));
          }
        }
        if (failed_) return false;
        if (progress) break;
      }
      if (progress) continue;
      for (const Tile& t : tiles_) done = done && t.head == t.queue.size();
      if (!done) return fail(describe_stall());
      break;
    }
    for (const Tile& t : tiles_) {
      for (const auto& fifo : t.ring) {
        if (!fifo.empty()) return fail("ring data left over");
      }
    }
    if (output_.size() != output_bytes_) return fail("output DMA and drained bytes differ");
    *output = output_;
    return true;
  }

  const std::vector<Instr>& code() const { return code_; }
  uint32_t macs_on_tile(uint32_t tile) const { return tiles_[tile].macs; }

 private:
  enum Engine : uint32_t {
    kCopy, kMesh, kToWide, kReceive, kToNarrow, kTransmit, kTensor, kFence, kEngines
  };
  static constexpr size_t kNarrowBytes = 64u * 1024u;

  struct Item {
    size_t instr = 0u;
    Engine engine = kFence;
    uint32_t step = 0u;
    bool done = false;
    // Filled on the first step.
    std::vector<std::vector<int64_t>> a, b, c, d;
    std::array<std::vector<std::pair<int64_t, std::vector<double>>>, kCores> acc;
  };
  struct Flit {
    Bytes data;
    int32_t infeed = -1;
  };
  struct Row {
    Bytes data;
    uint32_t call = 0u;  // 0: never written, or overwritten with scratch data
  };
  struct Byte {
    uint8_t v = 0u;
    uint32_t call = 0u;
  };
  struct Tile {
    std::vector<Byte> narrow;
    std::array<std::array<Row, kWideRows>, kCores> wide;
    std::array<std::array<uint32_t, 8>, 32> flags{};  // [flag][sub-flag]
    std::array<std::array<std::pair<uint32_t, uint32_t>, 4>, kCores> regs{};  // value, call
    std::array<std::deque<Flit>, kChannels> ring;
    std::array<std::vector<std::array<int32_t, 32>>, kCores> bias;
    std::vector<Item> queue;
    size_t head = 0u;
    uint32_t notified = 0u;  // fences that reported to the scalar core
    uint32_t to_notify = 0u;
    uint32_t macs = 0u;
  };

  uint32_t next() {
    rng_ ^= rng_ << 13;
    rng_ ^= rng_ >> 17;
    rng_ ^= rng_ << 5;
    return rng_;
  }

  bool fail(const std::string& msg) {
    if (!failed_) *err_ = msg;
    failed_ = true;
    return false;
  }

  std::string describe_stall() const {
    char tag[16];
    std::string s = "stall";
    if (pc_ < code_.size()) {
      std::snprintf(tag, sizeof(tag), "0x%03x", code_[pc_].tag);
      s += ", scalar core at packet " + std::to_string(pc_) + " (" + tag + ")";
    }
    for (uint32_t t = 0u; t < kTiles; ++t) {
      if (tiles_[t].head < tiles_[t].queue.size()) {
        const size_t i = tiles_[t].queue[tiles_[t].head].instr;
        std::snprintf(tag, sizeof(tag), "0x%03x", code_[i].tag);
        return s + ", tile " + std::to_string(t) + " at packet " + std::to_string(i) + " (" + tag + ")";
      }
    }
    return s;
  }

  static uint32_t channel(uint32_t mask) {
    uint32_t c = 0u;
    while (c + 1u < kChannels && ((mask >> c) & 1u) == 0u) ++c;
    return c;
  }

  // -------------------------------------------------------------------------------------------
  // Scalar core: issues packets in order, feeds the ring, waits in fences
  // -------------------------------------------------------------------------------------------

  static Engine engine_of(uint32_t tag) {
    switch (tag) {
      case 0x3C0u: return kCopy;
      case 0x5C0u: return kMesh;
      case 0x4C0u: return kToWide;
      case 0x440u: return kReceive;
      case 0x500u: return kToNarrow;
      case 0x400u: return kTransmit;
      case 0x680u: return kFence;
      default: return kTensor;  // TensorOps, 0x640 and 0x6c0
    }
  }

  bool scalar_step() {
    const Instr& in = code_[pc_];
    if (in.tag == 0x900u) {
      if (!fence_open(in)) return false;
      if (is_drain_fence(in)) {
        // Only a passed fence lets the next output burst start: it moves the ring token on every tile.
        for (; 2u * fenced_ < drain_events(in); ++fenced_) {
          for (Tile& t : tiles_) ++t.flags[17][0];
        }
      }
    } else if (in.tag == 0x980u) {
      if (!infeed(in)) return false;
    } else if (in.tag == 0xA40u) {
      const uint32_t kind = static_cast<uint32_t>(bits(in.raw, 32u, 3u));
      const size_t bytes = static_cast<size_t>(bits(in.raw, 435u, 32u)) + 1u;
      if (kind == 1u) {
        input_dma_ = bytes == program_.input_bytes;
        if (!input_dma_) return fail("input DMA size");
      } else if (kind == 2u) {
        param_dma_ = bytes == program_.param_bytes;
        if (!param_dma_) return fail("parameter DMA size");
      } else {
        output_bytes_ = bytes;
      }
    } else if (in.tag == 0x9C0u) {
      if (bits(in.raw, 399u, 24u) != output_bytes_ ||
          bits(in.raw, 306u, 6u) != (output_bytes_ - 1u) % kFlitBytes ||
          bits(in.raw, 312u, 6u) != std::min(output_bytes_, kFlitBytes) - 1u) {
        return fail("outfeed size");
      }
    } else if (in.tag != 0x940u) {
      if (in.tile_mask == 0u) return fail("tile packet without tiles");
      if (in.tag == 0x400u && in.transmit.target_mask == freetile::kRingSharedMemoryTarget) {
        drains_.push_back(in.tile_mask);
        uint32_t unfenced = 0u;
        for (size_t i = fenced_; i < drains_.size(); ++i) {
          unfenced += (drains_[i] & in.tile_mask) != 0u ? 1u : 0u;
        }
        if (unfenced > kMaxUnfencedDrains) return fail("too many output bursts queued on one tile");
      }
      for (uint32_t t = 0u; t < kTiles; ++t) {
        if (((in.tile_mask >> t) & 1u) == 0u) continue;
        Item item;
        item.instr = pc_;
        item.engine = engine_of(in.tag);
        if (item.engine == kFence && ((bits(in.raw, 128u, 64u) >> 24u) & 1u) != 0u) {
          ++tiles_[t].to_notify;
        }
        tiles_[t].queue.push_back(std::move(item));
      }
    }
    ++pc_;
    return true;
  }

  // Drain fences count two events for each transmission that reached shared memory.
  static bool is_drain_fence(const Instr& in) { return bits(in.raw, 699u, 1u) != 0u; }
  static uint64_t drain_events(const Instr& in) { return bits(in.raw, 269u, 25u); }

  bool fence_open(const Instr& in) const {
    // Fences with a tile mask wait for the notifying 0x680 packets of those tiles.
    const uint32_t mask = static_cast<uint32_t>(bits(in.raw, 32u, 16u));
    for (uint32_t t = 0u; t < kTiles; ++t) {
      if (((mask >> t) & 1u) != 0u && tiles_[t].notified < tiles_[t].to_notify) return false;
    }
    if (is_drain_fence(in) && 2u * arrivals_ < drain_events(in)) return false;
    // It is not known whether bit 718 waits for the previous infeed. Odd seeds assume that it does.
    if (bits(in.raw, 718u, 1u) != 0u && strict_infeed_fence_) {
      for (size_t pending : infeed_pending_) {
        if (pending != 0u) return false;
      }
    }
    return true;
  }

  bool infeed(const Instr& in) {
    const freetile::RingInfeedDesc& f = in.infeed;
    const bool params = f.kind == freetile::InfeedKind::PARAMETER;
    if (params ? !param_dma_ : !input_dma_) return fail("infeed before its DMA");
    const uint8_t* src = params ? program_.params : program_.input;
    const size_t src_bytes = params ? program_.param_bytes : program_.input_bytes;
    const size_t ring_rows = (params ? 128u : 16u) * 1024u / kFlitBytes;
    const size_t row0 = static_cast<size_t>(f.watchers[0].target - 1);
    if (f.shared_memory.base != row0 % (2u * ring_rows) || f.shared_memory.ring_size != ring_rows) {
      return fail("infeed base and sync target disagree");
    }
    const uint32_t ch = channel(f.channel_mask);
    for (uint32_t t = 0u; t < kTiles; ++t) {
      if (((f.target_mask >> t) & 1u) == 0u) continue;
      // Holds in every stream that ran on hardware.
      bool posted = false;
      for (const Item& item : tiles_[t].queue) {
        posted = posted || (!item.done && item.engine == kReceive &&
                            code_[item.instr].receive.channel_mask == f.channel_mask);
      }
      if (!posted) return fail("infeed without a queued receive on tile " + std::to_string(t));
    }

    size_t rows = 0u;
    for (const auto& step : walk(f.shared_memory, 1u)) rows += step.size();
    const int32_t id = static_cast<int32_t>(infeed_pending_.size());
    infeed_pending_.push_back(0u);
    for (size_t r = 0u; r < rows; ++r) {
      const size_t at = (row0 + r) * kFlitBytes;
      if (at >= src_bytes) return fail("infeed past the end of its stream");
      Bytes row(kFlitBytes, 0u);
      std::memcpy(row.data(), src + at, std::min(kFlitBytes, src_bytes - at));
      Bytes wire = row;
      if (f.unpack_u8_to_bf16) {
        wire.assign(2u * kFlitBytes, 0u);
        for (size_t i = 0u; i < kFlitBytes; ++i) {
          const float v = static_cast<float>(row[i]) - static_cast<float>(f.unpack_zero_point);
          uint32_t b = 0u;
          std::memcpy(&b, &v, sizeof(b));
          wire[2u * i] = static_cast<uint8_t>(b >> 16u);
          wire[2u * i + 1u] = static_cast<uint8_t>(b >> 24u);
        }
      }
      push(wire, f.target_mask, ch, id);
    }
    return true;
  }

  void push(const Bytes& burst, uint32_t tiles, uint32_t ch, int32_t infeed_id) {
    for (size_t off = 0u; off < burst.size(); off += kFlitBytes) {
      const size_t n = std::min(kFlitBytes, burst.size() - off);
      Flit flit;
      flit.infeed = infeed_id;
      flit.data.assign(burst.begin() + static_cast<std::ptrdiff_t>(off),
                       burst.begin() + static_cast<std::ptrdiff_t>(off + n));
      for (uint32_t t = 0u; t < kTiles; ++t) {
        if (((tiles >> t) & 1u) == 0u) continue;
        tiles_[t].ring[ch].push_back(flit);
        if (infeed_id >= 0) ++infeed_pending_[static_cast<size_t>(infeed_id)];
      }
    }
  }

  // -------------------------------------------------------------------------------------------
  // Tile engines: in order within an engine, concurrent between engines, held back by 0x680
  // -------------------------------------------------------------------------------------------

  bool tile_step(uint32_t t, Engine engine) {
    Tile& tile = tiles_[t];
    for (size_t i = tile.head; i < tile.queue.size(); ++i) {
      Item& item = tile.queue[i];
      if (item.done) continue;
      if (item.engine == engine) {
        const Instr& in = code_[item.instr];
        bool progress = false;
        switch (engine) {
          case kCopy: progress = copy(&tile, in, &item); break;
          case kMesh: progress = mesh(&tile, in, &item); break;
          case kToWide: progress = to_wide(&tile, in, &item); break;
          case kReceive: progress = receive(&tile, in, &item); break;
          case kToNarrow: progress = to_narrow(&tile, in, &item); break;
          case kTransmit: progress = transmit(&tile, in, &item); break;
          case kTensor: progress = tensor(&tile, in, &item); break;
          case kFence: progress = fence(&tile, in, &item, i); break;
          case kEngines: break;
        }
        while (tile.head < tile.queue.size() && tile.queue[tile.head].done) ++tile.head;
        return progress;
      }
      if (item.engine == kFence) return false;  // blocks everything behind it
    }
    return false;
  }

  // 0x680 waits for a set of engines. With the full reset mask it then clears their sync flags.
  bool fence(Tile* tile, const Instr& in, Item* item, size_t index) {
    const uint64_t w1 = bits(in.raw, 64u, 64u);
    const uint32_t engines = static_cast<uint32_t>(w1 & 0xFFu);
    const uint32_t cores = static_cast<uint32_t>((w1 >> 8u) & 0x3Fu);
    // Known masks: 0xF9 leaves out the ring transmit engines (bits 1 and 2), 0x20 is 0x4c0 only.
    std::array<bool, kEngines> waits{};
    waits[kTensor] = cores != 0u;
    waits[kTransmit] = (engines & 0x02u) != 0u;
    waits[kToWide] = (engines & 0x20u) != 0u;
    for (Engine e : {kCopy, kMesh, kReceive, kToNarrow}) waits[e] = (engines & 0xF9u) == 0xF9u;
    for (size_t i = tile->head; i < index; ++i) {
      if (!tile->queue[i].done && waits[tile->queue[i].engine]) return false;
    }
    if ((w1 >> 39u) == 0x1FFFFFu) {
      const auto clear = [&](Engine e, std::initializer_list<uint32_t> flags) {
        for (uint32_t f : flags) {
          if (waits[e]) tile->flags[f].fill(0u);
        }
      };
      clear(kTensor, {0u, 1u, 21u});
      clear(kMesh, {5u});
      clear(kToNarrow, {12u});
      clear(kToWide, {13u});
      clear(kReceive, {14u});
      clear(kTransmit, {17u});
      clear(kCopy, {19u});
    }
    if (((bits(in.raw, 128u, 64u) >> 24u) & 1u) != 0u) ++tile->notified;
    item->done = true;
    return true;
  }

  template <typename Watchers>
  bool ready(const Tile& tile, const Watchers& watchers, uint32_t step) const {
    for (const freetile::SyncWatcher& w : watchers) {
      if (w.enable && static_cast<int64_t>(tile.flags[w.flag][w.sub_flag]) <
                          w.target + int64_t{w.increment} * step) {
        return false;
      }
    }
    return true;
  }

  bool in_reservation(int64_t addr, size_t n) {
    if (addr >= 0 && static_cast<size_t>(addr) + n <= reserved_) return true;
    return fail("narrow access outside the reservation at " + std::to_string(addr));
  }

  void write_narrow(Tile* tile, int64_t addr, const uint8_t* src, size_t n) {
    if (!in_reservation(addr, n)) return;
    for (size_t i = 0u; i < n; ++i) {
      tile->narrow[static_cast<size_t>(addr) + i] = {src[i], call_};
    }
  }

  bool read_narrow(const Tile& tile, int64_t addr, uint8_t* dst, size_t n, const char* who) {
    if (!in_reservation(addr, n)) return false;
    for (size_t i = 0u; i < n; ++i) {
      const Byte& b = tile.narrow[static_cast<size_t>(addr) + i];
      if (b.call != call_) return fail(std::string(who) + " reads stale narrow memory");
      dst[i] = b.v;
    }
    return true;
  }

  bool finish(Item* item, size_t steps) {
    if (++item->step == steps) item->done = true;
    return !failed_;
  }

  bool copy(Tile* tile, const Instr& in, Item* item) {
    const freetile::NarrowCopyDesc& d = in.copy;
    if (!ready(*tile, d.source_watchers, item->step)) return false;
    if (item->a.empty()) {
      item->a = walk(d.source, 1u);
      item->b = walk(d.destination, 1u);
    }
    const auto& from = item->a[item->step];
    const auto& to = item->b[item->step];
    if (from.size() != to.size() || d.source.beat_bytes_m1 != d.destination.beat_bytes_m1) {
      return fail("0x3c0 traversals disagree");
    }
    Bytes beat(d.source.beat_bytes_m1 + 1u);
    for (size_t i = 0u; i < from.size(); ++i) {
      if (!read_narrow(*tile, from[i], beat.data(), beat.size(), "0x3c0")) return false;
      write_narrow(tile, to[i], beat.data(), beat.size());
    }
    tile->flags[19][0] += d.produce_source.enable ? 1u : 0u;
    return finish(item, item->a.size());
  }

  // 0x5c0 and 0x4c0 prepare the lookup table of the next 0x200 through a scratch area. Whatever they
  // overwrite is lost.
  bool mesh(Tile* tile, const Instr& in, Item* item) {
    const freetile::Traversal& d = in.mesh.destination;
    for (const auto& step : walk(d, 1u)) {
      for (int64_t a : step) {
        if (!in_reservation(a, d.beat_bytes_m1 + 1u)) return false;
        for (size_t i = 0u; i <= d.beat_bytes_m1; ++i) tile->narrow[static_cast<size_t>(a) + i].call = 0u;
      }
    }
    ++tile->flags[5][0];
    return finish(item, 1u);
  }

  bool to_wide(Tile* tile, const Instr& in, Item* item) {
    const freetile::NarrowToWideDesc& d = in.to_wide;
    if (!ready(*tile, d.watchers, 0u)) return false;
    for (uint32_t c = 0u; c < kCores; ++c) {
      if (((d.core_mask >> c) & 1u) != 0u) tile->wide[c][d.destination.base].call = 0u;
    }
    ++tile->flags[13][0];
    return finish(item, 1u);
  }

  void pop(std::deque<Flit>* fifo) {
    if (fifo->front().infeed >= 0) --infeed_pending_[static_cast<size_t>(fifo->front().infeed)];
    fifo->pop_front();
  }

  // Takes `n` bytes. Without a byte filter a beat must cover whole flits.
  bool take(std::deque<Flit>* fifo, size_t n, bool filtered, Bytes* out) {
    out->clear();
    while (n > 0u) {
      Bytes& data = fifo->front().data;
      const size_t k = std::min(n, data.size());
      if (!filtered && k != data.size()) return fail("receive beat splits a ring flit");
      out->insert(out->end(), data.begin(), data.begin() + static_cast<std::ptrdiff_t>(k));
      n -= k;
      if (k == data.size()) {
        pop(fifo);
      } else {
        data.erase(data.begin(), data.begin() + static_cast<std::ptrdiff_t>(k));
      }
    }
    return true;
  }

  bool receive(Tile* tile, const Instr& in, Item* item) {
    const freetile::RingReceiveDesc& d = in.receive;
    if (!ready(*tile, d.watchers, item->step)) return false;
    if (item->a.empty()) item->a = walk(d.destination, d.produce.loop);
    const auto& addresses = item->a[item->step];
    const size_t beat = d.destination.beat_bytes_m1 + 1u;
    const bool filtered = d.filter_a[0] != 0u || d.filter_a[1] != 0u;
    const bool prologue = d.destination.prologue_enable &&
                          item->step % (d.destination.loops[1].trip + 1u) == 0u;
    const size_t skip = filtered ? d.filter_b[0] : 0u;
    const size_t tail = filtered ? d.filter_b[2] : 0u;
    std::deque<Flit>& fifo = tile->ring[channel(d.channel_mask)];
    size_t available = 0u;
    const size_t need = skip + tail + addresses.size() * beat + (prologue ? kWideRowBytes : 0u);
    for (const Flit& f : fifo) {
      available += f.data.size();
      if (available >= need) break;
    }
    if (available < need) return false;

    Bytes data;
    const auto to_wide_row = [&](int64_t row) {
      if (row < 0 || row >= static_cast<int64_t>(kWideRows)) return fail("wide row out of range");
      for (uint32_t c = 0u; c < kCores; ++c) {
        if (((d.core_mask >> c) & 1u) != 0u) tile->wide[c][static_cast<size_t>(row)] = {data, call_};
      }
      return true;
    };
    if (prologue && (!take(&fifo, kWideRowBytes, false, &data) ||
                     !to_wide_row(d.destination.prologue_address[0]))) {
      return false;
    }
    if (skip > 0u && !take(&fifo, skip, true, &data)) return false;
    for (int64_t a : addresses) {
      if (!take(&fifo, beat, filtered, &data)) return false;
      if (d.to_wide_memory) {
        if (!to_wide_row(a)) return false;
      } else {
        write_narrow(tile, a, data.data(), data.size());
      }
    }
    if (tail > 0u && !take(&fifo, tail, true, &data)) return false;
    tile->flags[14][0] += d.produce.enable ? 1u : 0u;
    return finish(item, item->a.size());
  }

  bool transmit(Tile* tile, const Instr& in, Item* item) {
    const freetile::RingTransmitDesc& d = in.transmit;
    if (!ready(*tile, d.watchers, item->step)) return false;
    if (item->a.empty()) item->a = walk(d.source, d.produce_b.loop);
    Bytes burst(d.source.beat_bytes_m1 + 1u);
    const bool to_memory = (d.target_mask & freetile::kRingSharedMemoryTarget) != 0u;
    for (int64_t a : item->a[item->step]) {
      if (!read_narrow(*tile, a, burst.data(), burst.size(), "0x400")) return false;
      if (to_memory) {
        for (size_t off = 0u; off < burst.size(); off += kFlitBytes) {
          const size_t n = std::min(kFlitBytes, burst.size() - off);
          if (output_.size() % kFlitBytes + n > kFlitBytes) {
            return fail("output flit straddles a shared-memory row");
          }
          output_.insert(output_.end(), burst.begin() + static_cast<std::ptrdiff_t>(off),
                         burst.begin() + static_cast<std::ptrdiff_t>(off + n));
        }
      } else {
        push(burst, d.target_mask, channel(d.channel_mask), -1);
      }
    }
    // Ring tokens count on the tiles that receive. For shared memory the scalar core counts them.
    for (uint32_t t = 0u; t < kTiles; ++t) {
      if (((d.target_mask >> t) & 1u) != 0u) ++tiles_[t].flags[17][0];
    }
    arrivals_ += to_memory ? 1u : 0u;
    return finish(item, item->a.size());
  }

  // 0x500: one bias row per block. Blocks wait for the first weight pass and a free slot.
  bool to_narrow(Tile* tile, const Instr& in, Item* item) {
    const freetile::WideToNarrowDesc& d = in.to_narrow;
    if (!ready(*tile, d.watchers, item->step)) return false;
    if (item->step == 0u) {
      for (auto& core : tile->bias) core.clear();
    }
    for (uint32_t c = 0u; c < kCores; ++c) {
      std::array<int32_t, 32> values{};
      const Row& row = tile->wide[c][d.source.base];
      if (row.call != call_ && c == 0u) return fail("0x500 reads the bias of an earlier call");
      std::memcpy(values.data(), row.data.data(), kWideRowBytes);
      tile->bias[c].push_back(values);
    }
    ++tile->flags[12][0];
    return finish(item, d.source.loops[1].trip + 1u);
  }

  bool tensor(Tile* tile, const Instr& in, Item* item) {
    switch (in.tag) {
      case 0x640u:
        return finish(item, 1u);
      case 0x6C0u:
        if (in.load.register_index >= 4u) return fail("unknown 0x6c0 register");
        for (uint32_t c = 0u; c < kCores; ++c) {
          if (((in.load.core_mask >> c) & 1u) != 0u) {
            tile->regs[c][in.load.register_index] = {in.load.data, call_};
          }
        }
        return finish(item, 1u);
      case 0x040u:
        return mac(tile, in, item);
      default:
        return convert(tile, in, item);
    }
  }

  // 0x200 flips the sign bit of INT8 data (scale, spline table and zero points cancel), 0x240 turns
  // FP32 into FP16. Bytes that no core wrote stay invalid.
  bool convert(Tile* tile, const Instr& in, Item* item) {
    const freetile::TensorOpDesc& op = in.op;
    if (!ready(*tile, op.watchers, 0u)) return false;
    const auto from = walk(op.activation, 8u)[0];
    const auto to = walk(op.output, 8u)[0];
    const size_t in_beat = op.activation.beat_bytes_m1 + 1u;
    const size_t out_beat = op.output.beat_bytes_m1 + 1u;
    if (from.size() != to.size() || op.core_mask != 1u || op.header.base_register_enable != 0u ||
        in_beat != (in.tag == 0x240u ? 2u : 1u) * out_beat) {
      return fail("unexpected conversion packet");
    }
    for (size_t i = 0u; i < from.size(); ++i) {
      if (!in_reservation(from[i], in_beat) || !in_reservation(to[i], out_beat)) return false;
      const Byte* src = &tile->narrow[static_cast<size_t>(from[i])];
      Byte* dst = &tile->narrow[static_cast<size_t>(to[i])];
      if (in.tag == 0x200u) {
        for (size_t b = 0u; b < in_beat; ++b) {
          dst[b] = {static_cast<uint8_t>(src[b].v ^ 0x80u), src[b].call == call_ ? call_ : 0u};
        }
        continue;
      }
      for (size_t e = 0u; e < out_beat / 2u; ++e) {
        uint8_t raw[4]{};
        if (!read_narrow(*tile, from[i] + static_cast<int64_t>(4u * e), raw, 4u, "0x240")) return false;
        float f = 0.0f;
        std::memcpy(&f, raw, sizeof(f));
        const uint16_t h = float_to_half(f);
        const uint8_t half[2] = {static_cast<uint8_t>(h), static_cast<uint8_t>(h >> 8u)};
        write_narrow(tile, to[i] + static_cast<int64_t>(2u * e), half, 2u);
      }
    }
    ++tile->flags[1][0];
    tile->flags[21][0] += op.produce_activation.enable ? 1u : 0u;
    return finish(item, 1u);
  }

  bool mac(Tile* tile, const Instr& in, Item* item) {
    const freetile::TensorOpDesc& op = in.op;
    const uint32_t pass_loop = op.watchers[0].loop;
    if (item->a.empty()) {
      freetile::Traversal shared;
      for (uint32_t l = 0u; l < 8u; ++l) shared.loops[l].trip = op.trips[l];
      shared.last_trip = op.last_trip;
      shared.last_loop = op.last_loop;
      item->a = walk(shared, pass_loop);        // beats of each pass
      item->b = walk(op.activation, 8u);
      item->c = walk(op.weight, 8u);
      item->d = walk(op.accumulator, 8u);
      item->d.push_back(walk(op.output, 8u)[0]);
      size_t beats = 0u;
      for (const auto& pass : item->a) beats += pass.size();
      if (item->b[0].size() != beats || item->c[0].size() != beats || item->d[0].size() != beats) {
        return fail("MAC traversals disagree on the beat count");
      }
      if ((op.core_mask & (op.core_mask + 1u)) != 0u) return fail("MAC core mask has a gap");
      // On Tensor G6 a block that starts on the only accumulator of the last block corrupts it.
      const uint32_t blocks = op.trips[pass_loop + 1u] + 1u;
      const auto& acc = item->d[0];
      if (blocks > 1u && acc.front() == acc[beats / blocks - 1u] && acc.front() == acc[beats / blocks]) {
        return fail("MAC blocks share one accumulator");
      }
    }
    const uint32_t passes = op.trips[pass_loop] + 1u;  // per block
    const uint32_t pass = item->step % passes;
    const uint32_t block = item->step / passes;
    const freetile::SyncWatcher& weights = op.watchers[0];
    const freetile::SyncWatcher& bias = op.watchers[1];
    if (tile->flags[weights.flag][0] < static_cast<uint64_t>(weights.target) +
                                           uint64_t{weights.increment} * item->step ||
        (bias.enable && tile->flags[bias.flag][0] < static_cast<uint64_t>(bias.target) +
                                                        uint64_t{bias.increment} * block)) {
      return false;
    }

    size_t beat = 0u;
    for (uint32_t s = 0u; s < item->step; ++s) beat += item->a[s].size();
    const bool int8 = op.activation_type == freetile::OperandType::INT8;
    const uint32_t depth = int8 ? 4u : 2u;
    const uint32_t reg_enable = op.header.base_register_enable;
    for (uint32_t c = 0u; c < kCores; ++c) {
      if (((op.core_mask >> c) & 1u) == 0u) continue;
      int64_t act_base = 0;
      if (!base_register(*tile, c, reg_enable, 0u, &act_base)) return false;
      for (size_t i = beat; i < beat + item->a[item->step].size(); ++i) {
        const Row& row = tile->wide[c][static_cast<size_t>(item->c[0][i] / 4)];
        if (row.call != call_) return fail("MAC reads stale weights on core " + std::to_string(c));
        uint8_t act[4]{};
        if (!read_narrow(*tile, item->b[0][i] + act_base, act, 4u, "MAC")) return false;
        std::vector<double>* sum = nullptr;
        for (auto& kv : item->acc[c]) {
          if (kv.first == item->d[0][i]) sum = &kv.second;
        }
        if (sum == nullptr) {
          item->acc[c].push_back({item->d[0][i], std::vector<double>(32u, 0.0)});
          sum = &item->acc[c].back().second;
          for (uint32_t cell = 0u; cell < 32u && op.has_bias; ++cell) {
            (*sum)[cell] = tile->bias[c][block][cell];
          }
        }
        for (uint32_t e = 0u; e < depth; ++e) {
          const double a = int8 ? static_cast<double>(act[e]) - op.activation_zero_point
                                : half_to_float(static_cast<uint16_t>(act[2u * e] | (act[2u * e + 1u] << 8u)));
          for (uint32_t cell = 0u; cell < 32u; ++cell) {
            const uint8_t* w = &row.data[4u * cell];
            (*sum)[cell] += a * (int8 ? static_cast<double>(w[e]) - op.weight_zero_point
                                      : static_cast<double>(bits_to_float(
                                            (static_cast<uint32_t>(w[2u * e]) << 16u) |
                                            (static_cast<uint32_t>(w[2u * e + 1u]) << 24u))));
          }
        }
      }
      ++tile->flags[1][c];
    }
    if (pass + 1u == passes && !write_block(tile, op, item, block)) return false;
    if (item->step + 1u == item->a.size()) ++tile->macs;
    return finish(item, item->a.size());
  }

  bool base_register(const Tile& tile, uint32_t core, uint32_t enable, uint32_t reg, int64_t* out) {
    if (((enable >> reg) & 1u) == 0u) return true;
    if (tile.regs[core][reg].second != call_) return fail("MAC uses a stale base register");
    *out = tile.regs[core][reg].first;
    return true;
  }

  bool write_block(Tile* tile, const freetile::TensorOpDesc& op, Item* item, uint32_t block) {
    for (uint32_t c = 0u; c < kCores; ++c) {
      if (((op.core_mask >> c) & 1u) == 0u) continue;
      int64_t base = 0;
      if (!base_register(*tile, c, op.header.base_register_enable, 2u, &base)) return false;
      const size_t rows = item->acc[c].size();
      if ((block + 1u) * rows > item->d[1].size()) return fail("MAC writes more rows than its output");
      for (size_t r = 0u; r < rows; ++r) {
        Bytes out;
        for (double sum : item->acc[c][r].second) {
          const float v = static_cast<float>(sum) * bits_to_float(op.scale_bits);
          if (op.output_type == freetile::OutputType::INT8) {
            const float q = std::min(std::max(std::nearbyint(v), bits_to_float(op.clamp_min_bits)),
                                     bits_to_float(op.clamp_max_bits));
            out.push_back(static_cast<uint8_t>(static_cast<int32_t>(q) +
                                               static_cast<int32_t>(op.output_zero_point)));
          } else {
            uint8_t raw[4]{};
            std::memcpy(raw, &v, sizeof(v));
            out.insert(out.end(), raw, raw + 4);
          }
        }
        write_narrow(tile, item->d[1][block * rows + r] + base, out.data(), out.size());
      }
      item->acc[c].clear();
    }
    ++tile->flags[0][0];
    return !failed_;
  }

  std::vector<Tile> tiles_;
  std::vector<Instr> code_;
  Program program_;
  std::string* err_ = nullptr;
  bool failed_ = false;
  uint32_t call_ = 0u;
  uint32_t rng_ = 1u;
  size_t pc_ = 0u;
  size_t reserved_ = 0u;
  Bytes output_;
  size_t output_bytes_ = 0u;
  size_t arrivals_ = 0u;
  std::vector<uint32_t> drains_;  // tile masks of the output bursts issued
  size_t fenced_ = 0u;            // output bursts the scalar core has waited for
  bool input_dma_ = false;
  bool param_dma_ = false;
  bool strict_infeed_fence_ = false;
  std::vector<size_t> infeed_pending_;
};

}  // namespace malibu_model
