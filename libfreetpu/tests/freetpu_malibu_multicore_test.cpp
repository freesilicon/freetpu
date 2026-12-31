// SPDX-License-Identifier: Apache-2.0
// Tensor G6 GEMM programs on a host model of the tile engines (malibu_stream_model.hpp):
//   1. the default streams are the ones that ran on hardware, and the model accepts them;
//   2. a bias that changes on every call never comes back stale;
//   3. core splits (FREETPU_GEMM_CORES) compute the same products with the documented packets;
//   4. the model rejects broken streams;
//   5. the runtime registers, packs and submits every split to a simulated device;
//   6. FREETPU_W8A16 and FREETPU_GEMM_CORES choose between W8A16 rows, INT8 row batches and the CPU;
//   7. all rows of a call share one hash and one cache lookup of its weights.

#include "freetpu.h"
#include "freetpu_internal.h"
#include "malibu_stream_model.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using malibu_model::Bytes;
using malibu_model::Device;
using malibu_model::Instr;
using malibu_model::Program;

int g_failures = 0;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);     \
      ++g_failures;                                                              \
    }                                                                            \
  } while (0)

#define CHECK_MSG(cond, msg)                                                     \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "FAIL [%s:%d]: %s: %s\n", __FILE__, __LINE__, #cond,  \
                   std::string(msg).c_str());                                    \
      ++g_failures;                                                              \
    }                                                                            \
  } while (0)

struct Rng {
  uint32_t x;
  explicit Rng(uint32_t seed) : x(seed * 2654435761u + 17u) {}
  uint32_t next() {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
  }
};

std::vector<int8_t> random_i8(size_t count, uint32_t seed) {
  Rng rng(seed);
  std::vector<int8_t> v(count);
  for (int8_t& x : v) x = static_cast<int8_t>(static_cast<int32_t>((rng.next() >> 9u) % 256u) - 128);
  return v;
}

// Multiples of 1/32 up to 1: exact in FP16, and so are the FP32 sums.
std::vector<float> random_f32(size_t count, uint32_t seed) {
  Rng rng(seed);
  std::vector<float> v(count);
  for (float& x : v) x = static_cast<float>(static_cast<int32_t>((rng.next() >> 9u) % 65u) - 32) / 32.0f;
  return v;
}

struct Shape {
  uint32_t m;
  uint32_t k;
  uint32_t n;
  bool w8a16;
};

std::string name(const Shape& s, uint32_t cores) {
  char buf[96];
  std::snprintf(buf, sizeof(buf), "%s %ux%ux%u cores=%u", s.w8a16 ? "W8A16" : "INT8", s.m, s.k, s.n, cores);
  return buf;
}

int8_t requantize(int64_t acc, float scale) {
  const float q = std::nearbyint(static_cast<float>(acc) * scale);
  return static_cast<int8_t>(std::min(std::max(q, -128.0f), 127.0f));
}

// One GEMM call: inputs, the synthesized program and the expected output.
struct Call {
  Shape shape{};
  std::vector<int8_t> w;
  std::vector<int8_t> a;
  std::vector<float> f;
  std::vector<int32_t> bias;
  ob::GemmSynthResult parts;
  Bytes want;

  Program program() const {
    Program p;
    p.chunks = &parts.chunks;
    p.input = shape.w8a16 ? reinterpret_cast<const uint8_t*>(f.data())
                          : reinterpret_cast<const uint8_t*>(a.data());
    p.input_bytes = shape.w8a16 ? f.size() * sizeof(float) : a.size();
    p.params = parts.ext2_params.data();
    p.param_bytes = parts.ext2_params.size();
    p.narrow_reservation = parts.exec_field_14;
    return p;
  }
};

// `bias_seed` 0 means no bias. Weights depend on the shape only.
bool make_call(const Shape& s, uint32_t cores, uint32_t seed, uint32_t bias_seed, Call* c, std::string* err) {
  constexpr float kScale = 1.0f / 64.0f;
  c->shape = s;
  c->bias.clear();
  c->w = random_i8(static_cast<size_t>(s.n) * s.k, s.n * 31u + s.k);
  freetpu_status_t st = FREETPU_OK;
  if (s.w8a16) {
    c->f = random_f32(s.k, seed);
    st = ob::synthesize_w8a16_pt_1x_parts(s.k, s.n, 1.0f, c->w.data(), &c->parts, err,
                                          FREETPU_TARGET_MALIBU, cores);
  } else {
    c->a = random_i8(static_cast<size_t>(s.m) * s.k, seed);
    if (bias_seed != 0u) {
      Rng rng(bias_seed);
      c->bias.resize(s.n);
      for (int32_t& b : c->bias) b = static_cast<int32_t>(rng.next() % 8000u) * 2 - 7999;  // never 0
    }
    freetpu_gemm_desc_t desc{};
    desc.m_dim = s.m;
    desc.k_dim = s.k;
    desc.n_dim = s.n;
    desc.s_in = 1.0f;
    desc.s_w = 1.0f;
    desc.s_out = 1.0f / kScale;
    desc.weights_nk = c->w.data();
    desc.bias_n = c->bias.empty() ? nullptr : c->bias.data();
    st = ob::synthesize_gemm_parts(desc, &c->parts, err, FREETPU_TARGET_MALIBU, cores);
  }
  if (st != FREETPU_OK) return false;

  c->want.clear();
  for (uint32_t m = 0u; m < s.m; ++m) {
    for (uint32_t n = 0u; n < s.n; ++n) {
      const int8_t* row = c->w.data() + static_cast<size_t>(n) * s.k;
      if (s.w8a16) {
        double acc = 0.0;
        for (uint32_t k = 0u; k < s.k; ++k) acc += static_cast<double>(c->f[k]) * row[k];
        const float v = static_cast<float>(acc);
        const uint8_t* raw = reinterpret_cast<const uint8_t*>(&v);
        c->want.insert(c->want.end(), raw, raw + sizeof(v));
      } else {
        int64_t acc = c->bias.empty() ? 0 : c->bias[n];
        for (uint32_t k = 0u; k < s.k; ++k) {
          acc += static_cast<int64_t>(c->a[static_cast<size_t>(m) * s.k + k]) * row[k];
        }
        c->want.push_back(static_cast<uint8_t>(requantize(acc, kScale)));
      }
    }
  }
  return true;
}

// Runs `calls` programs with new activations on one device, each with another interleaving.
bool run_calls(Device* dev, const Shape& s, uint32_t cores, uint32_t calls) {
  for (uint32_t i = 0u; i < calls; ++i) {
    Call c;
    Bytes got;
    std::string err;
    const std::string label = name(s, cores) + " call " + std::to_string(i);
    if (!make_call(s, cores, 100u + i, 0u, &c, &err) || !dev->run(c.program(), i, &got, &err)) {
      CHECK_MSG(false, label + ": " + err);
      return false;
    }
    CHECK_MSG(got == c.want, label + ": wrong output");
    if (got != c.want) return false;
  }
  return true;
}

// The shapes of proof/malibu-tensor-g6-*.
const std::vector<Shape>& executed_shapes() {
  static const std::vector<Shape> shapes = {
      {1u, 64u, 64u, false},    {1u, 128u, 128u, false},  {1u, 512u, 512u, false},
      {1u, 512u, 512u, true},   {1u, 1024u, 1024u, true}, {1u, 1536u, 1536u, true},
      {1u, 2048u, 2048u, true}, {1u, 1536u, 2048u, true}, {1u, 2048u, 1536u, true},
  };
  return shapes;
}

std::string test_executed_streams() {
  // Digest of the packets, parameters and executable fields these shapes had when they ran. The
  // default streams must not change.
  Bytes all;
  const auto add = [&all](const Bytes& b) { all.insert(all.end(), b.begin(), b.end()); };
  const auto add_u32 = [&all](uint32_t v) {
    for (uint32_t i = 0u; i < 4u; ++i) all.push_back(static_cast<uint8_t>(v >> (8u * i)));
  };
  Device dev;
  for (const Shape& s : executed_shapes()) {
    Call c;
    std::string err;
    CHECK_MSG(make_call(s, 1u, 1u, 0u, &c, &err), err);
    for (const Bytes& chunk : c.parts.chunks) add(chunk);
    add(c.parts.ext0_dive);
    add(c.parts.ext2_params);
    add_u32(c.parts.exec_field_14);
    add_u32(c.parts.dive_scratch_size);
    CHECK(c.parts.split_cores == 1u);
    run_calls(&dev, s, 1u, s.w8a16 ? 4u : 24u);
  }
  uint8_t digest[32]{};
  ob::sha256_compute(all.data(), all.size(), digest);
  std::string hex;
  for (uint8_t b : digest) {
    char buf[3];
    std::snprintf(buf, sizeof(buf), "%02x", b);
    hex += buf;
  }
  CHECK_MSG(hex == "5d0bf01ee31ed0d52deca2f556d1728123d9c95bd2c2e732f0a517c1f860cf90", hex);
  // K > 2 N: the FP16 activations end after the outputs, and the reservation has to cover them.
  run_calls(&dev, {1u, 1536u, 512u, true}, 1u, 4u);
  run_calls(&dev, {1u, 2048u, 512u, true}, 1u, 4u);
  return std::to_string(executed_shapes().size()) + " shapes bit-identical and accepted by the model";
}

std::string test_changing_bias() {
  for (uint32_t kn : {64u, 128u, 512u}) {
    const Shape s{1u, kn, kn, false};
    Device dev;
    Device broken;
    uint32_t caught = 0u;
    constexpr uint32_t kCalls = 12u;
    for (uint32_t call = 0u; call < kCalls; ++call) {
      const std::string label = name(s, 1u) + " bias " + std::to_string(call);
      Call c;
      Bytes got;
      std::string err;
      CHECK_MSG(make_call(s, 1u, 7u, 1u + call, &c, &err), err);
      CHECK_MSG(dev.run(c.program(), call, &got, &err), label + ": " + err);
      CHECK_MSG(got == c.want, label + ": wrong output");

      // The bias move and the MAC wait for the same receive: one per K tile and the first pass.
      uint32_t moves = 0u;
      for (const Instr& in : dev.code()) {
        if (in.tag == 0x500u) {
          ++moves;
          CHECK(in.to_narrow.watchers[0].target == static_cast<int32_t>(kn / 32u + 1u));
        } else if (in.tag == 0x040u) {
          CHECK(in.op.watchers[0].target == static_cast<int32_t>(kn / 32u + 1u));
        }
      }
      CHECK(moves == 1u);

      // Control: a wait of 3, the value for K = 64, at every K.
      broken.edit = [](std::vector<Instr>* code) {
        for (Instr& in : *code) {
          if (in.tag == 0x500u) in.to_narrow.watchers[0].target = 3;
        }
      };
      if (!broken.run(c.program(), call, &got, &err)) {
        ++caught;
        CHECK_MSG(err == "0x500 reads the bias of an earlier call", err);
      }
    }
    CHECK_MSG(kn == 64u ? caught == 0u : caught > 0u, name(s, 1u) + " with a wait of 3");
  }
  // Only the stream builder covers K = 256 (test_edgetpu_gemm).
  Call c;
  std::string err;
  CHECK(!make_call({1u, 256u, 256u, false}, 1u, 1u, 1u, &c, &err));
  return "K = 64, 128, 512; a fixed wait of 3 is caught";
}

// Weight order of an M = 1 split, written out from the packet order: tiles, then iterations, passes and
// cores, then 32 cells of g weights for each step of the pass.
Bytes interleaved_weights(const Call& c, uint32_t cores, uint32_t iters) {
  const uint32_t g = c.shape.w8a16 ? 2u : 4u;
  const uint32_t steps = c.shape.k / g;
  const uint32_t blocks = c.shape.n / 32u;
  Bytes out;
  for (uint32_t tile = 0u; tile * cores * iters < blocks; ++tile) {
    for (uint32_t iter = 0u; iter < iters; ++iter) {
      for (uint32_t first = 0u; first < steps; first += 12u) {
        for (uint32_t core = 0u; core < cores; ++core) {
          const uint32_t block = (tile * cores + core) * iters + iter;
          if (block >= blocks) continue;
          for (uint32_t step = first; step < std::min(first + 12u, steps); ++step) {
            for (uint32_t cell = 0u; cell < 32u; ++cell) {
              for (uint32_t e = 0u; e < g; ++e) {
                const size_t at = static_cast<size_t>(block * 32u + cell) * c.shape.k + step * g + e;
                out.push_back(static_cast<uint8_t>(static_cast<uint8_t>(c.w[at]) ^ 0x80u));
              }
            }
          }
        }
      }
    }
  }
  return out;
}

struct Structure {
  uint32_t mac_tiles = 0u;
  uint32_t core_mask = 0u;
  uint32_t base_writes = 0u;
  std::vector<uint32_t> wide_receive_cores;  // core masks in issue order
  std::vector<uint32_t> drain_tiles;
};

Structure inspect(const std::vector<Instr>& code) {
  Structure s;
  for (const Instr& in : code) {
    if (in.tag == 0x040u) {
      s.mac_tiles |= in.tile_mask;
      s.core_mask |= in.op.core_mask;
    } else if (in.tag == 0x6C0u) {
      ++s.base_writes;
    } else if (in.tag == 0x440u && in.receive.to_wide_memory) {
      s.wide_receive_cores.push_back(in.receive.core_mask);
    } else if (in.tag == 0x400u && in.transmit.target_mask == freetile::kRingSharedMemoryTarget) {
      s.drain_tiles.push_back(in.tile_mask);
    }
  }
  return s;
}

std::string test_core_splits() {
  Device dev;
  uint32_t programs = 0u;
  for (uint32_t cores = 2u; cores <= 6u; ++cores) {
    std::vector<Shape> shapes = {
        {cores, 64u, 64u, false}, {1u, 64u, 64u, false},    {1u, 64u, 64u * cores, false},
        {1u, 64u, 96u, false},    // the last 64 B output row is half full
        {1u, 512u, 384u, false},  // with 3 cores, four full tiles
        {1u, 128u, 128u, false},  {1u, 512u, 512u, false},  {1u, 512u, 128u, false},
        {1u, 512u, 2048u, false}, {1u, 512u, 512u, true},   {1u, 512u, 2048u, true},
        {1u, 2048u, 512u, true},  {1u, 1536u, 1024u, true},
    };
    if (cores >= 3u) shapes.push_back({1u, 64u, 192u, false});
    for (const Shape& s : shapes) {
      const std::string label = name(s, cores);
      if (!run_calls(&dev, s, cores, s.w8a16 ? 2u : (s.k == 512u ? 4u : 16u))) continue;
      ++programs;

      const Structure st = inspect(dev.code());
      const uint32_t split = ob::malibu_split_cores(cores, s.m, s.k, s.n, s.w8a16);
      Call c;
      std::string err;
      CHECK_MSG(make_call(s, cores, 1u, 0u, &c, &err), err);
      CHECK_MSG(split > 1u && split <= cores && c.parts.split_cores == split, label);
      CHECK_MSG(c.parts.dive_scratch_size >= 175360u + c.parts.ext0_dive.size(), label);
      CHECK_MSG(st.core_mask == (1u << split) - 1u, label);
      CHECK_MSG(st.base_writes == 2u * split, label);
      const uint32_t tiles = static_cast<uint32_t>(__builtin_popcount(st.mac_tiles));
      if (s.m > 1u) {
        // Every core receives all weights and owns one row.
        CHECK_MSG(split == s.m && st.mac_tiles == 3u, label);
        CHECK_MSG(st.wide_receive_cores == std::vector<uint32_t>(2u, 0x3Fu), label);
        CHECK_MSG(st.drain_tiles.size() == 2u * s.m, label);
        CHECK_MSG(c.parts.ext2_params == ob::pack_ext2_for_tile(s.n, s.k, c.w.data(), nullptr), label);
      } else {
        // One-hot receives, one for each block and pass.
        const uint32_t passes = (s.k / (s.w8a16 ? 2u : 4u) + 11u) / 12u;
        CHECK_MSG(st.wide_receive_cores.size() == static_cast<size_t>(s.n / 32u) * passes, label);
        for (uint32_t mask : st.wide_receive_cores) CHECK_MSG((mask & (mask - 1u)) == 0u, label);
        CHECK_MSG(st.drain_tiles.size() == (s.w8a16 ? tiles : s.n / 32u), label);
        const uint32_t iters = (s.n / 32u + tiles * split - 1u) / (tiles * split);
        CHECK_MSG(c.parts.ext2_params == interleaved_weights(c, split, iters), label);
      }
    }
  }

  // The two first hardware checks of the packet document.
  CHECK(run_calls(&dev, {6u, 64u, 64u, false}, 6u, 64u));
  Structure st = inspect(dev.code());
  CHECK(st.core_mask == 0x3Fu && st.mac_tiles == 3u && st.base_writes == 12u);
  for (const Instr& in : dev.code()) {
    if (in.tag != 0x440u || !in.receive.to_wide_memory) continue;
    for (uint32_t c = 0u; c < 8u; ++c) {
      CHECK(in.receive.watchers[c].enable == (c < 6u));
      CHECK(!in.receive.watchers[c].enable || in.receive.watchers[c].sub_flag == c);
    }
  }
  CHECK(run_calls(&dev, {1u, 64u, 192u, false}, 6u, 64u));
  st = inspect(dev.code());
  CHECK(st.core_mask == 0x3Fu && st.mac_tiles == 1u);
  CHECK((st.wide_receive_cores == std::vector<uint32_t>{1u, 2u, 4u, 8u, 16u, 32u, 1u, 2u, 4u, 8u, 16u, 32u}));
  return std::to_string(programs) + " programs, 2..6 cores";
}

// K = 512 with many rows. The device returns [16, m, N / 16] for each group of rows; `want` is [M, N].
Bytes by_tile(const Call& c) {
  Bytes out;
  const uint32_t n = c.shape.n / 16u;
  const uint32_t group = n == 32u ? 64u : (n == 64u ? 32u : (n == 96u ? 20u : 16u));
  for (uint32_t first = 0u; first < c.shape.m; first += group) {
    for (uint32_t t = 0u; t < 16u; ++t) {
      for (uint32_t m = first; m < std::min(first + group, c.shape.m); ++m) {
        const auto row = c.want.begin() + static_cast<std::ptrdiff_t>(m * c.shape.n + n * t);
        out.insert(out.end(), row, row + n);
      }
    }
  }
  return out;
}

std::string test_row_batches() {
  Device dev;
  uint32_t programs = 0u;
  for (uint32_t cores = 2u; cores <= 6u; ++cores) {
    const uint32_t step = cores % 2u == 0u ? cores : 2u * cores;
    for (uint32_t m : {step, 2u * step, 30u, 32u, 36u, 66u, 70u, 72u}) {  // 32 rows fill the ring
      if (m % step != 0u) continue;
      const Shape s{m, 512u, m < 2u * cores ? 512u : 512u * (1u + programs % 4u), false};
      const std::string label = name(s, cores);
      CHECK_MSG(ob::is_malibu_row_batch(cores, m, 512u, s.n), label);
      for (uint32_t call = 0u; call < 6u; ++call) {
        Call c;
        Bytes got;
        std::string err;
        CHECK_MSG(make_call(s, cores, 40u + call, 0u, &c, &err), label + ": " + err);
        CHECK_MSG(dev.run(c.program(), call, &got, &err), label + ": " + err);
        CHECK_MSG(got == by_tile(c), label + ": wrong output");
        CHECK_MSG(c.parts.split_cores == cores, label);
        CHECK_MSG(c.parts.ext2_params == ob::pack_ext2_for_tile(s.n, 512u, c.w.data(), nullptr), label);
      }
      const Structure st = inspect(dev.code());
      CHECK_MSG(st.core_mask == (1u << cores) - 1u && st.mac_tiles == 0xFFFFu, label);
      CHECK_MSG(st.drain_tiles.size() == 16u * ((m + ob::malibu_burst_rows(s.n) - 1u) / ob::malibu_burst_rows(s.n)), label);
      ++programs;
    }
  }
  CHECK(!ob::is_malibu_row_batch(1u, 6u, 512u, 512u) && !ob::is_malibu_row_batch(6u, 1u, 512u, 512u));
  CHECK(!ob::is_malibu_row_batch(6u, 8u, 512u, 512u) && !ob::is_malibu_row_batch(5u, 5u, 512u, 512u));
  CHECK(!ob::is_malibu_row_batch(4u, 64u, 512u, 512u) && !ob::is_malibu_row_batch(2u, 64u, 512u, 1024u));
  CHECK(!ob::is_malibu_row_batch(6u, 78u, 512u, 512u) && !ob::is_malibu_row_batch(6u, 12u, 512u, 768u));
  CHECK(!ob::is_malibu_row_batch(6u, 6u, 512u, 1024u) && ob::is_malibu_row_batch(6u, 12u, 512u, 1024u));

  // Tiles cannot take turns row by row: a burst waits for the scalar fence of the one before it.
  Call c;
  std::string err;
  CHECK_MSG(make_call({12u, 512u, 512u, false}, 6u, 1u, 0u, &c, &err), err);
  dev = Device();
  dev.edit = [](std::vector<Instr>* code) {
    for (Instr& in : *code) {
      if (in.tag != 0x400u || in.transmit.target_mask != freetile::kRingSharedMemoryTarget) continue;
      in.transmit.source.loops[0] = {32, 11u, true};
      in.transmit.source.tail_bytes_m1 = in.transmit.source.beat_bytes_m1 = 31u;
      in.transmit.watchers[0].loop = in.transmit.produce_b.loop = 0u;
    }
  };
  Bytes got;
  CHECK_MSG(!dev.run(c.program(), 0u, &got, &err) && err.find("stall") == 0u, err);
  return std::to_string(programs) + " programs, up to 72 rows";
}

std::string test_split_rules() {
  const auto split = [](uint32_t cores, uint32_t m, uint32_t k, uint32_t n, bool w8a16) {
    return ob::malibu_split_cores(cores, m, k, n, w8a16);
  };
  CHECK(split(0u, 1u, 512u, 512u, false) == 1u && split(1u, 1u, 512u, 512u, false) == 1u);
  CHECK(split(6u, 1u, 64u, 64u, false) == 2u);      // two blocks
  CHECK(split(6u, 1u, 64u, 32u, false) == 1u);      // one block
  CHECK(split(6u, 1u, 256u, 256u, false) == 1u);    // no activation stages for K = 256
  CHECK(split(6u, 1u, 64u, 48u, false) == 1u);
  CHECK(split(2u, 1u, 64u, 192u, false) == 1u);     // three tiles, but only two hold K tiles
  CHECK(split(6u, 6u, 64u, 64u, false) == 6u && split(4u, 4u, 64u, 64u, false) == 4u);
  CHECK(split(4u, 6u, 64u, 64u, false) == 1u);      // more rows than cores
  CHECK(split(6u, 6u, 128u, 128u, false) == 1u && split(6u, 6u, 64u, 128u, false) == 1u);
  CHECK(split(6u, 6u, 512u, 512u, false) == 6u && split(4u, 6u, 512u, 512u, false) == 1u);
  CHECK(split(6u, 6u, 512u, 512u, true) == 1u && split(6u, 1u, 576u, 512u, true) == 1u);
  CHECK(split(7u, 1u, 512u, 512u, false) == 1u);

  // Shapes without a split keep the single-core rules, bit for bit.
  Call c;
  Call one;
  std::string err;
  CHECK(!make_call({6u, 64u, 64u, false}, 1u, 1u, 0u, &c, &err));
  CHECK(!make_call({6u, 64u, 64u, false}, 4u, 1u, 0u, &c, &err));
  CHECK(!make_call({1u, 64u, 192u, false}, 1u, 1u, 0u, &c, &err));
  CHECK(!make_call({1u, 64u, 192u, false}, 6u, 1u, 5u, &c, &err));  // a bias needs one core
  CHECK(make_call({1u, 512u, 512u, false}, 6u, 1u, 5u, &c, &err));
  CHECK(make_call({1u, 512u, 512u, false}, 1u, 1u, 5u, &one, &err));
  CHECK(c.parts.split_cores == 1u && c.parts.chunks == one.parts.chunks &&
        c.parts.ext2_params == one.parts.ext2_params);

  // Weights a caller packed are in the single-core order.
  CHECK(make_call({1u, 512u, 512u, false}, 1u, 1u, 0u, &one, &err));
  freetpu_gemm_desc_t packed{};
  packed.m_dim = 1u;
  packed.k_dim = packed.n_dim = 512u;
  packed.s_in = packed.s_w = 1.0f;
  packed.s_out = 64.0f;
  packed.packed_params = one.parts.ext2_params.data();
  packed.packed_params_bytes = one.parts.ext2_params.size();
  ob::GemmSynthResult parts;
  CHECK(ob::synthesize_gemm_parts(packed, &parts, &err, FREETPU_TARGET_MALIBU, 6u) == FREETPU_OK);
  CHECK(parts.split_cores == 1u && parts.chunks == one.parts.chunks);
  return "shapes without a split keep the single-core stream";
}

// Runs an edited program until some interleaving fails. Returns the error, or "" if none does.
std::string break_program(const Call& c, const std::function<void(std::vector<Instr>*)>& edit) {
  Device dev;
  dev.edit = edit;
  for (uint32_t seed = 0u; seed < 48u; ++seed) {
    Bytes got;
    std::string err;
    if (!dev.run(c.program(), seed, &got, &err)) return err;
    if (got != c.want) return "wrong output";
  }
  return "";
}

std::string test_model_rejects_broken_streams() {
  Call decode;
  Call prefill;
  std::string err;
  CHECK_MSG(make_call({1u, 64u, 192u, false}, 6u, 1u, 0u, &decode, &err), err);
  CHECK_MSG(make_call({6u, 64u, 64u, false}, 6u, 1u, 0u, &prefill, &err), err);
  const auto each = [](uint32_t tag, const std::function<void(Instr*)>& edit) {
    return [=](std::vector<Instr>* code) {
      for (Instr& in : *code) {
        if (in.tag == tag) edit(&in);
      }
    };
  };
  CHECK(break_program(decode, nullptr).empty() && break_program(prefill, nullptr).empty());

  // The MAC starts after one core's weights instead of all six.
  err = break_program(decode, each(0x040u, [](Instr* in) { in->op.watchers[0].target = 3; }));
  CHECK_MSG(err.find("MAC reads stale weights") == 0u, err);
  // Core 5 is missing from the MAC, so row 5 still holds activations.
  err = break_program(prefill, each(0x040u, [](Instr* in) { in->op.core_mask = 0x1Fu; }));
  CHECK_MSG(err == "wrong output", err);
  // All base registers go to core 0.
  err = break_program(prefill, each(0x6C0u, [](Instr* in) { in->load.core_mask = 1u; }));
  CHECK_MSG(err == "MAC uses a stale base register", err);
  // Every core works on row 0.
  err = break_program(prefill, each(0x6C0u, [](Instr* in) {
    if (in->load.register_index == freetile::TileLoadStoreDesc::kActivationBase) in->load.data = 256u;
  }));
  CHECK_MSG(err == "wrong output", err);
  // Output bursts do not wait for their turn.
  err = break_program(prefill, each(0x400u, [](Instr* in) {
    if (in->transmit.target_mask == freetile::kRingSharedMemoryTarget) in->transmit.watchers[0].target = 0;
  }));
  CHECK_MSG(err == "wrong output", err);
  // No receive is queued when the first infeed starts.
  err = break_program(decode, [](std::vector<Instr>* code) {
    for (size_t i = 0u; i < code->size(); ++i) {
      if ((*code)[i].tag == 0x440u && (*code)[i].receive.to_wide_memory) {
        std::rotate(code->begin() + static_cast<std::ptrdiff_t>(i),
                    code->begin() + static_cast<std::ptrdiff_t>(i) + 1, code->end() - 1);
        return;
      }
    }
  });
  CHECK_MSG(err == "infeed without a queued receive on tile 0", err);
  // All output bursts before the first scalar fence, as in the single-core streams.
  err = break_program(decode, [](std::vector<Instr>* code) {
    const auto is_burst = [](const Instr& in) {
      return in.tag == 0x400u && in.transmit.target_mask == freetile::kRingSharedMemoryTarget;
    };
    const auto first = std::find_if(code->begin(), code->end(), is_burst);
    std::stable_partition(first, code->end(), is_burst);
  });
  CHECK_MSG(err == "too many output bursts queued on one tile", err);
  // Weights in the single-core order.
  decode.parts.ext2_params = ob::pack_ext2_for_tile(192u, 64u, decode.w.data(), nullptr);
  err = break_program(decode, nullptr);
  CHECK_MSG(err == "wrong output", err);
  // Too small a narrow-memory reservation.
  prefill.parts.exec_field_14 -= 1024u;
  err = break_program(prefill, nullptr);
  CHECK_MSG(err.find("narrow access outside the reservation") == 0u, err);
  return "9 negative controls";
}

// ---------------------------------------------------------------------------------------------
// Simulated device behind the runtime
// ---------------------------------------------------------------------------------------------

uint32_t read_u32(const Bytes& b, size_t at) {
  uint32_t v = 0u;
  if (at + 4u <= b.size()) std::memcpy(&v, b.data() + at, 4u);
  return v;
}

// Position of table field `index`, 0 when it is absent.
size_t fb_field(const Bytes& b, size_t table, uint32_t index) {
  const size_t vtable =
      static_cast<size_t>(static_cast<int64_t>(table) - static_cast<int32_t>(read_u32(b, table)));
  const uint32_t size = read_u32(b, vtable) & 0xFFFFu;
  const size_t slot = 4u + 2u * index;
  const uint32_t off = slot + 2u <= size ? read_u32(b, vtable + slot) & 0xFFFFu : 0u;
  return off == 0u ? 0u : table + off;
}

// The seven instruction chunks of a registered DIVE module.
bool chunks_from_dive(const Bytes& b, malibu_model::Chunks* out) {
  const size_t field = fb_field(b, read_u32(b, 0u), 3u);
  if (field == 0u) return false;
  const size_t vec = field + read_u32(b, field);
  if (read_u32(b, vec) != out->size()) return false;
  for (size_t i = 0u; i < out->size(); ++i) {
    const size_t at = vec + 4u + 4u * i;
    const size_t bytes_field = fb_field(b, at + read_u32(b, at), 0u);
    if (bytes_field == 0u) return false;
    const size_t bytes = bytes_field + read_u32(b, bytes_field);
    const size_t n = read_u32(b, bytes);
    if (bytes + 4u + n > b.size()) return false;
    (*out)[i].assign(b.begin() + static_cast<std::ptrdiff_t>(bytes + 4u),
                     b.begin() + static_cast<std::ptrdiff_t>(bytes + 4u + n));
  }
  return true;
}

struct Dispatch {
  bool w8a16 = false;
  uint32_t core_mask = 0u;
  float scale = 0.0f;
  Bytes output;
};

// Executes what the runtime registered and submitted: chunks from the DIVE module, parameters and
// inputs from the buffers the command names.
class SimulatedTpu {
 public:
  std::vector<Dispatch> dispatches;
  std::string error;

  ob::DeviceTestHooks hooks() {
    ob::DeviceTestHooks h{};
    h.user_data = this;
    h.submit_cmd = [](freetpu_context* ctx, const void* buf, size_t len, uint64_t seq, int* out_errno,
                      void* self) -> int {
      return static_cast<SimulatedTpu*>(self)->submit(ctx, static_cast<const uint8_t*>(buf), len, seq,
                                                      out_errno);
    };
    h.pop_resp = [](freetpu_context*, uint8_t resp[LITEBUF_VII_RESPONSE_BYTES], uint64_t* out_seq,
                    uint16_t* out_code, int* out_errno, void* self) -> int {
      return static_cast<SimulatedTpu*>(self)->pop(resp, out_seq, out_code, out_errno);
    };
    h.poll_fds = [](freetpu_context*, int, bool* resp, bool* error_fd, int*, void* self) -> int {
      *resp = !static_cast<SimulatedTpu*>(self)->responses_.empty();
      *error_fd = false;
      return 0;
    };
    return h;
  }

 private:
  static freetpu_buffer* find(freetpu_context* ctx, uint64_t iova) {
    for (uint32_t i = 0u; i < FREETPU_MAX_CREDITS; ++i) {
      for (freetpu_buffer* b : {ctx->gemm_in_bufs_4k[i], ctx->gemm_in_bufs[i], ctx->gemm_out_bufs_4k[i],
                                ctx->gemm_out_bufs[i], ctx->credits[i].exec_cmd_buf}) {
        if (b != nullptr && b->slab.iova == iova) return b;
      }
    }
    for (const auto& kv : ctx->weight_cache_map) {
      if (kv.second->ext2_buf != nullptr && kv.second->ext2_buf->slab.iova == iova) return kv.second->ext2_buf;
    }
    return nullptr;
  }

  int submit(freetpu_context* ctx, const uint8_t* p, size_t len, uint64_t seq, int* out_errno) {
    struct litebuf_header hdr{};
    struct litebuf_vii_command_root root{};
    std::memcpy(&hdr, p, sizeof(hdr));
    std::memcpy(&root, p + hdr.root_offset, sizeof(root));
    responses_.push_back({seq, root.union_type});
    if (root.union_type != LITEBUF_VII_CMD_EXECUTE) return 0;
    struct litebuf_vii_execute exec{};
    const size_t at = static_cast<size_t>(static_cast<int64_t>(hdr.root_offset) + root.union_offset);
    if (at + sizeof(exec) <= len) std::memcpy(&exec, p + at, sizeof(exec));
    if (execute(ctx, exec)) return 0;
    responses_.pop_back();
    *out_errno = EIO;
    return -1;
  }

  bool fail(const char* msg) {
    if (error.empty()) error = msg;
    return false;
  }

  bool execute(freetpu_context* ctx, const struct litebuf_vii_execute& exec) {
    const ob::CachedGraph* graph = nullptr;
    for (const auto& kv : ctx->cache_map) {
      if (kv.second->model_handle == exec.model_id) graph = kv.second;
    }
    const freetpu_buffer* cmd = find(ctx, exec.dive_cmd_address);
    if (graph == nullptr || cmd == nullptr) return fail("unknown model or command buffer");
    constexpr size_t kExec = 0x20u;  // inner Execute table
    struct litebuf_dive_execute ex{};
    std::memcpy(&ex, cmd->slab.data + kExec, sizeof(ex));
    struct litebuf_dive_buffer_slice in{};
    struct litebuf_dive_buffer_slice out{};
    struct litebuf_dive_buffer_slice par{};
    if (ex.inputs_count != 1u || ex.outputs_count != 1u || ex.parameters_count != 1u) return fail("slices");
    std::memcpy(&in, cmd->slab.data + kExec + static_cast<size_t>(ex.inputs_offset), sizeof(in));
    std::memcpy(&out, cmd->slab.data + kExec + static_cast<size_t>(ex.outputs_offset), sizeof(out));
    std::memcpy(&par, cmd->slab.data + kExec + static_cast<size_t>(ex.parameters_offset), sizeof(par));
    freetpu_buffer* in_buf = find(ctx, in.address);
    freetpu_buffer* out_buf = find(ctx, out.address);
    freetpu_buffer* par_buf = find(ctx, par.address);
    if (in_buf == nullptr || out_buf == nullptr || par_buf == nullptr) return fail("unknown buffer");

    const size_t dive_bytes = static_cast<size_t>(graph->parsed.ext_dive_vm_ir.size);
    const Bytes dive(graph->vm_ir_buf->slab.data, graph->vm_ir_buf->slab.data + dive_bytes);
    malibu_model::Chunks chunks;
    if (!chunks_from_dive(dive, &chunks)) return fail("DIVE module without seven chunks");
    Program program;
    program.chunks = &chunks;
    program.input = in_buf->slab.data;
    program.input_bytes = static_cast<size_t>(in.size_bytes);
    program.params = par_buf->slab.data;
    program.param_bytes = static_cast<size_t>(par.size_bytes);
    program.narrow_reservation = graph->parsed.exec_field_14;
    Dispatch d;
    if (!device_->run(program, seed_++, &d.output, &error)) return false;
    if (d.output.size() != out.size_bytes) return fail("output size");
    std::memcpy(out_buf->slab.data, d.output.data(), d.output.size());
    for (const Instr& instr : device_->code()) {
      if (instr.tag != 0x040u) continue;
      d.w8a16 = instr.op.activation_type == freetile::OperandType::FP16;
      d.core_mask |= instr.op.core_mask;
      d.scale = malibu_model::bits_to_float(instr.op.scale_bits);
    }
    dispatches.push_back(std::move(d));
    return true;
  }

  int pop(uint8_t* resp, uint64_t* out_seq, uint16_t* out_code, int* out_errno) {
    if (responses_.empty()) {
      *out_errno = ENOENT;
      return -1;
    }
    const std::pair<uint64_t, uint16_t> r = responses_.front();
    responses_.pop_front();
    *out_seq = r.first;
    *out_code = 0u;
    std::memset(resp, 0, LITEBUF_VII_RESPONSE_BYTES);
    struct litebuf_header hdr{};
    hdr.schema_id = LITEBUF_SCHEMA_RUNTIME_MESSAGES;
    hdr.log2_alignment = LITEBUF_LOG2_ALIGN_16;
    hdr.root_offset = LITEBUF_HEADER_SIZE;
    struct litebuf_vii_response_root root{};
    root.table_size = 12u;
    root.union_offset = 16;
    root.union_type = LITEBUF_VII_RESP_VOID_OK;
    const uint16_t payload = 12u;
    if (r.second == LITEBUF_VII_CMD_REGISTER_MODEL) {
      root.union_type = LITEBUF_VII_RESP_REGISTER_MODEL;
      const uint32_t handle = next_handle_++;
      std::memcpy(resp + 0x24u, &handle, sizeof(handle));
    } else if (r.second == LITEBUF_VII_CMD_EXECUTE) {
      root.union_type = LITEBUF_VII_RESP_EXECUTE;
      const uint32_t hw_us = 42u;
      std::memcpy(resp + 0x24u, &hw_us, sizeof(hw_us));
    }
    std::memcpy(resp + 0x20u, &payload, sizeof(payload));
    std::memcpy(resp, &hdr, sizeof(hdr));
    std::memcpy(resp + LITEBUF_HEADER_SIZE, &root, sizeof(root));
    return 0;
  }

  std::unique_ptr<Device> device_{new Device()};
  std::deque<std::pair<uint64_t, uint16_t>> responses_;
  uint32_t next_handle_ = 0x4000u;
  uint32_t seed_ = 1u;
};

struct RuntimeContext {
  freetpu_context_t* ctx = nullptr;
  SimulatedTpu tpu;
  ob::DeviceTestHooks hooks{};

  // nullptr leaves a variable unset. By default quantized batches use INT8 tiles.
  RuntimeContext(const char* target, const char* cores, const char* w8a16 = "0") {
    const auto set = [](const char* key, const char* value) {
      if (value != nullptr) {
        ::setenv(key, value, 1);
      } else {
        ::unsetenv(key);
      }
    };
    set("FREETPU_TARGET", target);
    set("FREETPU_GEMM_CORES", cores);
    set("FREETPU_W8A16", w8a16);
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK && ctx != nullptr);
    ::unsetenv("FREETPU_TARGET");
    ::unsetenv("FREETPU_GEMM_CORES");
    ::unsetenv("FREETPU_W8A16");
    ctx->builtin_dive_interp.assign(65536u, 0x13u);
    ctx->gemm_emitter = ob::builtin_gemm_emitter_cb;
    ctx->gemm_emitter_user_data = ctx;
    ctx->builtin_emitter_active = true;
    hooks = tpu.hooks();
    ctx->test_hooks = &hooks;
  }
  ~RuntimeContext() { freetpu_context_destroy(ctx); }
  RuntimeContext(const RuntimeContext&) = delete;
  RuntimeContext& operator=(const RuntimeContext&) = delete;
};

// Checks INT8 dispatches at the device: a mock context adds the products on the host, so the values that
// return through the API do not come from it. Tiles come in order of rows, then channels. `device_k` is the
// part of K that runs on the device, 0 for all of it.
void check_int8_runtime(RuntimeContext* rt, uint32_t m, uint32_t k, uint32_t n, uint32_t want_dispatches,
                        uint32_t want_mask, uint32_t device_k = 0u) {
  const std::string label = name({m, k, n, false}, rt->ctx->gemm_cores) + " runtime";
  const std::vector<int8_t> a = random_i8(static_cast<size_t>(m) * k, m + k + n);
  const std::vector<int8_t> b = random_i8(static_cast<size_t>(n) * k, 3u * k + n);
  std::vector<int32_t> bias(n);
  for (uint32_t i = 0u; i < n; ++i) bias[i] = static_cast<int32_t>(i) - 7;
  std::vector<int32_t> want(static_cast<size_t>(m) * n);
  std::vector<int32_t> device_want(want.size());
  for (uint32_t r = 0u; r < m; ++r) {
    for (uint32_t c = 0u; c < n; ++c) {
      int32_t acc = 0;
      for (uint32_t j = 0u; j < k; ++j) {
        acc += static_cast<int32_t>(a[static_cast<size_t>(r) * k + j]) * b[static_cast<size_t>(c) * k + j];
        if (j + 1u == (device_k == 0u ? k : device_k)) device_want[static_cast<size_t>(r) * n + c] = acc;
      }
      want[static_cast<size_t>(r) * n + c] = acc;
    }
  }
  for (uint32_t repeat = 0u; repeat < 2u; ++repeat) {  // cold, then from both caches
    rt->tpu.dispatches.clear();
    std::vector<int32_t> c(want.size(), 0);
    freetpu_invoke_stats_t stats{};
    CHECK_MSG(freetpu_gemm_matmul_int8(rt->ctx, a.data(), b.data(), bias.data(), c.data(), m, k, n, 0, 0,
                                       &stats) == FREETPU_OK, label + ": " + rt->tpu.error);
    CHECK_MSG(rt->tpu.error.empty(), label + ": " + rt->tpu.error);
    CHECK_MSG(rt->tpu.dispatches.size() == want_dispatches, label);
    CHECK_MSG(stats.tiles_dispatched == want_dispatches, label);
    CHECK_MSG(repeat == 0u || stats.cache_hits == want_dispatches, label);
    bool exact = true;
    for (size_t i = 0u; i < want.size(); ++i) {
      exact = exact && c[i] == want[i] + bias[i % n];
    }
    CHECK_MSG(exact, label);
    uint32_t m0 = 0u;
    uint32_t n0 = 0u;
    for (const Dispatch& d : rt->tpu.dispatches) {
      CHECK_MSG(d.core_mask == want_mask || (m0 != 0u && m - m0 == 1u), label);
      const uint32_t rows = std::min(m > 1u ? rt->ctx->gemm_cores : 1u, m - m0);
      const uint32_t cols = static_cast<uint32_t>(d.output.size()) / rows;
      bool ok = true;
      for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t x = 0u; x < std::min(cols, n - n0); ++x) {
          const int32_t acc = device_want[static_cast<size_t>(m0 + r) * n + n0 + x];
          ok = ok && static_cast<int8_t>(d.output[static_cast<size_t>(r) * cols + x]) ==
                         requantize(acc, d.scale);
        }
      }
      CHECK_MSG(ok, label + ": wrong device output");
      n0 += cols;
      if (n0 >= n) {
        n0 = 0u;
        m0 += rows;
      }
    }
  }
}

void check_w8a16_runtime(RuntimeContext* rt, uint32_t k, uint32_t n, uint32_t want_mask) {
  const std::string label = name({1u, k, n, true}, rt->ctx->gemm_cores) + " runtime";
  const std::vector<int8_t> w = random_i8(static_cast<size_t>(n) * k, k + n);
  const std::vector<float> sb(n, 1.0f);
  for (uint32_t call = 0u; call < 2u; ++call) {
    const std::vector<float> a = random_f32(k, call + 1u);
    std::vector<float> got(n, -1.0f);
    freetpu_invoke_stats_t stats{};
    rt->tpu.dispatches.clear();
    CHECK_MSG(freetpu_gemm_matmul_f32_w8a16_tile(rt->ctx, a.data(), w.data(), sb.data(), k, n, got.data(),
                                                 &stats) == FREETPU_OK, label + ": " + rt->tpu.error);
    CHECK_MSG((stats.flags & (FREETPU_STAT_FLAG_CPU_FALLBACK | FREETPU_STAT_FLAG_MOCK)) == 0u, label);
    CHECK_MSG(rt->tpu.dispatches.size() == 1u && rt->tpu.dispatches[0].core_mask == want_mask, label);
    bool exact = true;
    for (uint32_t i = 0u; i < n; ++i) {
      double acc = 0.0;
      for (uint32_t j = 0u; j < k; ++j) acc += static_cast<double>(a[j]) * w[static_cast<size_t>(i) * k + j];
      exact = exact && got[i] == static_cast<float>(acc);
    }
    CHECK_MSG(exact, label + ": wrong result");
  }
}

// Prepacks and runs a batch of Q8_0 jobs. The results come from the simulated device, within the error
// of its INT8 activations and outputs.
// With `sparse_last` the last job has nearly empty weights, too small to share a tile with the others.
void check_quant_batch(RuntimeContext* rt, uint32_t m, uint32_t k, const std::vector<uint32_t>& ns,
                       bool sparse_last = false) {
  Rng rng(m * 1000u + k);
  const std::vector<float> a = random_f32(static_cast<size_t>(m) * k, k);
  std::vector<std::vector<freetpu_block_q8_0_t>> b(ns.size());
  std::vector<std::vector<float>> got(ns.size());
  std::vector<freetpu_gemm_f32_quant_job_t> jobs(ns.size());
  std::string label = "Q8_0 " + std::to_string(m) + "x" + std::to_string(k) + "x{";
  for (size_t j = 0u; j < ns.size(); ++j) {
    label += (j == 0u ? "" : ",") + std::to_string(ns[j]);
    b[j].resize(static_cast<size_t>(ns[j]) * k / 32u);
    for (freetpu_block_q8_0_t& block : b[j]) {
      block.d = 0x2C00u;  // 1/16 in FP16
      for (int8_t& v : block.qs) {
        const uint32_t r = rng.next() >> 9u;
        const bool sparse = sparse_last && j + 1u == ns.size();
        v = static_cast<int8_t>(sparse ? (r % 40u == 0u ? 1 : 0) : static_cast<int32_t>(r % 255u) - 127);
      }
    }
    got[j].assign(static_cast<size_t>(m) * ns[j], -7.0f);
    jobs[j] = freetpu_gemm_f32_quant_job_t{};
    jobs[j].b_nk = b[j].data();
    jobs[j].c_mn = got[j].data();
    jobs[j].n_dim = ns[j];
    freetpu_gemm_f32_quant_job_set_type(&jobs[j], FREETPU_QUANT_Q8_0);
  }
  label += "} cores=" + std::to_string(rt->ctx->gemm_cores) + " runtime";
  const uint32_t count = static_cast<uint32_t>(jobs.size());
  freetpu_prepack_stats_t prepack{};
  CHECK_MSG(freetpu_gemm_prepack_quant_batch(rt->ctx, m, k, jobs.data(), count, &prepack) == FREETPU_OK, label);
  const uint64_t packs = rt->ctx->weight_pack_count;
  freetpu_invoke_stats_t stats{};
  rt->tpu.dispatches.clear();
  CHECK_MSG(freetpu_gemm_matmul_f32_quant_batch(rt->ctx, a.data(), m, k, jobs.data(), count, &stats) == FREETPU_OK,
            label + ": " + rt->tpu.error);
  CHECK_MSG(rt->tpu.error.empty(), label + ": " + rt->tpu.error);
  CHECK_MSG((stats.flags & FREETPU_STAT_FLAG_CPU_FALLBACK) == 0u, label);
  CHECK_MSG(rt->ctx->weight_pack_count == packs, label + ": prepack missed a tile");
  CHECK_MSG(!rt->tpu.dispatches.empty(), label);
  for (const Dispatch& d : rt->tpu.dispatches) {
    CHECK_MSG(rt->ctx->gemm_cores > 1u ? d.core_mask > 1u : d.core_mask == 1u, label);
  }
  bool rejected = false;
  for (const auto& kv : rt->ctx->weight_cache_map) rejected = rejected || kv.second->rejected_fusion;
  CHECK_MSG(rejected == sparse_last, label);
  for (size_t j = 0u; j < ns.size(); ++j) {
    double error = 0.0;
    double energy = 0.0;
    for (uint32_t r = 0u; r < m; ++r) {
      for (uint32_t n = 0u; n < ns[j]; ++n) {
        double want = 0.0;
        for (uint32_t i = 0u; i < k; ++i) {
          want += static_cast<double>(a[static_cast<size_t>(r) * k + i]) *
                  b[j][static_cast<size_t>(n) * (k / 32u) + i / 32u].qs[i % 32u] / 16.0;
        }
        const double diff = got[j][static_cast<size_t>(r) * ns[j] + n] - want;
        error += diff * diff;
        energy += want * want;
      }
    }
    CHECK_MSG(error < 0.01 * energy, label + ": wrong result for job " + std::to_string(j));
  }
}

std::string test_runtime() {
  // Only 2..6 on Tensor G6 turn the split on.
  const struct {
    const char* target;
    const char* value;
    uint32_t cores;
  } knobs[] = {{"malibu", nullptr, 1u}, {"malibu", "", 1u},   {"malibu", "0", 1u}, {"malibu", "1", 1u},
               {"malibu", "2", 2u},     {"malibu", "6", 6u},  {"malibu", "7", 1u}, {"malibu", "-1", 1u},
               {"malibu", "6abc", 1u},  {"malibu", "all", 1u}, {"buenos_a0", "4", 1u}};
  for (const auto& knob : knobs) {
    RuntimeContext rt(knob.target, knob.value);
    CHECK_MSG(rt.ctx->gemm_cores == knob.cores, knob.value != nullptr ? knob.value : "(unset)");
  }

  for (uint32_t cores = 1u; cores <= 6u; ++cores) {
    RuntimeContext rt("malibu", std::to_string(cores).c_str());
    const uint32_t all = (1u << cores) - 1u;
    check_int8_runtime(&rt, 1u, 512u, 512u, 1u, all);
    check_int8_runtime(&rt, 1u, 128u, 128u, 1u, (1u << std::min(cores, 4u)) - 1u);
    if (cores == 1u) {
      check_int8_runtime(&rt, 1u, 64u, 192u, 3u, 1u);  // three 64x64 tiles
      CHECK(rt.ctx->split_streams.load() == 0u);
      // M > 1 has no single-core stream and stays on the CPU.
      check_int8_runtime(&rt, 6u, 64u, 64u, 0u, 0u);
    } else {
      check_int8_runtime(&rt, 1u, 64u, 64u * cores, 1u, all);
      check_int8_runtime(&rt, 1u, 64u, 90u, 1u, (1u << std::min(cores, 4u)) - 1u);  // N padded to 128
      check_int8_runtime(&rt, 1u, 512u, 90u, 1u, (1u << std::min(cores, 4u)) - 1u);
      check_int8_runtime(&rt, cores, 64u, 64u, 1u, all);
      check_int8_runtime(&rt, cores + 1u, 64u, 64u, 2u, all);  // the last row is an M = 1 tile
      // A K limit of 48 gives tiles of 48 and 16. The first is padded to 64, the second has no stream.
      CHECK(freetpu_gemm_set_tile_limits(rt.ctx, 16u, 48u, 64u) == FREETPU_OK);
      check_int8_runtime(&rt, cores, 64u, 64u, 1u, all, 48u);
      CHECK(freetpu_gemm_set_tile_limits(rt.ctx, 64u, 2048u, 2048u) == FREETPU_OK);
      CHECK(rt.ctx->split_streams.load() >= 5u);
    }
    if (cores == 6u) check_int8_runtime(&rt, 1u, 64u, 192u, 1u, 0x3Fu);
    check_w8a16_runtime(&rt, 512u, 1024u, all);
    check_w8a16_runtime(&rt, 2048u, 1024u, all);
    if (cores > 1u) {
      check_quant_batch(&rt, 1u, 512u, {100u, 200u, 90u});
      check_quant_batch(&rt, 1u, 128u, {90u, 300u});
      check_quant_batch(&rt, 7u, 64u, {90u, 33u});
      CHECK(rt.ctx->prof.horiz_fusions > 0u);
      // Row batches: padded rows, K and N, several K tiles, and a last row on its own.
      check_quant_batch(&rt, 72u, 512u, {512u});
      check_quant_batch(&rt, 17u, 512u, {300u, 512u});
      check_quant_batch(&rt, 64u, 896u, {600u});
      CHECK(rt.tpu.dispatches.size() == 2u);  // one for each K tile
      check_int8_runtime(&rt, 8u, 512u, 512u, 0u, 0u);  // too little work for a launch
      check_quant_batch(&rt, 73u, 512u, {512u, 2100u});
      check_quant_batch(&rt, 1u, 512u, {300u, 40u}, true);  // runs as two tiles instead
    }
  }

  return "1..6 cores on a simulated device";
}

// Runs a Q8_0 batch (check_quant_batch) and counts its INT8 and W8A16 launches.
void check_route(RuntimeContext* rt, uint32_t m, uint32_t k, const std::vector<uint32_t>& ns,
                 uint32_t want_int8, uint32_t want_w8a16) {
  check_quant_batch(rt, m, k, ns);
  uint32_t w8a16 = 0u;
  for (const Dispatch& d : rt->tpu.dispatches) w8a16 += d.w8a16 ? 1u : 0u;
  const uint32_t int8 = static_cast<uint32_t>(rt->tpu.dispatches.size()) - w8a16;
  CHECK_MSG(int8 == want_int8 && w8a16 == want_w8a16,
            "Q8_0 " + std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(ns[0]) + " cores=" +
                std::to_string(rt->ctx->gemm_cores) + ": " + std::to_string(int8) + " INT8 and " +
                std::to_string(w8a16) + " W8A16 launches");
}

// Expected route of a GEMM: launches by format. Rows that no launch covers run on the CPU.
struct Route {
  uint32_t int8;
  uint32_t w8a16;
  bool cpu;
};

struct EnvRow {
  bool raw;  // freetpu_gemm_matmul_int8, else freetpu_gemm_matmul_f32_q8_0
  uint32_t m;
  uint32_t k;
  uint32_t n;
  Route on[3];   // W8A16 on, with 1, 2 and 6 cores
  Route off[3];  // W8A16 off
};

// Runs one GEMM on a new context for every combination of the two variables.
void check_env_row(const EnvRow& row) {
  const uint32_t m = row.m;
  const uint32_t k = row.k;
  const uint32_t n = row.n;
  const std::vector<float> a = random_f32(static_cast<size_t>(m) * k, 1u);
  const std::vector<int8_t> a_i8 = random_i8(static_cast<size_t>(m) * k, 1u);
  std::vector<int8_t> b_i8 = random_i8(static_cast<size_t>(n) * k, 2u);
  std::vector<freetpu_block_q8_0_t> b(b_i8.size() / 32u);
  for (size_t i = 0u; i < b_i8.size(); ++i) {
    // As in real Q8_0 blocks, the largest value is 127. The runtime then keeps the weights as they are.
    b_i8[i] = i % 32u == 0u ? int8_t{127} : std::max(b_i8[i], int8_t{-127});
    b[i / 32u].d = 0x2C00u;  // 1/16 in FP16
    b[i / 32u].qs[i % 32u] = b_i8[i];
  }
  std::vector<double> want(static_cast<size_t>(m) * n);
  for (uint32_t r = 0u; r < m; ++r) {
    for (uint32_t c = 0u; c < n; ++c) {
      double acc = 0.0;
      for (uint32_t i = 0u; i < k; ++i) {
        const size_t at = static_cast<size_t>(r) * k + i;
        const double x = row.raw ? static_cast<double>(a_i8[at]) : static_cast<double>(a[at]) / 16.0;
        acc += x * b_i8[static_cast<size_t>(c) * k + i];
      }
      want[static_cast<size_t>(r) * n + c] = acc;
    }
  }

  const struct {
    const char* value;
    bool on;
  } w8a16_values[] = {{nullptr, true}, {"0", false}, {"1", true}};
  const struct {
    const char* value;
    uint32_t cores;
    uint32_t column;
  } core_values[] = {{nullptr, 1u, 0u}, {"1", 1u, 0u}, {"2", 2u, 1u}, {"6", 6u, 2u}};
  for (const auto& w : w8a16_values) {
    for (const auto& g : core_values) {
      std::string label = row.raw ? "INT8 " : "Q8_0 ";
      label += std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n);
      label += std::string(" FREETPU_W8A16=") + (w.value != nullptr ? w.value : "(unset)");
      label += std::string(" FREETPU_GEMM_CORES=") + (g.value != nullptr ? g.value : "(unset)");
      const Route& route = (w.on ? row.on : row.off)[g.column];

      RuntimeContext rt("malibu", g.value, w.value);
      CHECK_MSG(rt.ctx->w8a16_mode == (w.on ? 1u : 0u) && rt.ctx->gemm_cores == g.cores, label);
      freetpu_invoke_stats_t stats{};
      std::vector<double> got;
      freetpu_status_t st = FREETPU_OK;
      if (row.raw) {
        std::vector<int32_t> c(want.size(), -7);
        st = freetpu_gemm_matmul_int8(rt.ctx, a_i8.data(), b_i8.data(), nullptr, c.data(), m, k, n, 0, 0, &stats);
        got.assign(c.begin(), c.end());
      } else {
        std::vector<float> c(want.size(), -7.0f);
        st = freetpu_gemm_matmul_f32_q8_0(rt.ctx, a.data(), b.data(), c.data(), m, k, n, &stats);
        got.assign(c.begin(), c.end());
      }
      CHECK_MSG(st == FREETPU_OK && rt.tpu.error.empty(), label + ": " + rt.tpu.error);

      uint32_t w8a16 = 0u;
      for (const Dispatch& d : rt.tpu.dispatches) {
        w8a16 += d.w8a16 ? 1u : 0u;
        CHECK_MSG(d.core_mask == (1u << g.cores) - 1u, label);
      }
      const uint32_t int8 = static_cast<uint32_t>(rt.tpu.dispatches.size()) - w8a16;
      // A mock context always adds INT8 API products on the host, so there only "no launch" means CPU.
      const bool cpu = row.raw ? rt.tpu.dispatches.empty() : (stats.flags & FREETPU_STAT_FLAG_CPU_FALLBACK) != 0u;
      CHECK_MSG(int8 == route.int8 && w8a16 == route.w8a16 && cpu == route.cpu,
                label + ": " + std::to_string(int8) + " INT8 and " + std::to_string(w8a16) + " W8A16 launches" +
                    (cpu ? ", CPU" : ""));

      // The inputs are exact in FP16, so of the quantized GEMMs only INT8 launches lose precision.
      double error = 0.0;
      double energy = 0.0;
      for (size_t i = 0u; i < want.size(); ++i) {
        error += (got[i] - want[i]) * (got[i] - want[i]);
        energy += want[i] * want[i];
      }
      const double limit = row.raw ? 0.0 : (route.int8 == 0u ? 1e-9 : 1e-3);
      CHECK_MSG(error <= limit * energy, label + ": wrong result");
    }
  }
}

// The table in docs/env-vars.md. Unset means 1 for both variables. With more cores, INT8 row batches and
// row splits go before W8A16, also when FREETPU_W8A16=1 is set explicitly.
std::string test_env_precedence() {
  const auto int8 = [](uint32_t launches) { return Route{launches, 0u, false}; };
  const auto w8a16 = [](uint32_t launches) { return Route{0u, launches, false}; };
  const Route cpu{0u, 0u, true};
  const EnvRow rows[] = {
      {false, 1u, 512u, 512u, {w8a16(1u), w8a16(1u), w8a16(1u)}, {int8(1u), int8(1u), int8(1u)}},
      {false, 1u, 896u, 896u, {w8a16(1u), w8a16(1u), w8a16(1u)}, {cpu, cpu, cpu}},
      {false, 6u, 64u, 64u, {w8a16(6u), int8(3u), int8(1u)}, {cpu, int8(3u), int8(1u)}},
      {false, 8u, 512u, 512u, {w8a16(8u), w8a16(8u), w8a16(8u)}, {cpu, cpu, cpu}},
      {false, 64u, 512u, 512u, {w8a16(64u), int8(1u), int8(1u)}, {cpu, int8(1u), int8(1u)}},
      {false, 64u, 896u, 896u, {w8a16(64u), int8(2u), int8(2u)}, {cpu, int8(2u), int8(2u)}},
      // The batch takes 64 rows. The other three run as W8A16 or on the CPU.
      {false, 67u, 512u, 512u, {w8a16(67u), {1u, 3u, false}, {1u, 3u, false}}, {cpu, {1u, 0u, true}, {1u, 0u, true}}},
      {true, 1u, 512u, 512u, {int8(1u), int8(1u), int8(1u)}, {int8(1u), int8(1u), int8(1u)}},
      {true, 6u, 64u, 64u, {int8(6u), int8(3u), int8(1u)}, {cpu, int8(3u), int8(1u)}},
      {true, 64u, 512u, 512u, {int8(64u), int8(1u), int8(1u)}, {cpu, int8(1u), int8(1u)}},
  };
  for (const EnvRow& row : rows) check_env_row(row);

  // Tensor G5: W8A16 is opt-in and the core count is ignored.
  const char* const unset = nullptr;
  for (const char* mode : {unset, "0", "1"}) {
    for (const char* cores : {unset, "1", "2", "6"}) {
      RuntimeContext rt("buenos_a0", cores, mode);
      CHECK(rt.ctx->w8a16_mode == (mode != nullptr && mode[0] == '1' ? 1u : 0u) && rt.ctx->gemm_cores == 1u);
    }
  }
  return std::to_string(std::size(rows)) + " GEMMs, 12 combinations of FREETPU_W8A16 and FREETPU_GEMM_CORES each";
}

std::string test_routing() {
  {
    // Neither variable set: W8A16, one row and one core at a time, any K and N.
    RuntimeContext rt("malibu", nullptr, nullptr);
    CHECK(rt.ctx->w8a16_mode == 1u && rt.ctx->gemm_cores == 1u);
    check_route(&rt, 1u, 32u, {32u}, 0u, 1u);
    check_route(&rt, 1u, 64u, {64u}, 0u, 1u);
    check_route(&rt, 1u, 896u, {128u}, 0u, 1u);
    check_route(&rt, 1u, 896u, {4864u}, 0u, 3u);
    check_route(&rt, 1u, 2080u, {576u}, 0u, 2u);
    check_route(&rt, 1u, 576u, {576u, 192u, 192u}, 0u, 1u);  // one fused tile
    check_route(&rt, 4u, 576u, {600u}, 0u, 4u);
    check_route(&rt, 4u, 576u, {576u, 192u, 192u}, 0u, 4u);
    check_route(&rt, 5u, 64u, {90u}, 0u, 5u);
    check_route(&rt, 64u, 512u, {512u}, 0u, 64u);  // a row batch with more cores
    CHECK(rt.ctx->prof.cpu_fallbacks == 0u);
    check_int8_runtime(&rt, 6u, 64u, 64u, 6u, 1u);
    CHECK(rt.ctx->split_streams.load() == 0u);
  }
  for (uint32_t cores = 2u; cores <= 6u; ++cores) {
    // Row batches go first. W8A16 takes the rows and shapes they leave.
    RuntimeContext rt("malibu", std::to_string(cores).c_str(), nullptr);
    CHECK(rt.ctx->w8a16_mode == 1u && rt.ctx->gemm_cores == cores);
    check_route(&rt, 64u, 512u, {512u}, 1u, 0u);
    CHECK(rt.tpu.dispatches[0].core_mask == (1u << cores) - 1u);
    check_route(&rt, 64u, 896u, {896u}, 2u, 0u);  // one for each K tile
    check_route(&rt, 67u, 512u, {512u}, 1u, 3u);         // the row limit is 64, so three rows are left
    check_route(&rt, cores, 64u, {64u}, 1u, 0u);         // one row per core
    check_route(&rt, 4u, 512u, {512u}, 0u, 4u);          // too few rows for a batch
    check_route(&rt, 8u, 512u, {512u}, 0u, 8u);          // too little work for one
    check_route(&rt, 64u, 512u, {512u, 128u}, 0u, 64u);  // N = 128 has no batch
    check_route(&rt, 1u, 576u, {576u, 192u, 192u}, 0u, 1u);
    CHECK(rt.ctx->prof.cpu_fallbacks == 0u);
    // The INT8 API keeps its plan: too little work for a batch stays on the CPU.
    check_int8_runtime(&rt, 8u, 512u, 512u, 0u, 0u);
    check_int8_runtime(&rt, 1u, 512u, 512u, 1u, (1u << cores) - 1u);

    RuntimeContext off("malibu", std::to_string(cores).c_str(), "0");
    CHECK(off.ctx->w8a16_mode == 0u && off.ctx->gemm_cores == cores);
    check_route(&off, 64u, 512u, {512u}, 1u, 0u);
    check_route(&off, 64u, 896u, {896u}, 2u, 0u);
    check_route(&off, 1u, 512u, {512u}, 1u, 0u);
  }
  {
    // FREETPU_W8A16=0 on one core: M = 1 INT8 tiles, and the CPU for M > 1.
    RuntimeContext rt("malibu", nullptr, "0");
    CHECK(rt.ctx->w8a16_mode == 0u && rt.ctx->gemm_cores == 1u);
    check_route(&rt, 1u, 128u, {128u}, 1u, 0u);
    CHECK(rt.ctx->prof.cpu_fallbacks == 0u);
    const std::vector<float> a = random_f32(64u * 512u, 1u);
    const std::vector<freetpu_block_q8_0_t> b(512u * 512u / 32u);
    std::vector<float> c(64u * 512u, -1.0f);
    freetpu_invoke_stats_t stats{};
    rt.tpu.dispatches.clear();
    CHECK(freetpu_gemm_matmul_f32_q8_0(rt.ctx, a.data(), b.data(), c.data(), 64u, 512u, 512u, &stats) == FREETPU_OK);
    CHECK((stats.flags & FREETPU_STAT_FLAG_CPU_FALLBACK) != 0u);
    CHECK(rt.tpu.dispatches.empty() && rt.ctx->prof.cpu_fallbacks > 0u);
    CHECK(c == std::vector<float>(c.size(), 0.0f));
    check_int8_runtime(&rt, 6u, 64u, 64u, 0u, 0u);
  }
  return "W8A16 rows by default, row batches with 2..6 cores, FREETPU_W8A16=0";
}

// ---------------------------------------------------------------------------------------------
// Weight identity of a call
// ---------------------------------------------------------------------------------------------

using Q8Blocks = std::vector<freetpu_block_q8_0_t>;

Q8Blocks random_q8(uint32_t k, uint32_t n, uint32_t seed) {
  Rng rng(seed);
  Q8Blocks b(static_cast<size_t>(n) * k / 32u);
  for (freetpu_block_q8_0_t& block : b) {
    block.d = 0x2C00u;
    for (int8_t& v : block.qs) v = static_cast<int8_t>(static_cast<int32_t>((rng.next() >> 9u) % 255u) - 127);
  }
  return b;
}

freetpu_gemm_f32_quant_job_t q8_job(const freetpu_block_q8_0_t* b, uint32_t n, float* c) {
  freetpu_gemm_f32_quant_job_t job{};
  job.b_nk = b;
  job.c_mn = c;
  job.n_dim = n;
  freetpu_gemm_f32_quant_job_set_type(&job, FREETPU_QUANT_Q8_0);
  return job;
}

// Weight cache work since the last call of since().
struct WeightWork {
  uint64_t hashes = 0u;
  uint64_t hashed_bytes = 0u;
  uint64_t lookups = 0u;
  uint64_t packs = 0u;
  uint64_t evictions = 0u;

  static WeightWork total(const freetpu_context_t* ctx) {
    return {ctx->weight_hash_count, ctx->weight_hash_bytes, ctx->weight_cache_lookups, ctx->weight_pack_count,
            ctx->weight_cache_evictions};
  }
  WeightWork since(const WeightWork& t) const {
    return {hashes - t.hashes, hashed_bytes - t.hashed_bytes, lookups - t.lookups, packs - t.packs,
            evictions - t.evictions};
  }
};

// Runs one Q8_0 job and returns its output. `work` gets the weight cache work of the call.
std::vector<float> run_q8(RuntimeContext* rt, const std::vector<float>& a, const Q8Blocks& b, uint32_t m,
                          uint32_t k, uint32_t n, WeightWork* work = nullptr) {
  std::vector<float> c(static_cast<size_t>(m) * n, -7.0f);
  const freetpu_gemm_f32_quant_job_t job = q8_job(b.data(), n, c.data());
  const WeightWork before = WeightWork::total(rt->ctx);
  rt->tpu.dispatches.clear();
  freetpu_invoke_stats_t stats{};
  CHECK_MSG(freetpu_gemm_matmul_f32_quant_batch(rt->ctx, a.data(), m, k, &job, 1u, &stats) == FREETPU_OK,
            rt->tpu.error);
  CHECK((stats.flags & FREETPU_STAT_FLAG_CPU_FALLBACK) == 0u);
  if (work != nullptr) *work = WeightWork::total(rt->ctx).since(before);
  return c;
}

// The same rows as one call each, on a context of their own.
std::vector<float> run_q8_rows(const std::vector<float>& a, const Q8Blocks& b, uint32_t m, uint32_t k, uint32_t n) {
  RuntimeContext rt("malibu", nullptr, nullptr);
  std::vector<float> c;
  for (uint32_t r = 0u; r < m; ++r) {
    const auto row = a.begin() + static_cast<std::ptrdiff_t>(r) * k;
    const std::vector<float> got = run_q8(&rt, std::vector<float>(row, row + k), b, 1u, k, n);
    c.insert(c.end(), got.begin(), got.end());
  }
  return c;
}

std::string test_hash_once_per_call() {
  constexpr uint32_t kM = 64u;
  constexpr uint32_t kK = 128u;
  constexpr uint32_t kN = 128u;
  const std::vector<float> a = random_f32(static_cast<size_t>(kM) * kK, 11u);
  WeightWork work;
  {
    // One tile: 64 launches from one hash, one lookup and one pack.
    RuntimeContext rt("malibu", nullptr, nullptr);
    const Q8Blocks b = random_q8(kK, kN, 12u);
    const std::vector<float> want = run_q8_rows(a, b, kM, kK, kN);
    for (uint32_t call = 0u; call < 2u; ++call) {
      CHECK(run_q8(&rt, a, b, kM, kK, kN, &work) == want);
      CHECK(rt.tpu.dispatches.size() == kM);
      CHECK_MSG(work.hashes == 1u, std::to_string(work.hashes) + " hashes");
      CHECK(work.hashed_bytes == b.size() * sizeof(b[0]));
      CHECK_MSG(work.lookups == 1u, std::to_string(work.lookups) + " lookups");
      CHECK(work.packs == (call == 0u ? 1u : 0u));
    }
    CHECK(rt.ctx->weight_cache_misses == 1u && rt.ctx->weight_cache_hits == 2u * kM - 1u);
    // M = 1 shares the packed tile, and prepack leaves nothing to pack.
    CHECK(run_q8(&rt, std::vector<float>(a.begin(), a.begin() + kK), b, 1u, kK, kN, &work) ==
          std::vector<float>(want.begin(), want.begin() + kN));
    CHECK(work.hashes == 1u && work.lookups == 1u && work.packs == 0u);
    const Q8Blocks other = random_q8(kK, kN, 13u);
    const freetpu_gemm_f32_quant_job_t job = q8_job(other.data(), kN, nullptr);
    const WeightWork before = WeightWork::total(rt.ctx);
    CHECK(freetpu_gemm_prepack_quant_batch(rt.ctx, kM, kK, &job, 1u, nullptr) == FREETPU_OK);
    work = WeightWork::total(rt.ctx).since(before);
    CHECK(work.hashes == 1u && work.packs == 1u);
    run_q8(&rt, a, other, kM, kK, kN, &work);
    CHECK(work.hashes == 1u && work.lookups == 1u && work.packs == 0u);
  }
  {
    // Several tiles in K and N: one pass over the weights for all rows together.
    RuntimeContext rt("malibu", nullptr, nullptr);
    const uint32_t k = 2080u;
    const uint32_t n = 2112u;
    const Q8Blocks b = random_q8(k, n, 14u);
    const std::vector<float> rows = random_f32(3u * k, 15u);
    const std::vector<float> got = run_q8(&rt, rows, b, 3u, k, n, &work);
    const size_t tiles = rt.tpu.dispatches.size() / 3u;
    CHECK(tiles > 1u && rt.tpu.dispatches.size() == 3u * tiles);
    CHECK(work.hashes == tiles && work.lookups == tiles && work.packs == tiles);
    CHECK(work.hashed_bytes == b.size() * sizeof(b[0]));
    CHECK(got == run_q8_rows(rows, b, 3u, k, n));
  }
  {
    // Jobs that share a tile, and INT8 jobs with scales too far apart for that, which run as a tile each
    // after all. Both hash each job once.
    for (const bool sparse : {false, true}) {
      RuntimeContext rt("malibu", sparse ? "2" : nullptr, sparse ? "0" : nullptr);
      const uint32_t m = sparse ? 1u : 8u;
      const Q8Blocks b0 = random_q8(512u, 320u, 16u);
      Q8Blocks b1 = random_q8(512u, 64u, 17u);
      if (sparse) {
        for (freetpu_block_q8_0_t& block : b1) {
          for (size_t i = 0u; i < 32u; ++i) block.qs[i] = i == 3u ? 1 : 0;
        }
      }
      const std::vector<float> rows = random_f32(m * 512u, 18u);
      std::vector<float> c0(m * 320u);
      std::vector<float> c1(m * 64u);
      const freetpu_gemm_f32_quant_job_t jobs[2] = {q8_job(b0.data(), 320u, c0.data()),
                                                    q8_job(b1.data(), 64u, c1.data())};
      const WeightWork before = WeightWork::total(rt.ctx);
      rt.tpu.dispatches.clear();
      CHECK(freetpu_gemm_matmul_f32_quant_batch(rt.ctx, rows.data(), m, 512u, jobs, 2u, nullptr) == FREETPU_OK);
      work = WeightWork::total(rt.ctx).since(before);
      CHECK_MSG(rt.tpu.dispatches.size() == (sparse ? 2u : m), std::to_string(rt.tpu.dispatches.size()));
      CHECK_MSG(work.hashes == 2u, std::to_string(work.hashes) + " hashes");
    }
  }
  {
    // INT8 API
    RuntimeContext rt("malibu", nullptr, nullptr);
    const std::vector<int8_t> ai = random_i8(static_cast<size_t>(kM) * 64u, 19u);
    const std::vector<int8_t> bi = random_i8(64u * 64u, 20u);
    std::vector<int32_t> c(static_cast<size_t>(kM) * 64u);
    for (uint32_t call = 0u; call < 2u; ++call) {
      const WeightWork before = WeightWork::total(rt.ctx);
      rt.tpu.dispatches.clear();
      CHECK(freetpu_gemm_matmul_int8(rt.ctx, ai.data(), bi.data(), nullptr, c.data(), kM, 64u, 64u, 0, 0, nullptr) ==
            FREETPU_OK);
      work = WeightWork::total(rt.ctx).since(before);
      CHECK(rt.tpu.dispatches.size() == kM);
      CHECK(work.hashes == 1u && work.lookups == 1u && work.packs == (call == 0u ? 1u : 0u));
    }
  }
  return "one hash and one lookup for 64 rows";
}

std::string test_weight_changes() {
  constexpr uint32_t kM = 64u;
  constexpr uint32_t kK = 128u;
  constexpr uint32_t kN = 128u;
  const std::vector<float> a = random_f32(static_cast<size_t>(kM) * kK, 21u);
  RuntimeContext rt("malibu", nullptr, nullptr);
  WeightWork work;

  // Unregistered weights may change between two calls, in any byte.
  Q8Blocks b = random_q8(kK, kN, 22u);
  std::vector<float> last = run_q8(&rt, a, b, kM, kK, kN);
  for (const size_t at : {size_t{0u}, b.size() / 2u, b.size() - 1u}) {
    b[at].qs[31] = static_cast<int8_t>(b[at].qs[31] ^ 0x40);
    const std::vector<float> got = run_q8(&rt, a, b, kM, kK, kN, &work);
    CHECK(got != last);
    CHECK(got == run_q8_rows(a, b, kM, kK, kN));
    CHECK(work.hashes == 1u && work.packs == 1u);
    last = got;
  }

  // Immutable weights are not read for their identity. A new version drops the packed tiles.
  const size_t bytes = b.size() * sizeof(b[0]);
  CHECK(freetpu_gemm_register_immutable_weights(rt.ctx, b.data(), bytes, 1u) == FREETPU_OK);
  for (uint32_t call = 0u; call < 2u; ++call) {
    CHECK(run_q8(&rt, a, b, kM, kK, kN, &work) == last);
    CHECK(rt.tpu.dispatches.size() == kM);
    CHECK_MSG(work.hashes == 0u && work.hashed_bytes == 0u, std::to_string(work.hashes) + " hashes");
    CHECK(work.lookups == 1u && work.packs == (call == 0u ? 1u : 0u));
  }
  b[1].qs[0] = static_cast<int8_t>(b[1].qs[0] ^ 0x40);
  CHECK(freetpu_gemm_register_immutable_weights(rt.ctx, b.data(), bytes, 2u) == FREETPU_OK);
  const std::vector<float> want = run_q8_rows(a, b, kM, kK, kN);
  CHECK(want != last);
  CHECK(run_q8(&rt, a, b, kM, kK, kN, &work) == want);
  CHECK(work.hashes == 0u && work.packs == 1u);
  // Unregistered again, they are hashed again.
  CHECK(freetpu_gemm_unregister_immutable_weights(rt.ctx, b.data(), bytes) == FREETPU_OK);
  CHECK(run_q8(&rt, a, b, kM, kK, kN, &work) == want);
  CHECK(work.hashes == 1u);
  return "changed weights are read again, immutable ones never";
}

std::string test_weight_eviction() {
  constexpr uint32_t kM = 8u;
  constexpr uint32_t kK = 128u;
  {
    // With room for one entry, the tiles of a row evict each other. The next row packs them again, from
    // the same identity.
    const uint32_t n = 4224u;
    const Q8Blocks b = random_q8(kK, n, 31u);
    const std::vector<float> a = random_f32(static_cast<size_t>(kM) * kK, 32u);
    RuntimeContext rt("malibu", nullptr, nullptr);
    rt.ctx->weight_cache_max_entries = 1u;
    WeightWork work;
    const std::vector<float> got = run_q8(&rt, a, b, kM, kK, n, &work);
    const size_t tiles = rt.tpu.dispatches.size() / kM;
    CHECK(tiles > 1u);
    CHECK(work.hashes == tiles && work.hashed_bytes == b.size() * sizeof(b[0]));
    CHECK(work.packs == kM * tiles && work.evictions == work.packs - 1u);
    CHECK(got == run_q8_rows(a, b, kM, kK, n));
  }

  // Threads on one context and a cache of two entries. All read the same weights, and each also has its
  // own, which it changes between calls.
  constexpr uint32_t kThreads = 4u;
  constexpr uint32_t kCalls = 6u;
  const std::vector<float> a = random_f32(static_cast<size_t>(kM) * kK, 33u);
  const Q8Blocks shared = random_q8(kK, kK, 34u);
  const std::vector<float> want_shared = run_q8_rows(a, shared, kM, kK, kK);
  std::vector<std::vector<Q8Blocks>> own(kThreads);
  std::vector<std::vector<std::vector<float>>> want(kThreads);
  for (uint32_t t = 0u; t < kThreads; ++t) {
    for (uint32_t i = 0u; i < kCalls; ++i) {
      own[t].push_back(random_q8(kK, kK, 100u + t * kCalls + i));
      want[t].push_back(run_q8_rows(a, own[t][i], kM, kK, kK));
    }
  }
  RuntimeContext rt("malibu", nullptr, nullptr);
  rt.ctx->weight_cache_max_entries = 2u;
  std::atomic<uint32_t> wrong{0u};
  std::vector<std::thread> threads;
  for (uint32_t t = 0u; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      Q8Blocks b(shared.size());
      std::vector<float> c(static_cast<size_t>(kM) * kK);
      const auto run = [&](const Q8Blocks& weights, const std::vector<float>& expected) {
        const freetpu_gemm_f32_quant_job_t job = q8_job(weights.data(), kK, c.data());
        if (freetpu_gemm_matmul_f32_quant_batch(rt.ctx, a.data(), kM, kK, &job, 1u, nullptr) != FREETPU_OK ||
            c != expected) {
          wrong.fetch_add(1u);
        }
      };
      for (uint32_t i = 0u; i < kCalls; ++i) {
        std::copy(own[t][i].begin(), own[t][i].end(), b.begin());
        run(b, want[t][i]);
        run(shared, want_shared);
      }
    });
  }
  for (std::thread& t : threads) t.join();
  CHECK_MSG(wrong.load() == 0u, std::to_string(wrong.load()) + " wrong results");
  CHECK_MSG(rt.tpu.error.empty(), rt.tpu.error);
  CHECK(rt.ctx->weight_hash_count == 2u * kThreads * kCalls);
  CHECK(rt.ctx->weight_cache_evictions > 0u);
  return "evicted tiles are packed again, also with 4 threads";
}

}  // namespace

int main() {
  const struct {
    const char* name;
    std::string (*run)();
  } suites[] = {
      {"test_executed_streams", test_executed_streams},
      {"test_changing_bias", test_changing_bias},
      {"test_core_splits", test_core_splits},
      {"test_row_batches", test_row_batches},
      {"test_split_rules", test_split_rules},
      {"test_model_rejects_broken_streams", test_model_rejects_broken_streams},
      {"test_runtime", test_runtime},
      {"test_env_precedence", test_env_precedence},
      {"test_routing", test_routing},
      {"test_hash_once_per_call", test_hash_once_per_call},
      {"test_weight_changes", test_weight_changes},
      {"test_weight_eviction", test_weight_eviction},
  };
  for (const auto& suite : suites) {
    const int before = g_failures;
    const std::string detail = suite.run();
    std::printf("[%s] %s (%s)\n", g_failures == before ? "PASS" : "FAIL", suite.name, detail.c_str());
  }
  if (g_failures != 0) {
    std::fprintf(stderr, "FREETPU MALIBU MULTICORE TESTS FAILED (%d failures)\n", g_failures);
    return 1;
  }
  std::printf("ALL FREETPU MALIBU MULTICORE TESTS PASSED\n");
  return 0;
}
