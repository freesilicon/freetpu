// Host-only guards for buffer-pool slab rounding, worker-pool range claims,
// and DGC0 scratchpad dimension products. No device access.

#include "freetpu_internal.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_fails = 0;

void check(bool cond, const char* expr, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL %s:%d %s\n", "freetpu_pool_guards_test.cpp", line, expr);
    ++g_fails;
  }
}

#define CHECK(cond) check(static_cast<bool>(cond), #cond, __LINE__)

// Back-to-front FlatBuffer writer sufficient to build a minimal DGC0/DWS0 nest.
class MiniFb {
 public:
  uint32_t pos() const { return static_cast<uint32_t>(buf_.size()); }

  void pad(size_t n) { buf_.insert(buf_.end(), n, 0u); }

  void prep(size_t align, size_t additional_bytes = 0u) {
    if (align > minalign_) minalign_ = align;
    const size_t align_size = (~(buf_.size() + additional_bytes) + 1u) & (align - 1u);
    pad(align_size);
  }

  void push_bytes_rev(const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = len; i > 0u; --i) buf_.push_back(p[i - 1u]);
  }

  void push_u8(uint8_t v) {
    prep(1u);
    buf_.push_back(v);
  }

  void push_u32(uint32_t v) {
    prep(4u);
    push_bytes_rev(&v, sizeof(v));
  }

  void push_i32(int32_t v) {
    prep(4u);
    push_bytes_rev(&v, sizeof(v));
  }

  void push_u64(uint64_t v) {
    prep(8u);
    push_bytes_rev(&v, sizeof(v));
  }

  void push_uoffset(uint32_t target_off) {
    prep(4u);
    const uint32_t rel = pos() - target_off + 4u;
    push_bytes_rev(&rel, sizeof(rel));
  }

  uint32_t create_vector_bytes(const uint8_t* data, size_t len) {
    prep(4u, len);
    if (len > 0u && data) push_bytes_rev(data, len);
    push_u32(static_cast<uint32_t>(len));
    return pos();
  }

  uint32_t create_vector_i32(const int32_t* vals, size_t count) {
    prep(4u, count * 4u);
    for (size_t i = count; i > 0u; --i) push_i32(vals[i - 1u]);
    push_u32(static_cast<uint32_t>(count));
    return pos();
  }

  uint32_t create_vector_uoffsets(const uint32_t* offs, size_t count) {
    prep(4u, count * 4u);
    for (size_t i = count; i > 0u; --i) push_uoffset(offs[i - 1u]);
    push_u32(static_cast<uint32_t>(count));
    return pos();
  }

  void start_table() {
    cur_fields_.clear();
    table_start_ = pos();
  }

  void add_u8(uint16_t slot, uint8_t v) {
    push_u8(v);
    cur_fields_.push_back({slot, pos()});
  }

  void add_u64(uint16_t slot, uint64_t v, uint32_t* from_end) {
    push_u64(v);
    const uint32_t p = pos();
    cur_fields_.push_back({slot, p});
    if (from_end) *from_end = p;
  }

  void add_uoffset(uint16_t slot, uint32_t off) {
    if (off == 0u) return;
    push_uoffset(off);
    cur_fields_.push_back({slot, pos()});
  }

  uint32_t end_table() {
    push_i32(0);
    const uint32_t table_off = pos();
    int32_t max_slot = -1;
    for (const auto& f : cur_fields_) {
      if (static_cast<int32_t>(f.first) > max_slot) max_slot = static_cast<int32_t>(f.first);
    }
    const size_t nslots = (max_slot >= 0) ? static_cast<size_t>(max_slot + 1) : 0u;
    const uint16_t obj_size = static_cast<uint16_t>(table_off - table_start_);
    const uint16_t vt_size = static_cast<uint16_t>(4u + 2u * nslots);
    std::vector<uint8_t> vt_bytes(vt_size, 0u);
    std::memcpy(vt_bytes.data(), &vt_size, 2u);
    std::memcpy(vt_bytes.data() + 2u, &obj_size, 2u);
    for (const auto& f : cur_fields_) {
      const uint16_t rel = static_cast<uint16_t>(table_off - f.second);
      std::memcpy(vt_bytes.data() + 4u + static_cast<size_t>(f.first) * 2u, &rel, 2u);
    }
    prep(2u, vt_bytes.size());
    push_bytes_rev(vt_bytes.data(), vt_bytes.size());
    const uint32_t vt_off = pos();
    const int32_t soff = static_cast<int32_t>(vt_off) - static_cast<int32_t>(table_off);
    const auto* sp = reinterpret_cast<const uint8_t*>(&soff);
    buf_[table_off - 4u] = sp[3];
    buf_[table_off - 3u] = sp[2];
    buf_[table_off - 2u] = sp[1];
    buf_[table_off - 1u] = sp[0];
    return table_off;
  }

  std::vector<uint8_t> finish(uint32_t root_off, const char* file_id_4) {
    if (file_id_4) {
      prep(minalign_, 8u);
      push_bytes_rev(file_id_4, 4u);
      push_uoffset(root_off);
    } else {
      prep(minalign_, 4u);
      push_uoffset(root_off);
    }
    std::vector<uint8_t> out(buf_.size());
    for (size_t i = 0; i < buf_.size(); ++i) out[i] = buf_[buf_.size() - 1u - i];
    return out;
  }

 private:
  std::vector<uint8_t> buf_;
  size_t minalign_ = 1u;
  std::vector<std::pair<uint16_t, uint32_t>> cur_fields_;
  uint32_t table_start_ = 0u;
};

std::vector<uint8_t> make_mexec() {
  MiniFb fb;
  auto layer = [&](uint64_t sz) {
    fb.start_table();
    fb.add_u64(3u, sz, nullptr);
    return fb.end_table();
  };
  const uint32_t in_layer = layer(16u);
  const uint32_t out_layer = layer(16u);
  const uint32_t ins = fb.create_vector_uoffsets(&in_layer, 1u);
  const uint32_t outs = fb.create_vector_uoffsets(&out_layer, 1u);
  fb.start_table();
  fb.add_uoffset(4u, outs);
  fb.add_uoffset(3u, ins);
  const uint32_t exec = fb.end_table();
  const uint32_t execs = fb.create_vector_uoffsets(&exec, 1u);
  fb.start_table();
  fb.add_uoffset(1u, execs);
  return fb.finish(fb.end_table(), nullptr);
}

std::vector<uint8_t> make_dws0(const int32_t* dims, size_t ndims) {
  const std::vector<uint8_t> mexec = make_mexec();
  MiniFb fb;
  const uint32_t d_off = fb.create_vector_i32(dims, ndims);
  fb.start_table();
  fb.add_u8(5u, 3u);
  fb.add_u8(1u, 1u);
  fb.add_uoffset(0u, d_off);
  const uint32_t tensor = fb.end_table();
  const uint32_t tensors = fb.create_vector_uoffsets(&tensor, 1u);

  const uint32_t me_vec = fb.create_vector_bytes(mexec.data(), mexec.size());
  fb.start_table();
  fb.add_uoffset(0u, me_vec);
  const uint32_t detail = fb.end_table();

  fb.start_table();
  fb.add_uoffset(1u, detail);
  fb.add_u8(0u, 2u);
  const uint32_t op = fb.end_table();
  const uint32_t ops = fb.create_vector_uoffsets(&op, 1u);

  fb.start_table();
  fb.add_uoffset(3u, ops);
  fb.add_uoffset(0u, tensors);
  const uint32_t sg = fb.end_table();
  const uint32_t sgs = fb.create_vector_uoffsets(&sg, 1u);

  fb.start_table();
  fb.add_uoffset(3u, sgs);
  return fb.finish(fb.end_table(), "DWS0");
}

std::vector<uint8_t> make_dgc0(const int32_t* dims, size_t ndims) {
  const std::vector<uint8_t> dws = make_dws0(dims, ndims);
  MiniFb fb;
  const uint32_t dws_vec = fb.create_vector_bytes(dws.data(), dws.size());
  uint32_t from_end[2] = {};
  uint32_t eb[2] = {};
  for (size_t i = 0; i < 2u; ++i) {
    fb.start_table();
    fb.add_u64(1u, 32u, nullptr);
    fb.add_u64(0u, 0u, &from_end[i]);
    eb[i] = fb.end_table();
  }
  const uint32_t ebs = fb.create_vector_uoffsets(eb, 2u);
  fb.start_table();
  fb.add_uoffset(7u, ebs);
  fb.add_uoffset(0u, dws_vec);
  std::vector<uint8_t> hdr = fb.finish(fb.end_table(), "DGC0");
  const uint64_t payload_off = hdr.size();
  for (size_t i = 0; i < 2u; ++i) {
    const size_t pos = hdr.size() - static_cast<size_t>(from_end[i]);
    std::memcpy(hdr.data() + pos, &payload_off, sizeof(payload_off));
  }
  hdr.insert(hdr.end(), 32u, 0u);
  return hdr;
}

bool ranges_cover_once(std::vector<std::pair<uint32_t, uint32_t>> ranges, uint32_t total) {
  std::sort(ranges.begin(), ranges.end());
  uint64_t cursor = 0u;
  for (const auto& r : ranges) {
    if (static_cast<uint64_t>(r.first) != cursor || r.second < r.first) return false;
    cursor = r.second;
  }
  return cursor == total && !ranges.empty();
}

void test_worker_pool_claim_does_not_reissue() {
  ob::WorkerPool pool;
  pool.init(2u);
  struct Rec {
    std::mutex mu;
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
  } rec;
  constexpr uint32_t kTotal = UINT32_MAX;
  pool.parallel_for_fn(kTotal, 1u, [&](uint32_t s, uint32_t e, uint32_t) {
    std::lock_guard<std::mutex> lk(rec.mu);
    rec.ranges.emplace_back(s, e);
  });
  CHECK(ranges_cover_once(rec.ranges, kTotal));
  CHECK(rec.ranges.size() == 8u);

  rec.ranges.clear();
  constexpr uint32_t kSmall = 1027u;
  pool.parallel_for_fn(kSmall, 7u, [&](uint32_t s, uint32_t e, uint32_t) {
    std::lock_guard<std::mutex> lk(rec.mu);
    rec.ranges.emplace_back(s, e);
  });
  CHECK(ranges_cover_once(rec.ranges, kSmall));
  CHECK(rec.ranges.size() > 1u);
  pool.shutdown();

  // Restart after shutdown must reset job_gen so newly spawned workers do not replay stale jobs.
  pool.init(2u);
  rec.ranges.clear();
  pool.parallel_for_fn(257u, 1u, [&](uint32_t s, uint32_t e, uint32_t) {
    std::lock_guard<std::mutex> lk(rec.mu);
    rec.ranges.emplace_back(s, e);
  });
  CHECK(ranges_cover_once(rec.ranges, 257u));
  CHECK(rec.ranges.size() > 1u);
  pool.shutdown();
}

void test_slab_round_up_rejects_wrap() {
  auto* ctx = new (std::nothrow) freetpu_context();
  CHECK(ctx != nullptr);
  if (!ctx) return;
  ctx->mock_mode = true;

  freetpu_buffer_t* huge = nullptr;
  const freetpu_status_t st = freetpu_buffer_alloc(ctx, SIZE_MAX - 100u, FREETPU_BUF_NO_POOL, &huge);
  if (huge) freetpu_buffer_free(huge);
  CHECK(st == FREETPU_ERR_OVERFLOW);
  CHECK(huge == nullptr);

  freetpu_buffer_t* a = nullptr;
  freetpu_buffer_t* b = nullptr;
  CHECK(freetpu_buffer_alloc(ctx, 100u, FREETPU_BUF_NO_POOL, &a) == FREETPU_OK);
  CHECK(freetpu_buffer_alloc(ctx, 8192u, FREETPU_BUF_NO_POOL, &b) == FREETPU_OK);
  CHECK(a && b);
  if (a && b) {
    CHECK(freetpu_buffer_size(a) == 100u);
    CHECK(freetpu_buffer_size(b) == 8192u);
    CHECK(a->slab.alloc_size >= a->requested_size);
    CHECK(b->slab.alloc_size >= b->requested_size);
    CHECK(a->slab.iova != b->slab.iova);
    std::memset(freetpu_buffer_data(a), 0x5a, freetpu_buffer_size(a));
    std::memset(freetpu_buffer_data(b), 0xa5, 64u);
  }
  if (a) freetpu_buffer_free(a);
  if (b) freetpu_buffer_free(b);
  delete ctx;
}

void test_scratchpad_product_overflow() {
  const int32_t ok_dims[2] = {4, 5};
  const std::vector<uint8_t> ok = make_dgc0(ok_dims, 2u);
  ob::ParsedDgc0 parsed;
  std::string err;
  freetpu_status_t st = ob::parse_dgc0_buffer(ok.data(), ok.size(), &parsed, &err);
  if (st != FREETPU_OK) {
    std::fprintf(stderr, "valid dgc0 parse failed: %s\n", err.c_str());
  }
  CHECK(st == FREETPU_OK);
  CHECK(parsed.dive_scratch_size == 20u);
  CHECK(parsed.input_sizes.size() == 1u && parsed.input_sizes[0] == 16u);
  CHECK(parsed.output_sizes.size() == 1u && parsed.output_sizes[0] == 16u);

  const int32_t near_cap_dims[2] = {65535, 65536};
  const std::vector<uint8_t> near_cap = make_dgc0(near_cap_dims, 2u);
  parsed = ob::ParsedDgc0{};
  err.clear();
  st = ob::parse_dgc0_buffer(near_cap.data(), near_cap.size(), &parsed, &err);
  CHECK(st == FREETPU_OK);
  CHECK(parsed.dive_scratch_size == 4294901760ULL);

  const int32_t four_gib_dims[2] = {65536, 65536};
  const std::vector<uint8_t> four_gib = make_dgc0(four_gib_dims, 2u);
  parsed = ob::ParsedDgc0{};
  err.clear();
  st = ob::parse_dgc0_buffer(four_gib.data(), four_gib.size(), &parsed, &err);
  CHECK(st == FREETPU_ERR_OVERFLOW);
  CHECK(parsed.dive_scratch_size == 0u);

  const int32_t u32_max_dims[5] = {3, 5, 17, 257, 65537};
  const std::vector<uint8_t> u32_max = make_dgc0(u32_max_dims, 5u);
  parsed = ob::ParsedDgc0{};
  err.clear();
  st = ob::parse_dgc0_buffer(u32_max.data(), u32_max.size(), &parsed, &err);
  CHECK(st == FREETPU_ERR_OVERFLOW);
  CHECK(parsed.dive_scratch_size == 0u);

  const int32_t boom[4] = {65536, 65536, 65536, 65536};
  const std::vector<uint8_t> bad = make_dgc0(boom, 4u);
  parsed = ob::ParsedDgc0{};
  err.clear();
  st = ob::parse_dgc0_buffer(bad.data(), bad.size(), &parsed, &err);
  CHECK(st == FREETPU_ERR_OVERFLOW);
  CHECK(parsed.dive_scratch_size == 0u);

  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
  if (ctx) {
    freetpu_graph_t* g_bad = nullptr;
    CHECK(freetpu_graph_register_dgc0(ctx, four_gib.data(), four_gib.size(), 0u, &g_bad) == FREETPU_ERR_OVERFLOW);
    CHECK(g_bad == nullptr);

    freetpu_graph_t* g_ok = nullptr;
    CHECK(freetpu_graph_register_dgc0(ctx, ok.data(), ok.size(), 0u, &g_ok) == FREETPU_OK);
    CHECK(g_ok != nullptr);
    if (g_ok) {
      freetpu_dgc0_info_t info{};
      CHECK(freetpu_graph_get_info(g_ok, &info) == FREETPU_OK);
      CHECK(info.dive_scratch_size == 20u);
      freetpu_graph_release(g_ok);
    }
    freetpu_context_destroy(ctx);
  }
}

}  // namespace

int main() {
  test_worker_pool_claim_does_not_reissue();
  test_slab_round_up_rejects_wrap();
  test_scratchpad_product_overflow();
  if (g_fails != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_fails);
    return 1;
  }
  std::printf("freetpu_pool_guards_test: ok\n");
  return 0;
}
