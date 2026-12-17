// Offline deterministic conformance & regression tests for libfreetpu core runtime:
//   1) SHA-256 (NIST FIPS 180-4 vectors, block boundaries, reference parity, null guards)
//   2) DGC0 FlatBuffer parser (corrupt vtables, zero-size I/O, i32 overflow, negative dims, reuse)
//   3) Buffer pool (exact/best-fit reuse, O(1) LRU eviction, zero-cap guards, zero-init, ext dmabuf)
//   4) Graph cache & file registration (warm keyed fast-path, S_ISREG/empty/magic guards, shared ext[1])

#include "freetpu.h"
#include "freetpu_internal.h"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

int g_fails = 0;

void check_impl(bool cond, const char* expr, int line) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] freetpu_runtime_conformance_test.cpp:%d: %s\n", line, expr);
    ++g_fails;
  }
}

#define CHECK(cond) check_impl(static_cast<bool>(cond), #cond, __LINE__)

// ---------------------------------------------------------------------------
// Independent reference scalar SHA-256 for differential verification
// ---------------------------------------------------------------------------
void ref_sha256_compress(uint32_t st[8], const uint8_t blk[64]) {
  static constexpr uint32_t kK[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
      0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
      0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
      0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
      0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
      0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
      0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
      0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
      0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
  auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
  uint32_t w[64];
  for (int i = 0; i < 16; ++i) {
    w[i] = (static_cast<uint32_t>(blk[i * 4 + 0]) << 24) |
           (static_cast<uint32_t>(blk[i * 4 + 1]) << 16) |
           (static_cast<uint32_t>(blk[i * 4 + 2]) << 8) |
           static_cast<uint32_t>(blk[i * 4 + 3]);
  }
  for (int i = 16; i < 64; ++i) {
    const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
    const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
  uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
  for (int i = 0; i < 64; ++i) {
    const uint32_t t1 = h + (rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u)) +
                        ((e & f) ^ ((~e) & g)) + kK[i] + w[i];
    const uint32_t t2 = (rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u)) +
                        ((a & b) ^ (a & c) ^ (b & c));
    h = g;
    g = f;
    f = e;
    e = d + t1;
    d = c;
    c = b;
    b = a;
    a = t1 + t2;
  }
  st[0] += a;
  st[1] += b;
  st[2] += c;
  st[3] += d;
  st[4] += e;
  st[5] += f;
  st[6] += g;
  st[7] += h;
}

void ref_sha256(const uint8_t* data, size_t len, uint8_t out[32]) {
  uint32_t st[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  const size_t full = len / 64u;
  for (size_t i = 0; i < full; ++i) ref_sha256_compress(st, data + i * 64u);
  uint8_t tail[128]{};
  const size_t rem = len % 64u;
  if (rem > 0u) std::memcpy(tail, data + full * 64u, rem);
  tail[rem] = 0x80u;
  const size_t total = (rem < 56u) ? 64u : 128u;
  const uint64_t bits = static_cast<uint64_t>(len) * 8ULL;
  for (int i = 0; i < 8; ++i) {
    tail[total - 1u - static_cast<size_t>(i)] = static_cast<uint8_t>((bits >> (i * 8)) & 0xffu);
  }
  ref_sha256_compress(st, tail);
  if (total == 128u) ref_sha256_compress(st, tail + 64u);
  for (int i = 0; i < 8; ++i) {
    out[i * 4 + 0] = static_cast<uint8_t>((st[i] >> 24) & 0xffu);
    out[i * 4 + 1] = static_cast<uint8_t>((st[i] >> 16) & 0xffu);
    out[i * 4 + 2] = static_cast<uint8_t>((st[i] >> 8) & 0xffu);
    out[i * 4 + 3] = static_cast<uint8_t>(st[i] & 0xffu);
  }
}

std::string hex_digest(const uint8_t d[32]) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string s(64u, '0');
  for (size_t i = 0; i < 32u; ++i) {
    s[i * 2u] = kHex[(d[i] >> 4) & 0xfu];
    s[i * 2u + 1u] = kHex[d[i] & 0xfu];
  }
  return s;
}

void test_sha256_nist_and_boundaries() {
  uint8_t got[32]{};
  uint8_t ref[32]{};

  // NIST FIPS 180-4 vector 1: empty message
  ob::sha256_compute("", 0u, got);
  CHECK(hex_digest(got) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

  // Null pointer with zero length hashes empty string cleanly
  std::memset(got, 0, sizeof(got));
  ob::sha256_compute(nullptr, 0u, got);
  CHECK(hex_digest(got) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

  // Null pointer with non-zero length zeroes output safely without dereferencing null
  std::memset(got, 0xAA, sizeof(got));
  ob::sha256_compute(nullptr, 128u, got);
  bool all_zero = true;
  for (uint8_t b : got) {
    if (b != 0u) all_zero = false;
  }
  CHECK(all_zero);

  // Null output pointer is a safe no-op
  ob::sha256_compute("abc", 3u, nullptr);

  // NIST vector 2: "abc"
  ob::sha256_compute("abc", 3u, got);
  CHECK(hex_digest(got) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

  // NIST vector 3: 448-bit (56-byte) two-block boundary
  const char* v3 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  ob::sha256_compute(v3, std::strlen(v3), got);
  CHECK(hex_digest(got) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

  // NIST vector 4: 1,000,000 repetitions of 'a'
  std::vector<uint8_t> million_a(1000000u, static_cast<uint8_t>('a'));
  ob::sha256_compute(million_a.data(), million_a.size(), got);
  CHECK(hex_digest(got) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");

  // Differential check across all tricky block/tail/unaligned lengths
  const size_t lengths[] = {0u,   1u,   2u,   31u,  55u,  56u,  57u,   63u,    64u,
                            65u,  119u, 120u, 127u, 128u, 129u, 191u,  192u,   255u,
                            256u, 513u, 4096u, 65537u};
  std::vector<uint8_t> buf(65540u);
  for (size_t i = 0; i < buf.size(); ++i) {
    buf[i] = static_cast<uint8_t>((i * 131u + 29u) & 0xFFu);
  }
  for (size_t len : lengths) {
    for (size_t align_off = 0u; align_off < 3u; ++align_off) {
      ob::sha256_compute(buf.data() + align_off, len, got);
      ref_sha256(buf.data() + align_off, len, ref);
      CHECK(std::memcmp(got, ref, 32u) == 0);
    }
  }
  std::printf("[PASS] test_sha256_nist_and_boundaries\n");
}

// ---------------------------------------------------------------------------
// Minimal back-to-front FlatBuffer builder for DGC0 conformance probes
// ---------------------------------------------------------------------------
class MiniFb {
 public:
  uint32_t pos() const { return static_cast<uint32_t>(buf_.size()); }
  void pad(size_t n) { buf_.insert(buf_.end(), n, 0u); }
  void prep(size_t align, size_t additional = 0u) {
    if (align > minalign_) minalign_ = align;
    const size_t align_size = (~(buf_.size() + additional) + 1u) & (align - 1u);
    pad(align_size);
  }
  void push_bytes_rev(const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = len; i > 0u; --i) buf_.push_back(p[i - 1u]);
  }
  void push_u8(uint8_t v) { prep(1u); buf_.push_back(v); }
  void push_u32(uint32_t v) { prep(4u); push_bytes_rev(&v, sizeof(v)); }
  void push_i32(int32_t v) { prep(4u); push_bytes_rev(&v, sizeof(v)); }
  void push_i64(int64_t v) { prep(8u); push_bytes_rev(&v, sizeof(v)); }
  void push_u64(uint64_t v) { prep(8u); push_bytes_rev(&v, sizeof(v)); }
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
  void start_table() { cur_fields_.clear(); table_start_ = pos(); }
  void add_u8(uint16_t slot, uint8_t v) { push_u8(v); cur_fields_.push_back({slot, pos()}); }
  void add_u32(uint16_t slot, uint32_t v) { push_u32(v); cur_fields_.push_back({slot, pos()}); }
  void add_i64(uint16_t slot, int64_t v) { push_i64(v); cur_fields_.push_back({slot, pos()}); }
  void add_u64(uint16_t slot, uint64_t v, uint32_t* from_end = nullptr) {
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

struct Dgc0Fixture {
  std::vector<int32_t> scratch_dims = {16, 16};
  uint32_t num_inputs = 1u;
  uint64_t in_size = 64u;
  uint64_t out_size = 32u;
  int64_t dive_heap_size = 4096;
  int64_t exec_field_29 = 8192;
  uint32_t cluster_id = 2u;
  bool include_ext2 = false;
  bool corrupt_io_vtable = false;
  bool corrupt_root_vtoff_int32_min = false;
  bool corrupt_op_vtable = false;
  bool corrupt_exec_field14_vtable = false;
};

std::vector<uint8_t> build_fixture_dgc0(const Dgc0Fixture& f) {
  MiniFb me;
  auto layer = [&](uint64_t sz) {
    me.start_table();
    me.add_u64(3u, sz);
    return me.end_table();
  };
  std::vector<uint32_t> in_layers;
  in_layers.reserve(f.num_inputs);
  for (uint32_t i = 0; i < f.num_inputs; ++i) in_layers.push_back(layer(f.in_size));
  const uint32_t out_layer = layer(f.out_size);
  const uint32_t ins = me.create_vector_uoffsets(in_layers.data(), in_layers.size());
  const uint32_t outs = me.create_vector_uoffsets(&out_layer, 1u);
  me.start_table();
  me.add_i64(29u, f.exec_field_29);
  me.add_i64(28u, f.dive_heap_size);
  me.add_u32(14u, 7u);
  me.add_u32(8u, f.cluster_id);
  me.add_uoffset(4u, outs);
  me.add_uoffset(3u, ins);
  const uint32_t exec = me.end_table();
  const uint32_t execs = me.create_vector_uoffsets(&exec, 1u);
  me.start_table();
  me.add_uoffset(1u, execs);
  std::vector<uint8_t> mexec = me.finish(me.end_table(), nullptr);

  auto locate_exec_and_first_in = [&](size_t* out_ex, size_t* out_ex_vt, size_t* out_in_tbl) {
    uint32_t root = 0;
    std::memcpy(&root, mexec.data(), 4u);
    int32_t vt_rel = 0;
    std::memcpy(&vt_rel, mexec.data() + root, 4u);
    const size_t vt = static_cast<size_t>(static_cast<int64_t>(root) - vt_rel);
    uint16_t foff = 0;
    std::memcpy(&foff, mexec.data() + vt + 6u, 2u);
    uint32_t rel = 0;
    std::memcpy(&rel, mexec.data() + root + foff, 4u);
    const size_t ex_vec = root + foff + rel;
    std::memcpy(&rel, mexec.data() + ex_vec + 4u, 4u);
    const size_t ex = ex_vec + 4u + rel;
    std::memcpy(&vt_rel, mexec.data() + ex, 4u);
    const size_t ex_vt = static_cast<size_t>(static_cast<int64_t>(ex) - vt_rel);
    std::memcpy(&foff, mexec.data() + ex_vt + 4u + 3u * 2u, 2u);
    std::memcpy(&rel, mexec.data() + ex + foff, 4u);
    const size_t in_vec = ex + foff + rel;
    std::memcpy(&rel, mexec.data() + in_vec + 4u, 4u);
    const size_t in_tbl = in_vec + 4u + rel;
    if (out_ex) *out_ex = ex;
    if (out_ex_vt) *out_ex_vt = ex_vt;
    if (out_in_tbl) *out_in_tbl = in_tbl;
  };

  if (f.corrupt_io_vtable) {
    size_t in_tbl = 0;
    locate_exec_and_first_in(nullptr, nullptr, &in_tbl);
    const int32_t bad_vtoff = 0x70000000;
    std::memcpy(mexec.data() + in_tbl, &bad_vtoff, 4u);
  }
  if (f.corrupt_exec_field14_vtable) {
    size_t ex_vt = 0;
    locate_exec_and_first_in(nullptr, &ex_vt, nullptr);
    const uint16_t bad_foff = 0xFFFFu;
    std::memcpy(mexec.data() + ex_vt + 4u + 14u * 2u, &bad_foff, 2u);
  }

  MiniFb dws;
  const uint32_t d_off = dws.create_vector_i32(f.scratch_dims.data(), f.scratch_dims.size());
  dws.start_table();
  dws.add_u8(5u, 3u);
  dws.add_u8(1u, 1u);
  dws.add_uoffset(0u, d_off);
  const uint32_t tensor = dws.end_table();
  const uint32_t tensors = dws.create_vector_uoffsets(&tensor, 1u);

  const uint32_t me_vec = dws.create_vector_bytes(mexec.data(), mexec.size());
  dws.start_table();
  dws.add_uoffset(0u, me_vec);
  const uint32_t detail = dws.end_table();

  dws.start_table();
  dws.add_uoffset(1u, detail);
  dws.add_u8(0u, 2u);
  const uint32_t op = dws.end_table();
  const uint32_t ops = dws.create_vector_uoffsets(&op, 1u);

  dws.start_table();
  dws.add_uoffset(3u, ops);
  dws.add_uoffset(0u, tensors);
  const uint32_t sg = dws.end_table();
  const uint32_t sgs = dws.create_vector_uoffsets(&sg, 1u);

  dws.start_table();
  dws.add_uoffset(3u, sgs);
  std::vector<uint8_t> dws_bytes = dws.finish(dws.end_table(), "DWS0");

  if (f.corrupt_op_vtable) {
    uint32_t root = 0;
    std::memcpy(&root, dws_bytes.data(), 4u);
    int32_t vt_rel = 0;
    std::memcpy(&vt_rel, dws_bytes.data() + root, 4u);
    const size_t vt = static_cast<size_t>(static_cast<int64_t>(root) - vt_rel);
    uint16_t foff = 0;
    std::memcpy(&foff, dws_bytes.data() + vt + 4u + 3u * 2u, 2u);
    uint32_t rel = 0;
    std::memcpy(&rel, dws_bytes.data() + root + foff, 4u);
    const size_t sg_vec = root + foff + rel;
    std::memcpy(&rel, dws_bytes.data() + sg_vec + 4u, 4u);
    const size_t sg_pos = sg_vec + 4u + rel;
    std::memcpy(&vt_rel, dws_bytes.data() + sg_pos, 4u);
    const size_t sg_vt = static_cast<size_t>(static_cast<int64_t>(sg_pos) - vt_rel);
    std::memcpy(&foff, dws_bytes.data() + sg_vt + 4u + 3u * 2u, 2u);
    std::memcpy(&rel, dws_bytes.data() + sg_pos + foff, 4u);
    const size_t op_vec = sg_pos + foff + rel;
    std::memcpy(&rel, dws_bytes.data() + op_vec + 4u, 4u);
    const size_t op_pos = op_vec + 4u + rel;
    const int32_t bad_vtoff = INT32_MIN;
    std::memcpy(dws_bytes.data() + op_pos, &bad_vtoff, 4u);
  }

  MiniFb dgc;
  const uint32_t dws_vec = dgc.create_vector_bytes(dws_bytes.data(), dws_bytes.size());
  const size_t num_ext = f.include_ext2 ? 3u : 2u;
  uint32_t from_end[3] = {};
  uint32_t eb[3] = {};
  for (size_t i = 0; i < num_ext; ++i) {
    dgc.start_table();
    dgc.add_u64(1u, 64u);
    dgc.add_u64(0u, 0u, &from_end[i]);
    eb[i] = dgc.end_table();
  }
  const uint32_t ebs = dgc.create_vector_uoffsets(eb, num_ext);
  dgc.start_table();
  dgc.add_uoffset(7u, ebs);
  dgc.add_uoffset(0u, dws_vec);
  std::vector<uint8_t> hdr = dgc.finish(dgc.end_table(), "DGC0");
  const uint64_t payload_off = hdr.size();
  for (size_t i = 0; i < num_ext; ++i) {
    const size_t pos = hdr.size() - static_cast<size_t>(from_end[i]);
    std::memcpy(hdr.data() + pos, &payload_off, sizeof(payload_off));
  }
  hdr.insert(hdr.end(), 64u, 0x5Au);

  if (f.corrupt_root_vtoff_int32_min) {
    uint32_t root = 0;
    std::memcpy(&root, hdr.data(), 4u);
    const int32_t bad_vtoff = INT32_MIN;
    std::memcpy(hdr.data() + root, &bad_vtoff, 4u);
  }
  return hdr;
}

void test_dgc0_parser_conformance_and_faults() {
  ob::ParsedDgc0 parsed{};
  std::string err;

  // Baseline valid parse + reuse across has_params=true -> has_params=false
  {
    Dgc0Fixture f1;
    f1.include_ext2 = true;
    auto b1 = build_fixture_dgc0(f1);
    CHECK(ob::parse_dgc0_buffer(b1.data(), b1.size(), &parsed, &err) == FREETPU_OK);
    CHECK(parsed.has_params);
    CHECK(parsed.dive_scratch_size == 256u);
    CHECK(parsed.dive_heap_size == 4096);
    CHECK(parsed.exec_field_29 == 8192);
    CHECK(parsed.input_sizes.size() == 1u && parsed.input_sizes[0] == 64u);
    CHECK(parsed.output_sizes.size() == 1u && parsed.output_sizes[0] == 32u);

    Dgc0Fixture f2;
    f2.include_ext2 = false;
    f2.scratch_dims = {16, 0};  // zero dimension -> 0-byte scratchpad
    auto b2 = build_fixture_dgc0(f2);
    CHECK(ob::parse_dgc0_buffer(b2.data(), b2.size(), &parsed, &err) == FREETPU_OK);
    CHECK(!parsed.has_params);
    CHECK(parsed.ext_params.size == 0u);
    CHECK(parsed.dive_scratch_size == 0u);
  }

  // Corrupt IO descriptor vtable must fail and reset output struct
  {
    Dgc0Fixture f;
    f.corrupt_io_vtable = true;
    auto b = build_fixture_dgc0(f);
    CHECK(ob::parse_dgc0_buffer(b.data(), b.size(), &parsed, &err) == FREETPU_ERR_BAD_DGC0);
    CHECK(parsed.input_sizes.empty() && parsed.output_sizes.empty());
  }

  // Zero-size input or output tensor descriptor must be rejected
  {
    Dgc0Fixture f;
    f.in_size = 0u;
    auto b = build_fixture_dgc0(f);
    CHECK(ob::parse_dgc0_buffer(b.data(), b.size(), &parsed, &err) == FREETPU_ERR_BAD_DGC0);
  }
  {
    Dgc0Fixture f;
    f.out_size = 0u;
    auto b = build_fixture_dgc0(f);
    CHECK(ob::parse_dgc0_buffer(b.data(), b.size(), &parsed, &err) == FREETPU_ERR_BAD_DGC0);
  }

  // Excess IO descriptors (> FREETPU_MAX_GRAPH_IO) rejected
  {
    Dgc0Fixture f;
    f.num_inputs = FREETPU_MAX_GRAPH_IO + 1u;
    auto b = build_fixture_dgc0(f);
    CHECK(ob::parse_dgc0_buffer(b.data(), b.size(), &parsed, &err) == FREETPU_ERR_BAD_DGC0);
  }

  // Narrowing overflow/underflow on dive_heap_size and exec_field_29
  {
    Dgc0Fixture f;
    f.dive_heap_size = static_cast<int64_t>(INT32_MAX) + 1LL;
    auto b = build_fixture_dgc0(f);
    CHECK(ob::parse_dgc0_buffer(b.data(), b.size(), &parsed, &err) == FREETPU_ERR_OVERFLOW);
  }
  {
    Dgc0Fixture f;
    f.dive_heap_size = static_cast<int64_t>(INT32_MIN) - 1LL;
    auto b = build_fixture_dgc0(f);
    CHECK(ob::parse_dgc0_buffer(b.data(), b.size(), &parsed, &err) == FREETPU_ERR_OVERFLOW);
  }
  {
    Dgc0Fixture f;
    f.exec_field_29 = static_cast<int64_t>(INT32_MAX) + 10LL;
    auto b = build_fixture_dgc0(f);
    CHECK(ob::parse_dgc0_buffer(b.data(), b.size(), &parsed, &err) == FREETPU_ERR_OVERFLOW);
  }
  {
    Dgc0Fixture f;
    f.exec_field_29 = static_cast<int64_t>(INT32_MIN) - 10LL;
    auto b = build_fixture_dgc0(f);
    CHECK(ob::parse_dgc0_buffer(b.data(), b.size(), &parsed, &err) == FREETPU_ERR_OVERFLOW);
  }

  // Negative scratchpad dimension rejected
  {
    Dgc0Fixture f;
    f.scratch_dims = {32, -8};
    auto b = build_fixture_dgc0(f);
    CHECK(ob::parse_dgc0_buffer(b.data(), b.size(), &parsed, &err) == FREETPU_ERR_BAD_DGC0);
  }

  // Corrupt vtables with INT32_MIN soffset (no UB) and corrupt exec metadata slot
  {
    Dgc0Fixture f;
    f.corrupt_root_vtoff_int32_min = true;
    auto b = build_fixture_dgc0(f);
    CHECK(ob::parse_dgc0_buffer(b.data(), b.size(), &parsed, &err) == FREETPU_ERR_BAD_DGC0);
  }
  {
    Dgc0Fixture f;
    f.corrupt_op_vtable = true;
    auto b = build_fixture_dgc0(f);
    CHECK(ob::parse_dgc0_buffer(b.data(), b.size(), &parsed, &err) == FREETPU_ERR_BAD_DGC0);
  }
  {
    Dgc0Fixture f;
    f.corrupt_exec_field14_vtable = true;
    auto b = build_fixture_dgc0(f);
    CHECK(ob::parse_dgc0_buffer(b.data(), b.size(), &parsed, &err) == FREETPU_ERR_BAD_DGC0);
  }

  std::printf("[PASS] test_dgc0_parser_conformance_and_faults\n");
}

void test_buffer_pool_invariants_and_guards() {
  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  cfg.buffer_pool_max_bytes = 4u * 1024u * 1024u;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
  if (!ctx) return;

  // 1) Exact hit, best-fit <= 2x reuse, and > 2x non-reuse
  freetpu_buffer_t* b1 = nullptr;
  CHECK(freetpu_buffer_alloc(ctx, 128u * 1024u, FREETPU_BUF_BIDIRECTIONAL, &b1) == FREETPU_OK);
  const uint64_t iova1 = freetpu_buffer_iova(b1);
  // Dirty the slab before freeing to test FREETPU_BUF_ZERO_INIT on pooled reuse.
  std::memset(freetpu_buffer_data(b1), 0xCD, 128u * 1024u);
  freetpu_buffer_free(b1);

  // Request 72 KiB (within 2x of 128 KiB) with ZERO_INIT -> best-fit hit & zeroed.
  freetpu_buffer_t* b2 = nullptr;
  CHECK(freetpu_buffer_alloc(ctx, 72u * 1024u, FREETPU_BUF_BIDIRECTIONAL | FREETPU_BUF_ZERO_INIT, &b2) == FREETPU_OK);
  CHECK(freetpu_buffer_iova(b2) == iova1);
  const auto* p2 = static_cast<const uint8_t*>(freetpu_buffer_data(b2));
  bool zero_ok = true;
  for (size_t i = 0; i < 72u * 1024u; ++i) {
    if (p2[i] != 0u) {
      zero_ok = false;
      break;
    }
  }
  CHECK(zero_ok);
  freetpu_buffer_free(b2);

  // Request 4 KiB (> 2x smaller than pooled 128 KiB) -> must miss and allocate fresh 4 KiB slab.
  freetpu_buffer_t* b3 = nullptr;
  CHECK(freetpu_buffer_alloc(ctx, 4096u, FREETPU_BUF_BIDIRECTIONAL, &b3) == FREETPU_OK);
  CHECK(freetpu_buffer_iova(b3) != iova1);
  freetpu_buffer_free(b3);

  // 2) High-churn across 128 distinct >64 KiB classes with cap=32 verifying exact map/count parity
  ob::buffer_pool_clear(ctx);
  ctx->pool_max_count = 32u;
  ctx->pool_max_bytes = 32u * 1024u * 1024u;
  for (size_t i = 0; i < 128u; ++i) {
    freetpu_buffer_t* b = nullptr;
    const size_t sz = (72u + (i % 64u) * 4u) * 1024u;
    CHECK(freetpu_buffer_alloc(ctx, sz, FREETPU_BUF_BIDIRECTIONAL, &b) == FREETPU_OK);
    freetpu_buffer_free(b);
    CHECK(ctx->pool_current_count <= 32u);
    CHECK(ctx->pool_buckets.size() == ctx->pool_current_count);
  }

  // 3) pool_max_count == 0 never caches any returned slab
  ob::buffer_pool_clear(ctx);
  ctx->pool_max_count = 0u;
  freetpu_buffer_t* b0 = nullptr;
  CHECK(freetpu_buffer_alloc(ctx, 4096u, FREETPU_BUF_BIDIRECTIONAL, &b0) == FREETPU_OK);
  freetpu_buffer_free(b0);
  size_t pbytes = 999u, pcnt = 999u;
  CHECK(freetpu_context_buffer_pool_stats(ctx, &pbytes, &pcnt, nullptr, nullptr) == FREETPU_OK);
  CHECK(pbytes == 0u && pcnt == 0u && ctx->pool_buckets.empty());

  // 4) External DMA-BUF without CPU mmap must reject write/read cleanly (no null deref)
  uint64_t ext_iova = 0u;
  CHECK(freetpu_dmabuf_map(ctx, 42, 0u, 8192u, FREETPU_BUF_BIDIRECTIONAL, &ext_iova) == FREETPU_OK);
  CHECK(ext_iova != 0u);
  {
    std::lock_guard<std::mutex> lk(ctx->pool_mu);
    auto it = ctx->ext_dmabuf_maps.find(ext_iova);
    CHECK(it != ctx->ext_dmabuf_maps.end() && it->second.buf != nullptr);
    if (it != ctx->ext_dmabuf_maps.end() && it->second.buf) {
      uint8_t tmp[16]{};
      CHECK(freetpu_buffer_write(it->second.buf, tmp, sizeof(tmp), 0u) == FREETPU_ERR_UNSUPPORTED);
      CHECK(freetpu_buffer_read(it->second.buf, tmp, sizeof(tmp), 0u) == FREETPU_ERR_UNSUPPORTED);
    }
  }
  CHECK(freetpu_dmabuf_unmap(ctx, ext_iova) == FREETPU_OK);

  freetpu_context_destroy(ctx);
  std::printf("[PASS] test_buffer_pool_invariants_and_guards\n");
}

void test_graph_cache_and_file_registration_conformance() {
  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  cfg.graph_cache_capacity = 4u;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
  if (!ctx) return;

  // 1) Non-DGC0 blob with key=0 rejected cleanly without polluting cache
  const uint8_t bogus[64]{};
  freetpu_graph_t* g_bad = nullptr;
  CHECK(freetpu_graph_register_dgc0(ctx, bogus, sizeof(bogus), 0u, &g_bad) == FREETPU_ERR_BAD_DGC0);
  CHECK(g_bad == nullptr);
  size_t entries = 99u;
  CHECK(freetpu_context_graph_cache_stats(ctx, &entries, nullptr, nullptr, nullptr) == FREETPU_OK);
  CHECK(entries == 0u);

  // 2) Directory path rejected with FREETPU_ERR_IO
  freetpu_graph_t* g_dir = nullptr;
  CHECK(freetpu_graph_register_dgc0_file(ctx, "/tmp", 0u, &g_dir) == FREETPU_ERR_IO);
  CHECK(g_dir == nullptr);

  // 3) Keyed file registration warm-hit skips filesystem I/O (succeeds even after unlink)
  Dgc0Fixture fix;
  auto blob = build_fixture_dgc0(fix);
  const std::string tmp_path = "/tmp/freetpu_conformance_test_" + std::to_string(::getpid()) + ".dgc0";
  {
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    CHECK(fd >= 0);
    if (fd >= 0) {
      size_t wr = 0;
      while (wr < blob.size()) {
        ssize_t n = ::write(fd, blob.data() + wr, blob.size() - wr);
        if (n <= 0) break;
        wr += static_cast<size_t>(n);
      }
      ::close(fd);
      CHECK(wr == blob.size());
    }
  }

  freetpu_graph_t* g1 = nullptr;
  CHECK(freetpu_graph_register_dgc0_file(ctx, tmp_path.c_str(), 4242u, &g1) == FREETPU_OK);
  CHECK(g1 != nullptr);
  freetpu_dgc0_info_t info1{};
  CHECK(freetpu_graph_get_info(g1, &info1) == FREETPU_OK);
  CHECK(info1.cache_hit == 0u);
  freetpu_graph_release(g1);

  // Remove the file from disk; warm cache_key hit MUST still succeed!
  CHECK(::unlink(tmp_path.c_str()) == 0);
  freetpu_graph_t* g2 = nullptr;
  CHECK(freetpu_graph_register_dgc0_file(ctx, tmp_path.c_str(), 4242u, &g2) == FREETPU_OK);
  CHECK(g2 != nullptr);
  freetpu_dgc0_info_t info2{};
  CHECK(freetpu_graph_get_info(g2, &info2) == FREETPU_OK);
  CHECK(info2.cache_hit == 1u);
  CHECK(info2.model_handle == info1.model_handle);

  // 4) Shared ext[1] image deduplication across distinct graph keys + LRU eviction of unreferenced
  freetpu_graph_t* pinned = g2;  // Keep key=4242 pinned (ref_count=1)
  uint64_t shared_img_iova = pinned->entry->image_buf ? pinned->entry->image_buf->slab.iova : 0u;
  CHECK(shared_img_iova != 0u);
  for (uint64_t k = 100u; k < 106u; ++k) {
    freetpu_graph_t* gk = nullptr;
    CHECK(freetpu_graph_register_dgc0(ctx, blob.data(), blob.size(), k, &gk) == FREETPU_OK);
    CHECK(gk != nullptr);
    if (gk) {
      CHECK(gk->entry->image_buf && gk->entry->image_buf->slab.iova == shared_img_iova);
      CHECK(!gk->entry->owns_image_buf);
      freetpu_graph_release(gk);
    }
  }
  uint64_t evictions = 0u;
  CHECK(freetpu_context_graph_cache_stats(ctx, &entries, nullptr, nullptr, &evictions) == FREETPU_OK);
  CHECK(entries == 4u);
  CHECK(evictions >= 3u);
  freetpu_graph_release(pinned);

  freetpu_context_destroy(ctx);
  std::printf("[PASS] test_graph_cache_and_file_registration_conformance\n");
}

}  // namespace

int main() {
  test_sha256_nist_and_boundaries();
  test_dgc0_parser_conformance_and_faults();
  test_buffer_pool_invariants_and_guards();
  test_graph_cache_and_file_registration_conformance();
  if (g_fails != 0) {
    std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_fails);
    return 1;
  }
  std::printf("ALL FREETPU RUNTIME CONFORMANCE TESTS PASSED (4/4 suites)\n");
  return 0;
}
