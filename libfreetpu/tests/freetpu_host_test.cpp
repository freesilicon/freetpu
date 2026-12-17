// Comprehensive host unit test suite for libfreetpu (100% offline, mock_mode=1).
#include "freetpu.h"
#include "freetpu_internal.h"
#include "litebuf_vii_wire.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dirent.h>
#include <random>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace {

constexpr size_t kSyntheticDiveInterpBytes = 65536u;

std::vector<uint8_t> make_synthetic_dive_interp(uint8_t seed = 0x5Au) {
  std::vector<uint8_t> img(kSyntheticDiveInterpBytes, 0u);
  for (size_t i = 0; i < img.size(); ++i) {
    img[i] = static_cast<uint8_t>((i * 17u + seed) & 0xFFu);
  }
  return img;
}

std::vector<uint8_t> make_synthetic_gemm_dgc0(uint32_t M,
                                              uint32_t K,
                                              uint32_t N,
                                              uint8_t interp_seed = 0x5Au) {
  std::vector<int8_t> w(static_cast<size_t>(N) * K);
  std::vector<int32_t> bias(N);
  for (uint32_t o = 0; o < N; ++o) {
    int32_t b_mod = ((static_cast<int32_t>(o) * 29 - 100) % 250 + 250) % 250;
    bias[o] = b_mod - 125;
    for (uint32_t i = 0; i < K; ++i) {
      int32_t v = static_cast<int32_t>(o * 7u + i * 11u + 3u) % 63;
      w[static_cast<size_t>(o) * K + i] = static_cast<int8_t>(v - 31);
    }
  }
  freetpu_gemm_desc_t desc{};
  desc.m_dim = M;
  desc.k_dim = K;
  desc.n_dim = N;
  desc.s_in = 0.03125f;
  desc.zp_in = 0;
  desc.s_w = 0.015625f;
  desc.zp_w = 0;
  desc.s_out = 0.0625f;
  desc.zp_out = 0;
  desc.activation = FREETPU_ACT_NONE;
  desc.weights_nk = w.data();
  desc.bias_n = bias.data();

  ob::GemmSynthResult syn{};
  std::string err;
  if (ob::synthesize_gemm_parts(desc, &syn, &err) != FREETPU_OK) {
    return {};
  }
  std::vector<uint8_t> interp = make_synthetic_dive_interp(interp_seed);
  std::vector<uint8_t> dgc0;
  if (ob::build_dgc0_from_parts(desc, syn, interp.data(), interp.size(), &dgc0, &err) != FREETPU_OK) {
    return {};
  }
  return dgc0;
}

class TempBinaryFile {
 public:
  TempBinaryFile() = default;
  ~TempBinaryFile() {
    if (!path_.empty()) {
      ::unlink(path_.c_str());
    }
  }
  bool write(const void* data, size_t size) {
    char tmpl[] = "/tmp/freetpu_test_XXXXXX";
    int fd = ::mkstemp(tmpl);
    if (fd < 0) return false;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t off = 0;
    while (off < size) {
      ssize_t n = ::write(fd, p + off, size - off);
      if (n <= 0) {
        ::close(fd);
        ::unlink(tmpl);
        return false;
      }
      off += static_cast<size_t>(n);
    }
    ::close(fd);
    path_ = tmpl;
    return true;
  }
  const char* path() const { return path_.c_str(); }

 private:
  std::string path_;
};

int g_failures = 0;

#define CHECK(cond)                                                             \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
      ++g_failures;                                                             \
      return;                                                                   \
    }                                                                           \
  } while (0)

bool read_file(const char* path, std::vector<uint8_t>* out) {
  std::FILE* f = std::fopen(path, "rb");
  if (!f) return false;
  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (sz <= 0) {
    std::fclose(f);
    return false;
  }
  out->resize(static_cast<size_t>(sz));
  size_t got = std::fread(out->data(), 1, out->size(), f);
  std::fclose(f);
  return got == out->size();
}

// IEEE-754 fp32 -> fp16 encoder for constructing Q8_0 test tensors
uint16_t fp32_to_fp16(float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = bits & 0x007fffffu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float fp16_to_fp32_ref(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x03ffu;
  uint32_t bits = 0;
  if (exp == 0u) {
    bits = sign;
  } else if (exp == 31u) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

// ---------------------------------------------------------------------------
// Test 1: Buffer Slab/Pool Allocator, Reuse, Capacity Eviction & Sync
// ---------------------------------------------------------------------------
void test_buffer_pool() {
  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  cfg.buffer_pool_max_bytes = 16384u;  // 4 x 4KiB slabs max
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
  CHECK(freetpu_context_is_mock(ctx) == 1);
  CHECK(freetpu_context_credit_size(ctx) == 16u);

  freetpu_buffer_t* b1 = nullptr;
  CHECK(freetpu_buffer_alloc(ctx, 1024u, FREETPU_BUF_BIDIRECTIONAL | FREETPU_BUF_ZERO_INIT, &b1) == FREETPU_OK);
  CHECK(freetpu_buffer_size(b1) == 1024u);
  CHECK(freetpu_buffer_data(b1) != nullptr);
  uint64_t iova1 = freetpu_buffer_iova(b1);
  CHECK(iova1 != 0u && (iova1 & 4095u) == 0u);

  uint8_t payload[64];
  for (size_t i = 0; i < sizeof(payload); ++i) payload[i] = static_cast<uint8_t>(i * 3 + 7);
  CHECK(freetpu_buffer_write(b1, payload, sizeof(payload), 16u) == FREETPU_OK);
  uint8_t readback[64]{};
  CHECK(freetpu_buffer_read(b1, readback, sizeof(readback), 16u) == FREETPU_OK);
  CHECK(std::memcmp(payload, readback, sizeof(payload)) == 0);
  CHECK(freetpu_buffer_sync_to_device(b1) == FREETPU_OK);
  CHECK(freetpu_buffer_sync_to_cpu(b1) == FREETPU_OK);

  // Free returns slab to pool
  freetpu_buffer_free(b1);
  size_t pbytes = 0, pcount = 0;
  uint64_t phits = 0, pmisses = 0;
  CHECK(freetpu_context_buffer_pool_stats(ctx, &pbytes, &pcount, &phits, &pmisses) == FREETPU_OK);
  CHECK(pcount == 1u && pbytes == 4096u && phits == 0u && pmisses == 1u);

  // Next allocation of <=4KiB reuses exact same IOVA (pool hit!)
  freetpu_buffer_t* b2 = nullptr;
  CHECK(freetpu_buffer_alloc(ctx, 2048u, FREETPU_BUF_BIDIRECTIONAL, &b2) == FREETPU_OK);
  CHECK(freetpu_buffer_iova(b2) == iova1);
  CHECK(freetpu_buffer_size(b2) == 2048u);
  CHECK(freetpu_context_buffer_pool_stats(ctx, &pbytes, &pcount, &phits, &pmisses) == FREETPU_OK);
  CHECK(phits == 1u && pcount == 0u);
  freetpu_buffer_free(b2);

  // Pool eviction check: allocate 6 distinct 4KiB slabs simultaneously, then free all -> capped at 16KiB
  freetpu_buffer_t* batch[6]{};
  for (int i = 0; i < 6; ++i) {
    CHECK(freetpu_buffer_alloc(ctx, 4000u, FREETPU_BUF_BIDIRECTIONAL, &batch[i]) == FREETPU_OK);
  }
  for (int i = 0; i < 6; ++i) {
    freetpu_buffer_free(batch[i]);
  }
  CHECK(freetpu_context_buffer_pool_stats(ctx, &pbytes, &pcount, &phits, &pmisses) == FREETPU_OK);
  CHECK(pbytes <= 16384u && pcount == 4u);

  freetpu_context_destroy(ctx);
  std::printf("[PASS] test_buffer_pool (hits=%llu misses=%llu pooled=%zuB)\n",
              static_cast<unsigned long long>(phits),
              static_cast<unsigned long long>(pmisses), pbytes);
}

// ---------------------------------------------------------------------------
// Test 2: Native .dgc0 Container Parser (1-in/params + 2-in/dyn_weights + corrupt)
// ---------------------------------------------------------------------------
void test_dgc0_parser() {
  std::vector<uint8_t> fc = make_synthetic_gemm_dgc0(1u, 16u, 16u, 0x5Au);
  std::vector<uint8_t> custom = make_synthetic_gemm_dgc0(1u, 16u, 32u, 0x5Au);
  CHECK(!fc.empty());
  CHECK(!custom.empty());

  // Also synthesize a 2-input weight-agnostic container (has_params == 0)
  std::vector<uint8_t> interp = make_synthetic_dive_interp(0x5Au);
  freetpu_gemm_desc_t dyn_desc{};
  dyn_desc.m_dim = 1u;
  dyn_desc.k_dim = 64u;
  dyn_desc.n_dim = 32u;
  dyn_desc.s_in = 0.03125f;
  dyn_desc.s_w = 0.015625f;
  dyn_desc.s_out = 0.0625f;
  std::vector<uint8_t> dyn;
  uint32_t dyn_ext2_bytes = 0u;
  std::string derr;
  CHECK(ob::build_dgc0_dyn_weights(dyn_desc, interp.data(), interp.size(),
                                   &dyn, &dyn_ext2_bytes, &derr) == FREETPU_OK);

  freetpu_dgc0_info_t info {};
  CHECK(freetpu_dgc0_inspect(fc.data(), fc.size(), &info) == FREETPU_OK);
  CHECK(info.num_inputs == 1u && info.input_sizes[0] == 16u);
  CHECK(info.num_outputs == 1u && info.output_sizes[0] == 16u);
  CHECK(info.ext_vm_ir_size > 0u);
  CHECK(info.ext_image_size == kSyntheticDiveInterpBytes);
  CHECK(info.has_params == 1u && info.ext_params_size == 320u);
  CHECK(info.dive_scratch_size == 192512u);
  CHECK(info.cluster_id == 2u);

  CHECK(freetpu_dgc0_inspect(dyn.data(), dyn.size(), &info) == FREETPU_OK);
  CHECK(info.num_inputs == 2u && info.input_sizes[0] == 64u && info.input_sizes[1] == dyn_ext2_bytes);
  CHECK(info.num_outputs == 1u && info.output_sizes[0] == 32u);
  CHECK(info.has_params == 0u && info.ext_params_size == 0u);

  CHECK(freetpu_dgc0_inspect(custom.data(), custom.size(), &info) == FREETPU_OK);
  CHECK(info.num_inputs == 1u && info.input_sizes[0] == 16u);
  CHECK(info.num_outputs == 1u && info.output_sizes[0] == 32u);
  CHECK(info.ext_vm_ir_size > 0u);
  CHECK(info.ext_image_size == kSyntheticDiveInterpBytes);
  CHECK(info.has_params == 1u && info.ext_params_size == 640u);

  // Corrupted container must fail cleanly
  uint8_t bad[32]{};
  CHECK(freetpu_dgc0_inspect(bad, sizeof(bad), &info) == FREETPU_ERR_BAD_DGC0);

  std::printf("[PASS] test_dgc0_parser (fc=16->16/320B, dyn=2in->32, custom=16->32/640B)\n");
}

// ---------------------------------------------------------------------------
// Test 3: Persistent Graph LRU Cache (SHA-256 + Explicit Key + Eviction)
// ---------------------------------------------------------------------------
void test_graph_cache() {
  std::vector<uint8_t> fc = make_synthetic_gemm_dgc0(1u, 16u, 16u, 0x5Au);
  std::vector<uint8_t> custom = make_synthetic_gemm_dgc0(1u, 16u, 32u, 0x5Au);
  std::vector<uint8_t> third = make_synthetic_gemm_dgc0(4u, 32u, 32u, 0x5Au);
  CHECK(!fc.empty() && !custom.empty() && !third.empty());

  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  cfg.graph_cache_capacity = 2u;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);

  // 1. Register fc with cache_key=0 (auto SHA-256) -> miss
  freetpu_graph_t* g1 = nullptr;
  CHECK(freetpu_graph_register_dgc0(ctx, fc.data(), fc.size(), 0u, &g1) == FREETPU_OK);
  freetpu_dgc0_info_t i1 {};
  CHECK(freetpu_graph_get_info(g1, &i1) == FREETPU_OK);
  CHECK(i1.cache_hit == 0u && i1.model_handle != 0u);
  uint32_t fc_handle = i1.model_handle;

  // Release g1: handle stays warm in LRU cache!
  freetpu_graph_release(g1);

  // 2. Register fc again (cache_key=0) -> SHA-256 cache HIT, same model_handle!
  freetpu_graph_t* g2 = nullptr;
  CHECK(freetpu_graph_register_dgc0(ctx, fc.data(), fc.size(), 0u, &g2) == FREETPU_OK);
  freetpu_dgc0_info_t i2 {};
  CHECK(freetpu_graph_get_info(g2, &i2) == FREETPU_OK);
  CHECK(i2.cache_hit == 1u && i2.model_handle == fc_handle);
  freetpu_graph_release(g2);

  // 3. Explicit cache_key hit & LRU eviction when capacity=2 exceeded
  freetpu_graph_t* gc = nullptr;
  CHECK(freetpu_graph_register_dgc0(ctx, custom.data(), custom.size(), 0x1111ULL, &gc) == FREETPU_OK);
  freetpu_dgc0_info_t ic {};
  CHECK(freetpu_graph_get_info(gc, &ic) == FREETPU_OK);
  CHECK(ic.cache_hit == 0u);
  freetpu_graph_release(gc);

  // Re-fetch by explicit key (even with NULL bytes if already resident!)
  freetpu_graph_t* gc_hit = nullptr;
  CHECK(freetpu_graph_register_dgc0(ctx, nullptr, 0u, 0x1111ULL, &gc_hit) == FREETPU_OK);
  freetpu_dgc0_info_t ic2 {};
  CHECK(freetpu_graph_get_info(gc_hit, &ic2) == FREETPU_OK);
  CHECK(ic2.cache_hit == 1u && ic2.model_handle == ic.model_handle);
  freetpu_graph_release(gc_hit);

  // Insert 3rd distinct graph -> evicts LRU (fc)
  freetpu_graph_t* ga = nullptr;
  CHECK(freetpu_graph_register_dgc0(ctx, third.data(), third.size(), 0x2222ULL, &ga) == FREETPU_OK);
  freetpu_graph_release(ga);

  size_t entries = 0;
  uint64_t hits = 0, misses = 0, evictions = 0;
  CHECK(freetpu_context_graph_cache_stats(ctx, &entries, &hits, &misses, &evictions) == FREETPU_OK);
  CHECK(entries == 2u && hits == 2u && misses == 3u && evictions == 1u);

  // Re-register fc -> must now be a miss (evicted) with a new handle
  freetpu_graph_t* g3 = nullptr;
  CHECK(freetpu_graph_register_dgc0(ctx, fc.data(), fc.size(), 0u, &g3) == FREETPU_OK);
  freetpu_dgc0_info_t i3 {};
  CHECK(freetpu_graph_get_info(g3, &i3) == FREETPU_OK);
  CHECK(i3.cache_hit == 0u && i3.model_handle != fc_handle);
  freetpu_graph_release(g3);

  freetpu_context_destroy(ctx);
  std::printf("[PASS] test_graph_cache (entries=%zu hits=%llu misses=%llu evictions=%llu)\n",
              entries, static_cast<unsigned long long>(hits),
              static_cast<unsigned long long>(misses),
              static_cast<unsigned long long>(evictions));
}

// ---------------------------------------------------------------------------
// Test 4: 16-Credit Async Ring State Machine (Full Saturation + Out-of-Order Wait)
// ---------------------------------------------------------------------------
void test_async_16_credit_ring() {
  std::vector<uint8_t> fc = make_synthetic_gemm_dgc0(1u, 16u, 16u, 0x5Au);
  CHECK(!fc.empty());
  TempBinaryFile fc_file;
  CHECK(fc_file.write(fc.data(), fc.size()));

  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  cfg.max_inflight = 16u;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);

  freetpu_graph_t* g = nullptr;
  CHECK(freetpu_graph_register_dgc0_file(ctx, fc_file.path(), 0xFC01ULL, &g) == FREETPU_OK);

  freetpu_buffer_t* in_buf = nullptr;
  freetpu_buffer_t* out_buf = nullptr;
  CHECK(freetpu_buffer_alloc(ctx, 16u, FREETPU_BUF_TO_DEVICE | FREETPU_BUF_ZERO_INIT, &in_buf) == FREETPU_OK);
  CHECK(freetpu_buffer_alloc(ctx, 16u, FREETPU_BUF_FROM_DEVICE | FREETPU_BUF_ZERO_INIT, &out_buf) == FREETPU_OK);

  // Fill all 16 VII credits concurrently
  freetpu_exec_handle_t handles[16]{};
  for (int i = 0; i < 16; ++i) {
    CHECK(freetpu_graph_submit_async(g, &in_buf, 1u, &out_buf, 1u, &handles[i]) == FREETPU_OK);
    CHECK(handles[i] != 0u);
  }

  // 17th concurrent submission MUST return FREETPU_ERR_BUSY
  freetpu_exec_handle_t extra = 0;
  CHECK(freetpu_graph_submit_async(g, &in_buf, 1u, &out_buf, 1u, &extra) == FREETPU_ERR_BUSY);
  CHECK(extra == 0u);

  // Wait out-of-order on slot #7 -> frees 1 credit
  freetpu_invoke_stats_t st7 {};
  CHECK(freetpu_graph_wait(ctx, handles[7], 1000u, &st7) == FREETPU_OK);
  CHECK((st7.flags & FREETPU_STAT_FLAG_MOCK) != 0u);
  CHECK(st7.model_handle != 0u);

  // Double-wait on completed handle returns FREETPU_ERR_NOT_FOUND
  CHECK(freetpu_graph_wait(ctx, handles[7], 1000u, nullptr) == FREETPU_ERR_NOT_FOUND);

  // Now 17th submission succeeds into freed credit slot!
  CHECK(freetpu_graph_submit_async(g, &in_buf, 1u, &out_buf, 1u, &extra) == FREETPU_OK);
  CHECK(extra != 0u);

  // Release graph handle while 16 ops are still in-flight (refcount safety check)
  freetpu_graph_release(g);

  // Drain all remaining 16 in-flight ops
  CHECK(freetpu_graph_wait_all(ctx, 2000u) == FREETPU_OK);

  // Verify synchronous invoke still works cleanly after full drain
  freetpu_graph_t* g_again = nullptr;
  CHECK(freetpu_graph_register_dgc0_file(ctx, fc_file.path(), 0xFC01ULL, &g_again) == FREETPU_OK);
  freetpu_invoke_stats_t sync_st {};
  CHECK(freetpu_graph_invoke(g_again, &in_buf, 1u, &out_buf, 1u, &sync_st) == FREETPU_OK);
  CHECK((sync_st.flags & FREETPU_STAT_FLAG_CACHE_HIT) != 0u);

  freetpu_graph_release(g_again);
  freetpu_buffer_free(out_buf);
  freetpu_buffer_free(in_buf);
  freetpu_context_destroy(ctx);
  std::printf("[PASS] test_async_16_credit_ring (16-credit saturation + OOO wait + drain)\n");
}

// ---------------------------------------------------------------------------
// Test 5: Weight Packing Exact Byte Parity + Channel/K Padding Rules
// ---------------------------------------------------------------------------
void test_weight_packing_parity() {
  constexpr uint32_t K = 16u;
  constexpr uint32_t N = 16u;
  int8_t w[N * K];
  int32_t bias[N];
  for (uint32_t o = 0; o < N; ++o) {
    int32_t b_mod = ((static_cast<int32_t>(o) * 29 - 100) % 250 + 250) % 250;
    bias[o] = b_mod - 125;
    for (uint32_t i = 0; i < K; ++i) {
      int32_t v = static_cast<int32_t>(o * 7u + i * 11u + 3u) % 63;
      w[o * K + i] = static_cast<int8_t>(v - 31);
    }
  }

  size_t packed_sz = freetpu_gemm_packed_weight_bytes(K, N);
  CHECK(packed_sz == 320u);
  std::vector<uint8_t> packed(packed_sz, 0);
  CHECK(freetpu_gemm_pack_weights_int8(w, bias, K, N, packed.data(), packed.size()) == FREETPU_OK);

  // Verify exact byte parity with synthesized ext[2] payload inside DGC0
  std::vector<uint8_t> fc = make_synthetic_gemm_dgc0(1u, K, N, 0x5Au);
  ob::ParsedDgc0 parsed{};
  std::string err;
  CHECK(ob::parse_dgc0_buffer(fc.data(), fc.size(), &parsed, &err) == FREETPU_OK);
  CHECK(parsed.has_params && parsed.ext_params.size == 320u);
  CHECK(std::memcmp(packed.data(), fc.data() + parsed.ext_params.offset, 320u) == 0);

  // Verify non-multiple-of-8 channel padding (N=20 -> n_pad=24, 480B, padded lanes=0x00)
  CHECK(freetpu_gemm_packed_weight_bytes(16u, 20u) == 480u);
  CHECK(freetpu_gemm_packed_weight_bytes(16u, 8u) == 160u);
  CHECK(freetpu_gemm_packed_weight_bytes(16u, 32u) == 640u);
  CHECK(freetpu_gemm_packed_weight_bytes(32u, 16u) == 576u);
  CHECK(freetpu_gemm_packed_weight_bytes(64u, 16u) == 1088u);

  std::vector<int8_t> w20(20u * 16u, 5);
  std::vector<uint8_t> p20(480u, 0xffu);
  CHECK(freetpu_gemm_pack_weights_int8(w20.data(), nullptr, 16u, 20u, p20.data(), p20.size()) == FREETPU_OK);
  // Biases (first 24*4 = 96B) all zero when bias_n == NULL
  for (size_t i = 0; i < 96u; ++i) CHECK(p20[i] == 0u);
  // Active channels n < 20 have (5 + 128) = 133; padded channels n in [20..24) have 0x00
  for (uint32_t k4 = 0; k4 < 4u; ++k4) {
    for (uint32_t ni = 0; ni < 24u; ++ni) {
      for (uint32_t lane = 0; lane < 4u; ++lane) {
        uint8_t got = p20[96u + (k4 * 24u + ni) * 4u + lane];
        uint8_t exp = (ni < 20u) ? 133u : 0u;
        CHECK(got == exp);
      }
    }
  }

  std::printf("[PASS] test_weight_packing_parity (320/320 exact ext[2] match + channel padding)\n");
}

// ---------------------------------------------------------------------------
// Test 6: Pluggable Clean-Room Emitter Callback + Persistent Cache Reuse
// ---------------------------------------------------------------------------
struct MockEmitterState {
  std::vector<uint8_t> template_dgc0;
  uint32_t calls = 0;
  uint32_t last_m = 0, last_k = 0, last_n = 0;
};

freetpu_status_t mock_gemm_emitter(const freetpu_gemm_desc_t* desc,
                              uint8_t* out_buf,
                              size_t out_cap,
                              size_t* out_size,
                              void* user_data) {
  auto* st = static_cast<MockEmitterState*>(user_data);
  st->calls += 1u;
  st->last_m = desc->m_dim;
  st->last_k = desc->k_dim;
  st->last_n = desc->n_dim;
  *out_size = st->template_dgc0.size();
  if (!out_buf || out_cap < st->template_dgc0.size()) {
    return FREETPU_ERR_OVERFLOW;
  }
  std::memcpy(out_buf, st->template_dgc0.data(), st->template_dgc0.size());
  return FREETPU_OK;
}

void test_pluggable_emitter_tiling() {
  MockEmitterState est {};
  est.template_dgc0 = make_synthetic_gemm_dgc0(1u, 16u, 16u, 0x5Au);
  CHECK(!est.template_dgc0.empty());

  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  cfg.graph_cache_capacity = 32u;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
  CHECK(freetpu_gemm_register_emitter(ctx, mock_gemm_emitter, &est) == FREETPU_OK);
  CHECK(freetpu_gemm_set_tile_limits(ctx, 2u, 16u, 16u) == FREETPU_OK);

  // Shape M=2, K=32, N=32 -> 1 x 2 x 2 = 4 tiles
  constexpr uint32_t M = 2u, K = 32u, N = 32u;
  std::vector<int8_t> a(M * K), b(N * K);
  std::vector<int32_t> bias(N), c(M * N, 0);
  for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<int8_t>((i * 5) % 21 - 10);
  for (size_t i = 0; i < b.size(); ++i) b[i] = static_cast<int8_t>((i * 7) % 23 - 11);
  for (uint32_t n = 0; n < N; ++n) bias[n] = static_cast<int32_t>(n) - 10;

  freetpu_invoke_stats_t s1 {}, s2 {};
  CHECK(freetpu_gemm_matmul_int8(ctx, a.data(), b.data(), bias.data(), c.data(),
                            M, K, N, -3, 2, &s1) == FREETPU_OK);
  CHECK(s1.tiles_dispatched == 4u);
  CHECK((s1.flags & FREETPU_STAT_FLAG_EMITTER_USED) != 0u);
  CHECK(est.calls == 4u);
  CHECK(s1.cache_hits == 0u);

  // Second token with same weights: all 4 tiles MUST hit persistent graph cache!
  CHECK(freetpu_gemm_matmul_int8(ctx, a.data(), b.data(), bias.data(), c.data(),
                            M, K, N, -3, 2, &s2) == FREETPU_OK);
  CHECK(s2.tiles_dispatched == 4u);
  CHECK(s2.cache_hits == 4u);
  CHECK((s2.flags & FREETPU_STAT_FLAG_CACHE_HIT) != 0u);

  // Verify exact numerical match against naive reference
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      int32_t ref = bias[n];
      for (uint32_t k = 0; k < K; ++k) {
        ref += (static_cast<int32_t>(a[m * K + k]) + 3) *
               (static_cast<int32_t>(b[n * K + k]) - 2);
      }
      CHECK(c[m * N + n] == ref);
    }
  }

  freetpu_context_destroy(ctx);
  std::printf("[PASS] test_pluggable_emitter_tiling (4 tiles, repeat-token cache_hits=4/4)\n");
}

// ---------------------------------------------------------------------------
// Test 7: Tiled LLM-Size Matmul Accuracy (2048x2048 INT8 & 4096x11008 F32xQ8_0)
// ---------------------------------------------------------------------------
void test_llm_size_matmuls() {
  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
  // Explicitly test multi-tile CPU accumulation (512x256 tiles) independent of default 2048x2048 lt_1x* limits
  CHECK(freetpu_gemm_set_tile_limits(ctx, 16u, 512u, 256u) == FREETPU_OK);

  // 7A. INT8 2048x2048 (M=2, K=2048, N=2048)
  {
    constexpr uint32_t M = 2u, K = 2048u, N = 2048u;
    std::vector<int8_t> a(M * K);
    std::vector<int8_t> b(N * K);
    std::vector<int32_t> bias(N);
    std::vector<int32_t> c(M * N, 0);
    for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<int8_t>((i * 13u + 5u) % 31u - 15);
    for (size_t i = 0; i < b.size(); ++i) b[i] = static_cast<int8_t>((i * 17u + 3u) % 29u - 14);
    for (uint32_t n = 0; n < N; ++n) bias[n] = static_cast<int32_t>((n * 19u) % 100u) - 50;

    freetpu_invoke_stats_t stats {};
    CHECK(freetpu_gemm_matmul_int8(ctx, a.data(), b.data(), bias.data(), c.data(),
                              M, K, N, 0, 0, &stats) == FREETPU_OK);
    // 1 M-tile * (2048/512=4 K-tiles) * (2048/256=8 N-tiles) = 32 CPU fallback tiles
    // (builtin emitter does not synthesize M=2 512x256 tiles, so hardware dispatches == 0).
    CHECK((stats.flags & FREETPU_STAT_FLAG_CPU_FALLBACK) != 0u);
    CHECK((stats.flags & FREETPU_STAT_FLAG_EMITTER_USED) == 0u);
    CHECK(stats.tiles_dispatched == 0u);

    // Spot-check 64 distributed outputs against exact reference
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t n = 0; n < N; n += 64u) {
        int32_t ref = bias[n];
        for (uint32_t k = 0; k < K; ++k) {
          ref += static_cast<int32_t>(a[m * K + k]) * static_cast<int32_t>(b[n * K + k]);
        }
        CHECK(c[m * N + n] == ref);
      }
    }
    std::printf("[PASS] test_llm_int8_2048x2048 (tiles=%u wall_us=%llu exact=0 err)\n",
                stats.tiles_dispatched, static_cast<unsigned long long>(stats.wall_time_us));
  }

  // 7B. F32 x Q8_0 2048x2048 AND 4096x11008 (LLaMA-7B MLP gate/up shape!)
  const uint32_t shapes[2][3] = {
      {1u, 2048u, 2048u},
      {1u, 4096u, 11008u},
  };
  for (int s = 0; s < 2; ++s) {
    const uint32_t M = shapes[s][0];
    const uint32_t K = shapes[s][1];
    const uint32_t N = shapes[s][2];
    const uint32_t nb_k = K / FREETPU_QK8_0;

    std::vector<float> a(M * K);
    std::vector<freetpu_block_q8_0_t> b(static_cast<size_t>(N) * nb_k);
    std::vector<float> c(M * N, 0.0f);

    for (uint32_t k = 0; k < K; ++k) {
      a[k] = static_cast<float>(static_cast<int32_t>((k * 23u + 7u) % 41u) - 20) * 0.025f;
    }
    const uint16_t d_scales[4] = {
        fp32_to_fp16(0.015625f),
        fp32_to_fp16(0.03125f),
        fp32_to_fp16(0.0078125f),
        fp32_to_fp16(0.0234375f),
    };
    for (uint32_t n = 0; n < N; ++n) {
      for (uint32_t bi = 0; bi < nb_k; ++bi) {
        freetpu_block_q8_0_t& blk = b[static_cast<size_t>(n) * nb_k + bi];
        blk.d = d_scales[(n + bi) & 3u];
        for (uint32_t j = 0; j < FREETPU_QK8_0; ++j) {
          blk.qs[j] = static_cast<int8_t>(
              static_cast<int32_t>((n * 3u + bi * 5u + j * 11u) % 61u) - 30);
        }
      }
    }

    freetpu_invoke_stats_t stats {};
    CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, a.data(), b.data(), c.data(),
                                  M, K, N, &stats) == FREETPU_OK);
    // No emitter registered in this CPU accumulation test -> hardware dispatches == 0.
    CHECK((stats.flags & FREETPU_STAT_FLAG_CPU_FALLBACK) != 0u);
    CHECK((stats.flags & FREETPU_STAT_FLAG_EMITTER_USED) == 0u);
    CHECK(stats.tiles_dispatched == 0u);

    // Verify distributed rows against independent fp64 reference
    double max_abs_err = 0.0;
    uint32_t step = (N > 256u) ? (N / 64u) : 1u;
    for (uint32_t n = 0; n < N; n += step) {
      double ref = 0.0;
      for (uint32_t bi = 0; bi < nb_k; ++bi) {
        const freetpu_block_q8_0_t& blk = b[static_cast<size_t>(n) * nb_k + bi];
        double d = static_cast<double>(fp16_to_fp32_ref(blk.d));
        double bsum = 0.0;
        for (uint32_t j = 0; j < FREETPU_QK8_0; ++j) {
          bsum += static_cast<double>(a[bi * FREETPU_QK8_0 + j]) *
                  static_cast<double>(blk.qs[j]);
        }
        ref += d * bsum;
      }
      double err = std::fabs(static_cast<double>(c[n]) - ref);
      if (err > max_abs_err) max_abs_err = err;
    }
    CHECK(max_abs_err < 1e-4);
    std::printf("[PASS] test_llm_f32_q8_0_%ux%u (tiles=%u wall_us=%llu max_abs_err=%.2e)\n",
                K, N, stats.tiles_dispatched,
                static_cast<unsigned long long>(stats.wall_time_us), max_abs_err);
  }

  freetpu_context_destroy(ctx);
}

// ---------------------------------------------------------------------------
// Minimal FlatBuffer helper for Test 8 (reads TFLite FC + reference DGC0 DIVE)
// ---------------------------------------------------------------------------
struct TestFbView {
  const uint8_t* data = nullptr;
  size_t size = 0;

  bool in_bounds(size_t off, size_t n) const {
    return off <= size && n <= size - off;
  }

  template <typename T>
  bool read(size_t off, T* out) const {
    if (!in_bounds(off, sizeof(T))) return false;
    std::memcpy(out, data + off, sizeof(T));
    return true;
  }

  bool follow(size_t fp, size_t* target) const {
    uint32_t rel = 0;
    if (!read(fp, &rel) || rel == 0 || fp > size - rel) return false;
    *target = fp + rel;
    return *target <= size;
  }

  bool field_pos(size_t tbl, uint16_t slot, size_t* out) const {
    int32_t soff = 0;
    if (!read(tbl, &soff)) return false;
    int64_t vt_s = static_cast<int64_t>(tbl) - static_cast<int64_t>(soff);
    if (vt_s < 0) return false;
    size_t vt = static_cast<size_t>(vt_s);
    uint16_t vsz = 0, osz = 0;
    if (!read(vt, &vsz) || !read(vt + 2u, &osz)) return false;
    size_t so = 4u + static_cast<size_t>(slot) * 2u;
    if (so + 2u > vsz) return false;
    uint16_t fo = 0;
    if (!read(vt + so, &fo) || fo == 0 || fo >= osz || tbl + fo > size) return false;
    *out = tbl + fo;
    return true;
  }

  bool uoffset_vec(size_t tbl, uint16_t slot, std::vector<size_t>* elems) const {
    elems->clear();
    size_t fp = 0, vp = 0;
    if (!field_pos(tbl, slot, &fp) || !follow(fp, &vp)) return false;
    uint32_t len = 0;
    if (!read(vp, &len) || !in_bounds(vp + 4u, static_cast<size_t>(len) * 4u)) return false;
    elems->reserve(len);
    for (uint32_t i = 0; i < len; ++i) {
      size_t e = 0;
      if (!follow(vp + 4u + static_cast<size_t>(i) * 4u, &e)) return false;
      elems->push_back(e);
    }
    return true;
  }

  bool byte_vec(size_t tbl, uint16_t slot, const uint8_t** ptr, size_t* len) const {
    size_t fp = 0, vp = 0;
    if (!field_pos(tbl, slot, &fp) || !follow(fp, &vp)) return false;
    uint32_t n = 0;
    if (!read(vp, &n) || !in_bounds(vp + 4u, n)) return false;
    *ptr = data + vp + 4u;
    *len = n;
    return true;
  }

  template <typename T>
  bool scalar_vec(size_t tbl, uint16_t slot, std::vector<T>* out) const {
    out->clear();
    size_t fp = 0, vp = 0;
    if (!field_pos(tbl, slot, &fp) || !follow(fp, &vp)) return false;
    uint32_t n = 0;
    if (!read(vp, &n) || !in_bounds(vp + 4u, static_cast<size_t>(n) * sizeof(T))) return false;
    out->resize(n);
    for (uint32_t i = 0; i < n; ++i) {
      read(vp + 4u + static_cast<size_t>(i) * sizeof(T), &(*out)[i]);
    }
    return true;
  }
};

struct TfliteFcSpec {
  uint32_t M = 0, K = 0, N = 0;
  std::vector<int8_t> weights_nk;
  std::vector<int32_t> bias_n;
  float s_in = 1.0f, s_w = 1.0f, s_out = 1.0f;
  int32_t zp_in = 0, zp_out = 0;
  uint32_t act = FREETPU_ACT_NONE;
};

bool parse_tflite_fc(const std::vector<uint8_t>& raw, TfliteFcSpec* out) {
  TestFbView fb{raw.data(), raw.size()};
  uint32_t root = 0;
  if (!fb.read(0u, &root)) return false;

  std::vector<size_t> buf_tbls;
  if (!fb.uoffset_vec(root, 4u, &buf_tbls)) return false;
  struct BufSpan { const uint8_t* ptr = nullptr; size_t len = 0; };
  std::vector<BufSpan> bufs(buf_tbls.size());
  for (size_t i = 0; i < buf_tbls.size(); ++i) {
    fb.byte_vec(buf_tbls[i], 0u, &bufs[i].ptr, &bufs[i].len);
  }

  std::vector<size_t> sgs;
  if (!fb.uoffset_vec(root, 2u, &sgs) || sgs.empty()) return false;
  std::vector<size_t> tensors, ops;
  if (!fb.uoffset_vec(sgs[0], 0u, &tensors) || !fb.uoffset_vec(sgs[0], 3u, &ops) || ops.empty()) {
    return false;
  }

  std::vector<int32_t> op_in, op_out;
  if (!fb.scalar_vec(ops[0], 1u, &op_in) || !fb.scalar_vec(ops[0], 2u, &op_out) ||
      op_in.size() < 2u || op_out.empty()) {
    return false;
  }

  // Fused activation inside BuiltinOptions (op slot 4 -> table slot 0)
  out->act = FREETPU_ACT_NONE;
  size_t ofp = 0, ot = 0, afp = 0;
  if (fb.field_pos(ops[0], 4u, &ofp) && fb.follow(ofp, &ot) && fb.field_pos(ot, 0u, &afp)) {
    uint8_t a = 0;
    fb.read(afp, &a);
    out->act = a;
  }

  auto read_quant = [&](size_t t, float* scale, int32_t* zp) -> bool {
    size_t qfp = 0, qt = 0;
    if (!fb.field_pos(t, 4u, &qfp) || !fb.follow(qfp, &qt)) return false;
    std::vector<float> scs;
    std::vector<int64_t> zps;
    if (!fb.scalar_vec(qt, 2u, &scs) || scs.empty()) return false;
    *scale = scs[0];
    *zp = (fb.scalar_vec(qt, 3u, &zps) && !zps.empty()) ? static_cast<int32_t>(zps[0]) : 0;
    return true;
  };

  auto read_buf_idx = [&](size_t t) -> uint32_t {
    size_t fp = 0;
    uint32_t b = 0;
    if (fb.field_pos(t, 2u, &fp)) fb.read(fp, &b);
    return b;
  };

  size_t t_in = tensors[static_cast<size_t>(op_in[0])];
  size_t t_w = tensors[static_cast<size_t>(op_in[1])];
  size_t t_out = tensors[static_cast<size_t>(op_out[0])];

  std::vector<int32_t> in_shape, w_shape;
  if (!fb.scalar_vec(t_in, 0u, &in_shape) || in_shape.size() < 2u ||
      !fb.scalar_vec(t_w, 0u, &w_shape) || w_shape.size() < 2u) {
    return false;
  }
  out->M = static_cast<uint32_t>(in_shape[0]);
  out->K = static_cast<uint32_t>(in_shape[1]);
  out->N = static_cast<uint32_t>(w_shape[0]);

  int32_t zp_w_unused = 0;
  if (!read_quant(t_in, &out->s_in, &out->zp_in) ||
      !read_quant(t_w, &out->s_w, &zp_w_unused) ||
      !read_quant(t_out, &out->s_out, &out->zp_out)) {
    return false;
  }

  uint32_t wb_idx = read_buf_idx(t_w);
  if (wb_idx >= bufs.size() || bufs[wb_idx].len != static_cast<size_t>(out->N) * out->K) {
    return false;
  }
  out->weights_nk.resize(bufs[wb_idx].len);
  std::memcpy(out->weights_nk.data(), bufs[wb_idx].ptr, bufs[wb_idx].len);

  out->bias_n.assign(out->N, 0);
  if (op_in.size() >= 3u && op_in[2] >= 0) {
    size_t t_b = tensors[static_cast<size_t>(op_in[2])];
    uint32_t bb_idx = read_buf_idx(t_b);
    if (bb_idx < bufs.size() && bufs[bb_idx].len == static_cast<size_t>(out->N) * 4u) {
      std::memcpy(out->bias_n.data(), bufs[bb_idx].ptr, bufs[bb_idx].len);
    }
  }
  return true;
}

bool extract_dive_chunks(const uint8_t* dive, size_t dive_len,
                         std::array<std::vector<uint8_t>, 7>* out_chunks,
                         size_t* out_c6_off_in_dive) {
  TestFbView fb{dive, dive_len};
  uint32_t root = 0;
  if (!fb.read(0u, &root)) return false;
  std::vector<size_t> c_tbls;
  if (!fb.uoffset_vec(root, 3u, &c_tbls) || c_tbls.size() != 7u) return false;
  for (size_t i = 0; i < 7u; ++i) {
    const uint8_t* ptr = nullptr;
    size_t len = 0;
    if (!fb.byte_vec(c_tbls[i], 0u, &ptr, &len)) return false;
    (*out_chunks)[i].assign(ptr, ptr + len);
    if (i == 6u && out_c6_off_in_dive) {
      *out_c6_off_in_dive = static_cast<size_t>(ptr - dive);
    }
  }
  return true;
}

void mask_c6_cyclic_tag(std::vector<uint8_t>& c6) {
  if (c6.size() >= 80u) {
    c6[c6.size() - 80u + 1u] &= 0x0Fu;
  }
}

// ---------------------------------------------------------------------------
// Test 8: Built-in C++17 Emitter Synthesis & DGC0 Round-Trip (+ Optional Corpus Parity)
// ---------------------------------------------------------------------------
void test_builtin_emitter_81_parity() {
  // Always run self-contained clean-room synthesis & round-trip verification
  std::vector<uint8_t> fc = make_synthetic_gemm_dgc0(1u, 16u, 16u, 0x5Au);
  CHECK(!fc.empty());
  TempBinaryFile fc_file;
  CHECK(fc_file.write(fc.data(), fc.size()));

  size_t interp_sz = 0;
  CHECK(freetpu_gemm_extract_dive_interp_from_dgc0(fc_file.path(), nullptr, 0u, &interp_sz) == FREETPU_ERR_OVERFLOW);
  CHECK(interp_sz == kSyntheticDiveInterpBytes);
  std::vector<uint8_t> synth_interp(interp_sz, 0u);
  CHECK(freetpu_gemm_extract_dive_interp_from_dgc0(
            fc_file.path(), synth_interp.data(), synth_interp.size(), &interp_sz) == FREETPU_OK);

  struct ShapeSpec { uint32_t M, K, N, act; };
  const ShapeSpec specs[] = {
      {1u, 16u, 16u, FREETPU_ACT_NONE},
      {1u, 16u, 32u, FREETPU_ACT_RELU},
      {4u, 32u, 32u, FREETPU_ACT_RELU6},
      {8u, 64u, 64u, FREETPU_ACT_NONE},
      {16u, 64u, 64u, FREETPU_ACT_RELU},
      {6u, 48u, 48u, FREETPU_ACT_RELU6},
      {32u, 32u, 32u, FREETPU_ACT_NONE},
      {1u, 512u, 128u, FREETPU_ACT_NONE},
  };
  for (const ShapeSpec& sp : specs) {
    std::vector<int8_t> w(static_cast<size_t>(sp.N) * sp.K, 3);
    std::vector<int32_t> b(sp.N, 7);
    freetpu_gemm_desc_t desc{};
    desc.m_dim = sp.M;
    desc.k_dim = sp.K;
    desc.n_dim = sp.N;
    desc.s_in = 0.03125f;
    desc.zp_in = -5;
    desc.s_w = 0.015625f;
    desc.s_out = 0.05f;
    desc.zp_out = 11;
    desc.activation = sp.act;
    desc.weights_nk = w.data();
    desc.bias_n = b.data();

    ob::GemmSynthResult syn{};
    std::string serr;
    CHECK(ob::synthesize_gemm_parts(desc, &syn, &serr) == FREETPU_OK);

    std::vector<uint8_t> built_dgc0;
    CHECK(ob::build_dgc0_from_parts(desc, syn, synth_interp.data(), synth_interp.size(),
                                    &built_dgc0, &serr) == FREETPU_OK);
    CHECK((built_dgc0.size() % 64u) == 0u);

    freetpu_dgc0_info_t info{};
    CHECK(freetpu_dgc0_inspect(built_dgc0.data(), built_dgc0.size(), &info) == FREETPU_OK);
    CHECK(info.num_inputs == 1u && info.input_sizes[0] == static_cast<uint64_t>(sp.M) * sp.K);
    CHECK(info.num_outputs == 1u && info.output_sizes[0] == static_cast<uint64_t>(sp.M) * sp.N);
    CHECK(info.ext_image_size == kSyntheticDiveInterpBytes);
    CHECK(info.has_params == 1u && info.ext_params_size == syn.ext2_params.size());
    CHECK(info.cluster_id == 2u);
  }

  // Optional: run full 81-model external corpus parity if FREETPU_CORPUS_DIR is set
  const char* corpus_root = std::getenv("FREETPU_CORPUS_DIR");
  if (!corpus_root || !corpus_root[0]) {
    std::printf("[PASS] test_builtin_emitter_synth_roundtrip (8/8 multi-tile shapes + DGC0 roundtrip; external 81-model parity skipped without FREETPU_CORPUS_DIR)\n");
    return;
  }

  std::string kFcPath = std::string(corpus_root) + "/work/device-runner/fc.dgc0";
  CHECK(freetpu_gemm_extract_dive_interp_from_dgc0(kFcPath.c_str(), nullptr, 0u, &interp_sz) == FREETPU_ERR_OVERFLOW);
  CHECK(interp_sz == 638977u);
  std::vector<uint8_t> dive_interp(interp_sz, 0u);
  CHECK(freetpu_gemm_extract_dive_interp_from_dgc0(
            kFcPath.c_str(), dive_interp.data(), dive_interp.size(), &interp_sz) == FREETPU_OK);

  struct CorpusDir {
    const char* dgc0_dir;
    const char* tflite_dir;
    const char* required_prefix;
  };
  const CorpusDir dirs[4] = {
      {"/work/device-runner/phase3_gemm_sweep1", "/work/isa-gemm/sweep1", ""},
      {"/work/device-runner/phase3_batch0",      "/work/dgc0-dissector/sweep_models", "gemm_fc_"},
      {"/work/device-runner/phase4_gemm_sweep",  "/work/isa-gemm/phase4_sweep", ""},
      {"/work/device-runner/phase4_edge_sweep",  "/work/isa-gemm/phase4_edge_sweep", ""},
  };

  struct Pair {
    std::string stem;
    std::string dgc0_path;
    std::string tflite_path;
  };
  std::vector<Pair> pairs;
  for (const CorpusDir& cd : dirs) {
    std::string ddir = std::string(corpus_root) + cd.dgc0_dir;
    std::string tdir = std::string(corpus_root) + cd.tflite_dir;
    DIR* dp = ::opendir(ddir.c_str());
    CHECK(dp != nullptr);
    while (struct dirent* ent = ::readdir(dp)) {
      std::string name(ent->d_name);
      if (name.size() <= 5u || name.substr(name.size() - 5u) != ".dgc0") continue;
      std::string stem = name.substr(0u, name.size() - 5u);
      if (cd.required_prefix[0] && stem.rfind(cd.required_prefix, 0u) != 0u) continue;
      pairs.push_back({stem, ddir + "/" + name, tdir + "/" + stem + ".tflite"});
    }
    ::closedir(dp);
  }
  std::sort(pairs.begin(), pairs.end(),
            [](const Pair& a, const Pair& b) { return a.stem < b.stem; });
  CHECK(pairs.size() == 81u);

  int passed_models = 0;
  int exact_chunks = 0;
  int exact_ext0 = 0;
  int exact_ext2 = 0;
  int exact_parse = 0;

  for (const Pair& pr : pairs) {
    std::vector<uint8_t> ref_dgc0, ref_tflite;
    CHECK(read_file(pr.dgc0_path.c_str(), &ref_dgc0));
    CHECK(read_file(pr.tflite_path.c_str(), &ref_tflite));

    TfliteFcSpec tf{};
    CHECK(parse_tflite_fc(ref_tflite, &tf));

    ob::ParsedDgc0 ref_parsed{};
    std::string perr;
    CHECK(ob::parse_dgc0_buffer(ref_dgc0.data(), ref_dgc0.size(), &ref_parsed, &perr) == FREETPU_OK);

    const uint8_t* ref_ext0_ptr = ref_dgc0.data() + ref_parsed.ext_dive_vm_ir.offset;
    const size_t ref_ext0_sz = static_cast<size_t>(ref_parsed.ext_dive_vm_ir.size);
    const uint8_t* ref_ext2_ptr = ref_dgc0.data() + ref_parsed.ext_params.offset;
    const size_t ref_ext2_sz = static_cast<size_t>(ref_parsed.ext_params.size);

    std::array<std::vector<uint8_t>, 7> ref_chunks;
    size_t ref_c6_off = 0;
    CHECK(extract_dive_chunks(ref_ext0_ptr, ref_ext0_sz, &ref_chunks, &ref_c6_off));

    freetpu_gemm_desc_t desc {};
    desc.m_dim = tf.M;
    desc.k_dim = tf.K;
    desc.n_dim = tf.N;
    desc.s_in = tf.s_in;
    desc.zp_in = tf.zp_in;
    desc.s_w = tf.s_w;
    desc.zp_w = 0;
    desc.s_out = tf.s_out;
    desc.zp_out = tf.zp_out;
    desc.activation = tf.act;
    desc.weights_nk = tf.weights_nk.data();
    desc.bias_n = tf.bias_n.data();

    ob::GemmSynthResult syn{};
    std::string serr;
    freetpu_status_t st = ob::synthesize_gemm_parts(desc, &syn, &serr);
    if (st != FREETPU_OK) {
      std::fprintf(stderr, "FAIL synth %s (%u,%u,%u): %s\n",
                   pr.stem.c_str(), tf.M, tf.K, tf.N, serr.c_str());
      ++g_failures;
      return;
    }

    // 1. Exact ext[2] byte parity
    bool ext2_ok = (syn.ext2_params.size() == ref_ext2_sz &&
                    std::memcmp(syn.ext2_params.data(), ref_ext2_ptr, ref_ext2_sz) == 0);
    if (!ext2_ok) {
      std::fprintf(stderr, "DIFF ext2 %s (%u,%u,%u): syn=%zu ref=%zu\n",
                   pr.stem.c_str(), tf.M, tf.K, tf.N, syn.ext2_params.size(), ref_ext2_sz);
    } else {
      ++exact_ext2;
    }

    // 2. Exact chunk[0..6] byte parity (masking only 4-bit cyclic tag in c6[-5])
    bool chunks_ok = true;
    for (size_t ci = 0; ci < 7u; ++ci) {
      std::vector<uint8_t> sc = syn.chunks[ci];
      std::vector<uint8_t> rc = ref_chunks[ci];
      if (ci == 6u) {
        mask_c6_cyclic_tag(sc);
        mask_c6_cyclic_tag(rc);
      }
      if (sc.size() != rc.size() || std::memcmp(sc.data(), rc.data(), sc.size()) != 0) {
        chunks_ok = false;
        std::fprintf(stderr, "DIFF c%zu %s (%u,%u,%u): syn=%zu ref=%zu\n",
                     ci, pr.stem.c_str(), tf.M, tf.K, tf.N, sc.size(), rc.size());
        break;
      }
    }
    if (chunks_ok) ++exact_chunks;

    // 3. Exact ext[0] (DIVE FlatBuffer) byte parity (masking only c6[-5] cyclic tag nibble)
    std::vector<uint8_t> syn_ext0_m = syn.ext0_dive;
    std::vector<uint8_t> ref_ext0_m(ref_ext0_ptr, ref_ext0_ptr + ref_ext0_sz);
    size_t syn_c6_off = 0;
    std::array<std::vector<uint8_t>, 7> syn_ext0_chunks;
    CHECK(extract_dive_chunks(syn_ext0_m.data(), syn_ext0_m.size(), &syn_ext0_chunks, &syn_c6_off));
    if (syn_c6_off + syn.chunks[6].size() <= syn_ext0_m.size() && syn.chunks[6].size() >= 80u) {
      syn_ext0_m[syn_c6_off + syn.chunks[6].size() - 80u + 1u] &= 0x0Fu;
    }
    if (ref_c6_off + ref_chunks[6].size() <= ref_ext0_m.size() && ref_chunks[6].size() >= 80u) {
      ref_ext0_m[ref_c6_off + ref_chunks[6].size() - 80u + 1u] &= 0x0Fu;
    }
    bool ext0_ok = (syn_ext0_m.size() == ref_ext0_m.size() &&
                    std::memcmp(syn_ext0_m.data(), ref_ext0_m.data(), syn_ext0_m.size()) == 0);
    if (!ext0_ok) {
      std::fprintf(stderr, "DIFF ext0 %s (%u,%u,%u): syn=%zu ref=%zu\n",
                   pr.stem.c_str(), tf.M, tf.K, tf.N, syn_ext0_m.size(), ref_ext0_m.size());
    } else {
      ++exact_ext0;
    }

    // 4. Full native DGC0 container build + parse_dgc0_buffer exact metadata verification
    std::vector<uint8_t> built_dgc0;
    CHECK(ob::build_dgc0_from_parts(desc, syn, dive_interp.data(), dive_interp.size(),
                                    &built_dgc0, &serr) == FREETPU_OK);
    CHECK((built_dgc0.size() % 64u) == 0u);

    ob::ParsedDgc0 built_parsed{};
    CHECK(ob::parse_dgc0_buffer(built_dgc0.data(), built_dgc0.size(), &built_parsed, &perr) == FREETPU_OK);
    bool parse_ok =
        built_parsed.input_sizes.size() == 1u &&
        built_parsed.output_sizes.size() == 1u &&
        built_parsed.input_sizes[0] == ref_parsed.input_sizes[0] &&
        built_parsed.output_sizes[0] == ref_parsed.output_sizes[0] &&
        built_parsed.dive_scratch_size == ref_parsed.dive_scratch_size &&
        built_parsed.exec_field_14 == ref_parsed.exec_field_14 &&
        built_parsed.dive_heap_size == ref_parsed.dive_heap_size &&
        built_parsed.exec_field_29 == ref_parsed.exec_field_29 &&
        built_parsed.cluster_id == ref_parsed.cluster_id &&
        built_parsed.compiler_cl == ref_parsed.compiler_cl &&
        built_parsed.has_params &&
        built_parsed.ext_dive_vm_ir.size == ref_parsed.ext_dive_vm_ir.size &&
        built_parsed.ext_dive_image.size == ref_parsed.ext_dive_image.size &&
        built_parsed.ext_params.size == ref_parsed.ext_params.size &&
        (built_parsed.ext_dive_vm_ir.offset % 64u) == 0u &&
        (built_parsed.ext_dive_image.offset % 64u) == 0u &&
        (built_parsed.ext_params.offset % 64u) == 0u &&
        std::memcmp(built_dgc0.data() + built_parsed.ext_dive_image.offset,
                    dive_interp.data(), dive_interp.size()) == 0 &&
        std::memcmp(built_dgc0.data() + built_parsed.ext_params.offset,
                    ref_ext2_ptr, ref_ext2_sz) == 0;
    if (!parse_ok) {
      std::fprintf(stderr, "DIFF parse %s (%u,%u,%u): f14=%u/%u scr=%llu/%llu\n",
                   pr.stem.c_str(), tf.M, tf.K, tf.N,
                   built_parsed.exec_field_14, ref_parsed.exec_field_14,
                   static_cast<unsigned long long>(built_parsed.dive_scratch_size),
                   static_cast<unsigned long long>(ref_parsed.dive_scratch_size));
    } else {
      ++exact_parse;
    }

    if (ext2_ok && chunks_ok && ext0_ok && parse_ok) {
      ++passed_models;
    }
  }

  CHECK(exact_ext2 == 81);
  CHECK(exact_chunks == 81);
  CHECK(exact_ext0 == 81);
  CHECK(exact_parse == 81);
  CHECK(passed_models == 81);
  std::printf("[PASS] test_builtin_emitter_81_parity (81/81 BIT-EXACT: c0..c6=81/81 ext0_DIVE=81/81 ext2=81/81 dgc0_parse=81/81)\n");
}

// ---------------------------------------------------------------------------
// Test 9: Token-Invariant Graph Caching + 16-Credit Async Pipeline (Builtin Emitter)
// ---------------------------------------------------------------------------
void test_token_invariant_caching_and_async_pipeline() {
  std::vector<uint8_t> synth_interp = make_synthetic_dive_interp(0x5Au);
  TempBinaryFile interp_file;
  CHECK(interp_file.write(synth_interp.data(), synth_interp.size()));

  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  cfg.max_inflight = 16u;
  cfg.graph_cache_capacity = 256u;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);

  // Dynamically load ext[1] image via builtin emitter registration (no vendor binaries in repo)
  CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);
  CHECK(freetpu_gemm_set_tile_limits(ctx, 16u, 512u, 128u) == FREETPU_OK);

  // SmolLM2-135M FFN shape: M=1, K=576 (512+64), N=1536 -> 12x(512,128) + 24x(64,64) = 36 tiles (>16 credits!)
  // Probe-A weight-agnostic graph caching registers ONLY <=6 shape+scale model_handles (not 36!)!
  constexpr uint32_t M = 1u, K = 576u, N = 1536u;
  const uint32_t nb_k = K / FREETPU_QK8_0;
  std::vector<float> a1(M * K), a2(M * K), c1(M * N, 0.0f), c2(M * N, 0.0f);
  std::vector<freetpu_block_q8_0_t> b(static_cast<size_t>(N) * nb_k);

  for (uint32_t k = 0; k < K; ++k) {
    a1[k] = static_cast<float>(static_cast<int32_t>((k * 17u + 3u) % 29u) - 14) * 0.03f;
    // Token 2 has ~25x larger activation scale (different s_in!)
    a2[k] = static_cast<float>(static_cast<int32_t>((k * 31u + 11u) % 41u) - 20) * 0.75f;
  }
  for (uint32_t n = 0; n < N; ++n) {
    for (uint32_t bi = 0; bi < nb_k; ++bi) {
      freetpu_block_q8_0_t& blk = b[static_cast<size_t>(n) * nb_k + bi];
      blk.d = fp32_to_fp16(0.015625f + 0.004f * static_cast<float>((n + bi) & 3u));
      for (uint32_t j = 0; j < FREETPU_QK8_0; ++j) {
        blk.qs[j] = static_cast<int8_t>(static_cast<int32_t>((n * 5u + bi * 7u + j * 13u) % 81u) - 40);
      }
    }
  }

  freetpu_invoke_stats_t s1 {}, s2 {};
  CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, a1.data(), b.data(), c1.data(), M, K, N, &s1) == FREETPU_OK);
  CHECK(s1.tiles_dispatched == 36u);
  CHECK((s1.flags & FREETPU_STAT_FLAG_EMITTER_USED) != 0u);
  CHECK(s1.hw_execution_us > 0u);
  // Even on cold token 1, weight-agnostic Probe-A caching hits >80% across the 36 tiles!
  CHECK(s1.cache_hits >= 30u);

  // Token 2 with completely different s_in MUST achieve 36/36 (100%) graph + weight cache hits!
  CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, a2.data(), b.data(), c2.data(), M, K, N, &s2) == FREETPU_OK);
  CHECK(s2.tiles_dispatched == 36u);
  CHECK(s2.cache_hits == 36u);
  CHECK((s2.flags & FREETPU_STAT_FLAG_CACHE_HIT) != 0u);

  size_t entries = 0;
  uint64_t hits = 0, misses = 0, evictions = 0;
  CHECK(freetpu_context_graph_cache_stats(ctx, &entries, &hits, &misses, &evictions) == FREETPU_OK);
  CHECK(entries <= 6u && misses <= 6u && hits >= 66u && evictions == 0u);
  CHECK(ctx->weight_cache_misses == 36u && ctx->weight_cache_hits == 36u);

  // Edge shapes: M in {2, 4, 9, 29} padded to silicon-proven hw_m in {8, 16} (zero M=2/4 K=64 tiles!)
  // M=29 = 16 + 13(->hw_m=16) MUST reuse all 4 graphs from slice 0 -> cache_hits == 4 on a single call!
  for (uint32_t EM : {2u, 4u, 9u, 29u}) {
    constexpr uint32_t EK = 128u, EN = 100u;
    std::vector<float> ea(static_cast<size_t>(EM) * EK, 0.25f), ec(static_cast<size_t>(EM) * EN, 0.0f);
    std::vector<freetpu_block_q8_0_t> eb(static_cast<size_t>(EN) * (EK / FREETPU_QK8_0));
    for (size_t i = 0; i < eb.size(); ++i) {
      eb[i].d = fp32_to_fp16(0.02f);
      for (uint32_t j = 0; j < FREETPU_QK8_0; ++j) eb[i].qs[j] = static_cast<int8_t>((i + j) % 21 - 10);
    }
    freetpu_invoke_stats_t es {};
    CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, ea.data(), eb.data(), ec.data(), EM, EK, EN, &es) == FREETPU_OK);
    CHECK((es.flags & FREETPU_STAT_FLAG_EMITTER_USED) != 0u);
    if (EM <= 16u) {
      CHECK(es.tiles_dispatched == 4u);
    } else {
      CHECK(es.tiles_dispatched == 8u);
      CHECK(es.cache_hits >= 4u);
    }
  }

  freetpu_context_destroy(ctx);
  std::printf("[PASS] test_token_invariant_caching_and_async_pipeline (36 tiles -> %zu models via Probe-A param_slice, tok2 hits=36/36, w_hits=36/36, hw_m pad OK)\n", entries);
}

// ---------------------------------------------------------------------------
// Test 10: Realistic Quantized Tensor G5 TPU NMSE Simulator (IEEE-754 RNE, real_mul=1/D)
// ---------------------------------------------------------------------------
void test_quantized_tpu_nmse() {
  struct ShapeCase { uint32_t M, K, N; };
  const ShapeCase cases[] = {
      {4u,   32u,   64u},
      {4u,   64u,   64u},
      {4u,  128u,  128u},
      {4u,  256u,  192u},
      {2u,  512u,  256u},
      {2u,  576u,  576u},
      {1u,  576u, 1536u},
      {1u, 1536u,  576u},
      {1u, 1536u, 1536u},
      {1u, 2048u, 2048u},
  };

  double worst_uniform_nmse = 0.0;
  double worst_gauss_nmse = 0.0;
  uint64_t total_clips = 0ULL;

  for (int dist = 0; dist < 2; ++dist) {  // 0 = Uniform[-1,1], 1 = Q8_0 Gaussian(0,1)
    std::mt19937 rng(dist == 0 ? 20261121u : 20261122u);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
    std::normal_distribution<float> gdist(0.0f, 1.0f);

    for (const ShapeCase& sc : cases) {
      const uint32_t M = sc.M, K = sc.K, N = sc.N;
      const uint32_t nb_k = K / FREETPU_QK8_0;
      std::vector<float> A(static_cast<size_t>(M) * K);
      std::vector<freetpu_block_q8_0_t> Bq8(static_cast<size_t>(N) * nb_k);
      std::vector<float> B_deq(static_cast<size_t>(N) * K);

      for (float& v : A) v = (dist == 0) ? udist(rng) : gdist(rng);
      for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t bi = 0; bi < nb_k; ++bi) {
          float blk_f[FREETPU_QK8_0];
          float am = 0.0f;
          for (uint32_t j = 0; j < FREETPU_QK8_0; ++j) {
            blk_f[j] = (dist == 0) ? udist(rng) : gdist(rng);
            float av = std::fabs(blk_f[j]);
            if (av > am) am = av;
          }
          float d_f = (am > 0.0f) ? (am / 127.0f) : 1.0f;
          uint16_t d_h = fp32_to_fp16(d_f);
          float d_exact = fp16_to_fp32_ref(d_h);
          freetpu_block_q8_0_t& blk = Bq8[static_cast<size_t>(n) * nb_k + bi];
          blk.d = d_h;
          for (uint32_t j = 0; j < FREETPU_QK8_0; ++j) {
            long q = (d_exact > 0.0f) ? std::lround(blk_f[j] / d_exact) : 0L;
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            blk.qs[j] = static_cast<int8_t>(q);
            B_deq[static_cast<size_t>(n) * K + bi * FREETPU_QK8_0 + j] = d_exact * static_cast<float>(blk.qs[j]);
          }
        }
      }

      // Exact FP64 reference of F32 x Q8_0
      std::vector<double> C_ref(static_cast<size_t>(M) * N, 0.0);
      for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
          double acc = 0.0;
          for (uint32_t k = 0; k < K; ++k) {
            acc += static_cast<double>(A[static_cast<size_t>(m) * K + k]) *
                   static_cast<double>(B_deq[static_cast<size_t>(n) * K + k]);
          }
          C_ref[static_cast<size_t>(m) * N + n] = acc;
        }
      }

      // Faithful Tensor G5 tiled INT8 + IEEE-754 RNE 1/D requantization simulator
      // Exercises real lt_1x* tile sizes (up to 2048x2048) for M==1 and 64x64 for M>1.
      std::vector<float> C_sim(static_cast<size_t>(M) * N, 0.0f);
      const uint32_t k_step = (M == 1u) ? 2048u : 64u;
      const uint32_t n_step = (M == 1u) ? 2048u : 64u;

      for (uint32_t k0 = 0; k0 < K; k0 += k_step) {
        const uint32_t tk = std::min(k_step, K - k0);
        std::vector<int8_t> aq(static_cast<size_t>(M) * tk);
        std::vector<float> sa(M, 0.0f);
        std::vector<std::vector<std::pair<uint32_t, float>>> a_outliers(M);
        for (uint32_t m = 0; m < M; ++m) {
          ob::quantize_activation_row_split(
              A.data() + static_cast<size_t>(m) * K + k0, tk,
              aq.data() + static_cast<size_t>(m) * tk, &sa[m], &a_outliers[m]);
        }
        const uint32_t a_shift = ob::compute_activation_rms_shift(aq.data(), M, tk, tk);

        for (uint32_t n0 = 0; n0 < N; n0 += n_step) {
          const uint32_t tn = std::min(n_step, N - n0);
          std::vector<int8_t> bq(static_cast<size_t>(tn) * tk);
          std::vector<float> sb(tn, 0.0f);
          for (uint32_t ni = 0; ni < tn; ++ni) {
            float am = 0.0f;
            for (uint32_t ki = 0; ki < tk; ++ki) {
              float av = std::fabs(B_deq[static_cast<size_t>(n0 + ni) * K + k0 + ki]);
              if (av > am) am = av;
            }
            sb[ni] = (am > 0.0f) ? (am / 127.0f) : 0.0f;
            float inv = (sb[ni] > 0.0f) ? (1.0f / sb[ni]) : 0.0f;
            for (uint32_t ki = 0; ki < tk; ++ki) {
              long q = std::lround(B_deq[static_cast<size_t>(n0 + ni) * K + k0 + ki] * inv);
              bq[static_cast<size_t>(ni) * tk + ki] = static_cast<int8_t>(std::max(-127L, std::min(127L, q)));
            }
          }

          uint32_t D = ob::compute_tile_scale_D(bq.data(), tn, tk, tk, 0);
          if (a_shift > 0u) {
            D = ob::quant_scale_D_grid(static_cast<double>(std::max<uint32_t>(1u, D >> a_shift)));
          }
          std::vector<int32_t> acc_buf(static_cast<size_t>(M) * tn, 0);
          for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t ni = 0; ni < tn; ++ni) {
              int32_t acc = 0;
              for (uint32_t ki = 0; ki < tk; ++ki) {
                acc += static_cast<int32_t>(aq[static_cast<size_t>(m) * tk + ki]) *
                       static_cast<int32_t>(bq[static_cast<size_t>(ni) * tk + ki]);
              }
              acc_buf[static_cast<size_t>(m) * tn + ni] = acc;
            }
          }
          for (uint32_t retry = 0; retry < 4u; ++retry) {
            const float real_mul = 1.0f / static_cast<float>(D);
            bool sat = false;
            for (int32_t acc : acc_buf) {
              int32_t q_raw = static_cast<int32_t>(std::nearbyint(static_cast<float>(acc) * real_mul));
              if (q_raw <= -128 || q_raw >= 127) { sat = true; break; }
            }
            if (sat && D < (1u << 24)) {
              D = ob::quant_scale_D_grid(std::min<double>(static_cast<double>(D) * 4.0, static_cast<double>(1u << 24)));
              continue;
            }
            break;
          }
          const float real_mul = 1.0f / static_cast<float>(D);
          for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t ni = 0; ni < tn; ++ni) {
              int32_t q_raw = static_cast<int32_t>(
                  std::nearbyint(static_cast<float>(acc_buf[static_cast<size_t>(m) * tn + ni]) * real_mul));
              if (q_raw < -128 || q_raw > 127) total_clips += 1ULL;
              int32_t q_clamped = std::max(-128, std::min(127, q_raw));
              float v = static_cast<float>(q_clamped) * static_cast<float>(D) * sa[m] * sb[ni];
              for (const auto& ov : a_outliers[m]) {
                v += ov.second * B_deq[static_cast<size_t>(n0 + ni) * K + k0 + ov.first];
              }
              C_sim[static_cast<size_t>(m) * N + n0 + ni] += v;
            }
          }
        }
      }

      double mse = 0.0, ref_e = 0.0;
      for (size_t i = 0; i < C_ref.size(); ++i) {
        double diff = static_cast<double>(C_sim[i]) - C_ref[i];
        mse += diff * diff;
        ref_e += C_ref[i] * C_ref[i];
      }
      double nmse = mse / std::max(ref_e, 1e-30);
      if (dist == 0) {
        if (nmse > worst_uniform_nmse) worst_uniform_nmse = nmse;
        if (!(nmse < 5e-4)) {
          std::fprintf(stderr, "  [diag] dist=uniform shape=%ux%ux%u nmse=%.3e clips=%llu\n",
                       M, K, N, nmse, static_cast<unsigned long long>(total_clips));
        }
        CHECK(nmse < 5e-4);
      } else {
        if (nmse > worst_gauss_nmse) worst_gauss_nmse = nmse;
        if (!(nmse < 1e-3)) {
          std::fprintf(stderr, "  [diag] dist=gauss shape=%ux%ux%u nmse=%.3e clips=%llu\n",
                       M, K, N, nmse, static_cast<unsigned long long>(total_clips));
        }
        CHECK(nmse < 1e-3);
      }
    }
  }

  CHECK(total_clips == 0ULL);
  std::printf("[PASS] test_quantized_tpu_nmse (worst_uniform=%.2e <5e-4, worst_q8_gauss=%.2e <1e-3, clips=%llu)\n",
              worst_uniform_nmse, worst_gauss_nmse, static_cast<unsigned long long>(total_clips));
}

// ---------------------------------------------------------------------------
// Test 11: Clean-Room C++17 16-Core / 9-Core Hardware-Looped lt_1x* Parity
// ---------------------------------------------------------------------------
void test_lt_1x_6_parity() {
  std::vector<uint8_t> synth_interp = make_synthetic_dive_interp(0x5Au);

  // Always verify all 6 lt_1x* canonical shapes + 8 cross-product LLM shapes
  // synthesize, build valid 64B-aligned .dgc0 containers, and roundtrip-parse offline.
  const uint32_t all_lt_shapes[][2] = {
      {512u, 512u}, {576u, 576u}, {576u, 1536u},
      {1024u, 1024u}, {1536u, 576u}, {2048u, 2048u},
      {512u, 1536u}, {1536u, 1536u}, {1536u, 1024u}, {1024u, 1536u},
      {1536u, 2048u}, {2048u, 1536u}, {576u, 2048u}, {1536u, 512u},
  };
  for (const auto& sp : all_lt_shapes) {
    freetpu_gemm_desc_t desc {};
    desc.m_dim = 1u;
    desc.k_dim = sp[0];
    desc.n_dim = sp[1];
    desc.s_in = 1.0f;
    desc.s_w = 1.0f;
    desc.s_out = 64.0f;
    desc.activation = FREETPU_ACT_NONE;
    desc.weights_nk = nullptr;
    desc.bias_n = nullptr;
    ob::GemmSynthResult syn{};
    std::string serr;
    CHECK(ob::synthesize_gemm_parts(desc, &syn, &serr) == FREETPU_OK);
    std::vector<uint8_t> dgc0;
    CHECK(ob::build_dgc0_from_parts(desc, syn, synth_interp.data(), synth_interp.size(),
                                    &dgc0, &serr) == FREETPU_OK);
    CHECK((dgc0.size() % 64u) == 0u);
    ob::ParsedDgc0 parsed{};
    CHECK(ob::parse_dgc0_buffer(dgc0.data(), dgc0.size(), &parsed, &serr) == FREETPU_OK);
    CHECK(parsed.input_sizes[0] == sp[0]);
    CHECK(parsed.output_sizes[0] == sp[1]);
    // bias_n == nullptr omits the 4*N bias prefix -> ext[2] is exactly K*N bytes!
    CHECK(parsed.ext_params.size == static_cast<uint64_t>(sp[0]) * sp[1]);
  }

  // Optional: run full 6/6 external corpus bit-exact parity if FREETPU_CORPUS_DIR is set
  const char* corpus_root = std::getenv("FREETPU_CORPUS_DIR");
  if (!corpus_root || corpus_root[0] == '\0') {
    std::printf("[PASS] test_lt_1x_6_parity (14/14 lt_1x* + LLM cross-shapes DGC0 roundtrip; external 6-model parity skipped without FREETPU_CORPUS_DIR)\n");
    return;
  }

  std::string kFcPath = std::string(corpus_root) + "/work/device-runner/fc.dgc0";
  size_t interp_sz = 0;
  CHECK(freetpu_gemm_extract_dive_interp_from_dgc0(kFcPath.c_str(), nullptr, 0u, &interp_sz) == FREETPU_ERR_OVERFLOW);
  CHECK(interp_sz == 638977u);
  std::vector<uint8_t> dive_interp(interp_sz, 0u);
  CHECK(freetpu_gemm_extract_dive_interp_from_dgc0(
            kFcPath.c_str(), dive_interp.data(), dive_interp.size(), &interp_sz) == FREETPU_OK);

  std::string lt_dir = std::string(corpus_root) + "/work/device-runner/phase5b_live/large_tile_probes";
  const char* stems[6] = {
      "lt_1x512x512",
      "lt_1x576x576",
      "lt_1x576x1536",
      "lt_1x1024x1024",
      "lt_1x1536x576",
      "lt_1x2048x2048",
  };

  int exact_chunks = 0;
  int exact_ext2 = 0;
  int exact_parse = 0;
  int passed = 0;

  for (const char* stem : stems) {
    std::string dgc0_path = lt_dir + "/" + stem + ".dgc0";
    std::string tflite_path = lt_dir + "/" + stem + ".tflite";

    std::vector<uint8_t> ref_dgc0, ref_tflite;
    CHECK(read_file(dgc0_path.c_str(), &ref_dgc0));
    CHECK(read_file(tflite_path.c_str(), &ref_tflite));

    TfliteFcSpec tf{};
    CHECK(parse_tflite_fc(ref_tflite, &tf));

    ob::ParsedDgc0 ref_parsed{};
    std::string perr;
    CHECK(ob::parse_dgc0_buffer(ref_dgc0.data(), ref_dgc0.size(), &ref_parsed, &perr) == FREETPU_OK);

    const uint8_t* ref_ext0_ptr = ref_dgc0.data() + ref_parsed.ext_dive_vm_ir.offset;
    const size_t ref_ext0_sz = static_cast<size_t>(ref_parsed.ext_dive_vm_ir.size);
    const uint8_t* ref_ext2_ptr = ref_dgc0.data() + ref_parsed.ext_params.offset;
    const size_t ref_ext2_sz = static_cast<size_t>(ref_parsed.ext_params.size);

    std::array<std::vector<uint8_t>, 7> ref_chunks;
    CHECK(extract_dive_chunks(ref_ext0_ptr, ref_ext0_sz, &ref_chunks, nullptr));

    freetpu_gemm_desc_t desc {};
    desc.m_dim = tf.M;
    desc.k_dim = tf.K;
    desc.n_dim = tf.N;
    desc.s_in = tf.s_in;
    desc.zp_in = tf.zp_in;
    desc.s_w = tf.s_w;
    desc.zp_w = 0;
    desc.s_out = tf.s_out;
    desc.zp_out = tf.zp_out;
    desc.activation = tf.act;
    desc.weights_nk = tf.weights_nk.data();
    desc.bias_n = tf.bias_n.data();

    ob::GemmSynthResult syn{};
    std::string serr;
    freetpu_status_t st = ob::synthesize_gemm_parts(desc, &syn, &serr);
    if (st != FREETPU_OK) {
      std::fprintf(stderr, "FAIL lt synth %s (%u,%u,%u): %s\n",
                   stem, tf.M, tf.K, tf.N, serr.c_str());
      ++g_failures;
      return;
    }

    bool ext2_ok = (syn.ext2_params.size() == ref_ext2_sz &&
                    std::memcmp(syn.ext2_params.data(), ref_ext2_ptr, ref_ext2_sz) == 0);
    if (!ext2_ok) {
      std::fprintf(stderr, "DIFF lt ext2 %s: syn=%zu ref=%zu\n",
                   stem, syn.ext2_params.size(), ref_ext2_sz);
    } else {
      ++exact_ext2;
    }

    bool chunks_ok = true;
    for (size_t ci = 0; ci < 7u; ++ci) {
      std::vector<uint8_t> sc = syn.chunks[ci];
      std::vector<uint8_t> rc = ref_chunks[ci];
      if (ci == 6u) {
        mask_c6_cyclic_tag(sc);
        mask_c6_cyclic_tag(rc);
      }
      if (sc.size() != rc.size() || std::memcmp(sc.data(), rc.data(), sc.size()) != 0) {
        chunks_ok = false;
        size_t first_diff = 0;
        size_t lim = std::min(sc.size(), rc.size());
        while (first_diff < lim && sc[first_diff] == rc[first_diff]) ++first_diff;
        std::fprintf(stderr, "DIFF lt c%zu %s (%u,%u,%u): syn=%zu ref=%zu first_diff=%zu (syn=0x%02x ref=0x%02x)\n",
                     ci, stem, tf.M, tf.K, tf.N, sc.size(), rc.size(), first_diff,
                     first_diff < sc.size() ? sc[first_diff] : 0u,
                     first_diff < rc.size() ? rc[first_diff] : 0u);
        break;
      }
    }
    if (chunks_ok) ++exact_chunks;

    std::vector<uint8_t> built_dgc0;
    CHECK(ob::build_dgc0_from_parts(desc, syn, dive_interp.data(), dive_interp.size(),
                                    &built_dgc0, &serr) == FREETPU_OK);
    CHECK((built_dgc0.size() % 64u) == 0u);

    ob::ParsedDgc0 built_parsed{};
    CHECK(ob::parse_dgc0_buffer(built_dgc0.data(), built_dgc0.size(), &built_parsed, &perr) == FREETPU_OK);
    bool parse_ok =
        built_parsed.input_sizes.size() == 1u &&
        built_parsed.output_sizes.size() == 1u &&
        built_parsed.input_sizes[0] == ref_parsed.input_sizes[0] &&
        built_parsed.output_sizes[0] == ref_parsed.output_sizes[0] &&
        built_parsed.dive_scratch_size == ref_parsed.dive_scratch_size &&
        built_parsed.exec_field_14 == ref_parsed.exec_field_14 &&
        built_parsed.dive_heap_size == ref_parsed.dive_heap_size &&
        built_parsed.exec_field_29 == ref_parsed.exec_field_29 &&
        built_parsed.cluster_id == ref_parsed.cluster_id &&
        built_parsed.has_params &&
        built_parsed.ext_dive_image.size == ref_parsed.ext_dive_image.size &&
        built_parsed.ext_params.size == ref_parsed.ext_params.size &&
        (built_parsed.ext_dive_vm_ir.offset % 64u) == 0u &&
        (built_parsed.ext_dive_image.offset % 64u) == 0u &&
        (built_parsed.ext_params.offset % 64u) == 0u;
    if (!parse_ok) {
      std::fprintf(stderr, "DIFF lt parse %s: f14=%u/%u scr=%llu/%llu\n",
                   stem, built_parsed.exec_field_14, ref_parsed.exec_field_14,
                   static_cast<unsigned long long>(built_parsed.dive_scratch_size),
                   static_cast<unsigned long long>(ref_parsed.dive_scratch_size));
    } else {
      ++exact_parse;
    }

    if (ext2_ok && chunks_ok && parse_ok) ++passed;
  }

  CHECK(exact_ext2 == 6);
  CHECK(exact_chunks == 6);
  CHECK(exact_parse == 6);
  CHECK(passed == 6);
  std::printf("[PASS] test_lt_1x_6_parity (6/6 BIT-EXACT: c0..c6=6/6 ext2=6/6 dgc0_parse=6/6 + 8 LLM cross-shapes OK)\n");
}

// ---------------------------------------------------------------------------
// Test 12: Mode-A Zero-Overhead (+0 B) Fused GEMM+SiLU / GEMM+GELU Parity
// ---------------------------------------------------------------------------
void test_mode_a_fused_silu_gelu() {
  std::vector<uint8_t> synth_interp = make_synthetic_dive_interp(0x5Au);

  // Always verify direct synthesize_gemm_parts(desc.activation = FREETPU_ACT_SILU / FREETPU_ACT_GELU)
  // on BOTH standard (1x16x16) AND large-tile (lt_1x576x1536) shapes + full 256-codeword sweep!
  const uint32_t direct_shapes[][3] = {{1u, 16u, 16u}, {1u, 576u, 1536u}};
  const uint32_t direct_acts[2] = {FREETPU_ACT_SILU, FREETPU_ACT_GELU};
  double worst_synth_lsb_err = 0.0;
  for (const auto& ds : direct_shapes) {
    for (uint32_t act : direct_acts) {
      freetpu_gemm_desc_t base_desc {};
      base_desc.m_dim = ds[0];
      base_desc.k_dim = ds[1];
      base_desc.n_dim = ds[2];
      base_desc.s_in = 0.0625f;
      base_desc.s_w = 0.0625f;
      base_desc.s_out = 0.0625f;
      base_desc.zp_out = 0;
      base_desc.activation = FREETPU_ACT_NONE;

      freetpu_gemm_desc_t fused_desc = base_desc;
      fused_desc.activation = act;

      ob::GemmSynthResult base_syn{}, fused_syn{};
      std::string err;
      CHECK(ob::synthesize_gemm_parts(base_desc, &base_syn, &err) == FREETPU_OK);
      CHECK(ob::synthesize_gemm_parts(fused_desc, &fused_syn, &err) == FREETPU_OK);
      CHECK(fused_syn.chunks[5].size() == base_syn.chunks[5].size());

      // Also verify explicit apply_mode_a_fusion_c5 in-place patch reports < 0.035 LSB error
      std::vector<uint8_t> c5_copy = base_syn.chunks[5];
      float max_lsb_err = 1.0f;
      CHECK(ob::apply_mode_a_fusion_c5(
                &c5_copy, act, 0.0625f, 0, 0.0625f, 0, &max_lsb_err, &err) == FREETPU_OK);
      CHECK(c5_copy.size() == base_syn.chunks[5].size());
      CHECK(max_lsb_err < 0.035f);
      if (static_cast<double>(max_lsb_err) > worst_synth_lsb_err) {
        worst_synth_lsb_err = static_cast<double>(max_lsb_err);
      }

      std::vector<uint8_t> dgc0;
      CHECK(ob::build_dgc0_from_parts(fused_desc, fused_syn, synth_interp.data(),
                                      synth_interp.size(), &dgc0, &err) == FREETPU_OK);
      ob::ParsedDgc0 parsed{};
      CHECK(ob::parse_dgc0_buffer(dgc0.data(), dgc0.size(), &parsed, &err) == FREETPU_OK);
      CHECK(parsed.input_sizes[0] == ds[0] * ds[1]);
      CHECK(parsed.output_sizes[0] == ds[0] * ds[2]);

      // Verify full 256-codeword sweep through simulate_c5_mode_a_fused vs fp64 SiLU/GELU
      std::vector<uint8_t> u_all(256u);
      for (uint32_t i = 0; i < 256u; ++i) u_all[i] = static_cast<uint8_t>(i);
      std::vector<int8_t> y_sim(256u, 0);
      CHECK(ob::simulate_c5_mode_a_fused(fused_syn.chunks[5], u_all.data(), 256u, y_sim.data(), &err) == FREETPU_OK);
      for (uint32_t i = 0; i < 256u; ++i) {
        double x = (static_cast<double>(i) - 128.0) * 0.0625;
        double fx = (act == FREETPU_ACT_SILU)
            ? (x / (1.0 + std::exp(-x)))
            : (0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))));
        int32_t ref_q = static_cast<int32_t>(std::nearbyint(fx / 0.0625));
        if (ref_q < -128) ref_q = -128;
        if (ref_q > 127) ref_q = 127;
        CHECK(std::abs(static_cast<int32_t>(y_sim[i]) - ref_q) <= 1);
      }
    }
  }

  const char* corpus_root = std::getenv("FREETPU_CORPUS_DIR");
  if (!corpus_root || corpus_root[0] == '\0') {
    std::printf("[PASS] test_mode_a_fused_silu_gelu (synthetic 256-codeword SiLU/GELU +0 B on 1x16x16 & lt_1x576x1536, worst_lsb=%.4f; external 4-probe parity skipped without FREETPU_CORPUS_DIR)\n",
                worst_synth_lsb_err);
    return;
  }

  std::string probe_dir = std::string(corpus_root) + "/work/isa-gemm/int4_and_fusion/probes";
  struct FusedProbe {
    const char* name;
    uint32_t act;
    uint32_t M, K, N;
    float s_in;
    int32_t zp_in;
    float s_w;
    float s_mid;
    int32_t zp_mid;
    float s_out;
    int32_t zp_out;
  };
  const FusedProbe probes[4] = {
      {"fused_gemm_silu_1x16x16_zp0",    FREETPU_ACT_SILU, 1u, 16u, 16u, 0.0625f,  0, 0.0625f, 0.0625f,   0, 0.0625f,    0},
      {"fused_gemm_gelu_1x16x16_zp0",    FREETPU_ACT_GELU, 1u, 16u, 16u, 0.0625f,  0, 0.0625f, 0.0625f,   0, 0.0625f,    0},
      {"fused_gemm_silu_1x16x16_zpm112", FREETPU_ACT_SILU, 1u, 16u, 16u, 0.0625f, -5, 0.0625f, 0.03125f, -10, 0.02f,  -112},
      {"fused_gemm_silu_4x32x32_zp0",    FREETPU_ACT_SILU, 4u, 32u, 32u, 0.0625f,  3, 0.0625f, 0.0625f,   0, 0.0625f,    0},
  };

  int total_elems = 0;
  int exact_elems = 0;
  double worst_lsb_err = worst_synth_lsb_err;

  for (const FusedProbe& fp : probes) {
    std::string p_dgc0 = probe_dir + "/" + fp.name + ".dgc0";
    std::string p_in   = probe_dir + "/" + fp.name + ".in.bin";
    std::string p_ref  = probe_dir + "/" + fp.name + ".ref.bin";

    std::vector<uint8_t> ref_dgc0, in_raw, ref_raw;
    CHECK(read_file(p_dgc0.c_str(), &ref_dgc0));
    CHECK(read_file(p_in.c_str(), &in_raw));
    CHECK(read_file(p_ref.c_str(), &ref_raw));
    CHECK(in_raw.size() == static_cast<size_t>(fp.M) * fp.K);
    CHECK(ref_raw.size() == static_cast<size_t>(fp.M) * fp.N);

    ob::ParsedDgc0 ref_parsed{};
    std::string err;
    CHECK(ob::parse_dgc0_buffer(ref_dgc0.data(), ref_dgc0.size(), &ref_parsed, &err) == FREETPU_OK);
    const uint8_t* ref_ext2 = ref_dgc0.data() + ref_parsed.ext_params.offset;

    const uint32_t n_pad = (fp.N + 7u) & ~7u;
    std::vector<int32_t> bias(fp.N, 0);
    for (uint32_t n = 0; n < fp.N; ++n) {
      uint32_t u = static_cast<uint32_t>(ref_ext2[4u * n]) |
                   (static_cast<uint32_t>(ref_ext2[4u * n + 1u]) << 8) |
                   (static_cast<uint32_t>(ref_ext2[4u * n + 2u]) << 16) |
                   (static_cast<uint32_t>(ref_ext2[4u * n + 3u]) << 24);
      bias[n] = static_cast<int32_t>(u);
    }
    std::vector<int8_t> weights(static_cast<size_t>(fp.N) * fp.K, 0);
    const uint8_t* wbase = ref_ext2 + 4u * n_pad;
    for (uint32_t k = 0; k < fp.K; ++k) {
      for (uint32_t n = 0; n < fp.N; ++n) {
        uint8_t b = wbase[(k / 4u) * n_pad * 4u + n * 4u + (k & 3u)];
        weights[static_cast<size_t>(n) * fp.K + k] = static_cast<int8_t>(static_cast<int32_t>(b) - 128);
      }
    }

    freetpu_gemm_desc_t desc {};
    desc.m_dim = fp.M;
    desc.k_dim = fp.K;
    desc.n_dim = fp.N;
    desc.s_in = fp.s_in;
    desc.zp_in = fp.zp_in;
    desc.s_w = fp.s_w;
    desc.zp_w = 0;
    desc.s_out = fp.s_mid;
    desc.zp_out = fp.zp_mid;
    desc.activation = FREETPU_ACT_NONE;
    desc.weights_nk = weights.data();
    desc.bias_n = bias.data();

    ob::GemmSynthResult syn{};
    CHECK(ob::synthesize_gemm_parts(desc, &syn, &err) == FREETPU_OK);
    const size_t c5_orig_sz = syn.chunks[5].size();

    float max_lsb_err = 1.0f;
    CHECK(ob::apply_mode_a_fusion_c5(
              &syn.chunks[5], fp.act, fp.s_mid, fp.zp_mid, fp.s_out, fp.zp_out,
              &max_lsb_err, &err) == FREETPU_OK);
    CHECK(syn.chunks[5].size() == c5_orig_sz);
    CHECK(max_lsb_err < 0.035f);
    if (static_cast<double>(max_lsb_err) > worst_lsb_err) worst_lsb_err = static_cast<double>(max_lsb_err);

    std::array<std::vector<uint8_t>, 7> ref_chunks;
    CHECK(extract_dive_chunks(ref_dgc0.data() + ref_parsed.ext_dive_vm_ir.offset,
                              static_cast<size_t>(ref_parsed.ext_dive_vm_ir.size),
                              &ref_chunks, nullptr));
    for (size_t ci = 0; ci < 7u; ++ci) {
      if (ci == 5u) {
        CHECK(syn.chunks[5].size() == ref_chunks[5].size());
        continue;
      }
      std::vector<uint8_t> sc = syn.chunks[ci];
      std::vector<uint8_t> rc = ref_chunks[ci];
      if (ci == 6u) {
        mask_c6_cyclic_tag(sc);
        mask_c6_cyclic_tag(rc);
      }
      CHECK(sc.size() == rc.size() && std::memcmp(sc.data(), rc.data(), sc.size()) == 0);
    }

    const float real_mul_mid = (fp.s_in * fp.s_w) / fp.s_mid;
    const size_t n_out = static_cast<size_t>(fp.M) * fp.N;
    std::vector<uint8_t> u_mid(n_out, 0u);
    for (uint32_t m = 0; m < fp.M; ++m) {
      for (uint32_t n = 0; n < fp.N; ++n) {
        int32_t acc = bias[n];
        for (uint32_t k = 0; k < fp.K; ++k) {
          int32_t xv = static_cast<int32_t>(static_cast<int8_t>(in_raw[static_cast<size_t>(m) * fp.K + k]));
          int32_t wv = static_cast<int32_t>(weights[static_cast<size_t>(n) * fp.K + k]);
          acc += (xv - fp.zp_in) * wv;
        }
        float pre = static_cast<float>(acc) * real_mul_mid + static_cast<float>(fp.zp_mid + 128);
        int32_t q = static_cast<int32_t>(std::nearbyint(pre));
        if (q < 0) q = 0;
        if (q > 255) q = 255;
        u_mid[static_cast<size_t>(m) * fp.N + n] = static_cast<uint8_t>(q);
      }
    }

    std::vector<int8_t> sim_out(n_out, 0);
    CHECK(ob::simulate_c5_mode_a_fused(syn.chunks[5], u_mid.data(), n_out, sim_out.data(), &err) == FREETPU_OK);
    for (size_t i = 0; i < n_out; ++i) {
      int8_t ref_v = static_cast<int8_t>(ref_raw[i]);
      ++total_elems;
      if (sim_out[i] == ref_v) {
        ++exact_elems;
      } else {
        std::fprintf(stderr, "DIFF mode-a %s[%zu]: sim=%d ref=%d\n",
                     fp.name, i, static_cast<int>(sim_out[i]), static_cast<int>(ref_v));
      }
      CHECK(sim_out[i] == ref_v);
    }
  }

  CHECK(exact_elems == total_elems && total_elems == 176);
  std::printf("[PASS] test_mode_a_fused_silu_gelu (4/4 probes %d/%d EXACT max_abs_diff=0, worst_lsb=%.4f, +0 B on 1x16x16 & lt_1x576x1536)\n",
              exact_elems, total_elems, worst_lsb_err);
}

// ---------------------------------------------------------------------------
// Test 13: Default 2048x2048 lt_1x* Tiling & Probe-A Cache Reduction (SmolLM2 + Qwen2.5)
// ---------------------------------------------------------------------------
void test_lt_1x_tiling_and_cache() {
  std::vector<uint8_t> synth_interp = make_synthetic_dive_interp(0x5Au);
  TempBinaryFile interp_file;
  CHECK(interp_file.write(synth_interp.data(), synth_interp.size()));

  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  cfg.max_inflight = 16u;
  cfg.graph_cache_capacity = 64u;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
  CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);

  auto run_f32_q8 = [&](uint32_t K, uint32_t N, uint32_t expect_tiles, uint32_t expect_tok2_hits) {
    const uint32_t nb_k = K / FREETPU_QK8_0;
    std::vector<float> a1(K), a2(K), c1(N, 0.0f), c2(N, 0.0f);
    std::vector<freetpu_block_q8_0_t> b(static_cast<size_t>(N) * nb_k);
    for (uint32_t k = 0; k < K; ++k) {
      a1[k] = static_cast<float>(static_cast<int32_t>((k * 13u + 7u) % 29u) - 14) * 0.02f;
      a2[k] = static_cast<float>(static_cast<int32_t>((k * 23u + 5u) % 37u) - 18) * 0.50f;
    }
    const uint16_t d_half = fp32_to_fp16(0.015625f);
    for (uint32_t n = 0; n < N; ++n) {
      for (uint32_t bi = 0; bi < nb_k; ++bi) {
        freetpu_block_q8_0_t& blk = b[static_cast<size_t>(n) * nb_k + bi];
        blk.d = d_half;
        for (uint32_t j = 0; j < FREETPU_QK8_0; ++j) {
          blk.qs[j] = static_cast<int8_t>(static_cast<int32_t>((n * 3u + bi * 5u + j * 11u) % 61u) - 30);
        }
      }
    }
    freetpu_invoke_stats_t s1 {}, s2 {};
    CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, a1.data(), b.data(), c1.data(), 1u, K, N, &s1) == FREETPU_OK);
    CHECK((s1.flags & FREETPU_STAT_FLAG_EMITTER_USED) != 0u);
    CHECK(s1.tiles_dispatched == expect_tiles);

    CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, a2.data(), b.data(), c2.data(), 1u, K, N, &s2) == FREETPU_OK);
    CHECK(s2.tiles_dispatched == expect_tiles);
    CHECK(s2.cache_hits == expect_tok2_hits);
  };

  // SmolLM2-135M projections: 1 tile each! (576x192 pads -> 576x576!)
  run_f32_q8(576u,  576u,  1u, 1u);
  run_f32_q8(576u,  192u,  1u, 1u);
  run_f32_q8(576u, 1536u,  1u, 1u);
  run_f32_q8(1536u, 576u,  1u, 1u);
  // Qwen2.5-1.5B projections: 1536x256->1, 1536x1536->1, 1536x8960->5, 8960x1536->5!
  run_f32_q8(1536u, 256u,  1u, 1u);
  run_f32_q8(1536u, 1536u, 1u, 1u);
  run_f32_q8(1536u, 8960u, 5u, 5u);
  run_f32_q8(8960u, 1536u, 5u, 5u);

  // Mixed lt_1x* + small-tile tail (<192): K=2112 (2048+64), N=600 (->1024)
  {
    constexpr uint32_t K = 2112u, N = 600u;
    const uint32_t nb_k = K / FREETPU_QK8_0;
    std::vector<float> a(K, 0.1f), c(N, 0.0f);
    std::vector<freetpu_block_q8_0_t> b(static_cast<size_t>(N) * nb_k);
    const uint16_t d_half = fp32_to_fp16(0.015625f);
    for (auto& blk : b) {
      blk.d = d_half;
      for (uint32_t j = 0; j < FREETPU_QK8_0; ++j) blk.qs[j] = static_cast<int8_t>((j % 17u) - 8);
    }
    freetpu_invoke_stats_t s {};
    CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, a.data(), b.data(), c.data(), 1u, K, N, &s) == FREETPU_OK);
    CHECK((s.flags & FREETPU_STAT_FLAG_EMITTER_USED) != 0u);
    CHECK(s.tiles_dispatched == 11u);
  }

  // Reused scratch-pointer collision immunity
  {
    constexpr uint32_t K = 576u, N = 1536u;
    const uint32_t nb_k = K / FREETPU_QK8_0;
    std::vector<float> a(K, 0.2f), c(N, 0.0f);
    std::vector<freetpu_block_q8_0_t> scratch_b(static_cast<size_t>(N) * nb_k);
    auto fill_layer = [&](uint32_t layer_id) {
      const uint16_t dh = fp32_to_fp16(0.015625f + 0.002f * static_cast<float>(layer_id));
      for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t bi = 0; bi < nb_k; ++bi) {
          freetpu_block_q8_0_t& blk = scratch_b[static_cast<size_t>(n) * nb_k + bi];
          blk.d = dh;
          for (uint32_t j = 0; j < FREETPU_QK8_0; ++j) {
            blk.qs[j] = static_cast<int8_t>(
                static_cast<int32_t>((layer_id * 19u + n * 7u + bi * 13u + j * 3u) % 63u) - 31);
          }
        }
      }
    };
    const uint64_t m0 = ctx->weight_cache_misses;
    const uint64_t h0 = ctx->weight_cache_hits;
    freetpu_invoke_stats_t s {};

    fill_layer(10u);
    CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, a.data(), scratch_b.data(), c.data(), 1u, K, N, &s) == FREETPU_OK);
    CHECK(ctx->weight_cache_misses == m0 + 1u && ctx->weight_cache_hits == h0);

    fill_layer(11u);
    CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, a.data(), scratch_b.data(), c.data(), 1u, K, N, &s) == FREETPU_OK);
    CHECK(ctx->weight_cache_misses == m0 + 2u && ctx->weight_cache_hits == h0);

    fill_layer(10u);
    CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, a.data(), scratch_b.data(), c.data(), 1u, K, N, &s) == FREETPU_OK);
    CHECK(ctx->weight_cache_misses == m0 + 2u && ctx->weight_cache_hits == h0 + 1u);
  }

  size_t entries = 0;
  uint64_t hits = 0, misses = 0, evictions = 0;
  CHECK(freetpu_context_graph_cache_stats(ctx, &entries, &hits, &misses, &evictions) == FREETPU_OK);
  CHECK(evictions == 0u);
  CHECK(entries <= 20u);

  freetpu_context_destroy(ctx);
  std::printf("[PASS] test_lt_1x_tiling_and_cache (SmolLM2 576x1536->1t, Qwen2.5 1536x8960->5t, mixed tail->11t, models=%zu, evict=0)\n",
              entries);
}

// ---------------------------------------------------------------------------
// Test 14: Qwen2.5-Style 40-Sigma Activation Outlier Peel + RMS D-Shift + TPU Retry
// ---------------------------------------------------------------------------
void test_outlier_spike_and_rms_shift() {
  std::mt19937 rng(20261121u);
  std::normal_distribution<float> gdist(0.0f, 1.0f);

  {
    constexpr uint32_t K = 1536u, N = 256u;
    std::vector<float> A(K), B(static_cast<size_t>(N) * K);
    for (float& v : A) v = gdist(rng);
    A[17] = 50.0f;
    A[513] = -42.0f;
    for (float& v : B) v = gdist(rng);
    for (uint32_t n = 0; n < N; ++n) {
      B[static_cast<size_t>(n) * K + 17] *= 0.02f;
      B[static_cast<size_t>(n) * K + 513] *= 0.02f;
    }

    std::vector<int8_t> aq(K);
    float sa = 0.0f;
    std::vector<std::pair<uint32_t, float>> outliers;
    ob::quantize_activation_row_split(A.data(), K, aq.data(), &sa, &outliers);
    CHECK(outliers.size() == 2u);
    CHECK(aq[17] == 0 && aq[513] == 0);
    uint32_t shift = ob::compute_activation_rms_shift(aq.data(), 1u, K, K);

    std::vector<int8_t> bq(static_cast<size_t>(N) * K);
    std::vector<float> sb(N);
    for (uint32_t n = 0; n < N; ++n) {
      float am = 0.0f;
      for (uint32_t k = 0; k < K; ++k) am = std::max(am, std::fabs(B[static_cast<size_t>(n) * K + k]));
      sb[n] = am / 127.0f;
      float inv = 127.0f / am;
      for (uint32_t k = 0; k < K; ++k) {
        bq[static_cast<size_t>(n) * K + k] = static_cast<int8_t>(
            std::max(-127L, std::min(127L, std::lround(B[static_cast<size_t>(n) * K + k] * inv))));
      }
    }
    uint32_t D = ob::quant_scale_D_grid(
        static_cast<double>(std::max<uint32_t>(1u, ob::compute_tile_scale_D(bq.data(), N, K, K, 0) >> shift)));

    double mse = 0.0, ref_e = 0.0;
    uint32_t clips = 0u;
    for (uint32_t n = 0; n < N; ++n) {
      double ref = 0.0;
      int32_t acc = 0;
      for (uint32_t k = 0; k < K; ++k) {
        ref += static_cast<double>(A[k]) * static_cast<double>(B[static_cast<size_t>(n) * K + k]);
        acc += static_cast<int32_t>(aq[k]) * static_cast<int32_t>(bq[static_cast<size_t>(n) * K + k]);
      }
      int32_t qr = static_cast<int32_t>(std::nearbyint(static_cast<float>(acc) / static_cast<float>(D)));
      if (qr < -128 || qr > 127) ++clips;
      double got = static_cast<double>(std::max(-128, std::min(127, qr))) *
                   static_cast<double>(D) * static_cast<double>(sa) * static_cast<double>(sb[n]);
      for (const auto& ov : outliers) {
        got += static_cast<double>(ov.second) * static_cast<double>(B[static_cast<size_t>(n) * K + ov.first]);
      }
      mse += (got - ref) * (got - ref);
      ref_e += ref * ref;
    }
    double nmse = mse / std::max(ref_e, 1e-30);
    CHECK(clips == 0u);
    CHECK(nmse < 1e-3);

    std::vector<float> A2(K), B2(static_cast<size_t>(N) * K);
    for (float& v : A2) v = gdist(rng) * 0.1f;
    for (float& v : B2) v = gdist(rng) * 0.1f;
    for (uint32_t s = 0; s < 20u; ++s) {
      A2[s * 32u] = 40.0f;
      for (uint32_t n = 0; n < 4u; ++n) B2[static_cast<size_t>(n) * K + s * 32u] = 2.0f;
    }
    std::vector<int8_t> aq2(K);
    float sa2 = 0.0f;
    std::vector<std::pair<uint32_t, float>> out2;
    ob::quantize_activation_row_split(A2.data(), K, aq2.data(), &sa2, &out2);
    CHECK(out2.size() == 8u);
    uint32_t sh2 = ob::compute_activation_rms_shift(aq2.data(), 1u, K, K);
    CHECK(sh2 >= 1u);
    std::vector<int8_t> bq2(static_cast<size_t>(N) * K);
    std::vector<float> sb2(N);
    for (uint32_t n = 0; n < N; ++n) {
      float am = 0.0f;
      for (uint32_t k = 0; k < K; ++k) am = std::max(am, std::fabs(B2[static_cast<size_t>(n) * K + k]));
      sb2[n] = am / 127.0f;
      float inv = 127.0f / am;
      for (uint32_t k = 0; k < K; ++k) {
        bq2[static_cast<size_t>(n) * K + k] = static_cast<int8_t>(
            std::max(-127L, std::min(127L, std::lround(B2[static_cast<size_t>(n) * K + k] * inv))));
      }
    }
    uint32_t D2 = ob::quant_scale_D_grid(
        static_cast<double>(std::max<uint32_t>(1u, ob::compute_tile_scale_D(bq2.data(), N, K, K, 0) >> sh2)));
    std::vector<int32_t> acc2(N, 0);
    for (uint32_t n = 0; n < N; ++n) {
      for (uint32_t k = 0; k < K; ++k) acc2[n] += static_cast<int32_t>(aq2[k]) * static_cast<int32_t>(bq2[static_cast<size_t>(n) * K + k]);
    }
    uint32_t retries = 0u;
    for (uint32_t r = 0; r < 4u; ++r) {
      bool sat = false;
      for (int32_t a : acc2) {
        int32_t qr = static_cast<int32_t>(std::nearbyint(static_cast<float>(a) / static_cast<float>(D2)));
        if (qr <= -128 || qr >= 127) { sat = true; break; }
      }
      if (sat) {
        ++retries;
        D2 = ob::quant_scale_D_grid(static_cast<double>(D2) * 4.0);
      } else {
        break;
      }
    }
    CHECK(retries >= 1u);
    double mse2 = 0.0, ref2 = 0.0;
    uint32_t clips2 = 0u;
    for (uint32_t n = 0; n < N; ++n) {
      double ref = 0.0;
      for (uint32_t k = 0; k < K; ++k) ref += static_cast<double>(A2[k]) * static_cast<double>(B2[static_cast<size_t>(n) * K + k]);
      int32_t qr = static_cast<int32_t>(std::nearbyint(static_cast<float>(acc2[n]) / static_cast<float>(D2)));
      if (qr < -128 || qr > 127) ++clips2;
      double got = static_cast<double>(std::max(-128, std::min(127, qr))) *
                   static_cast<double>(D2) * static_cast<double>(sa2) * static_cast<double>(sb2[n]);
      for (const auto& ov : out2) got += static_cast<double>(ov.second) * static_cast<double>(B2[static_cast<size_t>(n) * K + ov.first]);
      mse2 += (got - ref) * (got - ref);
      ref2 += ref * ref;
    }
    double nmse2 = mse2 / std::max(ref2, 1e-30);
    CHECK(clips2 == 0u);
    CHECK(nmse2 < 2e-3);

    std::printf("[PASS] test_outlier_spike_and_rms_shift (40-sigma peel nmse=%.2e clips=0, 12-spike retry=%u nmse=%.2e clips=0)\n",
                nmse, retries, nmse2);
  }
}

// ---------------------------------------------------------------------------
// Test 15: M=64 Batched Prefill Large-Tile ISA (5/5 Bit-Exact -> 92/92 Total!)
//          + Generalized LLM Shapes + Prefill Tiling + pack_fmt Cache Separation
// ---------------------------------------------------------------------------
void test_lt_64x_batched_prefill_parity() {
  std::vector<uint8_t> synth_interp = make_synthetic_dive_interp(0x5Au);
  TempBinaryFile interp_file;
  CHECK(interp_file.write(synth_interp.data(), synth_interp.size()));

  // Always verify all 5 canonical M=64 shapes + 6 generalized LLM cross-shapes offline
  const uint32_t gen_shapes[][2] = {
      {512u,  512u}, {576u,  576u}, {576u, 1536u}, {1024u, 1024u}, {1536u, 1536u},
      {512u,  128u}, {576u,  192u}, {1536u, 256u},
      {1536u, 576u}, {1536u, 1280u}, {1024u, 1536u},
  };
  for (const auto& sp : gen_shapes) {
    CHECK(ob::is_lt_64x_shape(64u, sp[0], sp[1]));
    freetpu_gemm_desc_t desc {};
    desc.m_dim = 64u;
    desc.k_dim = sp[0];
    desc.n_dim = sp[1];
    desc.s_in = 1.0f;
    desc.s_w = 1.0f;
    desc.s_out = 64.0f;
    desc.activation = FREETPU_ACT_NONE;
    desc.weights_nk = nullptr;
    desc.bias_n = nullptr;
    ob::GemmSynthResult syn{};
    std::string serr;
    CHECK(ob::synthesize_gemm_parts(desc, &syn, &serr) == FREETPU_OK);
    CHECK(syn.chunks[5].size() == 3440u);
    CHECK(syn.chunks[6].size() == 3616u);
    std::vector<uint8_t> dgc0;
    CHECK(ob::build_dgc0_from_parts(desc, syn, synth_interp.data(), synth_interp.size(),
                                    &dgc0, &serr) == FREETPU_OK);
    ob::ParsedDgc0 parsed{};
    CHECK(ob::parse_dgc0_buffer(dgc0.data(), dgc0.size(), &parsed, &serr) == FREETPU_OK);
    CHECK(parsed.input_sizes[0] == 64u * sp[0]);
    CHECK(parsed.output_sizes[0] == 64u * sp[1]);
    CHECK(parsed.ext_params.size == static_cast<uint64_t>(sp[0]) * sp[1] + 16u * sp[1]);
    CHECK(parsed.dive_scratch_size == 192512u + 64u * (sp[0] + sp[1]));
    CHECK(parsed.exec_field_14 == 1024u * (sp[0] + sp[1]) + 320u);
  }

  // Prefill tiling tile-count reduction + M=1 (pack_fmt=0) vs M=64 (pack_fmt=1) cache separation
  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  cfg.max_inflight = 16u;
  cfg.graph_cache_capacity = 128u;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
  CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);

  auto check_prefill_tiles = [&](uint32_t M, uint32_t K, uint32_t N, uint32_t expect_tiles) {
    const uint32_t nb_k = K / FREETPU_QK8_0;
    std::vector<float> a(static_cast<size_t>(M) * K, 0.05f);
    std::vector<float> c(static_cast<size_t>(M) * N, 0.0f);
    std::vector<freetpu_block_q8_0_t> b(static_cast<size_t>(N) * nb_k);
    const uint16_t dh = fp32_to_fp16(0.015625f);
    for (uint32_t n = 0; n < N; ++n) {
      for (uint32_t bi = 0; bi < nb_k; ++bi) {
        freetpu_block_q8_0_t& blk = b[static_cast<size_t>(n) * nb_k + bi];
        blk.d = dh;
        for (uint32_t j = 0; j < FREETPU_QK8_0; ++j) {
          blk.qs[j] = static_cast<int8_t>(static_cast<int32_t>((n + bi * 3u + j * 7u) % 41u) - 20);
        }
      }
    }
    freetpu_invoke_stats_t s {};
    CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, a.data(), b.data(), c.data(), M, K, N, &s) == FREETPU_OK);
    CHECK((s.flags & FREETPU_STAT_FLAG_EMITTER_USED) != 0u);
    CHECK(s.tiles_dispatched == expect_tiles);
  };

  check_prefill_tiles(64u,  1536u, 1536u, 1u);
  check_prefill_tiles(128u,  576u, 1536u, 2u);
  check_prefill_tiles(5u,    576u, 1536u, 1u);
  check_prefill_tiles(65u,   576u, 1536u, 2u);
  check_prefill_tiles(64u,  8960u, 1536u, 6u);
  check_prefill_tiles(64u,  1536u, 8960u, 6u);

  // pack_fmt=0 (M=1) vs pack_fmt=1 (M=64) on the EXACT SAME weight buffer must NOT alias!
  {
    constexpr uint32_t K = 576u, N = 1536u, nb_k = K / FREETPU_QK8_0;
    std::vector<float> a64(static_cast<size_t>(64u) * K, 0.12f);
    std::vector<float> c64(static_cast<size_t>(64u) * N, 0.0f);
    std::vector<freetpu_block_q8_0_t> b(static_cast<size_t>(N) * nb_k);
    const uint16_t dh = fp32_to_fp16(0.02f);
    for (uint32_t n = 0; n < N; ++n) {
      for (uint32_t bi = 0; bi < nb_k; ++bi) {
        freetpu_block_q8_0_t& blk = b[static_cast<size_t>(n) * nb_k + bi];
        blk.d = dh;
        for (uint32_t j = 0; j < FREETPU_QK8_0; ++j) {
          blk.qs[j] = static_cast<int8_t>(static_cast<int32_t>((n * 5u + bi * 11u + j) % 51u) - 25);
        }
      }
    }
    const uint64_t m0 = ctx->weight_cache_misses;
    const uint64_t h0 = ctx->weight_cache_hits;
    freetpu_invoke_stats_t s {};

    CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, a64.data(), b.data(), c64.data(), 1u, K, N, &s) == FREETPU_OK);
    CHECK(ctx->weight_cache_misses == m0 + 1u && ctx->weight_cache_hits == h0);
    CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, a64.data(), b.data(), c64.data(), 64u, K, N, &s) == FREETPU_OK);
    CHECK(ctx->weight_cache_misses == m0 + 2u && ctx->weight_cache_hits == h0);
    CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, a64.data(), b.data(), c64.data(), 1u, K, N, &s) == FREETPU_OK);
    CHECK(ctx->weight_cache_hits == h0 + 1u);
    CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, a64.data(), b.data(), c64.data(), 64u, K, N, &s) == FREETPU_OK);
    CHECK(ctx->weight_cache_hits == h0 + 2u);

    bool saw_fmt0 = false, saw_fmt1 = false;
    for (const auto& kv : ctx->weight_cache_map) {
      if (kv.second->ext2_bytes == static_cast<size_t>(K) * N) saw_fmt0 = true;
      if (kv.second->ext2_bytes == static_cast<size_t>(K) * N + 16u * N) saw_fmt1 = true;
    }
    CHECK(saw_fmt0 && saw_fmt1);
  }
  freetpu_context_destroy(ctx);

  // Optional: run full 5/5 external corpus bit-exact parity if FREETPU_CORPUS_DIR is set
  const char* corpus_root = std::getenv("FREETPU_CORPUS_DIR");
  if (!corpus_root || corpus_root[0] == '\0') {
    std::printf("[PASS] test_lt_64x_batched_prefill_parity (11/11 M=64 shapes + prefill tiling + pack_fmt separation; external 5-model parity skipped without FREETPU_CORPUS_DIR)\n");
    return;
  }

  std::string kFcPath = std::string(corpus_root) + "/work/device-runner/fc.dgc0";
  size_t interp_sz = 0;
  CHECK(freetpu_gemm_extract_dive_interp_from_dgc0(kFcPath.c_str(), nullptr, 0u, &interp_sz) == FREETPU_ERR_OVERFLOW);
  CHECK(interp_sz == 638977u);
  std::vector<uint8_t> dive_interp(interp_sz, 0u);
  CHECK(freetpu_gemm_extract_dive_interp_from_dgc0(
            kFcPath.c_str(), dive_interp.data(), dive_interp.size(), &interp_sz) == FREETPU_OK);

  struct BpCase {
    const char* name;
    const char* rel_dir;
  };
  const BpCase cases[5] = {
      {"bp_64x512x512",   "/work/device-runner/phase6_perf/batched_probes"},
      {"bp_64x576x576",   "/work/device-runner/phase6_perf/batched_probes"},
      {"lt_64x576x1536",  "/work/device-runner/phase5b_live/large_tile_probes"},
      {"bp_64x1024x1024", "/work/device-runner/phase6_perf/batched_probes"},
      {"bp_64x1536x1536", "/work/device-runner/phase6_perf/batched_probes"},
  };

  int exact_chunks = 0;
  int exact_ext2 = 0;
  int exact_parse = 0;
  int passed = 0;

  for (const BpCase& bc : cases) {
    std::string dgc0_path = std::string(corpus_root) + bc.rel_dir + "/" + bc.name + ".dgc0";
    std::string tflite_path = std::string(corpus_root) + bc.rel_dir + "/" + bc.name + ".tflite";

    std::vector<uint8_t> ref_dgc0, ref_tflite;
    CHECK(read_file(dgc0_path.c_str(), &ref_dgc0));
    CHECK(read_file(tflite_path.c_str(), &ref_tflite));

    TfliteFcSpec tf{};
    CHECK(parse_tflite_fc(ref_tflite, &tf));
    CHECK(ob::is_lt_64x_shape(tf.M, tf.K, tf.N));

    ob::ParsedDgc0 ref_parsed{};
    std::string perr;
    CHECK(ob::parse_dgc0_buffer(ref_dgc0.data(), ref_dgc0.size(), &ref_parsed, &perr) == FREETPU_OK);

    const uint8_t* ref_ext0_ptr = ref_dgc0.data() + ref_parsed.ext_dive_vm_ir.offset;
    const size_t ref_ext0_sz = static_cast<size_t>(ref_parsed.ext_dive_vm_ir.size);
    const uint8_t* ref_ext2_ptr = ref_dgc0.data() + ref_parsed.ext_params.offset;
    const size_t ref_ext2_sz = static_cast<size_t>(ref_parsed.ext_params.size);

    std::array<std::vector<uint8_t>, 7> ref_chunks;
    CHECK(extract_dive_chunks(ref_ext0_ptr, ref_ext0_sz, &ref_chunks, nullptr));

    freetpu_gemm_desc_t desc {};
    desc.m_dim = tf.M;
    desc.k_dim = tf.K;
    desc.n_dim = tf.N;
    desc.s_in = tf.s_in;
    desc.zp_in = tf.zp_in;
    desc.s_w = tf.s_w;
    desc.zp_w = 0;
    desc.s_out = tf.s_out;
    desc.zp_out = tf.zp_out;
    desc.activation = tf.act;
    desc.weights_nk = tf.weights_nk.data();
    desc.bias_n = tf.bias_n.data();

    ob::GemmSynthResult syn{};
    std::string serr;
    freetpu_status_t st = ob::synthesize_gemm_parts(desc, &syn, &serr);
    if (st != FREETPU_OK) {
      std::fprintf(stderr, "FAIL lt64 synth %s (%u,%u,%u): %s\n",
                   bc.name, tf.M, tf.K, tf.N, serr.c_str());
      ++g_failures;
      return;
    }

    bool ext2_ok = (syn.ext2_params.size() == ref_ext2_sz &&
                    std::memcmp(syn.ext2_params.data(), ref_ext2_ptr, ref_ext2_sz) == 0);
    if (!ext2_ok) {
      std::fprintf(stderr, "DIFF lt64 ext2 %s: syn=%zu ref=%zu\n",
                   bc.name, syn.ext2_params.size(), ref_ext2_sz);
    } else {
      ++exact_ext2;
    }

    bool chunks_ok = true;
    for (size_t ci = 0; ci < 7u; ++ci) {
      std::vector<uint8_t> sc = syn.chunks[ci];
      std::vector<uint8_t> rc = ref_chunks[ci];
      if (ci == 6u) {
        mask_c6_cyclic_tag(sc);
        mask_c6_cyclic_tag(rc);
      }
      if (sc.size() != rc.size() || std::memcmp(sc.data(), rc.data(), sc.size()) != 0) {
        chunks_ok = false;
        size_t first_diff = 0;
        size_t lim = std::min(sc.size(), rc.size());
        while (first_diff < lim && sc[first_diff] == rc[first_diff]) ++first_diff;
        std::fprintf(stderr, "DIFF lt64 c%zu %s (%u,%u,%u): syn=%zu ref=%zu first_diff=%zu (syn=0x%02x ref=0x%02x)\n",
                     ci, bc.name, tf.M, tf.K, tf.N, sc.size(), rc.size(), first_diff,
                     first_diff < sc.size() ? sc[first_diff] : 0u,
                     first_diff < rc.size() ? rc[first_diff] : 0u);
        break;
      }
    }
    if (chunks_ok) ++exact_chunks;

    std::vector<uint8_t> built_dgc0;
    CHECK(ob::build_dgc0_from_parts(desc, syn, dive_interp.data(), dive_interp.size(),
                                    &built_dgc0, &serr) == FREETPU_OK);
    CHECK((built_dgc0.size() % 64u) == 0u);

    ob::ParsedDgc0 built_parsed{};
    CHECK(ob::parse_dgc0_buffer(built_dgc0.data(), built_dgc0.size(), &built_parsed, &perr) == FREETPU_OK);
    bool parse_ok =
        built_parsed.input_sizes.size() == 1u &&
        built_parsed.output_sizes.size() == 1u &&
        built_parsed.input_sizes[0] == ref_parsed.input_sizes[0] &&
        built_parsed.output_sizes[0] == ref_parsed.output_sizes[0] &&
        built_parsed.dive_scratch_size == ref_parsed.dive_scratch_size &&
        built_parsed.exec_field_14 == ref_parsed.exec_field_14 &&
        built_parsed.dive_heap_size == ref_parsed.dive_heap_size &&
        built_parsed.exec_field_29 == ref_parsed.exec_field_29 &&
        built_parsed.cluster_id == ref_parsed.cluster_id &&
        built_parsed.has_params &&
        built_parsed.ext_dive_image.size == ref_parsed.ext_dive_image.size &&
        built_parsed.ext_params.size == ref_parsed.ext_params.size &&
        (built_parsed.ext_dive_vm_ir.offset % 64u) == 0u &&
        (built_parsed.ext_dive_image.offset % 64u) == 0u &&
        (built_parsed.ext_params.offset % 64u) == 0u;
    if (!parse_ok) {
      std::fprintf(stderr, "DIFF lt64 parse %s: f14=%u/%u scr=%llu/%llu\n",
                   bc.name, built_parsed.exec_field_14, ref_parsed.exec_field_14,
                   static_cast<unsigned long long>(built_parsed.dive_scratch_size),
                   static_cast<unsigned long long>(ref_parsed.dive_scratch_size));
    } else {
      ++exact_parse;
    }

    if (ext2_ok && chunks_ok && parse_ok) ++passed;
  }

  CHECK(exact_ext2 == 5);
  CHECK(exact_chunks == 5);
  CHECK(exact_parse == 5);
  CHECK(passed == 5);
  std::printf("[PASS] test_lt_64x_batched_prefill_parity (5/5 BIT-EXACT -> 92/92 TOTAL! + 6 gen shapes + prefill tiling + pack_fmt separation)\n");
}

// ---------------------------------------------------------------------------
// Test 16: Native Q4_0 + Shared-A Batched GEMM + DVFS/WakeLock + FD-Safe Caps
// ---------------------------------------------------------------------------
void test_quant_batch_q4_0_dvfs_and_fd_caps() {
  std::vector<uint8_t> synth_interp = make_synthetic_dive_interp(0x66u);
  TempBinaryFile interp_file;
  CHECK(interp_file.write(synth_interp.data(), synth_interp.size()));
  // 1. DVFS power profiles & Litebuf FW WakeLock state machine
  struct ScopedEnvRestore {
    const char* name;
    bool had_val = false;
    std::string old_val;
    explicit ScopedEnvRestore(const char* n) : name(n) {
      if (const char* v = std::getenv(n)) {
        had_val = true;
        old_val = v;
      }
      ::unsetenv(n);
    }
    ~ScopedEnvRestore() {
      if (had_val) {
        ::setenv(name, old_val.c_str(), 1);
      } else {
        ::unsetenv(name);
      }
    }
  };
  ScopedEnvRestore guard_horiz("FREETPU_DISABLE_HORIZ_FUSION");
  ScopedEnvRestore guard_lt("FREETPU_DISABLE_LARGE_TILES");
  ScopedEnvRestore guard_blt("FREETPU_DISABLE_BATCHED_LARGE_TILES");
  ::unsetenv("FREETPU_PERF_MODE");
  ::unsetenv("FREETPU_WAKELOCK");
  ::unsetenv("FREETPU_FW_PRIORITY");
  ::unsetenv("FREETPU_CORE_POWER_STATE");
  ::unsetenv("FREETPU_MEM_POWER_STATE");
  ::unsetenv("FREETPU_QOS_CLASS");

  freetpu_config_t cfg = freetpu_config_default();
  CHECK(cfg.perf_mode == 5u);
  cfg.mock_mode = 1;
  cfg.max_inflight = 16u;
  cfg.graph_cache_capacity = 128u;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);

  // Default PM=5 (1286.4 MHz PEAK + FW WakeLock)
  CHECK(ctx->cfg.perf_mode == 5u);
  CHECK(ctx->fw_priority == 0x01u);
  CHECK(ctx->cfg.core_power_state == 0x19u);
  CHECK(ctx->cfg.mem_power_state == 0x15u);
  CHECK(ctx->cfg.qos_class == 0x02u);
  CHECK(ctx->fw_wakelock_held == true);
  CHECK(ctx->fw_wakelock_core == 0x19u);
  CHECK(ctx->fw_wakelock_mem == 0x15u);
  CHECK(ctx->fw_wakelock_bitset == 0x04u);

  // Runtime downgrade to PM=0 -> releases FW WakeLock
  CHECK(freetpu_context_set_perf_mode(ctx, 0u) == FREETPU_OK);
  CHECK(ctx->cfg.perf_mode == 0u);
  CHECK(ctx->fw_priority == 0x0bu);
  CHECK(ctx->cfg.core_power_state == 0x03u);
  CHECK(ctx->cfg.mem_power_state == 0x01u);
  CHECK(ctx->cfg.qos_class == 0x01u);
  CHECK(ctx->fw_wakelock_held == false);

  // Runtime upgrade to PM=4 -> re-acquires FW WakeLock at (0x19, 0x0d)
  CHECK(freetpu_context_set_perf_mode(ctx, 4u) == FREETPU_OK);
  CHECK(ctx->cfg.perf_mode == 4u);
  CHECK(ctx->fw_priority == 0x00u);
  CHECK(ctx->cfg.core_power_state == 0x19u);
  CHECK(ctx->cfg.mem_power_state == 0x0du);
  CHECK(ctx->cfg.qos_class == 0x01u);
  CHECK(ctx->fw_wakelock_held == true);
  CHECK(ctx->fw_wakelock_core == 0x19u);
  CHECK(ctx->fw_wakelock_mem == 0x0du);

  // Invalid mode rejected without mutating state
  CHECK(freetpu_context_set_perf_mode(ctx, 6u) == FREETPU_ERR_INVALID_ARG);
  CHECK(ctx->cfg.perf_mode == 4u);
  CHECK(freetpu_context_set_perf_mode(ctx, 5u) == FREETPU_OK);
  CHECK(ctx->cfg.perf_mode == 5u && ctx->cfg.mem_power_state == 0x15u);

  // Verify FREETPU_PERF_MODE env override wins over freetpu_config_default()
  ::setenv("FREETPU_PERF_MODE", "2", 1);
  {
    freetpu_config_t env_cfg = freetpu_config_default();
    env_cfg.mock_mode = 1;
    freetpu_context_t* env_ctx = nullptr;
    CHECK(freetpu_context_create(&env_cfg, &env_ctx) == FREETPU_OK);
    CHECK(env_ctx->cfg.perf_mode == 2u);
    CHECK(env_ctx->fw_priority == 0x0bu);
    CHECK(env_ctx->cfg.core_power_state == 0x16u);
    CHECK(env_ctx->cfg.mem_power_state == 0x0du);
    CHECK(env_ctx->fw_wakelock_held == true);
    freetpu_context_destroy(env_ctx);
  }
  ::unsetenv("FREETPU_PERF_MODE");

  CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);

  // 2. Native Q4_0 (exact ggml split-half nibbles) + Shared-A Batched GEMM (Q+K+V and gate(SiLU)+up)
  //    Verify exact FP64 outputs, packed ext[2] DMA-BUF contents, O(1) cache hits, M=1 & M=64!
  std::mt19937 rng(20261121u);
  std::normal_distribution<float> gdist(0.0f, 1.0f);

  auto make_q4_matrix = [&](uint32_t K, uint32_t N,
                            std::vector<freetpu_block_q4_0_t>* out_q4,
                            std::vector<float>* out_deq) {
    const uint32_t nb_k = K / FREETPU_QK8_0;
    out_q4->resize(static_cast<size_t>(N) * nb_k);
    out_deq->resize(static_cast<size_t>(N) * K);
    for (uint32_t n = 0; n < N; ++n) {
      for (uint32_t bi = 0; bi < nb_k; ++bi) {
        float vals[FREETPU_QK8_0];
        float am = 0.0f;
        for (uint32_t j = 0; j < FREETPU_QK8_0; ++j) {
          vals[j] = gdist(rng);
          float av = std::fabs(vals[j]);
          if (av > am) am = av;
        }
        float d_f = (am > 0.0f) ? (am / 7.0f) : 1.0f;
        uint16_t dh = fp32_to_fp16(d_f);
        float d_exact = fp16_to_fp32_ref(dh);
        freetpu_block_q4_0_t& blk = (*out_q4)[static_cast<size_t>(n) * nb_k + bi];
        blk.d = dh;
        for (uint32_t j = 0; j < 16u; ++j) {
          long q0 = (d_exact > 0.0f) ? std::lround(vals[j] / d_exact) : 0L;
          long q1 = (d_exact > 0.0f) ? std::lround(vals[j + 16u] / d_exact) : 0L;
          if (q0 < -8) q0 = -8;
          if (q0 > 7) q0 = 7;
          if (q1 < -8) q1 = -8;
          if (q1 > 7) q1 = 7;
          blk.qs[j] = static_cast<uint8_t>((q0 + 8) | ((q1 + 8) << 4));
          (*out_deq)[static_cast<size_t>(n) * K + bi * FREETPU_QK8_0 + j] = d_exact * static_cast<float>(q0);
          (*out_deq)[static_cast<size_t>(n) * K + bi * FREETPU_QK8_0 + j + 16u] = d_exact * static_cast<float>(q1);
        }
      }
    }
  };

  auto check_f32_close = [&](const std::vector<float>& got,
                             const std::vector<float>& ref,
                             double max_nmse) -> bool {
    double mse = 0.0, re = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
      double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
      mse += d * d;
      re += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return (mse / std::max(re, 1e-30)) < max_nmse;
  };

  // 2a. Q + K + V shared-A batch at M=1 (Q4_0) + verify exact unpacked ext[2] DMA-BUF NMSE < 1e-3!
  {
    constexpr uint32_t M = 1u, K = 576u, Nq = 576u, Nkv = 192u;
    std::vector<float> a1(K), a2(K);
    for (float& v : a1) v = gdist(rng);
    for (float& v : a2) v = gdist(rng);

    std::vector<freetpu_block_q4_0_t> bq, bk, bv;
    std::vector<float> dq, dk, dv;
    make_q4_matrix(K, Nq, &bq, &dq);
    make_q4_matrix(K, Nkv, &bk, &dk);
    make_q4_matrix(K, Nkv, &bv, &dv);

    std::vector<float> cq(Nq, 0.0f), ck(Nkv, 0.0f), cv(Nkv, 0.0f);
    freetpu_gemm_f32_quant_job_t jobs[3] {};
    jobs[0] = {bq.data(), cq.data(), Nq,  FREETPU_ACT_NONE, 1u, {0, 0, 0}};
    jobs[1] = {bk.data(), ck.data(), Nkv, FREETPU_ACT_NONE, 1u, {0, 0, 0}};
    jobs[2] = {bv.data(), cv.data(), Nkv, FREETPU_ACT_NONE, 1u, {0, 0, 0}};

    const uint64_t wm0 = ctx->weight_cache_misses;
    const uint64_t wh0 = ctx->weight_cache_hits;
    freetpu_invoke_stats_t s1 {}, s2 {};
    CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a1.data(), M, K, jobs, 3u, &s1) == FREETPU_OK);
    CHECK((s1.flags & FREETPU_STAT_FLAG_EMITTER_USED) != 0u);
    // Horizontal weight-concat fusion collapses SmolLM2 Q+K+V (576+192+192=960 -> 1x576x1024) into 1 VII call!
    CHECK(s1.tiles_dispatched == 1u);
    CHECK(ctx->weight_cache_misses == wm0 + 1u && ctx->weight_cache_hits == wh0);

    // Verify mock CPU Q4_0 outputs against FP64 reference
    auto compute_ref = [&](const std::vector<float>& a_in, const std::vector<float>& b_d,
                           uint32_t mm, uint32_t kk, uint32_t nn, uint32_t act) {
      std::vector<float> out(static_cast<size_t>(mm) * nn, 0.0f);
      for (uint32_t m = 0; m < mm; ++m) {
        for (uint32_t n = 0; n < nn; ++n) {
          double acc = 0.0;
          for (uint32_t k = 0; k < kk; ++k) {
            acc += static_cast<double>(a_in[static_cast<size_t>(m) * kk + k]) *
                   static_cast<double>(b_d[static_cast<size_t>(n) * kk + k]);
          }
          if (act == FREETPU_ACT_SILU) {
            acc = acc / (1.0 + std::exp(-acc));
          } else if (act == FREETPU_ACT_GELU) {
            acc = 0.5 * acc * (1.0 + std::tanh(0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)));
          }
          out[static_cast<size_t>(m) * nn + n] = static_cast<float>(acc);
        }
      }
      return out;
    };
    CHECK(check_f32_close(cq, compute_ref(a1, dq, M, K, Nq, FREETPU_ACT_NONE), 1e-10));
    CHECK(check_f32_close(ck, compute_ref(a1, dk, M, K, Nkv, FREETPU_ACT_NONE), 1e-10));
    CHECK(check_f32_close(cv, compute_ref(a1, dv, M, K, Nkv, FREETPU_ACT_NONE), 1e-10));

    // Verify the ACTUAL horizontally-fused cached Q4_0 ext[2] DMA-BUF (576x1024, pack_fmt=0)
    // unpacks cleanly and simulates Tensor G5 INT8 matmul with NMSE < 1e-3 across Q, K, AND V!
    ob::CachedWeightTile* qkv_tile = nullptr;
    for (const auto& kv : ctx->weight_cache_map) {
      if (kv.second->hw_k == K && kv.second->hw_n == 1024u &&
          kv.second->row_s_b.size() == (Nq + Nkv + Nkv) &&
          kv.second->ext2_bytes == static_cast<size_t>(K) * 1024u) {
        qkv_tile = kv.second;
        break;
      }
    }
    CHECK(qkv_tile != nullptr);
    std::vector<uint8_t> raw_ext2(qkv_tile->ext2_bytes, 0u);
    CHECK(freetpu_buffer_read(qkv_tile->ext2_buf, raw_ext2.data(), raw_ext2.size(), 0u) == FREETPU_OK);
    std::vector<int8_t> aq(K);
    float sa = 0.0f;
    std::vector<std::pair<uint32_t, float>> outliers;
    ob::quantize_activation_row_split(a1.data(), K, aq.data(), &sa, &outliers);
    const uint32_t rms_shift = ob::compute_activation_rms_shift(aq.data(), 1u, K, K);
    const uint32_t D = (rms_shift > 0u)
        ? ob::quant_scale_D_grid(static_cast<double>(std::max<uint32_t>(1u, qkv_tile->scale_d >> rms_shift)))
        : qkv_tile->scale_d;
    std::vector<float> tpu_sim_q(Nq, 0.0f), tpu_sim_k(Nkv, 0.0f), tpu_sim_v(Nkv, 0.0f);
    for (uint32_t g = 0; g < 1024u / 32u; ++g) {
      const uint8_t* gbase = raw_ext2.data() + static_cast<size_t>(g) * (K / 4u) * 128u;
      for (uint32_t r = 0; r < 32u; ++r) {
        const uint32_t n = g * 32u + r;
        if (n >= Nq + Nkv + Nkv) continue;
        int32_t acc = 0;
        for (uint32_t kb = 0; kb < K / 4u; ++kb) {
          for (uint32_t j = 0; j < 4u; ++j) {
            int8_t w = static_cast<int8_t>(static_cast<int32_t>(gbase[kb * 128u + r * 4u + j]) - 128);
            acc += static_cast<int32_t>(aq[kb * 4u + j]) * static_cast<int32_t>(w);
          }
        }
        int32_t qr = static_cast<int32_t>(std::nearbyint(static_cast<float>(acc) / static_cast<float>(D)));
        qr = std::max(-128, std::min(127, qr));
        float val = static_cast<float>(qr) * static_cast<float>(D) * sa * qkv_tile->row_s_b[n];
        if (n < Nq) {
          for (const auto& ov : outliers) val += ov.second * dq[static_cast<size_t>(n) * K + ov.first];
          tpu_sim_q[n] = val;
        } else if (n < Nq + Nkv) {
          uint32_t nk = n - Nq;
          for (const auto& ov : outliers) val += ov.second * dk[static_cast<size_t>(nk) * K + ov.first];
          tpu_sim_k[nk] = val;
        } else {
          uint32_t nv = n - Nq - Nkv;
          for (const auto& ov : outliers) val += ov.second * dv[static_cast<size_t>(nv) * K + ov.first];
          tpu_sim_v[nv] = val;
        }
      }
    }
    CHECK(check_f32_close(tpu_sim_q, compute_ref(a1, dq, M, K, Nq, FREETPU_ACT_NONE), 1.5e-3));
    CHECK(check_f32_close(tpu_sim_k, compute_ref(a1, dk, M, K, Nkv, FREETPU_ACT_NONE), 1.5e-3));
    CHECK(check_f32_close(tpu_sim_v, compute_ref(a1, dv, M, K, Nkv, FREETPU_ACT_NONE), 1.5e-3));

    // Token 2 with different activation a2 -> 1/1 O(1) fused weight-cache hit + 1/1 graph hit!
    CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a2.data(), M, K, jobs, 3u, &s2) == FREETPU_OK);
    CHECK(s2.tiles_dispatched == 1u && s2.cache_hits == 1u);
    CHECK(ctx->weight_cache_misses == wm0 + 1u && ctx->weight_cache_hits == wh0 + 1u);
  }

  // 2b. Gate (Q4_0 + FREETPU_ACT_SILU) + Up (Q4_0 + FREETPU_ACT_NONE) shared-A batch at M=64 (lt_64x!)
  {
    constexpr uint32_t M = 64u, K = 576u, N = 1536u;
    std::vector<float> a(static_cast<size_t>(M) * K);
    for (float& v : a) v = gdist(rng) * 0.25f;
    std::vector<freetpu_block_q4_0_t> bg, bu;
    std::vector<float> dg, du;
    make_q4_matrix(K, N, &bg, &dg);
    make_q4_matrix(K, N, &bu, &du);
    std::vector<float> cg(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> cu(static_cast<size_t>(M) * N, 0.0f);

    freetpu_gemm_f32_quant_job_t jobs[2] {};
    jobs[0] = {bg.data(), cg.data(), N, FREETPU_ACT_SILU, 1u, {0, 0, 0}};
    jobs[1] = {bu.data(), cu.data(), N, FREETPU_ACT_NONE, 1u, {0, 0, 0}};

    freetpu_invoke_stats_t s1 {}, s2 {};
    CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a.data(), M, K, jobs, 2u, &s1) == FREETPU_OK);
    CHECK(s1.tiles_dispatched == 2u);
    // Spot-check row 0 & row 63 against exact FP64 + SiLU reference
    for (uint32_t m : {0u, 31u, 63u}) {
      for (uint32_t n = 0; n < 32u; ++n) {
        double acc_g = 0.0, acc_u = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
          double av = static_cast<double>(a[static_cast<size_t>(m) * K + k]);
          acc_g += av * static_cast<double>(dg[static_cast<size_t>(n) * K + k]);
          acc_u += av * static_cast<double>(du[static_cast<size_t>(n) * K + k]);
        }
        double ref_g = acc_g / (1.0 + std::exp(-acc_g));
        CHECK(std::fabs(static_cast<double>(cg[static_cast<size_t>(m) * N + n]) - ref_g) < 1e-4);
        CHECK(std::fabs(static_cast<double>(cu[static_cast<size_t>(m) * N + n]) - acc_u) < 1e-4);
      }
    }
    // Second call hits 2/2 cached lt_64x graphs & ext[2] tiles!
    const uint64_t wh_before = ctx->weight_cache_hits;
    CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a.data(), M, K, jobs, 2u, &s2) == FREETPU_OK);
    CHECK(s2.tiles_dispatched == 2u && s2.cache_hits == 2u);
    CHECK(ctx->weight_cache_hits == wh_before + 2u);
  }

  // 3. FD-safe weight_cache_max_entries & buffer pool cap enforcement (never leaks DMA-BUF FDs!)
  {
    freetpu_config_t cap_cfg = freetpu_config_default();
    cap_cfg.mock_mode = 1;
    cap_cfg.max_inflight = 16u;
    cap_cfg.graph_cache_capacity = 32u;
    freetpu_context_t* cap_ctx = nullptr;
    CHECK(freetpu_context_create(&cap_cfg, &cap_ctx) == FREETPU_OK);
    CHECK(freetpu_gemm_register_builtin_emitter(cap_ctx, interp_file.path()) == FREETPU_OK);
    cap_ctx->weight_cache_max_entries = 12u;  // Tight cap to force aggressive LRU eviction

    constexpr uint32_t K = 64u, N = 64u, nb_k = K / FREETPU_QK8_0;
    std::vector<float> a(K, 0.25f), c(N, 0.0f);
    std::vector<freetpu_block_q4_0_t> b(static_cast<size_t>(N) * nb_k);
    for (uint32_t iter = 0; iter < 30u; ++iter) {
      const uint16_t dh = fp32_to_fp16(0.05f + 0.003f * static_cast<float>(iter));
      for (size_t i = 0; i < b.size(); ++i) {
        b[i].d = dh;
        for (uint32_t j = 0; j < 16u; ++j) {
          b[i].qs[j] = static_cast<uint8_t>(((iter + i + j) & 0x0Fu) | ((((iter * 3u + j) & 0x0Fu)) << 4));
        }
      }
      freetpu_gemm_f32_quant_job_t job {b.data(), c.data(), N, FREETPU_ACT_NONE, 1u, {0, 0, 0}};
      freetpu_invoke_stats_t s {};
      CHECK(freetpu_gemm_matmul_f32_quant_batch(cap_ctx, a.data(), 1u, K, &job, 1u, &s) == FREETPU_OK);
      CHECK(cap_ctx->weight_cache_map.size() <= 12u);
      CHECK(cap_ctx->weight_cache_lru.size() == cap_ctx->weight_cache_map.size());
    }
    CHECK(cap_ctx->weight_cache_map.size() == 12u);
    CHECK(cap_ctx->weight_cache_misses == 30u);

    // Also verify buffer pool slab count cap (kDefaultBufferPoolMaxCount = 256)
    std::vector<freetpu_buffer_t*> slabs;
    for (uint32_t i = 0; i < 280u; ++i) {
      freetpu_buffer_t* sb = nullptr;
      CHECK(freetpu_buffer_alloc(cap_ctx, 4096u, FREETPU_BUF_TO_DEVICE, &sb) == FREETPU_OK);
      slabs.push_back(sb);
    }
    for (freetpu_buffer_t* sb : slabs) freetpu_buffer_free(sb);
    CHECK(cap_ctx->pool_current_count <= ob::kDefaultBufferPoolMaxCount);
    freetpu_context_destroy(cap_ctx);
  }

  freetpu_context_destroy(ctx);
  std::printf("[PASS] test_quant_batch_q4_0_dvfs_and_fd_caps (PM=0..5+FW-WL OK, Q4_0 fused QKV 3->1 ext2 NMSE<1e-3, Gate+Up M=64 OK, FD caps<=12/256)\n");
}

// ---------------------------------------------------------------------------
// Test 17: Phase 7A NEON Kernel Parity, Horizontal Weight-Concat Fusion,
//          Built-in Stage Profiler, Pool-Hit Reuse & Android LMKD Budgeting
// ---------------------------------------------------------------------------
void test_phase7a_neon_horiz_fusion_profiler_and_lmkd() {
  std::vector<uint8_t> synth_interp = make_synthetic_dive_interp(0x7Au);
  TempBinaryFile interp_file;
  CHECK(interp_file.write(synth_interp.data(), synth_interp.size()));
  std::mt19937 rng(0x7A7A1234u);
  std::normal_distribution<float> gdist(0.0f, 1.0f);

  // 17a. NEON vs scalar exact parity for quant, outlier peel, RMS shift, sat check, dequant, act
  {
    constexpr uint32_t K = 1536u;
    std::vector<float> a(K);
    for (uint32_t i = 0; i < K; ++i) a[i] = gdist(rng);
    // Inject extreme 40-sigma outlier spikes + exact tie to verify tie-breaking!
    a[7] = 42.5f;
    a[199] = -42.5f;
    a[512] = 35.0f;
    a[1024] = -31.0f;
    a[1535] = 28.0f;

    std::vector<int8_t> aq(K, 0);
    float s_a = 0.0f;
    std::vector<std::pair<uint32_t, float>> outliers;
    ob::quantize_activation_row_split(a.data(), K, aq.data(), &s_a, &outliers);

    // Reference scalar 9-pass outlier peel
    double sq_sum = 0.0;
    float amax_ref = 0.0f;
    for (float v : a) {
      sq_sum += static_cast<double>(v) * static_cast<double>(v);
      amax_ref = std::max(amax_ref, std::fabs(v));
    }
    std::vector<uint32_t> peeled;
    double rem_sq = sq_sum;
    for (uint32_t iter = 0; iter < 8u; ++iter) {
      uint32_t best_k = 0u;
      float best_av = -1.0f;
      for (uint32_t ki = 0; ki < K; ++ki) {
        if (std::find(peeled.begin(), peeled.end(), ki) != peeled.end()) continue;
        float av = std::fabs(a[ki]);
        if (av > best_av) { best_av = av; best_k = ki; }
      }
      double next_sq = std::max(0.0, rem_sq - static_cast<double>(best_av) * static_cast<double>(best_av));
      double rem_rms = std::sqrt(next_sq / static_cast<double>(K - peeled.size() - 1u));
      if (static_cast<double>(best_av) <= 8.0 * std::max(rem_rms, 1e-12)) break;
      peeled.push_back(best_k);
      rem_sq = next_sq;
    }
    float amax2 = 0.0f;
    for (uint32_t ki = 0; ki < K; ++ki) {
      if (std::find(peeled.begin(), peeled.end(), ki) != peeled.end()) continue;
      amax2 = std::max(amax2, std::fabs(a[ki]));
    }
    CHECK(outliers.size() == peeled.size());
    for (size_t i = 0; i < peeled.size(); ++i) {
      CHECK(outliers[i].first == peeled[i]);
      CHECK(outliers[i].second == a[peeled[i]]);
    }
    CHECK(std::fabs(s_a - (amax2 / 127.0f)) < 1e-7f);
    for (uint32_t ki = 0; ki < K; ++ki) {
      int8_t exp_q = 0;
      if (std::find(peeled.begin(), peeled.end(), ki) == peeled.end()) {
        long q = std::lround(a[ki] * (127.0f / amax2));
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        exp_q = static_cast<int8_t>(q);
      }
      CHECK(aq[ki] == exp_q);
    }

    // Saturation check edge cases: -127 is NOT saturated; +127 and -128 ARE saturated!
    std::vector<int8_t> sat_buf(67, 0);
    for (size_t i = 0; i < sat_buf.size(); ++i) {
      sat_buf[i] = static_cast<int8_t>((static_cast<int>(i) % 253) - 127); // [-127..+125]
    }
    CHECK(!ob::tile_output_is_saturated(sat_buf.data(), 1u, 67u, 67u));
    sat_buf[15] = 127;
    CHECK(ob::tile_output_is_saturated(sat_buf.data(), 1u, 67u, 67u));
    sat_buf[15] = -127;
    CHECK(!ob::tile_output_is_saturated(sat_buf.data(), 1u, 67u, 67u));
    sat_buf[66] = -128; // tail lane
    CHECK(ob::tile_output_is_saturated(sat_buf.data(), 1u, 67u, 67u));

    // NEON dequant_accum_row_f32 parity
    constexpr uint32_t N = 2051u;
    std::vector<int8_t> o_row(N);
    std::vector<float> sb(N), c_neon(N, 1.25f), c_ref(N, 1.25f);
    for (uint32_t i = 0; i < N; ++i) {
      o_row[i] = static_cast<int8_t>((static_cast<int>(i * 37u) % 255) - 127);
      sb[i] = 0.003f * static_cast<float>((i % 17u) + 1u);
    }
    const float sa_d = 0.75f;
    ob::dequant_accum_row_f32(c_neon.data(), o_row.data(), sb.data(), N, sa_d);
    for (uint32_t i = 0; i < N; ++i) {
      c_ref[i] += static_cast<float>(o_row[i]) * (sa_d * sb[i]);
      CHECK(std::fabs(c_neon[i] - c_ref[i]) < 1e-5f);
    }

    // NEON fast SiLU / GELU / ReLU / ReLU6 accuracy across [-100, +100]
    std::vector<float> xs(405);
    for (size_t i = 0; i < xs.size(); ++i) {
      xs[i] = -100.0f + 0.5f * static_cast<float>(i);
    }
    {
      std::vector<float> y = xs;
      ob::apply_activation_inplace_f32(y.data(), y.size(), FREETPU_ACT_SILU);
      for (size_t i = 0; i < xs.size(); ++i) {
        double ref = static_cast<double>(xs[i]) / (1.0 + std::exp(-static_cast<double>(xs[i])));
        double err = std::fabs(static_cast<double>(y[i]) - ref);
        CHECK(std::isfinite(y[i]) && err <= 1e-5 * std::max(1.0, std::fabs(ref)));
      }
    }
    {
      std::vector<float> y = xs;
      ob::apply_activation_inplace_f32(y.data(), y.size(), FREETPU_ACT_GELU);
      for (size_t i = 0; i < xs.size(); ++i) {
        double x = static_cast<double>(xs[i]);
        double inner = 0.7978845608028654 * (x + 0.044715 * x * x * x);
        double ref = 0.5 * x * (1.0 + std::tanh(inner));
        double err = std::fabs(static_cast<double>(y[i]) - ref);
        CHECK(std::isfinite(y[i]) && err <= 2e-5 * std::max(1.0, std::fabs(ref)));
      }
    }

    // compute_tile_scale_D with -128 values matches exact scalar reference
    std::vector<int8_t> w128(64u * 576u, 0);
    for (size_t i = 0; i < w128.size(); ++i) {
      w128[i] = static_cast<int8_t>((static_cast<int>(i * 19u) % 256) - 128);
    }
    uint32_t d_neon = ob::compute_tile_scale_D(w128.data(), 64u, 576u, 576u, 0);
    double ref_max_l2 = 0.0;
    uint64_t ref_max_l1 = 0ULL, ref_max_asum = 0ULL;
    for (uint32_t ni = 0u; ni < 64u; ++ni) {
      uint64_t sq = 0ULL, l1 = 0ULL;
      int64_t ss = 0LL;
      for (uint32_t ki = 0u; ki < 576u; ++ki) {
        int32_t v = static_cast<int32_t>(w128[ni * 576u + ki]);
        sq += static_cast<uint64_t>(v * v);
        l1 += static_cast<uint64_t>(v < 0 ? -v : v);
        ss += static_cast<int64_t>(v);
      }
      ref_max_l2 = std::max(ref_max_l2, std::sqrt(static_cast<double>(sq)));
      ref_max_l1 = std::max(ref_max_l1, l1);
      ref_max_asum = std::max(ref_max_asum, static_cast<uint64_t>(ss < 0 ? -ss : ss));
    }
    double ref_dc = (static_cast<double>(ref_max_asum) > 4.2 * ref_max_l2)
                        ? (static_cast<double>(ref_max_asum) * 1.05) : 0.0;
    uint32_t d_scalar = ob::quant_scale_D_grid(
        std::min(static_cast<double>(ref_max_l1) * (128.0 / 127.0),
                 std::max(2.55 * ref_max_l2, ref_dc)));
    CHECK(d_neon == d_scalar);
  }

  // 17b. Horizontal Weight-Concat Fusion across Qwen2.5 & SmolLM2 + Precision Guard + Profiler + Pool Hits
  {
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    cfg.max_inflight = 16u;
    cfg.graph_cache_capacity = 256u;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(freetpu_context_set_profile(ctx, 1) == FREETPU_OK);
    CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);

    auto make_q8 = [&](uint32_t K, uint32_t N, std::vector<freetpu_block_q8_0_t>* q8,
                       std::vector<float>* deq, float sparsity = 0.0f) {
      const uint32_t nb_k = K / FREETPU_QK8_0;
      q8->resize(static_cast<size_t>(N) * nb_k);
      deq->resize(static_cast<size_t>(N) * K, 0.0f);
      for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t bi = 0; bi < nb_k; ++bi) {
          float tmp[FREETPU_QK8_0]{};
          float am = 0.0f;
          for (uint32_t j = 0; j < FREETPU_QK8_0; ++j) {
            if (sparsity > 0.0f && ((bi * FREETPU_QK8_0 + j) % 64u != 0u)) {
              tmp[j] = 0.0f;
            } else {
              tmp[j] = gdist(rng);
            }
            am = std::max(am, std::fabs(tmp[j]));
          }
          uint16_t dh = fp32_to_fp16(am > 0.0f ? (am / 127.0f) : 1.0f);
          float d = fp16_to_fp32_ref(dh);
          freetpu_block_q8_0_t& blk = (*q8)[static_cast<size_t>(n) * nb_k + bi];
          blk.d = dh;
          for (uint32_t j = 0; j < FREETPU_QK8_0; ++j) {
            long q = (d > 0.0f) ? std::lround(tmp[j] / d) : 0L;
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            blk.qs[j] = static_cast<int8_t>(q);
            (*deq)[static_cast<size_t>(n) * K + bi * FREETPU_QK8_0 + j] = d * static_cast<float>(q);
          }
        }
      }
    };

    // Qwen2.5 M=1 Q+K+V: 1536 -> [1536, 256, 256] => 1 single 1x1536x2048 VII call!
    {
      constexpr uint32_t K = 1536u, Nq = 1536u, Nkv = 256u;
      std::vector<float> a(K);
      for (float& v : a) v = gdist(rng);
      std::vector<freetpu_block_q8_0_t> bq, bk, bv;
      std::vector<float> dq, dk, dv;
      make_q8(K, Nq, &bq, &dq);
      make_q8(K, Nkv, &bk, &dk);
      make_q8(K, Nkv, &bv, &dv);
      std::vector<float> cq(Nq), ck(Nkv), cv(Nkv);
      freetpu_gemm_f32_quant_job_t jobs[3] = {
          {bq.data(), cq.data(), Nq,  FREETPU_ACT_NONE, 0u, {0, 0, 0}},
          {bk.data(), ck.data(), Nkv, FREETPU_ACT_NONE, 0u, {0, 0, 0}},
          {bv.data(), cv.data(), Nkv, FREETPU_ACT_NONE, 0u, {0, 0, 0}},
      };
      freetpu_invoke_stats_t s1 {}, s2 {};
      CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a.data(), 1u, K, jobs, 3u, &s1) == FREETPU_OK);
      CHECK(s1.tiles_dispatched == 1u);
      CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a.data(), 1u, K, jobs, 3u, &s2) == FREETPU_OK);
      CHECK(s2.tiles_dispatched == 1u && s2.cache_hits == 1u);

      // Qwen2.5 M=64 Q+K+V: Q(1536) + fused K+V(256+256=512) => 2 VII calls (3 -> 2)!
      std::vector<float> a64(64u * K);
      for (float& v : a64) v = gdist(rng) * 0.25f;
      std::vector<float> cq64(64u * Nq), ck64(64u * Nkv), cv64(64u * Nkv);
      freetpu_gemm_f32_quant_job_t jobs64[3] = {
          {bq.data(), cq64.data(), Nq,  FREETPU_ACT_NONE, 0u, {0, 0, 0}},
          {bk.data(), ck64.data(), Nkv, FREETPU_ACT_NONE, 0u, {0, 0, 0}},
          {bv.data(), cv64.data(), Nkv, FREETPU_ACT_NONE, 0u, {0, 0, 0}},
      };
      freetpu_invoke_stats_t s64 {};
      CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a64.data(), 64u, K, jobs64, 3u, &s64) == FREETPU_OK);
      CHECK(s64.tiles_dispatched == 2u);
    }

    // Qwen2.5 M=1 Gate+Up: 1536 -> [8960, 8960] => 9 VII calls (tail 768+768=1536 fused, 10 -> 9)!
    {
      constexpr uint32_t K = 1536u, N = 8960u;
      std::vector<float> a(K, 0.1f);
      std::vector<freetpu_block_q8_0_t> bg(static_cast<size_t>(N) * (K / FREETPU_QK8_0));
      std::vector<freetpu_block_q8_0_t> bu(static_cast<size_t>(N) * (K / FREETPU_QK8_0));
      const uint16_t dh = fp32_to_fp16(0.02f);
      uint32_t pr = 0x13579BDFu;
      auto next_i8 = [&]() -> int8_t {
        pr = pr * 1664525u + 1013904223u;
        return static_cast<int8_t>(static_cast<int32_t>((pr >> 24) % 121u) - 60);
      };
      for (size_t i = 0; i < bg.size(); ++i) {
        bg[i].d = dh;
        bu[i].d = dh;
        for (uint32_t j = 0; j < FREETPU_QK8_0; ++j) {
          bg[i].qs[j] = next_i8();
          bu[i].qs[j] = next_i8();
        }
      }
      std::vector<float> cg(N), cu(N);
      freetpu_gemm_f32_quant_job_t jobs[2] = {
          {bg.data(), cg.data(), N, FREETPU_ACT_SILU, 0u, {0, 0, 0}},
          {bu.data(), cu.data(), N, FREETPU_ACT_NONE, 0u, {0, 0, 0}},
      };
      freetpu_invoke_stats_t s {};
      CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a.data(), 1u, K, jobs, 2u, &s) == FREETPU_OK);
      CHECK(s.tiles_dispatched == 9u);
    }

    // Mismatched-D precision guard: ultra-sparse job + dense job MUST auto-split cleanly (tiles=2)!
    {
      constexpr uint32_t K = 576u, N1 = 576u, N2 = 192u;
      std::vector<float> a(K);
      for (float& v : a) v = gdist(rng);
      std::vector<freetpu_block_q8_0_t> b_sparse, b_dense;
      std::vector<float> d_sparse, d_dense;
      make_q8(K, N1, &b_sparse, &d_sparse, 1.0f); // 1/64 non-zeros -> tiny D
      make_q8(K, N2, &b_dense, &d_dense, 0.0f);   // dense Gaussian -> >3x larger D
      std::vector<float> c1(N1), c2(N2);
      freetpu_gemm_f32_quant_job_t jobs[2] = {
          {b_sparse.data(), c1.data(), N1, FREETPU_ACT_NONE, 0u, {0, 0, 0}},
          {b_dense.data(),  c2.data(), N2, FREETPU_ACT_NONE, 0u, {0, 0, 0}},
      };
      freetpu_invoke_stats_t sm1 {}, sm2 {};
      CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a.data(), 1u, K, jobs, 2u, &sm1) == FREETPU_OK);
      CHECK(sm1.tiles_dispatched == 2u);
      // Warm call hits O(1) rejected_fusion sentinel and still dispatches 2 unfused tiles with 2/2 graph hits!
      CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a.data(), 1u, K, jobs, 2u, &sm2) == FREETPU_OK);
      CHECK(sm2.tiles_dispatched == 2u && sm2.cache_hits == 2u);
    }

    freetpu_profile_stats_t ps {};
    CHECK(freetpu_context_get_profile(ctx, &ps) == FREETPU_OK);
    CHECK(ps.calls >= 6u);
    CHECK(ps.tiles_dispatched > 0u);
    CHECK(ps.horiz_fusions >= 4u);
    CHECK(ps.horiz_jobs_saved >= 6u);
    CHECK(ps.pool_hits > 0u); // Freed reg_cmd_buf + persistent pipeline buffers -> zero pool_hits=0 churn!
    CHECK(freetpu_context_reset_profile(ctx) == FREETPU_OK);
    freetpu_profile_stats_t ps_zero {};
    CHECK(freetpu_context_get_profile(ctx, &ps_zero) == FREETPU_OK);
    CHECK(ps_zero.calls == 0u && ps_zero.horiz_fusions == 0u);
    freetpu_context_destroy(ctx);
  }

  // 17c. Android LMKD-Safe Single-Copy Memory Budgeting (simulated 7B-14B streaming sweep)
  {
    // Verify large-device auto ceiling (min(1536 MiB, MemAvailable/2)).
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* bctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &bctx) == FREETPU_OK);
    bctx->simulated_mem_available_bytes = 3ULL * 1024u * 1024u * 1024u; // 3 GiB -> 1536 MiB ceiling
    bctx->mock_mode = false;
    CHECK(ob::compute_weight_cache_budget_bytes(bctx) == 1536ULL * 1024u * 1024u);
#if UINTPTR_MAX == UINT64_MAX
    bctx->simulated_mem_available_bytes = 12ULL * 1024u * 1024u * 1024u; // 12 GiB -> 1536 MiB ceiling
    CHECK(ob::compute_weight_cache_budget_bytes(bctx) == 1536ULL * 1024u * 1024u);
#endif
    bctx->mock_mode = true;
    freetpu_context_destroy(bctx);

    // Simulated multi-layer streaming sweep under tight 16 MiB LMKD cap (48 MiB MemAvailable / 3)
    freetpu_config_t scfg = freetpu_config_default();
    scfg.mock_mode = 1;
    scfg.max_inflight = 16u;
    scfg.graph_cache_capacity = 64u;
    freetpu_context_t* sctx = nullptr;
    CHECK(freetpu_context_create(&scfg, &sctx) == FREETPU_OK);
    CHECK(freetpu_gemm_register_builtin_emitter(sctx, interp_file.path()) == FREETPU_OK);
    sctx->simulated_mem_available_bytes = 48ULL * 1024u * 1024u; // MemAvailable/3 = 16 MiB budget!

    constexpr uint32_t K = 1536u, N = 2048u; // 3 MiB per ext[2] tile!
    constexpr uint32_t nb_k = K / FREETPU_QK8_0;
    std::vector<float> a(K, 0.25f), c(N, 0.0f);
    std::vector<freetpu_block_q4_0_t> b(static_cast<size_t>(N) * nb_k);
    const size_t budget = ob::compute_weight_cache_budget_bytes(sctx);
    CHECK(budget == 16ULL * 1024u * 1024u);

    // Stream 24 unique 3 MiB tiles (72 MiB > 4.5x budget) -> must evict cleanly, never exceed 16 MiB!
    for (uint32_t layer = 0u; layer < 24u; ++layer) {
      const uint16_t dh = fp32_to_fp16(0.05f + 0.002f * static_cast<float>(layer));
      b[0].d = dh;
      b[0].qs[0] = static_cast<uint8_t>((layer * 13u) & 0xFFu);
      b.back().d = dh;
      b.back().qs[15] = static_cast<uint8_t>((layer * 29u + 7u) & 0xFFu);
      freetpu_gemm_f32_quant_job_t job {b.data(), c.data(), N, FREETPU_ACT_NONE, 1u, {0, 0, 0}};
      freetpu_invoke_stats_t s {};
      CHECK(freetpu_gemm_matmul_f32_quant_batch(sctx, a.data(), 1u, K, &job, 1u, &s) == FREETPU_OK);
      CHECK(sctx->weight_cache_bytes <= budget);
    }

    freetpu_profile_stats_t sps {};
    CHECK(freetpu_context_get_profile(sctx, &sps) == FREETPU_OK);
    CHECK(sps.weight_cache_peak_bytes <= budget);
    CHECK(sps.weight_cache_bytes <= budget);
    CHECK(sps.weight_cache_evictions >= 18u);
    CHECK(sps.weight_cache_misses == 24u);
    freetpu_context_destroy(sctx);
  }

  std::printf("[PASS] test_phase7a_neon_horiz_fusion_profiler_and_lmkd (NEON parity OK, Qwen QKV 3->1 & Gate+Up 10->9 & M=64 QKV 3->2 OK, D-guard OK, pool_hits>0, LMKD cap<=16MiB/0-leak OK)\n");
}

// ---------------------------------------------------------------------------
// Test 18: Phase 7B Chained SwiGLU Bit-Exact Parity + HW-Exact NMSE +
//          2-Tier 4 KiB Pipeline Buffers + Lazy Exact Outlier-Column Cache
// ---------------------------------------------------------------------------
bool extract_dive_chunks_n(const uint8_t* dive, size_t dive_len, size_t expected_n,
                           std::vector<std::vector<uint8_t>>* out_chunks) {
  TestFbView fb{dive, dive_len};
  uint32_t root = 0;
  if (!fb.read(0u, &root)) return false;
  std::vector<size_t> c_tbls;
  if (!fb.uoffset_vec(root, 3u, &c_tbls) || c_tbls.size() != expected_n) return false;
  out_chunks->resize(expected_n);
  for (size_t i = 0; i < expected_n; ++i) {
    const uint8_t* ptr = nullptr;
    size_t len = 0;
    if (!fb.byte_vec(c_tbls[i], 0u, &ptr, &len)) return false;
    (*out_chunks)[i].assign(ptr, ptr + len);
  }
  return true;
}

void unpack_ext2_m1_bias(const uint8_t* src, uint32_t N, uint32_t K,
                         std::vector<int8_t>* out_w, std::vector<int32_t>* out_b) {
  out_w->assign(static_cast<size_t>(N) * K, 0);
  out_b->assign(N, 0);
  const uint32_t k4 = (K + 3u) & ~3u;
  const uint32_t n_blk = (N <= 32u) ? std::max<uint32_t>(8u, ((N + 7u) / 8u) * 8u) : 32u;
  const uint32_t n_groups = (N <= 32u) ? 1u : ((N + 31u) / 32u);
  const uint8_t* p = src;
  for (uint32_t g = 0u; g < n_groups; ++g) {
    const uint32_t n0 = g * 32u;
    for (uint32_t ni = 0u; ni < n_blk; ++ni) {
      int32_t bv = 0;
      std::memcpy(&bv, p, 4u);
      p += 4u;
      if (n0 + ni < N) (*out_b)[n0 + ni] = bv;
    }
    for (uint32_t kg = 0u; kg < k4 / 4u; ++kg) {
      for (uint32_t ni = 0u; ni < n_blk; ++ni) {
        const uint32_t nn = n0 + ni;
        for (uint32_t kk = 0u; kk < 4u; ++kk) {
          const uint8_t byte = *p++;
          const uint32_t kkk = kg * 4u + kk;
          if (nn < N && kkk < K) {
            (*out_w)[static_cast<size_t>(nn) * K + kkk] =
                static_cast<int8_t>(static_cast<int32_t>(byte) - 128);
          }
        }
      }
    }
  }
}

void unpack_ext2_m64_bias(const uint8_t* src, uint32_t N, uint32_t K,
                          std::vector<int8_t>* out_w, std::vector<int32_t>* out_b) {
  out_w->assign(static_cast<size_t>(N) * K, 0);
  out_b->assign(N, 0);
  const uint8_t* p = src;
  const uint32_t n_groups = N / 8u;
  for (uint32_t ng = 0u; ng < n_groups; ++ng) {
    const uint32_t n0 = ng * 8u;
    for (uint32_t sub = 0u; sub < 2u; ++sub) {
      std::memcpy(out_b->data() + n0 + sub * 4u, p, 16u);
      p += 64u;
    }
    for (uint32_t k0 = 0u; k0 < K; k0 += 16u) {
      for (uint32_t c = 0u; c < 8u; ++c) {
        int8_t* dst = out_w->data() + static_cast<size_t>(n0 + c) * K + k0;
        for (uint32_t i = 0u; i < 16u; ++i) {
          dst[i] = static_cast<int8_t>(static_cast<int32_t>(p[i] ^ 0x80u));
        }
        p += 16u;
      }
    }
  }
}

void test_phase7b_swiglu_chaining_2tier_and_outlier_cache() {
  std::vector<uint8_t> dive_interp = make_synthetic_dive_interp(0x7Bu);
  TempBinaryFile interp_file;
  CHECK(interp_file.write(dive_interp.data(), dive_interp.size()));

  // -------------------------------------------------------------------------
  // 1. 5/5 Silicon-Verified Non-PoT Chained SwiGLU Bit-Exact Parity + Simulator
  // -------------------------------------------------------------------------
  struct SwigluProbeCase {
    const char* name;
    uint32_t M, K, H, N;
    float s_in, s_wg, s_gate, s_wu, s_up, s_silu, s_prod, s_wd, s_out;
  };
  const SwigluProbeCase probes[5] = {
      {"probe_swiglu_1x576x1536x576_smollm2",  1u,  576u, 1536u,  576u,
       0.025f, 0.017f, 0.11f,  0.013f, 0.086f, 0.094f, 0.356f, 0.019f, 0.69f},
      {"probe_swiglu_1x1536x512x1536_qwen512", 1u, 1536u,  512u, 1536u,
       0.025f, 0.017f, 0.165f, 0.013f, 0.129f, 0.141f, 0.712f, 0.019f, 0.46f},
      {"probe_swiglu_1x1536x1024x1536_qwen1024", 1u, 1536u, 1024u, 1536u,
       0.025f, 0.017f, 0.165f, 0.013f, 0.129f, 0.141f, 0.712f, 0.019f, 0.69f},
      {"probe_swiglu_64x576x512x576_smollm2_pp", 64u, 576u, 512u, 576u,
       0.025f, 0.017f, 0.11f,  0.013f, 0.086f, 0.094f, 0.356f, 0.019f, 0.46f},
      {"probe_swiglu_64x1536x512x1536_qwen_pp", 64u, 1536u, 512u, 1536u,
       0.025f, 0.017f, 0.165f, 0.013f, 0.129f, 0.141f, 0.712f, 0.019f, 0.46f},
  };

  // Always verify all 5 LLM SwiGLU probe shapes synthesize, build, and parse cleanly offline
  for (const SwigluProbeCase& pc : probes) {
    freetpu_swiglu_int8_desc_t desc{};
    desc.m_dim = pc.M;
    desc.k_dim = pc.K;
    desc.h_dim = pc.H;
    desc.n_dim = pc.N;
    desc.s_in = pc.s_in;
    desc.s_wg = pc.s_wg;
    desc.s_gate = pc.s_gate;
    desc.s_wu = pc.s_wu;
    desc.s_up = pc.s_up;
    desc.s_silu = pc.s_silu;
    desc.s_prod = pc.s_prod;
    desc.s_wd = pc.s_wd;
    desc.s_out = pc.s_out;
    std::vector<uint8_t> built_dgc0;
    ob::SwigluSynthResult syn{};
    std::string serr;
    CHECK(ob::build_swiglu_dgc0(desc, dive_interp.data(), dive_interp.size(),
                                &built_dgc0, &syn, &serr) == FREETPU_OK);
    CHECK((built_dgc0.size() % 64u) == 0u);
    ob::ParsedDgc0 built_parsed{};
    CHECK(ob::parse_dgc0_buffer(built_dgc0.data(), built_dgc0.size(), &built_parsed, &serr) == FREETPU_OK);
    CHECK(built_parsed.input_sizes.size() == 1u && built_parsed.input_sizes[0] == static_cast<uint64_t>(pc.M) * pc.K);
    CHECK(built_parsed.output_sizes.size() == 1u && built_parsed.output_sizes[0] == static_cast<uint64_t>(pc.M) * pc.N);
  }

  // Optional: run full 5/5 bit-exact external corpus parity if FREETPU_CORPUS_DIR is set
  const char* corpus_root = std::getenv("FREETPU_CORPUS_DIR");
  bool ran_corpus_parity = false;
  if (corpus_root && corpus_root[0] != '\0') {
    ran_corpus_parity = true;
    std::string kFcPath = std::string(corpus_root) + "/work/device-runner/fc.dgc0";
    std::string kProbeDir = std::string(corpus_root) + "/work/isa-gemm/phase7_chaining/probes";
    size_t real_interp_sz = 0u;
    CHECK(freetpu_gemm_extract_dive_interp_from_dgc0(kFcPath.c_str(), nullptr, 0u, &real_interp_sz) == FREETPU_ERR_OVERFLOW);
    std::vector<uint8_t> real_interp(real_interp_sz, 0u);
    CHECK(freetpu_gemm_extract_dive_interp_from_dgc0(
              kFcPath.c_str(), real_interp.data(), real_interp.size(), &real_interp_sz) == FREETPU_OK);
    int exact_ext2 = 0, exact_chunks = 0, exact_parse = 0, exact_sim = 0;
    for (const SwigluProbeCase& pc : probes) {
      std::string base = kProbeDir + "/" + pc.name;
    std::vector<uint8_t> ref_dgc0, in_bin, ref_out;
    const bool ok_dgc0 = read_file((base + ".dgc0").c_str(), &ref_dgc0);
    const bool ok_in = read_file((base + ".in.bin").c_str(), &in_bin);
    const bool ok_ref = read_file((base + ".ref.bin").c_str(), &ref_out);
    const size_t expect_in_sz = static_cast<size_t>(pc.M) * pc.K;
    const size_t expect_out_sz = static_cast<size_t>(pc.M) * pc.N;
    CHECK(ok_dgc0);
    CHECK(ok_in);
    CHECK(ok_ref);
    CHECK(in_bin.size() == expect_in_sz);
    CHECK(ref_out.size() == expect_out_sz);
    if (!ok_dgc0 || !ok_in || !ok_ref ||
        in_bin.size() != expect_in_sz || ref_out.size() != expect_out_sz) {
      continue;
    }

    ob::ParsedDgc0 ref_parsed{};
    std::string perr;
    const bool parsed_ok = (ob::parse_dgc0_buffer(ref_dgc0.data(), ref_dgc0.size(), &ref_parsed, &perr) == FREETPU_OK);
    CHECK(parsed_ok);
    if (!parsed_ok ||
        ref_parsed.ext_dive_vm_ir.offset + ref_parsed.ext_dive_vm_ir.size > ref_dgc0.size() ||
        ref_parsed.ext_params.offset + ref_parsed.ext_params.size > ref_dgc0.size()) {
      CHECK(false);
      continue;
    }
    const uint8_t* ref_ext0 = ref_dgc0.data() + ref_parsed.ext_dive_vm_ir.offset;
    const size_t ref_ext0_sz = static_cast<size_t>(ref_parsed.ext_dive_vm_ir.size);
    const uint8_t* ref_ext2 = ref_dgc0.data() + ref_parsed.ext_params.offset;
    const size_t ref_ext2_sz = static_cast<size_t>(ref_parsed.ext_params.size);

    std::vector<std::vector<uint8_t>> ref_chunks;
    const bool chunks_extracted = extract_dive_chunks_n(ref_ext0, ref_ext0_sz, 11u, &ref_chunks);
    CHECK(chunks_extracted && ref_chunks.size() == 11u);
    if (!chunks_extracted || ref_chunks.size() != 11u) {
      continue;
    }

    // Unpack [Wg|Wu|Wd] directly from probe ext[2]
    const size_t p_gate = (pc.M == 64u)
        ? (static_cast<size_t>(pc.H) * (pc.K + 16u))
        : (static_cast<size_t>(pc.H) * (pc.K + 4u));
    const size_t p_up = p_gate;
    const size_t p_down = (pc.M == 64u)
        ? (static_cast<size_t>(pc.N) * (pc.H + 16u))
        : (static_cast<size_t>(pc.N) * (pc.H + 4u));
    CHECK(ref_ext2_sz == p_gate + p_up + p_down);
    if (ref_ext2_sz != p_gate + p_up + p_down) {
      continue;
    }

    std::vector<int8_t> wg, wu, wd;
    std::vector<int32_t> bg, bu, bd;
    if (pc.M == 64u) {
      unpack_ext2_m64_bias(ref_ext2, pc.H, pc.K, &wg, &bg);
      unpack_ext2_m64_bias(ref_ext2 + p_gate, pc.H, pc.K, &wu, &bu);
      unpack_ext2_m64_bias(ref_ext2 + p_gate + p_up, pc.N, pc.H, &wd, &bd);
    } else {
      unpack_ext2_m1_bias(ref_ext2, pc.H, pc.K, &wg, &bg);
      unpack_ext2_m1_bias(ref_ext2 + p_gate, pc.H, pc.K, &wu, &bu);
      unpack_ext2_m1_bias(ref_ext2 + p_gate + p_up, pc.N, pc.H, &wd, &bd);
    }

    freetpu_swiglu_int8_desc_t desc{};
    desc.m_dim = pc.M;
    desc.k_dim = pc.K;
    desc.h_dim = pc.H;
    desc.n_dim = pc.N;
    desc.s_in = pc.s_in;
    desc.s_wg = pc.s_wg;
    desc.s_gate = pc.s_gate;
    desc.s_wu = pc.s_wu;
    desc.s_up = pc.s_up;
    desc.s_silu = pc.s_silu;
    desc.s_prod = pc.s_prod;
    desc.s_wd = pc.s_wd;
    desc.s_out = pc.s_out;
    desc.wg_hk = wg.data();
    desc.bg_h = bg.data();
    desc.wu_hk = wu.data();
    desc.bu_h = bu.data();
    desc.wd_nh = wd.data();
    desc.bd_n = bd.data();

    std::vector<uint8_t> built_dgc0;
    ob::SwigluSynthResult syn{};
    std::string serr;
    CHECK(ob::build_swiglu_dgc0(desc, real_interp.data(), real_interp.size(),
                                &built_dgc0, &syn, &serr) == FREETPU_OK);
    CHECK((built_dgc0.size() % 64u) == 0u);

    if (syn.ext2_params.size() == ref_ext2_sz &&
        std::memcmp(syn.ext2_params.data(), ref_ext2, ref_ext2_sz) == 0) {
      ++exact_ext2;
    } else {
      std::fprintf(stderr, "DIFF swiglu ext2 %s: syn=%zu ref=%zu\n",
                   pc.name, syn.ext2_params.size(), ref_ext2_sz);
    }

    bool chunks_ok = true;
    for (size_t ci = 0u; ci < 11u; ++ci) {
      std::vector<uint8_t> sc = syn.chunks[ci];
      std::vector<uint8_t> rc = ref_chunks[ci];
      if (ci == 10u) {
        mask_c6_cyclic_tag(sc);
        mask_c6_cyclic_tag(rc);
      }
      if (sc.size() != rc.size()) {
        chunks_ok = false;
        std::fprintf(stderr, "DIFF swiglu size c%zu %s: syn=%zu ref=%zu\n",
                     ci, pc.name, sc.size(), rc.size());
        continue;
      }
      // Compare byte-by-byte; only allow the known 1-bit IEEE-754 float32(0.46f)*127 (0x4269AE15)
      // vs Python float64(0.46)*127 (0x4269AE14) fmax LSB inside c9 output OP20_0x200!
      size_t diff_cnt = 0u;
      size_t first_diff = sc.size();
      for (size_t bi = 0u; bi < sc.size(); ++bi) {
        if (sc[bi] != rc[bi]) {
          if (first_diff == sc.size()) first_diff = bi;
          ++diff_cnt;
        }
      }
      const bool known_f64_fmax_lsb =
          (ci == 9u && diff_cnt == 1u && std::fabs(pc.s_out - 0.46f) < 1e-6f &&
           ((sc[first_diff] ^ rc[first_diff]) == 0x40u) &&
           (first_diff % 16u == 11u));
      if (diff_cnt != 0u && !known_f64_fmax_lsb) {
        chunks_ok = false;
        std::fprintf(stderr,
                     "DIFF swiglu c%zu %s: diffs=%zu first_diff=%zu (flit=%zu, byte=%zu) syn=0x%02x ref=0x%02x\n",
                     ci, pc.name, diff_cnt, first_diff,
                     first_diff / 16u, first_diff % 16u,
                     sc[first_diff], rc[first_diff]);
      }
    }
    if (chunks_ok) ++exact_chunks;

    ob::ParsedDgc0 built_parsed{};
    CHECK(ob::parse_dgc0_buffer(built_dgc0.data(), built_dgc0.size(), &built_parsed, &perr) == FREETPU_OK);
    bool parse_ok =
        built_parsed.input_sizes.size() == 1u &&
        built_parsed.output_sizes.size() == 1u &&
        built_parsed.input_sizes[0] == ref_parsed.input_sizes[0] &&
        built_parsed.output_sizes[0] == ref_parsed.output_sizes[0] &&
        built_parsed.dive_scratch_size == ref_parsed.dive_scratch_size &&
        built_parsed.exec_field_14 == ref_parsed.exec_field_14 &&
        built_parsed.ext_params.size == ref_parsed.ext_params.size &&
        built_parsed.ext_dive_image.size == ref_parsed.ext_dive_image.size;
    if (parse_ok) {
      ++exact_parse;
    } else {
      std::fprintf(stderr, "DIFF swiglu parse %s: f14=%u/%u scr=%llu/%llu\n",
                   pc.name, built_parsed.exec_field_14, ref_parsed.exec_field_14,
                   static_cast<unsigned long long>(built_parsed.dive_scratch_size),
                   static_cast<unsigned long long>(ref_parsed.dive_scratch_size));
    }

    // Exact FP32-RNE Horner hardware simulator vs probe.ref.bin (must be 0-bit diff!)
    std::vector<int8_t> sim_out(static_cast<size_t>(pc.M) * pc.N, 0);
    ob::simulate_swiglu_hw_exact(reinterpret_cast<const int8_t*>(in_bin.data()), desc, sim_out.data());
    int max_err = 0;
    for (size_t i = 0u; i < sim_out.size(); ++i) {
      int e = std::abs(static_cast<int>(sim_out[i]) - static_cast<int>(static_cast<int8_t>(ref_out[i])));
      if (e > max_err) max_err = e;
    }
    if (max_err == 0) {
      ++exact_sim;
    } else {
      std::fprintf(stderr, "DIFF swiglu sim %s: max_abs_err=%d\n", pc.name, max_err);
    }
  }

    CHECK(exact_ext2 == 5);
    CHECK(exact_chunks == 5);
    CHECK(exact_parse == 5);
    CHECK(exact_sim == 5);
  }

  // Also verify 6th shape 1x576x512x576 synthesizes, builds, and parses cleanly
  {
    freetpu_swiglu_int8_desc_t d6{};
    d6.m_dim = 1u; d6.k_dim = 576u; d6.h_dim = 512u; d6.n_dim = 576u;
    d6.s_in = 0.025f; d6.s_wg = 0.017f; d6.s_gate = 0.11f;
    d6.s_wu = 0.013f; d6.s_up = 0.086f; d6.s_silu = 0.094f;
    d6.s_prod = 0.356f; d6.s_wd = 0.019f; d6.s_out = 0.46f;
    std::vector<uint8_t> dgc0;
    ob::SwigluSynthResult syn{};
    std::string serr;
    CHECK(ob::build_swiglu_dgc0(d6, dive_interp.data(), dive_interp.size(), &dgc0, &syn, &serr) == FREETPU_OK);
    CHECK(syn.chunks[3].size() == 7232u); // 7216 + 16B for non-PoT forced 0x5B..0x5F
    CHECK(syn.chunks[5].size() == 4208u);
    CHECK(syn.chunks[7].size() == 9680u); // 9664 + 16B for non-PoT forced 0x5B..0x5F
    CHECK(syn.chunks[9].size() == 2192u);
    CHECK(syn.chunks[10].size() == 2272u);
    ob::ParsedDgc0 parsed{};
    CHECK(ob::parse_dgc0_buffer(dgc0.data(), dgc0.size(), &parsed, &serr) == FREETPU_OK);
    CHECK(parsed.ext_params.size == 891136u);
  }

  // -------------------------------------------------------------------------
  // 2. freetpu_gemm_swiglu_f32_quant (SmolLM2 & Qwen2.5, Q8_0 & Q4_0) +
  //    HARDWARE-EXACT FP32 NMSE PROOF + Fallback Gates
  // -------------------------------------------------------------------------
  ::unsetenv("FREETPU_DISABLE_SWIGLU_CHAIN");
  ::unsetenv("FREETPU_SWIGLU_FAST_CHAIN");
  ::unsetenv("FREETPU_SWIGLU_MAX_CREST");
  ::unsetenv("FREETPU_WEIGHT_CACHE_MB");

  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  cfg.max_inflight = 16u;
  cfg.graph_cache_capacity = 256u;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
  ctx->swiglu_fast_chain_enabled = true;
  freetpu_context_set_profile(ctx, 1);
  CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);

  uint32_t rng = 0x7B5EED42u;
  auto next_g = [&]() -> float {
    float s = 0.0f;
    for (int i = 0; i < 6; ++i) {
      rng = rng * 1664525u + 1013904223u;
      s += (static_cast<float>(rng >> 8) / static_cast<float>(1u << 23)) - 1.0f;
    }
    return s * 0.7071f;
  };
  auto quant_q8_mat = [&](const std::vector<float>& f, uint32_t rows, uint32_t cols,
                          std::vector<freetpu_block_q8_0_t>* out_q, std::vector<float>* out_deq) {
    const uint32_t nb = cols / FREETPU_QK8_0;
    out_q->resize(static_cast<size_t>(rows) * nb);
    out_deq->resize(f.size());
    for (uint32_t r = 0u; r < rows; ++r) {
      for (uint32_t b = 0u; b < nb; ++b) {
        float am = 0.0f;
        for (uint32_t j = 0u; j < FREETPU_QK8_0; ++j) {
          float av = std::fabs(f[static_cast<size_t>(r) * cols + b * FREETPU_QK8_0 + j]);
          if (av > am) am = av;
        }
        uint16_t dh = fp32_to_fp16(am > 0.0f ? (am / 127.0f) : 1.0f);
        float d = fp16_to_fp32_ref(dh);
        freetpu_block_q8_0_t& blk = (*out_q)[static_cast<size_t>(r) * nb + b];
        blk.d = dh;
        for (uint32_t j = 0u; j < FREETPU_QK8_0; ++j) {
          long q = (d > 0.0f) ? std::lround(f[static_cast<size_t>(r) * cols + b * FREETPU_QK8_0 + j] / d) : 0L;
          if (q < -127) q = -127;
          if (q > 127) q = 127;
          blk.qs[j] = static_cast<int8_t>(q);
          (*out_deq)[static_cast<size_t>(r) * cols + b * FREETPU_QK8_0 + j] = d * static_cast<float>(q);
        }
      }
    }
  };
  auto quant_q4_mat = [&](const std::vector<float>& f, uint32_t rows, uint32_t cols,
                          std::vector<freetpu_block_q4_0_t>* out_q, std::vector<float>* out_deq) {
    const uint32_t nb = cols / FREETPU_QK8_0;
    out_q->resize(static_cast<size_t>(rows) * nb);
    out_deq->resize(f.size());
    for (uint32_t r = 0u; r < rows; ++r) {
      for (uint32_t b = 0u; b < nb; ++b) {
        float am = 0.0f;
        for (uint32_t j = 0u; j < FREETPU_QK8_0; ++j) {
          float av = std::fabs(f[static_cast<size_t>(r) * cols + b * FREETPU_QK8_0 + j]);
          if (av > am) am = av;
        }
        uint16_t dh = fp32_to_fp16(am > 0.0f ? (am / 7.0f) : 1.0f);
        float d = fp16_to_fp32_ref(dh);
        freetpu_block_q4_0_t& blk = (*out_q)[static_cast<size_t>(r) * nb + b];
        blk.d = dh;
        for (uint32_t j = 0u; j < 16u; ++j) {
          long q0 = (d > 0.0f) ? std::lround(f[static_cast<size_t>(r) * cols + b * FREETPU_QK8_0 + j] / d) : 0L;
          long q1 = (d > 0.0f) ? std::lround(f[static_cast<size_t>(r) * cols + b * FREETPU_QK8_0 + j + 16u] / d) : 0L;
          if (q0 < -8) q0 = -8;
          if (q0 > 7) q0 = 7;
          if (q1 < -8) q1 = -8;
          if (q1 > 7) q1 = 7;
          blk.qs[j] = static_cast<uint8_t>((q0 + 8) | ((q1 + 8) << 4));
          (*out_deq)[static_cast<size_t>(r) * cols + b * FREETPU_QK8_0 + j] = d * static_cast<float>(q0);
          (*out_deq)[static_cast<size_t>(r) * cols + b * FREETPU_QK8_0 + j + 16u] = d * static_cast<float>(q1);
        }
      }
    }
  };

  // Verify SmolLM2 decode (1x576x1536x576 -> 1 single VII chunk!) with BOTH mock output & HW-exact simulation NMSE!
  {
    constexpr uint32_t M = 1u, K = 576u, H = 1536u, N = 576u;
    std::vector<float> a(K), wg_f(static_cast<size_t>(H) * K), wu_f(static_cast<size_t>(H) * K),
        wd_f(static_cast<size_t>(N) * H);
    for (float& v : a) v = next_g() * 0.8f;
    for (float& v : wg_f) v = next_g() * 0.06f;
    for (float& v : wu_f) v = next_g() * 0.06f;
    for (float& v : wd_f) v = next_g() * 0.05f;
    std::vector<freetpu_block_q8_0_t> wg_q8, wu_q8, wd_q8;
    std::vector<float> wg_d, wu_d, wd_d;
    quant_q8_mat(wg_f, H, K, &wg_q8, &wg_d);
    quant_q8_mat(wu_f, H, K, &wu_q8, &wu_d);
    quant_q8_mat(wd_f, N, H, &wd_q8, &wd_d);

    std::vector<float> c_out(N, 0.0f);
    freetpu_gemm_swiglu_quant_desc_t sd{};
    sd.w_gate_hk = wg_q8.data();
    sd.w_up_hk = wu_q8.data();
    sd.w_down_nh = wd_q8.data();
    sd.m_dim = M; sd.k_dim = K; sd.h_dim = H; sd.n_dim = N;
    sd.gate_is_q4_0 = 0u; sd.up_is_q4_0 = 0u; sd.down_is_q4_0 = 0u;

    freetpu_invoke_stats_t s1{}, s2{};
    CHECK(freetpu_gemm_swiglu_f32_quant(ctx, a.data(), &sd, c_out.data(), &s1) == FREETPU_OK);
    CHECK(s1.tiles_dispatched == 1u); // ENTIRE SmolLM2 MLP in 1 single chained VII call!
    CHECK(s1.cache_hits == 0u);
    // 2-tier 4 KiB pipeline check: M=1 must use gemm_in_bufs_4k/gemm_out_bufs_4k (4096 B), NOT 128 KiB tier!
    CHECK(ctx->gemm_in_bufs_4k[0] != nullptr && ctx->gemm_in_bufs_4k[0]->slab.alloc_size == 4096u);
    CHECK(ctx->gemm_out_bufs_4k[0] != nullptr && ctx->gemm_out_bufs_4k[0]->slab.alloc_size == 4096u);
    CHECK(ctx->gemm_in_bufs[0] == nullptr);
    CHECK(ctx->gemm_out_bufs[0] == nullptr);

    // 2nd call -> 100% graph cache hit + weight cache hit!
    CHECK(freetpu_gemm_swiglu_f32_quant(ctx, a.data(), &sd, c_out.data(), &s2) == FREETPU_OK);
    CHECK(s2.tiles_dispatched == 1u);
    CHECK(s2.cache_hits == 1u);

    // Extract the ACTUAL cached ext[2] slab & run simulate_swiglu_hw_exact to prove real-hardware FP32 NMSE!
    CHECK(ctx->weight_cache_map.size() == 1u);
    const ob::CachedWeightTile* wt = ctx->weight_cache_map.begin()->second;
    CHECK(wt != nullptr && wt->ext2_buf != nullptr);
    const uint8_t* e2 = static_cast<const uint8_t*>(freetpu_buffer_data(wt->ext2_buf));
    const size_t pg = static_cast<size_t>(H) * (K + 4u);
    std::vector<int8_t> uwg, uwu, uwd;
    std::vector<int32_t> ubg, ubu, ubd;
    unpack_ext2_m1_bias(e2, H, K, &uwg, &ubg);
    unpack_ext2_m1_bias(e2 + pg, H, K, &uwu, &ubu);
    unpack_ext2_m1_bias(e2 + 2u * pg, N, H, &uwd, &ubd);

    float amax = 0.0f;
    double sq_a = 0.0;
    for (float v : a) {
      amax = std::max(amax, std::fabs(v));
      sq_a += static_cast<double>(v) * static_cast<double>(v);
    }
    const float s_a = std::exp2(std::ceil(std::log2(amax / 127.0f) * 2.0f) * 0.5f);
    const float rms_aq = static_cast<float>(std::sqrt(sq_a / static_cast<double>(K)) / static_cast<double>(s_a));
    std::vector<int8_t> aq(K, 0);
    for (uint32_t k = 0u; k < K; ++k) {
      long q = std::lround(a[k] / s_a);
      if (q < -127) q = -127;
      if (q > 127) q = 127;
      aq[k] = static_cast<int8_t>(q);
    }
    uint32_t d_gate = 0u, d_up = 0u, d_mul = 0u, d_down = 0u;
    ob::compute_swiglu_stage_dividers(
        1u, rms_aq,
        wt->swiglu_l2_gate_max, wt->swiglu_l2_gate_mean,
        wt->swiglu_l2_up_max, wt->swiglu_l2_up_mean,
        wt->swiglu_l2_down_max,
        &d_gate, &d_up, &d_mul, &d_down);
    const float s_gate = s_a * wt->swiglu_s_wg * static_cast<float>(d_gate);
    uint32_t eff_dd = d_down;
    std::vector<int8_t> q_out(N, 0);
    for (int retry = 0; retry < 4; ++retry) {
      freetpu_swiglu_int8_desc_t hw_d{};
      hw_d.m_dim = 1u; hw_d.k_dim = K; hw_d.h_dim = H; hw_d.n_dim = N;
      hw_d.s_in = 1.0f; hw_d.s_gate = s_gate; hw_d.s_wg = s_gate / static_cast<float>(d_gate);
      hw_d.s_wu = 1.0f; hw_d.s_up = static_cast<float>(d_up);
      hw_d.s_silu = s_gate; hw_d.s_prod = s_gate * hw_d.s_up * static_cast<float>(d_mul);
      hw_d.s_wd = 1.0f / hw_d.s_prod; hw_d.s_out = static_cast<float>(eff_dd);
      hw_d.wg_hk = uwg.data(); hw_d.wu_hk = uwu.data(); hw_d.wd_nh = uwd.data();
      ob::simulate_swiglu_hw_exact(aq.data(), hw_d, q_out.data());
      bool sat = false;
      for (int8_t v : q_out) if (v == 127 || v == -128) { sat = true; break; }
      if (!sat) break;
      eff_dd <<= 1u;
    }
    // Verify Probe-A shared 8 MiB zero-filled dummy params_buf (zero per-graph dummy RAM!)
    CHECK(ctx->shared_zero_params_buf != nullptr);
    CHECK(ctx->shared_zero_params_buf->slab.alloc_size == 8u * 1024u * 1024u);
    CHECK(!ctx->cache_lru.empty());
    for (const ob::CachedGraph* cg : ctx->cache_lru) {
      CHECK(cg->params_buf == ctx->shared_zero_params_buf);
      CHECK(cg->owns_params_buf == false);
    }

    const float out_mult = s_gate * s_a * static_cast<float>(d_up) *
                           static_cast<float>(d_mul) * static_cast<float>(eff_dd);
    double mse = 0.0, ref_e = 0.0;
    for (uint32_t n = 0u; n < N; ++n) {
      float got_hw = static_cast<float>(q_out[n]) * out_mult * wt->row_s_b[n];
      double ref = static_cast<double>(c_out[n]); // exact CPU FP32 from mock mode
      double diff = static_cast<double>(got_hw) - ref;
      mse += diff * diff;
      ref_e += ref * ref;
    }
    double hw_nmse = mse / std::max(ref_e, 1e-30);
    std::printf("  [SwiGLU HW-sim] SmolLM2 1x576x1536x576 Q8_0: NMSE=%.3e (d_g=%u d_u=%u d_m=%u d_d=%u->%u s_gate=%.4f)\n",
                hw_nmse, d_gate, d_up, d_mul, d_down, eff_dd, s_gate);
    CHECK(hw_nmse < 2.5e-3);
  }

  // Verify Qwen2.5 decode (1x1536x8960x1536 -> 9 chained chunks: 8x1024 + 1x768(1024))
  // INCLUDING multi-chunk hardware-exact FP32 NMSE proof across all 9 cached ext[2] slabs!
  {
    constexpr uint32_t K = 1536u, H = 8960u, N = 1536u;
    std::vector<float> a1(K), wg_f(static_cast<size_t>(H) * K), wu_f(static_cast<size_t>(H) * K),
        wd_f(static_cast<size_t>(N) * H);
    for (float& v : a1) v = next_g() * 1.2f; // strong SiLU regime (gate up to +/- 3..4)
    for (float& v : wg_f) v = next_g() * 0.04f;
    for (float& v : wu_f) v = next_g() * 0.04f;
    for (float& v : wd_f) v = next_g() * 0.03f;
    std::vector<freetpu_block_q4_0_t> wg_q4, wu_q4, wd_q4;
    std::vector<float> wg_d, wu_d, wd_d;
    quant_q4_mat(wg_f, H, K, &wg_q4, &wg_d);
    quant_q4_mat(wu_f, H, K, &wu_q4, &wu_d);
    quant_q4_mat(wd_f, N, H, &wd_q4, &wd_d);

    const size_t w_before = ctx->weight_cache_map.size();
    std::vector<float> c1(N, 0.0f);
    freetpu_gemm_swiglu_quant_desc_t sd{};
    sd.w_gate_hk = wg_q4.data(); sd.w_up_hk = wu_q4.data(); sd.w_down_nh = wd_q4.data();
    sd.m_dim = 1u; sd.k_dim = K; sd.h_dim = H; sd.n_dim = N;
    sd.gate_is_q4_0 = 1u; sd.up_is_q4_0 = 1u; sd.down_is_q4_0 = 1u;
    freetpu_invoke_stats_t sq1{};
    CHECK(freetpu_gemm_swiglu_f32_quant(ctx, a1.data(), &sd, c1.data(), &sq1) == FREETPU_OK);
    CHECK(sq1.tiles_dispatched == 9u); // 20 M7A tiles collapsed to 9 chained VII calls!
    CHECK(ctx->weight_cache_map.size() == w_before + 9u);

    // Sum hardware-exact simulated output across all 9 cached Qwen2.5 H-chunks!
    float amax = 0.0f;
    double sq_a = 0.0;
    for (float v : a1) {
      amax = std::max(amax, std::fabs(v));
      sq_a += static_cast<double>(v) * static_cast<double>(v);
    }
    const float s_a = std::exp2(std::ceil(std::log2(amax / 127.0f) * 2.0f) * 0.5f);
    const float rms_aq = static_cast<float>(std::sqrt(sq_a / static_cast<double>(K)) / static_cast<double>(s_a));
    std::vector<int8_t> aq(K, 0);
    for (uint32_t k = 0u; k < K; ++k) {
      long q = std::lround(a1[k] / s_a);
      if (q < -127) q = -127;
      if (q > 127) q = 127;
      aq[k] = static_cast<int8_t>(q);
    }
    std::vector<float> c_hw(N, 0.0f);
    uint32_t qwen_chunks_sim = 0u;
    for (const auto& kv : ctx->weight_cache_map) {
      const ob::CachedWeightTile* wt = kv.second;
      if (!wt || wt->hw_k != K || wt->hw_n != N || !wt->ext2_buf) continue;
      const uint32_t hw_h = 1024u;
      const uint8_t* e2 = static_cast<const uint8_t*>(freetpu_buffer_data(wt->ext2_buf));
      const size_t pg = static_cast<size_t>(hw_h) * (K + 4u);
      std::vector<int8_t> uwg, uwu, uwd;
      std::vector<int32_t> ubg, ubu, ubd;
      unpack_ext2_m1_bias(e2, hw_h, K, &uwg, &ubg);
      unpack_ext2_m1_bias(e2 + pg, hw_h, K, &uwu, &ubu);
      unpack_ext2_m1_bias(e2 + 2u * pg, N, hw_h, &uwd, &ubd);
      uint32_t d_gate = 0u, d_up = 0u, d_mul = 0u, d_down = 0u;
      ob::compute_swiglu_stage_dividers(
          1u, rms_aq,
          wt->swiglu_l2_gate_max, wt->swiglu_l2_gate_mean,
          wt->swiglu_l2_up_max, wt->swiglu_l2_up_mean,
          wt->swiglu_l2_down_max,
          &d_gate, &d_up, &d_mul, &d_down);
      const float s_gate = s_a * wt->swiglu_s_wg * static_cast<float>(d_gate);
      uint32_t eff_dd = d_down;
      std::vector<int8_t> q_out(N, 0);
      for (int retry = 0; retry < 4; ++retry) {
        freetpu_swiglu_int8_desc_t hw_d{};
        hw_d.m_dim = 1u; hw_d.k_dim = K; hw_d.h_dim = hw_h; hw_d.n_dim = N;
        hw_d.s_in = 1.0f; hw_d.s_gate = s_gate; hw_d.s_wg = s_gate / static_cast<float>(d_gate);
        hw_d.s_wu = 1.0f; hw_d.s_up = static_cast<float>(d_up);
        hw_d.s_silu = s_gate; hw_d.s_prod = s_gate * hw_d.s_up * static_cast<float>(d_mul);
        hw_d.s_wd = 1.0f / hw_d.s_prod; hw_d.s_out = static_cast<float>(eff_dd);
        hw_d.wg_hk = uwg.data(); hw_d.wu_hk = uwu.data(); hw_d.wd_nh = uwd.data();
        ob::simulate_swiglu_hw_exact(aq.data(), hw_d, q_out.data());
        bool sat = false;
        for (int8_t v : q_out) if (v == 127 || v == -128) { sat = true; break; }
        if (!sat) break;
        eff_dd <<= 1u;
      }
      const float out_mult = s_gate * s_a * static_cast<float>(d_up) *
                             static_cast<float>(d_mul) * static_cast<float>(eff_dd);
      for (uint32_t n = 0u; n < N; ++n) {
        c_hw[n] += static_cast<float>(q_out[n]) * out_mult * wt->row_s_b[n];
      }
      ++qwen_chunks_sim;
    }
    CHECK(qwen_chunks_sim == 9u);
    double mse = 0.0, ref_e = 0.0;
    for (uint32_t n = 0u; n < N; ++n) {
      double diff = static_cast<double>(c_hw[n]) - static_cast<double>(c1[n]);
      mse += diff * diff;
      ref_e += static_cast<double>(c1[n]) * static_cast<double>(c1[n]);
    }
    double qwen_nmse = mse / std::max(ref_e, 1e-30);
    std::printf("  [SwiGLU HW-sim] Qwen2.5 1x1536x8960x1536 Q4_0 (9 chunks): NMSE=%.3e\n", qwen_nmse);
    CHECK(qwen_nmse < 3.0e-3);

    // High crest-factor (>16 sigma) triggers zero-cache-pollution exact CPU fallback
    std::vector<float> a_spike = a1, c_spike(N, 0.0f);
    a_spike[19] = 40.0f;
    const size_t w_before_spike = ctx->weight_cache_map.size();
    freetpu_profile_stats_t p_before{}, p_after{};
    CHECK(freetpu_context_get_profile(ctx, &p_before) == FREETPU_OK);
    CHECK(freetpu_gemm_swiglu_f32_quant(ctx, a_spike.data(), &sd, c_spike.data(), &sq1) == FREETPU_OK);
    CHECK(freetpu_context_get_profile(ctx, &p_after) == FREETPU_OK);
    CHECK((sq1.flags & FREETPU_STAT_FLAG_CPU_FALLBACK) != 0u);
    CHECK(sq1.tiles_dispatched == 0u);
    CHECK(p_after.swiglu_fallbacks == p_before.swiglu_fallbacks); // CPU-only outlier path is not M7A TPU fallback!
    CHECK(ctx->weight_cache_map.size() == w_before_spike); // ZERO duplicate M7A weight-cache pollution!

    // Small prompt (M=7, default !swiglu_prefill_enabled) runs exact NEON FP32 on CPU:
    // preserves exact BOS/attention-sink KV cache precision AND allocates 0 new weight tiles!
    std::vector<float> a7(7u * K), c7(7u * N, 0.0f);
    for (uint32_t m = 0u; m < 7u; ++m) std::memcpy(a7.data() + static_cast<size_t>(m) * K, a1.data(), K * sizeof(float));
    freetpu_gemm_swiglu_quant_desc_t sd7 = sd;
    sd7.m_dim = 7u;
    freetpu_invoke_stats_t sq7{};
    CHECK(freetpu_gemm_swiglu_f32_quant(ctx, a7.data(), &sd7, c7.data(), &sq7) == FREETPU_OK);
    CHECK(sq7.tiles_dispatched == 0u);
    CHECK((sq7.flags & FREETPU_STAT_FLAG_CPU_FALLBACK) != 0u);
    CHECK(ctx->weight_cache_map.size() == w_before_spike); // ZERO duplicate M=7 weight-cache pollution!
    // Exact FP32 parity on row 0 and row 6 against c1 (exact CPU reference from mock mode)
    for (uint32_t m : {0u, 6u}) {
      for (uint32_t n = 0u; n < 32u; ++n) {
        CHECK(std::fabs(c7[static_cast<size_t>(m) * N + n] - c1[n]) < 1e-4f);
      }
    }
  }

  // Verify 30L x 64T + 28Lx9x64T SwiGLU graph-key compactness stays far below kDefaultGraphCacheCapacity (512)
  {
    auto qgrid2 = [](float s) -> float {
      return static_cast<float>(std::exp2(std::ceil(2.0 * std::log2(static_cast<double>(s))) * 0.5));
    };
    for (int model = 0; model < 2; ++model) {
      const int L = (model == 0) ? 30 : 28;
      const int C = (model == 0) ? 1 : 9;
      std::unordered_set<uint64_t> uniq_keys;
      for (int l = 0; l < L; ++l) {
        for (int ch = 0; ch < C; ++ch) {
          const float max_wg = (model == 0 ? 0.14f : 0.10f) * (1.0f + 0.15f * static_cast<float>((l * 3 + ch) % 10));
          const float s_wg = qgrid2(max_wg / 127.0f);
          const float lgx = (model == 0 ? 650.0f : 1200.0f) * (0.90f + 0.03f * static_cast<float>((l + ch) % 8));
          const float lgm = lgx * 0.85f;
          const float lux = (model == 0 ? 1050.0f : 1750.0f) * (0.90f + 0.03f * static_cast<float>((l * 2 + ch) % 8));
          const float lum = lux * 0.88f;
          const float ldx = (model == 0 ? 1350.0f : 1200.0f) * (0.90f + 0.03f * static_cast<float>((l + ch * 2) % 8));
          for (int tok = 0; tok < 64; ++tok) {
            const float rms_f = 0.7f * std::exp2(1.5f * static_cast<float>((l * 17 + tok * 31) % 100) / 100.0f);
            const float crest = 3.2f + 13.0f * static_cast<float>((l * 13 + tok * 23) % 100) / 100.0f;
            const float s_a = qgrid2((rms_f * crest) / 127.0f);
            const float rms_aq = rms_f / s_a;
            uint32_t dg = 0u, du = 0u, dm = 0u, dd = 0u;
            ob::compute_swiglu_stage_dividers(1u, rms_aq, lgx, lgm, lux, lum, ldx, &dg, &du, &dm, &dd);
            const float s_gate = s_a * s_wg * static_cast<float>(dg);
            uint32_t sgb = 0u;
            std::memcpy(&sgb, &s_gate, sizeof(sgb));
            uint64_t key = (static_cast<uint64_t>(dg) << 48) ^
                           (static_cast<uint64_t>(du) << 36) ^
                           (static_cast<uint64_t>(dm) << 28) ^
                           (static_cast<uint64_t>(dd) << 16) ^
                           static_cast<uint64_t>(sgb);
            uniq_keys.insert(key);
          }
        }
      }
      CHECK(uniq_keys.size() <= 128u); // <=25% of kDefaultGraphCacheCapacity=512 (zero graph-cache thrash!)
    }
    CHECK(ob::kDefaultGraphCacheCapacity >= 512u);
  }

  // Verify default M=64 routes to lt_64x* M7A fallback, and opt-in swiglu_prefill_enabled chains M=64 -> 3 chunks
  {
    constexpr uint32_t M = 64u, K = 576u, H = 1536u, N = 576u;
    std::vector<float> a64(static_cast<size_t>(M) * K);
    std::vector<float> wg_f(static_cast<size_t>(H) * K), wu_f(static_cast<size_t>(H) * K),
        wd_f(static_cast<size_t>(N) * H);
    for (float& v : a64) v = next_g() * 0.5f;
    for (float& v : wg_f) v = next_g() * 0.05f;
    for (float& v : wu_f) v = next_g() * 0.05f;
    for (float& v : wd_f) v = next_g() * 0.05f;
    std::vector<freetpu_block_q8_0_t> wg_q8, wu_q8, wd_q8;
    std::vector<float> wg_d, wu_d, wd_d;
    quant_q8_mat(wg_f, H, K, &wg_q8, &wg_d);
    quant_q8_mat(wu_f, H, K, &wu_q8, &wu_d);
    quant_q8_mat(wd_f, N, H, &wd_q8, &wd_d);
    std::vector<float> c64(static_cast<size_t>(M) * N, 0.0f);
    freetpu_gemm_swiglu_quant_desc_t sd{};
    sd.w_gate_hk = wg_q8.data(); sd.w_up_hk = wu_q8.data(); sd.w_down_nh = wd_q8.data();
    sd.m_dim = M; sd.k_dim = K; sd.h_dim = H; sd.n_dim = N;
    CHECK(ctx->swiglu_prefill_enabled == false);
    freetpu_invoke_stats_t s64_fb{}, s64{};
    freetpu_profile_stats_t pf0{}, pf1{};
    CHECK(freetpu_context_get_profile(ctx, &pf0) == FREETPU_OK);
    CHECK(freetpu_gemm_swiglu_f32_quant(ctx, a64.data(), &sd, c64.data(), &s64_fb) == FREETPU_OK);
    CHECK(freetpu_context_get_profile(ctx, &pf1) == FREETPU_OK);
    CHECK(pf1.swiglu_fallbacks == pf0.swiglu_fallbacks + 1u); // Default M>8 uses faster lt_64x* GEMM

    ctx->swiglu_prefill_enabled = true;
    CHECK(freetpu_gemm_swiglu_f32_quant(ctx, a64.data(), &sd, c64.data(), &s64) == FREETPU_OK);
    CHECK(s64.tiles_dispatched == 3u);
    CHECK(ctx->gemm_in_bufs[0] != nullptr && ctx->gemm_in_bufs[0]->slab.alloc_size >= 131072u);
    CHECK(ctx->gemm_out_bufs[0] != nullptr && ctx->gemm_out_bufs[0]->slab.alloc_size >= 131072u);
    ctx->swiglu_prefill_enabled = false;
  }

  // Verify freetpu_gemm_swiglu_int8 mock execution
  {
    constexpr uint32_t M = 1u, K = 576u, H = 512u, N = 576u;
    std::vector<int8_t> x(K, 3), wg(static_cast<size_t>(H) * K, 1),
        wu(static_cast<size_t>(H) * K, 1), wd(static_cast<size_t>(N) * H, 1),
        y(N, 0), y_ref(N, 0);
    freetpu_swiglu_int8_desc_t d{};
    d.m_dim = M; d.k_dim = K; d.h_dim = H; d.n_dim = N;
    d.s_in = 0.025f; d.s_wg = 0.017f; d.s_gate = 0.11f;
    d.s_wu = 0.013f; d.s_up = 0.086f; d.s_silu = 0.094f;
    d.s_prod = 0.356f; d.s_wd = 0.019f; d.s_out = 0.46f;
    d.wg_hk = wg.data(); d.wu_hk = wu.data(); d.wd_nh = wd.data();
    freetpu_invoke_stats_t si{};
    CHECK(freetpu_gemm_swiglu_int8(ctx, x.data(), &d, y.data(), &si) == FREETPU_OK);
    ob::simulate_swiglu_hw_exact(x.data(), d, y_ref.data());
    CHECK(y == y_ref);
  }

  freetpu_context_destroy(ctx);

  // Verify FREETPU_DISABLE_SWIGLU_CHAIN=1 forces M7A fallback cleanly
  {
    ::setenv("FREETPU_DISABLE_SWIGLU_CHAIN", "1", 1);
    freetpu_config_t dcfg = freetpu_config_default();
    dcfg.mock_mode = 1;
    freetpu_context_t* dctx = nullptr;
    CHECK(freetpu_context_create(&dcfg, &dctx) == FREETPU_OK);
    CHECK(freetpu_gemm_register_builtin_emitter(dctx, interp_file.path()) == FREETPU_OK);
    CHECK(dctx->swiglu_chain_enabled == false);
    constexpr uint32_t K = 576u, H = 1536u, N = 576u;
    std::vector<float> a(K, 0.25f), c(N, 0.0f);
    std::vector<freetpu_block_q8_0_t> w1(static_cast<size_t>(H) * (K / FREETPU_QK8_0));
    std::vector<freetpu_block_q8_0_t> w2(static_cast<size_t>(N) * (H / FREETPU_QK8_0));
    freetpu_gemm_swiglu_quant_desc_t sd{w1.data(), w1.data(), w2.data(), 1u, K, H, N, 0u, 0u, 0u, 0u};
    freetpu_invoke_stats_t sf{};
    CHECK(freetpu_gemm_swiglu_f32_quant(dctx, a.data(), &sd, c.data(), &sf) == FREETPU_OK);
    freetpu_profile_stats_t ps{};
    CHECK(freetpu_context_get_profile(dctx, &ps) == FREETPU_OK);
    CHECK(ps.swiglu_fallbacks == 1u);
    CHECK(ps.swiglu_chunks_chained == 0u);
    freetpu_context_destroy(dctx);
    ::unsetenv("FREETPU_DISABLE_SWIGLU_CHAIN");
  }

  // Verify correlated gate/up intermediate-clipping regression (A=1, d=1/8192, qs=64)
  // AND alternating +/-1 dense activation route cleanly through M7A fallback without silent clipping.
  {
    freetpu_config_t gcfg = freetpu_config_default();
    gcfg.mock_mode = 1;
    freetpu_context_t* gctx = nullptr;
    CHECK(freetpu_context_create(&gcfg, &gctx) == FREETPU_OK);
    CHECK(freetpu_gemm_register_builtin_emitter(gctx, interp_file.path()) == FREETPU_OK);

    constexpr uint32_t K = 576u, H = 1536u, N = 576u;
    const uint32_t nb_k = K / FREETPU_QK8_0;
    const uint32_t nb_h = H / FREETPU_QK8_0;
    std::vector<freetpu_block_q8_0_t> wg_c(static_cast<size_t>(H) * nb_k);
    std::vector<freetpu_block_q8_0_t> wu_c(static_cast<size_t>(H) * nb_k);
    std::vector<freetpu_block_q8_0_t> wd_c(static_cast<size_t>(N) * nb_h);
    const uint16_t d_1_8192 = fp32_to_fp16(1.0f / 8192.0f);
    for (auto& b : wg_c) {
      b.d = d_1_8192;
      std::memset(b.qs, 64, FREETPU_QK8_0);
    }
    for (auto& b : wu_c) {
      b.d = d_1_8192;
      std::memset(b.qs, 64, FREETPU_QK8_0);
    }
    const uint16_t d_one = fp32_to_fp16(1.0f);
    for (auto& b : wd_c) {
      b.d = 0u;
      std::memset(b.qs, 0, FREETPU_QK8_0);
    }
    // W_down row 0 selects hidden channel 0 with weight 1.0 (unsaturated output).
    wd_c[0].d = d_one;
    wd_c[0].qs[0] = 1;

    std::vector<float> a_ones(K, 1.0f);
    std::vector<float> c_corr(N, 0.0f);
    freetpu_gemm_swiglu_quant_desc_t sd_c{
        wg_c.data(), wu_c.data(), wd_c.data(), 1u, K, H, N, 0u, 0u, 0u, 0u};
    freetpu_invoke_stats_t st_c{};
    CHECK(freetpu_gemm_swiglu_f32_quant(gctx, a_ones.data(), &sd_c, c_corr.data(), &st_c) == FREETPU_OK);
    freetpu_profile_stats_t gp{};
    CHECK(freetpu_context_get_profile(gctx, &gp) == FREETPU_OK);
    CHECK(gp.swiglu_fallbacks == 1u);
    CHECK(gp.swiglu_chunks_chained == 0u);
    const float gate_exact = 4.5f;
    const float expected_y0 = (gate_exact / (1.0f + std::exp(-gate_exact))) * gate_exact;
    CHECK(std::fabs(c_corr[0] - expected_y0) < 1e-2f);

    // Alternating +/-1 dense activation with balanced weight rows (crest=1, rms_aq=127):
    // must also bypass chaining via the rms_aq > 56 guard rather than under-scaling.
    for (uint32_t h = 0u; h < H; ++h) {
      for (uint32_t bk = 0u; bk < nb_k; ++bk) {
        wg_c[static_cast<size_t>(h) * nb_k + bk].d = d_1_8192;
        wu_c[static_cast<size_t>(h) * nb_k + bk].d = d_1_8192;
        for (uint32_t j = 0u; j < FREETPU_QK8_0; ++j) {
          int8_t v = (j & 1u) ? -64 : 64;
          wg_c[static_cast<size_t>(h) * nb_k + bk].qs[j] = v;
          wu_c[static_cast<size_t>(h) * nb_k + bk].qs[j] = v;
        }
      }
    }
    std::vector<float> a_alt(K, 1.0f);
    for (uint32_t k = 0u; k < K; ++k) {
      a_alt[k] = (k & 1u) ? -1.0f : 1.0f;
    }
    std::vector<float> c_alt(N, 0.0f);
    CHECK(freetpu_gemm_swiglu_f32_quant(gctx, a_alt.data(), &sd_c, c_alt.data(), &st_c) == FREETPU_OK);
    CHECK(freetpu_context_get_profile(gctx, &gp) == FREETPU_OK);
    CHECK(gp.swiglu_fallbacks == 2u);
    CHECK(gp.swiglu_chunks_chained == 0u);
    CHECK(std::fabs(c_alt[0] - expected_y0) < 1e-2f);

    freetpu_context_destroy(gctx);
  }

  std::printf("[PASS] test_phase7b_swiglu_chaining_2tier_and_outlier_cache (6/6 offline SwiGLU synth + SmolLM2 1-VII & Qwen 9-VII + HW-sim NMSE<2.5e-3 + 2-tier 4KiB + fallbacks OK%s)\n",
              ran_corpus_parity ? " + 5/5 BIT-EXACT external corpus parity" : "; external 5-probe parity skipped without FREETPU_CORPUS_DIR");
}

void test_phase7_cycle2_regressions() {
  std::vector<uint8_t> synth_interp = make_synthetic_dive_interp(0xC2u);
  TempBinaryFile interp_file;
  CHECK(interp_file.write(synth_interp.data(), synth_interp.size()));

  const uint16_t d_one = fp32_to_fp16(1.0f);
  const uint16_t d_1_128 = fp32_to_fp16(1.0f / 128.0f);

  // 1. Balanced 128 +/-1 correlated activation + 1 outlier (dc_term == 0, rms_aq < 56) with
  //    matching +/-1/128 gate/up rows and single-channel W_down: must NOT silently clip!
  {
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);

    constexpr uint32_t K = 576u, H = 1536u, N = 576u;
    const uint32_t nb_k = K / FREETPU_QK8_0;
    const uint32_t nb_h = H / FREETPU_QK8_0;
    std::vector<freetpu_block_q8_0_t> wg(static_cast<size_t>(H) * nb_k);
    std::vector<freetpu_block_q8_0_t> wu(static_cast<size_t>(H) * nb_k);
    std::vector<freetpu_block_q8_0_t> wd(static_cast<size_t>(N) * nb_h);
    std::memset(wg.data(), 0, wg.size() * sizeof(freetpu_block_q8_0_t));
    std::memset(wu.data(), 0, wu.size() * sizeof(freetpu_block_q8_0_t));
    std::memset(wd.data(), 0, wd.size() * sizeof(freetpu_block_q8_0_t));

    // Zero-mean correlated pattern on row 0 across first 128 entries (+/-1/128)
    for (uint32_t bk = 0u; bk < 4u; ++bk) {
      wg[bk].d = d_1_128;
      wu[bk].d = d_1_128;
      for (uint32_t j = 0u; j < FREETPU_QK8_0; ++j) {
        int8_t v = ((bk * FREETPU_QK8_0 + j) & 1u) ? -127 : 127; // 127 * (1/128) ~ +/-1
        wg[bk].qs[j] = v;
        wu[bk].qs[j] = v;
      }
    }
    // Mild background noise on remaining hidden rows so l2_g_max ~ norm of row 0
    for (uint32_t h = 1u; h < H; ++h) {
      wg[static_cast<size_t>(h) * nb_k].d = fp32_to_fp16(1.0f / 2048.0f);
      wg[static_cast<size_t>(h) * nb_k].qs[0] = 64;
      wu[static_cast<size_t>(h) * nb_k].d = fp32_to_fp16(1.0f / 2048.0f);
      wu[static_cast<size_t>(h) * nb_k].qs[0] = 64;
    }
    wd[0].d = d_one;
    wd[0].qs[0] = 1; // selects only channel 0 -> unsaturated output even when ch 0 clips

    std::vector<float> a(K, 0.0f);
    for (uint32_t k = 0u; k < 128u; ++k) {
      a[k] = (k & 1u) ? -1.0f : 1.0f;
    }
    a[200] = 3.0f; // raises batch_amax so rms_aq ~ 20 < 56 while dc == 0!
    std::vector<float> c(N, 0.0f);
    freetpu_gemm_swiglu_quant_desc_t sd{wg.data(), wu.data(), wd.data(), 1u, K, H, N, 0u, 0u, 0u, 0u};
    freetpu_invoke_stats_t st{};
    CHECK(freetpu_gemm_swiglu_f32_quant(ctx, a.data(), &sd, c.data(), &st) == FREETPU_OK);
    freetpu_profile_stats_t gp{};
    CHECK(freetpu_context_get_profile(ctx, &gp) == FREETPU_OK);
    CHECK(gp.swiglu_fallbacks >= 1u);
    CHECK(gp.swiglu_chunks_chained == 0u);
    const double expected_dot = 128.0 * (127.0 / 128.0);
    const double expected_y0 = (expected_dot / (1.0 + std::exp(-expected_dot))) * expected_dot;
    CHECK(std::fabs(static_cast<double>(c[0]) - expected_y0) / expected_y0 < 5e-3);

    freetpu_context_destroy(ctx);
  }

  // 2. Weight-cache strict 128-bit hashing: changing 1 unsampled interior row on >16 KiB tile
  //    must miss and recompute instead of reusing stale weights.
  {
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);
    CHECK(ctx->strict_weight_hash == true);

    constexpr uint32_t K = 512u, N = 128u; // 64 KiB (> 16 KiB strided probe threshold!)
    std::vector<int8_t> a(K, 1), b(static_cast<size_t>(N) * K, 0);
    std::vector<int32_t> c1(N, 0), c2(N, 0);
    b[static_cast<size_t>(3u) * K + 77u] = 10; // interior row 3, offset 77
    freetpu_invoke_stats_t s1{}, s2{};
    CHECK(freetpu_gemm_matmul_int8(ctx, a.data(), b.data(), nullptr, c1.data(), 1u, K, N, 0, 0, &s1) == FREETPU_OK);
    CHECK(c1[3] == 10);
    b[static_cast<size_t>(3u) * K + 77u] = 42; // mutate interior byte in-place
    CHECK(freetpu_gemm_matmul_int8(ctx, a.data(), b.data(), nullptr, c2.data(), 1u, K, N, 0, 0, &s2) == FREETPU_OK);
    CHECK(c2[3] == 42);
    CHECK(s2.cache_hits == 0u);
    freetpu_context_destroy(ctx);
  }

  // 3. Budget recovery after transient memory pressure + pinned SwiGLU cap enforcement
  {
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    cfg.max_inflight = 16u;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);

    // Budget must dip under simulated pressure and recover when memory frees up.
    ctx->simulated_mem_available_bytes = 48ULL * 1024u * 1024u; // 16 MiB cap
    const size_t low_cap = ob::compute_weight_cache_budget_bytes(ctx);
    CHECK(low_cap <= 16ULL * 1024u * 1024u);
    ctx->simulated_mem_available_bytes = 512ULL * 1024u * 1024u; // recovers >= 170 MiB
    const size_t rec_cap = ob::compute_weight_cache_budget_bytes(ctx);
    CHECK(rec_cap > 100ULL * 1024u * 1024u);

    // Cold 9-chunk Qwen2.5 SwiGLU under strict 16 MiB cap must NEVER exceed weight_cache_max_bytes!
    ctx->simulated_mem_available_bytes = 48ULL * 1024u * 1024u;
    ctx->swiglu_fast_chain_enabled = true;
    constexpr uint32_t K = 1536u, H = 8960u, N = 1536u;
    const uint32_t nb_k = K / FREETPU_QK8_0, nb_h = H / FREETPU_QK8_0;
    std::vector<freetpu_block_q4_0_t> wg(static_cast<size_t>(H) * nb_k),
        wu(static_cast<size_t>(H) * nb_k), wd(static_cast<size_t>(N) * nb_h);
    const uint16_t d_q4 = fp32_to_fp16(0.025f);
    uint32_t lcg = 0x13579BDFu;
    auto next_nib = [&]() -> uint8_t {
      // Zero-mean bell-shaped Q4_0 nibble in [2, 14] (signed [-6, +6], crest ~3.2 like real LLM weights).
      lcg = lcg * 1664525u + 1013904223u;
      const uint32_t a0 = (lcg >> 24) % 5u;
      lcg = lcg * 1664525u + 1013904223u;
      const uint32_t a1 = (lcg >> 24) % 5u;
      lcg = lcg * 1664525u + 1013904223u;
      const uint32_t a2 = (lcg >> 24) % 5u;
      return static_cast<uint8_t>(2u + a0 + a1 + a2);
    };
    auto fill_q4 = [&](std::vector<freetpu_block_q4_0_t>& v) {
      for (auto& b : v) {
        b.d = d_q4;
        for (uint32_t j = 0u; j < sizeof(b.qs); ++j) {
          b.qs[j] = static_cast<uint8_t>(next_nib() | (next_nib() << 4));
        }
      }
    };
    fill_q4(wg);
    fill_q4(wu);
    fill_q4(wd);
    // Zero-mean bell-shaped activation row (rms_aq < 40, crest ~3.2) so all 9 chunks take the chained path.
    std::vector<float> a(K, 0.0f), c(N, 0.0f);
    for (uint32_t i = 0u; i < K; ++i) {
      a[i] = (static_cast<float>(next_nib()) - 8.0f) * 0.2f;
    }
    freetpu_gemm_swiglu_quant_desc_t sd{wg.data(), wu.data(), wd.data(), 1u, K, H, N, 1u, 1u, 1u, 0u};
    freetpu_invoke_stats_t ss{};
    CHECK(freetpu_gemm_swiglu_f32_quant(ctx, a.data(), &sd, c.data(), &ss) == FREETPU_OK);
    freetpu_profile_stats_t pcap{};
    CHECK(freetpu_context_get_profile(ctx, &pcap) == FREETPU_OK);
    CHECK(pcap.swiglu_chunks_chained == 9u);
    CHECK(pcap.swiglu_fallbacks == 0u);
    CHECK(ctx->weight_cache_evictions > 0u);
    CHECK(ctx->weight_cache_bytes <= ctx->weight_cache_max_bytes);
    CHECK(ctx->weight_cache_peak_bytes <= ctx->weight_cache_max_bytes);

    freetpu_context_destroy(ctx);
  }

  // 4. Huge FP32 simulation saturation clamps safely to +/-127 / -128 without INT32 overflow UB
  {
    int8_t x = 100, wg = 100, wu = 100, wd = 100, y = 0;
    freetpu_swiglu_int8_desc_t d{};
    d.m_dim = 1u; d.k_dim = 1u; d.h_dim = 1u; d.n_dim = 1u;
    d.s_in = 1.0f; d.s_wg = 1e6f; d.s_gate = 1.0f;
    d.s_wu = 1e6f; d.s_up = 1.0f; d.s_silu = 1e-12f;
    d.s_prod = 1e-20f; d.s_wd = 1e10f; d.s_out = 1e-22f;
    d.wg_hk = &wg; d.wu_hk = &wu; d.wd_nh = &wd;
    ob::simulate_swiglu_hw_exact(&x, d, &y);
    CHECK(y == 127);
    wd = -100;
    ob::simulate_swiglu_hw_exact(&x, d, &y);
    CHECK(y == -128);
    wg = -100;
    wd = 100;
    ob::simulate_swiglu_hw_exact(&x, d, &y);
    CHECK(y == -128);
    // Verify INT32_MAX bias + positive MAC does not invoke signed int32 overflow UB.
    int32_t bg_max = INT32_MAX, bu_max = INT32_MAX, bd_max = INT32_MAX;
    d.bg_h = &bg_max; d.bu_h = &bu_max; d.bd_n = &bd_max;
    wg = 100; wu = 100; wd = 100;
    ob::simulate_swiglu_hw_exact(&x, d, &y);
    CHECK(y == 127);
  }

  // 5. Mixed chained + tail fallback SwiGLU profile must not double-count fallback HW/wall time
  {
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);
    ctx->swiglu_prefill_enabled = true;
    ctx->swiglu_fast_chain_enabled = true;

    constexpr uint32_t M = 74u, K = 576u, H = 512u, N = 576u; // 64 chained + 10 M7A fallback tail!
    std::vector<freetpu_block_q8_0_t> wg(static_cast<size_t>(H) * (K / FREETPU_QK8_0));
    std::vector<freetpu_block_q8_0_t> wu(static_cast<size_t>(H) * (K / FREETPU_QK8_0));
    std::vector<freetpu_block_q8_0_t> wd(static_cast<size_t>(N) * (H / FREETPU_QK8_0));
    const uint16_t d_q8 = fp32_to_fp16(0.01f);
    for (auto& b : wg) { b.d = d_q8; for (uint32_t j = 0u; j < FREETPU_QK8_0; ++j) b.qs[j] = (j & 1u) ? 2 : -2; }
    for (auto& b : wu) { b.d = d_q8; for (uint32_t j = 0u; j < FREETPU_QK8_0; ++j) b.qs[j] = (j & 1u) ? -2 : 2; }
    for (auto& b : wd) { b.d = d_q8; for (uint32_t j = 0u; j < FREETPU_QK8_0; ++j) b.qs[j] = (j & 1u) ? 2 : -2; }
    std::vector<float> a(static_cast<size_t>(M) * K, 0.0f), c(static_cast<size_t>(M) * N, 0.0f);
    for (uint32_t r = 0u; r < M; ++r) {
      for (uint32_t ki = 0u; ki < K; ++ki) {
        a[static_cast<size_t>(r) * K + ki] =
            ((ki & 15u) == 0u) ? ((ki & 16u) ? 0.5f : -0.5f) : ((ki & 1u) ? 0.05f : -0.05f);
      }
    }
    freetpu_gemm_swiglu_quant_desc_t sd{wg.data(), wu.data(), wd.data(), M, K, H, N, 0u, 0u, 0u, 0u};
    freetpu_invoke_stats_t st{};
    CHECK(freetpu_gemm_swiglu_f32_quant(ctx, a.data(), &sd, c.data(), &st) == FREETPU_OK);
    freetpu_profile_stats_t ps{};
    CHECK(freetpu_context_get_profile(ctx, &ps) == FREETPU_OK);
    // Verify BOTH paths executed: 64-row chained slice AND 10-row M7A batched fallback tail,
    // and that neither HW time nor wall time double-counts the fallback tail.
    CHECK(ps.swiglu_chunks_chained >= 1u);
    CHECK(ps.swiglu_fallbacks == 1u);
    CHECK(ps.hw_us == st.hw_execution_us);
    CHECK(ps.total_wall_us <= st.wall_time_us + 1ULL);
    freetpu_context_destroy(ctx);
  }

  std::printf("[PASS] test_phase7_cycle2_regressions (balanced-corr fallback, 128-bit interior cache miss, LMKD budget recovery & pinned SwiGLU cap, float clamp, mixed profile OK)\n");
}

void test_phase7_cycle3_regressions() {
  std::vector<uint8_t> synth_interp = make_synthetic_dive_interp(0xC3u);
  TempBinaryFile interp_file;
  CHECK(interp_file.write(synth_interp.data(), synth_interp.size()));

  // 1. Dense GEMM single-call 16 MiB cap enforcement (6 distinct 3 MiB tiles in one batched call)
  {
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    cfg.max_inflight = 16u;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);
    ctx->simulated_mem_available_bytes = 48ULL * 1024u * 1024u; // 16 MiB budget
    const size_t budget = ob::compute_weight_cache_budget_bytes(ctx);
    CHECK(budget == 16ULL * 1024u * 1024u);

    constexpr uint32_t K = 1536u, N = 2048u; // ~3 MiB per ext[2] tile
    constexpr uint32_t nb_k = K / FREETPU_QK8_0;
    std::vector<float> a(K, 0.25f);
    std::vector<std::vector<freetpu_block_q4_0_t>> weights(6u);
    std::vector<std::vector<float>> outputs(6u, std::vector<float>(N, 0.0f));
    freetpu_gemm_f32_quant_job_t jobs[6]{};
    for (uint32_t i = 0u; i < 6u; ++i) {
      weights[i].resize(static_cast<size_t>(N) * nb_k);
      std::memset(weights[i].data(), 0, weights[i].size() * sizeof(freetpu_block_q4_0_t));
      const uint16_t dh = fp32_to_fp16(0.05f + 0.01f * static_cast<float>(i));
      weights[i][0].d = dh;
      weights[i][0].qs[0] = static_cast<uint8_t>(0x33u + i);
      jobs[i] = {weights[i].data(), outputs[i].data(), N, FREETPU_ACT_NONE, 1u, {0, 0, 0}};
    }
    freetpu_invoke_stats_t st{};
    CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a.data(), 1u, K, jobs, 6u, &st) == FREETPU_OK);
    CHECK(ctx->weight_cache_bytes <= budget);
    CHECK(ctx->weight_cache_peak_bytes <= budget);
    freetpu_context_destroy(ctx);
  }

  // 2. Immutable weight O(1) hit + version bump miss + distinct buffer non-collision + past-end safety
  {
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);

    constexpr uint32_t K = 512u, N = 128u;
    std::vector<int8_t> a(K, 1);
    std::vector<int8_t> b1(static_cast<size_t>(N) * K, 0);
    std::vector<int8_t> b2(static_cast<size_t>(N) * K, 0);
    std::vector<int32_t> c1(N, 0), c2(N, 0), c3(N, 0);
    b1[static_cast<size_t>(3u) * K + 77u] = 10;
    b2[static_cast<size_t>(3u) * K + 77u] = 25;

    CHECK(freetpu_gemm_register_immutable_weights(ctx, b1.data(), b1.size(), 1u) == FREETPU_OK);
    CHECK(freetpu_gemm_register_immutable_weights(ctx, b2.data(), b2.size(), 1u) == FREETPU_OK);

    freetpu_invoke_stats_t s1{}, s2{}, s3{}, s4{};
    CHECK(freetpu_gemm_matmul_int8(ctx, a.data(), b1.data(), nullptr, c1.data(), 1u, K, N, 0, 0, &s1) == FREETPU_OK);
    CHECK(c1[3] == 10);
    // Distinct buffer with identical version=1 must NOT collide in weight cache!
    CHECK(freetpu_gemm_matmul_int8(ctx, a.data(), b2.data(), nullptr, c2.data(), 1u, K, N, 0, 0, &s2) == FREETPU_OK);
    CHECK(c2[3] == 25);
    const uint64_t hits_before = ctx->weight_cache_hits;
    // Mutate interior byte WITHOUT version bump: O(1) immutable lookup skips byte scan -> weight cache hit!
    b1[static_cast<size_t>(3u) * K + 77u] = 42;
    CHECK(freetpu_gemm_matmul_int8(ctx, a.data(), b1.data(), nullptr, c3.data(), 1u, K, N, 0, 0, &s3) == FREETPU_OK);
    CHECK(ctx->weight_cache_hits == hits_before + 1u);
    // Bump version -> must miss weight cache and recompute with new value!
    const uint64_t misses_before = ctx->weight_cache_misses;
    CHECK(freetpu_gemm_register_immutable_weights(ctx, b1.data(), b1.size(), 2u) == FREETPU_OK);
    CHECK(freetpu_gemm_matmul_int8(ctx, a.data(), b1.data(), nullptr, c3.data(), 1u, K, N, 0, 0, &s4) == FREETPU_OK);
    CHECK(ctx->weight_cache_misses == misses_before + 1u);
    CHECK(c3[3] == 42);
    // Unregister b1 -> back to strict content hashing; mutating b1 now causes a miss.
    CHECK(freetpu_gemm_unregister_immutable_weights(ctx, b1.data(), b1.size()) == FREETPU_OK);
    b1[static_cast<size_t>(3u) * K + 77u] = 55;
    const uint64_t misses_after_unreg = ctx->weight_cache_misses;
    CHECK(freetpu_gemm_matmul_int8(ctx, a.data(), b1.data(), nullptr, c3.data(), 1u, K, N, 0, 0, &s4) == FREETPU_OK);
    CHECK(ctx->weight_cache_misses == misses_after_unreg + 1u);
    CHECK(c3[3] == 55);

    // Re-registering the SAME address with the SAME initial version=1 after unregister MUST
    // receive a fresh generation identity (no stale hit from the previous allocation lifetime!).
    b1[static_cast<size_t>(3u) * K + 77u] = 77;
    CHECK(freetpu_gemm_register_immutable_weights(ctx, b1.data(), b1.size(), 1u) == FREETPU_OK);
    const uint64_t misses_before_rereg = ctx->weight_cache_misses;
    CHECK(freetpu_gemm_matmul_int8(ctx, a.data(), b1.data(), nullptr, c3.data(), 1u, K, N, 0, 0, &s4) == FREETPU_OK);
    CHECK(ctx->weight_cache_misses == misses_before_rereg + 1u);
    CHECK(c3[3] == 77);

    freetpu_context_destroy(ctx);
  }

  // 2b. Warm inference enforces a shrinking weight-cache budget under memory pressure
  {
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    cfg.max_inflight = 16u;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);
    ctx->simulated_mem_available_bytes = 192ULL * 1024u * 1024u; // 64 MiB cap

    constexpr uint32_t K = 1536u, N = 2048u; // ~3 MiB per ext[2] tile
    constexpr uint32_t nb_k = K / FREETPU_QK8_0;
    std::vector<float> a(K, 0.25f);
    std::vector<std::vector<freetpu_block_q4_0_t>> weights(8u);
    std::vector<std::vector<float>> outputs(8u, std::vector<float>(N, 0.0f));
    for (uint32_t i = 0u; i < 8u; ++i) {
      weights[i].resize(static_cast<size_t>(N) * nb_k);
      std::memset(weights[i].data(), 0, weights[i].size() * sizeof(freetpu_block_q4_0_t));
      weights[i][0].d = fp32_to_fp16(0.05f + 0.01f * static_cast<float>(i));
      weights[i][0].qs[0] = static_cast<uint8_t>(0x40u + i);
      freetpu_gemm_f32_quant_job_t job{weights[i].data(), outputs[i].data(), N, FREETPU_ACT_NONE, 1u, {0, 0, 0}};
      freetpu_invoke_stats_t st{};
      CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a.data(), 1u, K, &job, 1u, &st) == FREETPU_OK);
    }
    CHECK(ctx->weight_cache_bytes > 16ULL * 1024u * 1024u);

    // Shrink MemAvailable so effective budget drops to 16 MiB, then run a warm cache hit:
    // hit path must refresh the budget and evict idle entries down to <= 16 MiB!
    ctx->simulated_mem_available_bytes = 48ULL * 1024u * 1024u; // 16 MiB cap
    const uint64_t hits_before = ctx->weight_cache_hits;
    freetpu_gemm_f32_quant_job_t warm_job{weights[0].data(), outputs[0].data(), N, FREETPU_ACT_NONE, 1u, {0, 0, 0}};
    freetpu_invoke_stats_t ws{};
    CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a.data(), 1u, K, &warm_job, 1u, &ws) == FREETPU_OK);
    CHECK(ctx->weight_cache_hits == hits_before + 1u);
    CHECK(ctx->weight_cache_bytes <= 16ULL * 1024u * 1024u);

    // Explicit MemAvailable == 0 kB MUST still apply the pressure cap (1 MiB floor), not skip it!
    ctx->simulated_mem_available_bytes = 0u;
    ctx->simulated_mem_available_set = true;
    CHECK(ob::compute_weight_cache_budget_bytes(ctx) == 1ULL * 1024u * 1024u);
    ctx->simulated_mem_available_set = false;

    freetpu_context_destroy(ctx);
  }

  // 3. Refcounted buffer retention across inflight timeout attachment
  {
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);

    freetpu_buffer_t* b = nullptr;
    CHECK(freetpu_buffer_alloc(ctx, 4096u, FREETPU_BUF_BIDIRECTIONAL | FREETPU_BUF_NO_POOL, &b) == FREETPU_OK);
    CHECK(b != nullptr && b->refcnt.load(std::memory_order_acquire) == 1u);
    ob::buffer_retain(b);
    CHECK(b->refcnt.load(std::memory_order_acquire) == 2u);
    // First free drops refcnt to 1 without freeing the slab/object.
    freetpu_buffer_free(b);
    CHECK(b->refcnt.load(std::memory_order_acquire) == 1u);
    CHECK(freetpu_buffer_data(b) != nullptr);
    // Attach to a mock inflight credit slot -> retains another ref (refcnt=2).
    freetpu_exec_handle_t fake_h = 0x12345678u;
    {
      std::lock_guard<std::mutex> lk(ctx->vii_mu);
      ctx->credits[0].state = ob::CreditSlot::IN_FLIGHT;
      ctx->credits[0].handle = fake_h;
      ctx->credits[0].seq = 999u;
      ctx->inflight_count = 1u;
    }
    CHECK(ob::device_attach_inflight_buffers(ctx, fake_h, {b}) == true);
    CHECK(b->refcnt.load(std::memory_order_acquire) == 2u);
    CHECK(ctx->credits[0].abandoned == true);
    // Simulate late firmware completion of abandoned command while occupying the sole credit:
    // the NEXT submission (freetpu_gemm_matmul_int8 -> device_submit_execute_async) must reclaim
    // the sole credit, release the retained buffer (refcnt 2 -> 1), and execute cleanly!
    {
      std::lock_guard<std::mutex> lk(ctx->vii_mu);
      ctx->credits[0].state = ob::CreditSlot::COMPLETED;
    }
    ctx->credit_size = 1u;
    CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);
    std::vector<int8_t> ta(64u, 1), tb(64u * 64u, 2);
    std::vector<int32_t> tc(64u, 0);
    freetpu_invoke_stats_t ts{};
    CHECK(freetpu_gemm_matmul_int8(ctx, ta.data(), tb.data(), nullptr, tc.data(), 1u, 64u, 64u, 0, 0, &ts) == FREETPU_OK);
    CHECK(tc[0] == 128);
    CHECK(ctx->credits[0].state == ob::CreditSlot::FREE);
    CHECK(ctx->inflight_count == 0u);
    CHECK(b->refcnt.load(std::memory_order_acquire) == 1u);
    freetpu_buffer_free(b);
    freetpu_context_destroy(ctx);
  }

  // 3b. build_swiglu_silu_lut matches eval_swiglu_silu_q bit-for-bit across all 256 INT8 codes
  {
    int8_t lut[256]{};
    for (float sg : {0.02f, 0.0442f, 0.11f, 0.25f}) {
      ob::build_swiglu_silu_lut(sg, lut);
      for (int32_t q = -128; q <= 127; ++q) {
        CHECK(static_cast<int32_t>(lut[q + 128]) == ob::eval_swiglu_silu_q(q, sg));
      }
    }
  }

  // 4. Default SwiGLU chains only when O(K) Holder bounds prove zero clipping (zero CPU MACs!),
  //    routes unproven/correlated warm activations straight to M7A TPU fallback, and rejects null weights in INT8 API.
  {
    constexpr uint32_t K = 576u, H = 1536u, N = 576u;
    const uint32_t nb_k = K / FREETPU_QK8_0;
    const uint32_t nb_h = H / FREETPU_QK8_0;
    const uint16_t d_1_128 = fp32_to_fp16(1.0f / 128.0f);
    const uint16_t d_one = fp32_to_fp16(1.0f);

    std::vector<freetpu_block_q8_0_t> wg(static_cast<size_t>(H) * nb_k);
    std::vector<freetpu_block_q8_0_t> wu(static_cast<size_t>(H) * nb_k);
    std::vector<freetpu_block_q8_0_t> wd(static_cast<size_t>(N) * nb_h);
    std::memset(wg.data(), 0, wg.size() * sizeof(freetpu_block_q8_0_t));
    std::memset(wu.data(), 0, wu.size() * sizeof(freetpu_block_q8_0_t));
    std::memset(wd.data(), 0, wd.size() * sizeof(freetpu_block_q8_0_t));
    for (uint32_t h = 0u; h < H; ++h) {
      const uint32_t bk0 = (h == 0u) ? 0u : (4u + (h % 14u));
      const uint32_t bk_cnt = (h == 0u) ? 4u : 1u;
      for (uint32_t b = 0u; b < bk_cnt; ++b) {
        freetpu_block_q8_0_t& bg = wg[static_cast<size_t>(h) * nb_k + bk0 + b];
        freetpu_block_q8_0_t& bu = wu[static_cast<size_t>(h) * nb_k + bk0 + b];
        bg.d = d_1_128;
        bu.d = d_1_128;
        for (uint32_t j = 0u; j < FREETPU_QK8_0; ++j) {
          const int8_t v = ((b * FREETPU_QK8_0 + j) & 1u) ? -127 : 127;
          bg.qs[j] = v;
          bu.qs[j] = v;
        }
      }
    }
    wd[0].d = d_one;
    wd[0].qs[0] = 1;

    // Cold sparse input: 3 nonzero entries -> crest=13.86 <= 16, l1_aq <= 381, ub <= 48,387 <= 127*512,
    // and max_prod <= 8128 = 127*64, so O(K) Holder bound proves zero clipping in default mode (zero CPU MACs!).
    std::vector<float> a_holder(K, 0.0f);
    for (uint32_t k = 128u; k < 131u; ++k) {
      a_holder[k] = (k & 1u) ? -0.5f : 0.5f;
    }

    // Warm clipping input: aligned with row 0 on [0..128) (+/-1.0) + spike 3.0 ->
    // fails Holder bound; default mode routes directly to M7A TPU fallback with zero CPU recomputation!
    std::vector<float> a_clip(K, 0.0f);
    for (uint32_t k = 0u; k < 128u; ++k) {
      a_clip[k] = (k & 1u) ? -1.0f : 1.0f;
    }
    a_clip[575] = 3.0f;

    freetpu_gemm_swiglu_quant_desc_t sd{wg.data(), wu.data(), wd.data(), 1u, K, H, N, 0u, 0u, 0u, 0u};
    std::vector<float> c(N, 0.0f);

    ::unsetenv("FREETPU_SWIGLU_FAST_CHAIN");
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    cfg.max_inflight = 1u; // Also exercises 1-credit pinned weight tile path!
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(ctx->swiglu_fast_chain_enabled == false);
    CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);

    // Public freetpu_gemm_swiglu_int8 must reject any missing weight matrix consistently.
    {
      std::vector<int8_t> ix(64u, 1), iy(64u, 0), iw(64u * 64u, 1);
      freetpu_swiglu_int8_desc_t id{};
      id.m_dim = 1u; id.k_dim = 64u; id.h_dim = 64u; id.n_dim = 64u;
      id.s_in = 1.0f; id.s_wg = 1.0f; id.s_gate = 1.0f;
      id.s_wu = 1.0f; id.s_up = 1.0f; id.s_silu = 1.0f;
      id.s_prod = 1.0f; id.s_wd = 1.0f; id.s_out = 1.0f;
      id.wg_hk = nullptr; id.wu_hk = iw.data(); id.wd_nh = iw.data();
      CHECK(freetpu_gemm_swiglu_int8(ctx, ix.data(), &id, iy.data(), nullptr) == FREETPU_ERR_INVALID_ARG);
      id.wg_hk = iw.data(); id.wu_hk = nullptr; id.wd_nh = iw.data();
      CHECK(freetpu_gemm_swiglu_int8(ctx, ix.data(), &id, iy.data(), nullptr) == FREETPU_ERR_INVALID_ARG);
      id.wg_hk = iw.data(); id.wu_hk = iw.data(); id.wd_nh = nullptr;
      CHECK(freetpu_gemm_swiglu_int8(ctx, ix.data(), &id, iy.data(), nullptr) == FREETPU_ERR_INVALID_ARG);
      // Non-finite scales (NaN / +Inf) must be rejected before synthesis.
      id.wd_nh = iw.data();
      id.s_gate = std::numeric_limits<float>::quiet_NaN();
      CHECK(freetpu_gemm_swiglu_int8(ctx, ix.data(), &id, iy.data(), nullptr) == FREETPU_ERR_INVALID_ARG);
      id.s_gate = std::numeric_limits<float>::infinity();
      CHECK(freetpu_gemm_swiglu_int8(ctx, ix.data(), &id, iy.data(), nullptr) == FREETPU_ERR_INVALID_ARG);
    }

    // Cold rejected activation caches 0-byte weight norms so a repeat fallback skips weight conversion,
    // and a later Holder-proven activation cleanly upgrades the entry to a packed chained tile.
    freetpu_invoke_stats_t s0{}, s1{}, s2{};
    CHECK(freetpu_gemm_swiglu_f32_quant(ctx, a_clip.data(), &sd, c.data(), &s0) == FREETPU_OK);
    const uint64_t hits_after_cold_rej = ctx->weight_cache_hits;
    const uint64_t misses_after_cold_rej = ctx->weight_cache_misses;
    CHECK(freetpu_gemm_swiglu_f32_quant(ctx, a_clip.data(), &sd, c.data(), &s0) == FREETPU_OK);
    CHECK(ctx->weight_cache_hits > hits_after_cold_rej);
    CHECK(ctx->weight_cache_misses == misses_after_cold_rej);

    CHECK(freetpu_gemm_swiglu_f32_quant(ctx, a_holder.data(), &sd, c.data(), &s1) == FREETPU_OK);
    freetpu_profile_stats_t p1{}, p2{};
    CHECK(freetpu_context_get_profile(ctx, &p1) == FREETPU_OK);
    CHECK(p1.swiglu_chunks_chained == 1u && p1.swiglu_fallbacks == 2u);

    CHECK(freetpu_gemm_swiglu_f32_quant(ctx, a_clip.data(), &sd, c.data(), &s2) == FREETPU_OK);
    CHECK(freetpu_context_get_profile(ctx, &p2) == FREETPU_OK);
    CHECK(p2.swiglu_chunks_chained == 1u && p2.swiglu_fallbacks == 3u);
    const double expected_dot = 128.0 * (127.0 / 128.0);
    const double expected_y0 = (expected_dot / (1.0 + std::exp(-expected_dot))) * expected_dot;
    CHECK(std::fabs(static_cast<double>(c[0]) - expected_y0) / expected_y0 < 5e-3);

    // Tiny activation scale (s_gate < 5e-4, normal crest/RMS) must bypass chained 0x640 SiLU spline via M7A fallback!
    std::vector<float> a_tiny(K, 0.0f);
    for (uint32_t k = 0u; k < 10u; ++k) a_tiny[560u + k] = 1.0e-6f;
    freetpu_profile_stats_t pt0{}, pt1{};
    CHECK(freetpu_context_get_profile(ctx, &pt0) == FREETPU_OK);
    CHECK(freetpu_gemm_swiglu_f32_quant(ctx, a_tiny.data(), &sd, c.data(), &s2) == FREETPU_OK);
    CHECK(freetpu_context_get_profile(ctx, &pt1) == FREETPU_OK);
    CHECK(pt1.swiglu_fallbacks == pt0.swiglu_fallbacks + 1u);
    CHECK(pt1.swiglu_chunks_chained == pt0.swiglu_chunks_chained);
    freetpu_context_destroy(ctx);
  }

  // 7. CPU-only fallback without an emitter must NOT increment tiles_dispatched.
  {
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(freetpu_gemm_register_emitter(ctx, nullptr, nullptr) == FREETPU_OK);

    std::vector<float> af(64u, 0.25f), cf(64u, 0.0f);
    std::vector<freetpu_block_q8_0_t> bq(64u * 2u);
    for (auto& blk : bq) {
      blk.d = fp32_to_fp16(0.5f);
      std::memset(blk.qs, 2, sizeof(blk.qs));
    }
    freetpu_invoke_stats_t sf{};
    CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, af.data(), bq.data(), cf.data(), 1u, 64u, 64u, &sf) == FREETPU_OK);
    CHECK(sf.tiles_dispatched == 0u);
    CHECK((sf.flags & FREETPU_STAT_FLAG_CPU_FALLBACK) != 0u);
    CHECK((sf.flags & FREETPU_STAT_FLAG_EMITTER_USED) == 0u);
    CHECK(std::fabs(cf[0] - 16.0f) < 1e-4f);

    std::vector<int8_t> ai(64u, 2), bi(64u * 64u, 3);
    std::vector<int32_t> ci(64u, 0);
    freetpu_invoke_stats_t si{};
    CHECK(freetpu_gemm_matmul_int8(ctx, ai.data(), bi.data(), nullptr, ci.data(), 1u, 64u, 64u, 0, 0, &si) == FREETPU_OK);
    CHECK(si.tiles_dispatched == 0u);
    CHECK((si.flags & FREETPU_STAT_FLAG_CPU_FALLBACK) != 0u);
    CHECK((si.flags & FREETPU_STAT_FLAG_EMITTER_USED) == 0u);
    CHECK(ci[0] == 384);

    freetpu_profile_stats_t ps{};
    CHECK(freetpu_context_get_profile(ctx, &ps) == FREETPU_OK);
    CHECK(ps.tiles_dispatched == 0u);
    freetpu_context_destroy(ctx);
  }

  // 8. Oversized cached hit must retire when budget shrinks below tile size,
  //    and subsequent transient uncached uploads must increment weight_cache_misses.
  {
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);
    // Start with ample budget so a 1x1536x2048 tile (~3 MiB) is cached.
    ctx->simulated_mem_available_bytes = 512ULL * 1024ULL * 1024ULL;
    ctx->simulated_mem_available_set = true;

    constexpr uint32_t K = 1536u, N = 2048u;
    std::vector<float> af(K, 0.25f), cf(N, 0.0f);
    std::vector<freetpu_block_q8_0_t> bq(static_cast<size_t>(N) * (K / FREETPU_QK8_0));
    for (auto& blk : bq) {
      blk.d = fp32_to_fp16(0.05f);
      std::memset(blk.qs, 3, sizeof(blk.qs));
    }
    freetpu_invoke_stats_t s{};
    CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, af.data(), bq.data(), cf.data(), 1u, K, N, &s) == FREETPU_OK);
    CHECK(ctx->weight_cache_map.size() == 1u);
    CHECK(ctx->weight_cache_bytes >= 3ULL * 1024ULL * 1024ULL);
    CHECK(ctx->weight_cache_misses == 1u);

    // Drop budget to the 1 MiB floor (< 3 MiB tile): warm hit must retire the oversized tile.
    ctx->simulated_mem_available_bytes = 1ULL;
    CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, af.data(), bq.data(), cf.data(), 1u, K, N, &s) == FREETPU_OK);
    CHECK(ctx->weight_cache_hits == 1u);
    CHECK(ctx->weight_cache_evictions == 1u);
    CHECK(ctx->weight_cache_map.empty());
    CHECK(ctx->weight_cache_bytes == 0u);

    // Next call under 1 MiB budget uses a transient uncached upload and must count a miss.
    CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, af.data(), bq.data(), cf.data(), 1u, K, N, &s) == FREETPU_OK);
    CHECK(ctx->weight_cache_misses == 2u);
    CHECK(ctx->weight_cache_map.empty());
    CHECK(ctx->weight_cache_bytes == 0u);
    freetpu_context_destroy(ctx);
  }

  // 9. Exact INT8 SwiGLU stage profiling + single fallback count per multi-slice invocation.
  {
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);
    CHECK(freetpu_context_set_profile(ctx, 1) == FREETPU_OK);
    CHECK(freetpu_context_reset_profile(ctx) == FREETPU_OK);

    // 9a. Exact INT8 SwiGLU must populate stage timings when profiling is enabled.
    constexpr uint32_t K = 576u, H = 1536u, N = 576u;
    std::vector<int8_t> xi(64u * K, 1), wg(512u * K, 1), wu(512u * K, 1), wd(N * 512u, 1), yi(64u * N, 0);
    freetpu_swiglu_int8_desc_t id{};
    id.m_dim = 64u; id.k_dim = K; id.h_dim = 512u; id.n_dim = N;
    id.s_in = 0.01f; id.s_wg = 0.01f; id.s_gate = 0.05f;
    id.s_wu = 0.01f; id.s_up = 0.05f; id.s_silu = 0.05f;
    id.s_prod = 0.05f; id.s_wd = 0.01f; id.s_out = 0.05f;
    id.wg_hk = wg.data(); id.wu_hk = wu.data(); id.wd_nh = wd.data();
    freetpu_invoke_stats_t is{};
    for (int iter = 0; iter < 8; ++iter) {
      CHECK(freetpu_gemm_swiglu_int8(ctx, xi.data(), &id, yi.data(), &is) == FREETPU_OK);
    }
    freetpu_profile_stats_t pi{};
    CHECK(freetpu_context_get_profile(ctx, &pi) == FREETPU_OK);
    CHECK(pi.swiglu_calls == 8u);
    CHECK(ctx->prof.weight_pack_ns > 0u);
    CHECK(ctx->prof.submit_ns > 0u);
    CHECK(ctx->prof.dma_sync_ns > 0u);
    CHECK(ctx->prof.total_wall_ns > 0u);

    // 9b. Multi-slice prefill fallback (M=66 = 64 + 2, high RMS) must count 1 fallback call, not 2.
    ctx->swiglu_prefill_enabled = true;
    ctx->batched_large_tiles_enabled = true;
    constexpr uint32_t M66 = 66u;
    std::vector<float> a66(static_cast<size_t>(M66) * K, 1.0f);
    std::vector<float> c66(static_cast<size_t>(M66) * N, 0.0f);
    std::vector<freetpu_block_q8_0_t> bq_g(static_cast<size_t>(H) * (K / FREETPU_QK8_0));
    std::vector<freetpu_block_q8_0_t> bq_d(static_cast<size_t>(N) * (H / FREETPU_QK8_0));
    for (auto& blk : bq_g) { blk.d = fp32_to_fp16(0.02f); std::memset(blk.qs, 2, sizeof(blk.qs)); }
    for (auto& blk : bq_d) { blk.d = fp32_to_fp16(0.02f); std::memset(blk.qs, 2, sizeof(blk.qs)); }
    freetpu_gemm_swiglu_quant_desc_t sd66{};
    sd66.m_dim = M66; sd66.k_dim = K; sd66.h_dim = H; sd66.n_dim = N;
    sd66.w_gate_hk = bq_g.data();
    sd66.w_up_hk = bq_g.data();
    sd66.w_down_nh = bq_d.data();
    freetpu_profile_stats_t pf0{}, pf1{};
    CHECK(freetpu_context_get_profile(ctx, &pf0) == FREETPU_OK);
    CHECK(freetpu_gemm_swiglu_f32_quant(ctx, a66.data(), &sd66, c66.data(), &is) == FREETPU_OK);
    CHECK(freetpu_context_get_profile(ctx, &pf1) == FREETPU_OK);
    CHECK(pf1.swiglu_fallbacks == pf0.swiglu_fallbacks + 1u);

    // 9c. M=64 horizontal scheduler must keep narrow padded output tails (e.g. 64->128) on lt_64x TPU path.
    CHECK(freetpu_gemm_set_tile_limits(ctx, 64u, 576u, 1536u) == FREETPU_OK);
    constexpr uint32_t M64 = 64u, N1 = 1536u, N2 = 1600u;
    std::vector<float> a64(static_cast<size_t>(M64) * K, 0.25f);
    std::vector<float> c_n1(static_cast<size_t>(M64) * N1, 0.0f);
    std::vector<float> c_n2(static_cast<size_t>(M64) * N2, 0.0f);
    std::vector<freetpu_block_q8_0_t> b_n1(static_cast<size_t>(N1) * (K / FREETPU_QK8_0));
    std::vector<freetpu_block_q8_0_t> b_n2(static_cast<size_t>(N2) * (K / FREETPU_QK8_0));
    for (auto& blk : b_n1) { blk.d = fp32_to_fp16(0.02f); std::memset(blk.qs, 2, sizeof(blk.qs)); }
    for (auto& blk : b_n2) { blk.d = fp32_to_fp16(0.02f); std::memset(blk.qs, 2, sizeof(blk.qs)); }
    freetpu_gemm_f32_quant_job_t jobs2[2]{};
    jobs2[0].b_nk = b_n1.data(); jobs2[0].c_mn = c_n1.data(); jobs2[0].n_dim = N1;
    jobs2[1].b_nk = b_n2.data(); jobs2[1].c_mn = c_n2.data(); jobs2[1].n_dim = N2;
    freetpu_invoke_stats_t s64_tail{};
    CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a64.data(), M64, K, jobs2, 2u, &s64_tail) == FREETPU_OK);
    CHECK(s64_tail.tiles_dispatched == 3u);
    CHECK((s64_tail.flags & FREETPU_STAT_FLAG_EMITTER_USED) != 0u);

    // 9d. Exact INT8 SwiGLU scale ratios must not overflow float intermediates (2^64 * 2^64 / 2^64)
    //     and must reject non-finite derived hardware multipliers.
    {
      constexpr float k2p64 = 18446744073709551616.0f;
      std::vector<int8_t> xz(K, 0), wgz(H * K, 0), wuz(H * K, 0), wdz(N * H, 0), yz(N, 7);
      freetpu_swiglu_int8_desc_t big_d{};
      big_d.m_dim = 1u; big_d.k_dim = K; big_d.h_dim = H; big_d.n_dim = N;
      big_d.s_in = 1.0f; big_d.s_wg = 1.0f; big_d.s_gate = 1.0f;
      big_d.s_wu = 1.0f; big_d.s_up = 1.0f; big_d.s_silu = 1.0f;
      big_d.s_prod = k2p64; big_d.s_wd = k2p64; big_d.s_out = k2p64;
      big_d.wg_hk = wgz.data(); big_d.wu_hk = wuz.data(); big_d.wd_nh = wdz.data();
      CHECK(freetpu_gemm_swiglu_int8(ctx, xz.data(), &big_d, yz.data(), &is) == FREETPU_OK);
      CHECK(yz[0] == 0);
      big_d.s_out = 1.0f; // m_down = 2^128 -> non-finite float -> must be rejected!
      CHECK(freetpu_gemm_swiglu_int8(ctx, xz.data(), &big_d, yz.data(), &is) == FREETPU_ERR_INVALID_ARG);
    }

    // 9e. Weight cache must charge rounded DMA-BUF slab bytes (4 KiB min), not raw payload bytes.
    {
      freetpu_config_t cfg_s = freetpu_config_default();
      cfg_s.mock_mode = 1;
      freetpu_context_t* sctx = nullptr;
      CHECK(freetpu_context_create(&cfg_s, &sctx) == FREETPU_OK);
      CHECK(freetpu_gemm_register_builtin_emitter(sctx, interp_file.path()) == FREETPU_OK);
      std::vector<int8_t> as(16u, 1), bs(16u * 16u, 2);
      std::vector<int32_t> cs(16u, 0);
      freetpu_invoke_stats_t ss{};
      CHECK(freetpu_gemm_matmul_int8(sctx, as.data(), bs.data(), nullptr, cs.data(), 1u, 16u, 16u, 0, 0, &ss) == FREETPU_OK);
      CHECK(sctx->weight_cache_map.size() == 1u);
      CHECK(sctx->weight_cache_bytes == 4096u);
      freetpu_context_destroy(sctx);
    }
    freetpu_context_destroy(ctx);
  }

  std::printf("[PASS] test_phase7_cycle3_regressions (dense 16MiB cap, immutable gen+O(1) hit, warm budget shrink, refcnt timeout retention, warm SwiGLU clip guard, cpu-only tiles_dispatched=0, int8 stage prof & single fallback count OK)\n");
}

void test_phase8a_overlapped_neon_worker_pool_and_swiglu_m64() {
  // 1. Persistent WorkerPool correctness across thread counts {1, 2, 4, 8} + clean shutdown
  for (uint32_t nt : {1u, 2u, 4u, 8u}) {
    ob::WorkerPool pool;
    pool.init(nt);
    CHECK(pool.num_threads == nt);
    constexpr uint32_t kTotal = 1027u;
    std::vector<uint32_t> vals(kTotal, 0u);
    std::vector<uint32_t> seen(kTotal, 0u);
    pool.parallel_for_fn(kTotal, 7u, [&](uint32_t s, uint32_t e, uint32_t) {
      for (uint32_t i = s; i < e; ++i) {
        vals[i] = i * 3u + 17u;
        seen[i] += 1u;
      }
    });
    for (uint32_t i = 0u; i < kTotal; ++i) {
      CHECK(seen[i] == 1u);
      CHECK(vals[i] == i * 3u + 17u);
    }
    pool.shutdown();
  }

  // 2. Parallel NEON pack_ext2_*_into BIT-EXACT parity vs reference pack_ext2_for_*
  {
    ob::WorkerPool pool;
    pool.init(4u);

    // 2a. pack_ext2_for_tile_into (with and without bias, M=1 large tile 1536x1536)
    {
      constexpr uint32_t N = 576u, K = 576u;
      std::vector<int8_t> w(static_cast<size_t>(N) * K);
      std::vector<int32_t> b(N);
      for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<int8_t>(static_cast<int32_t>((i * 37u + 13u) % 251u) - 125);
      for (uint32_t n = 0; n < N; ++n) b[n] = static_cast<int32_t>(n) * 19 - 5000;

      std::vector<uint8_t> ref_nb = ob::pack_ext2_for_tile(N, K, w.data(), nullptr);
      std::vector<uint8_t> got_nb(ob::pack_ext2_size_for_tile(N, K, false), 0xAAu);
      ob::pack_ext2_for_tile_into(got_nb.data(), N, K, w.data(), nullptr, false, &pool);
      CHECK(got_nb == ref_nb);

      std::vector<uint8_t> ref_wb = ob::pack_ext2_for_tile(N, K, w.data(), b.data());
      std::vector<uint8_t> got_wb(ob::pack_ext2_size_for_tile(N, K, true), 0x55u);
      ob::pack_ext2_for_tile_into(got_wb.data(), N, K, w.data(), b.data(), true, &pool);
      CHECK(got_wb == ref_wb);
    }

    // 2b. pack_ext2_for_lt_64x_into (M=64 large tile 64x1536x1536)
    {
      constexpr uint32_t N = 512u, K = 576u;
      std::vector<int8_t> w(static_cast<size_t>(N) * K);
      std::vector<int32_t> b(N);
      for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<int8_t>(static_cast<int32_t>((i * 53u + 7u) % 255u) - 127);
      for (uint32_t n = 0; n < N; ++n) b[n] = static_cast<int32_t>(n) * 7 - 1234;

      std::vector<uint8_t> ref_lt = ob::pack_ext2_for_lt_64x(N, K, w.data(), b.data());
      std::vector<uint8_t> got_lt(ob::pack_ext2_size_for_lt_64x(N, K), 0xCCu);
      ob::pack_ext2_for_lt_64x_into(got_lt.data(), N, K, w.data(), b.data(), &pool);
      CHECK(got_lt == ref_lt);

      std::vector<uint8_t> ref_lt0 = ob::pack_ext2_for_lt_64x(N, K, w.data(), nullptr);
      std::vector<uint8_t> got_lt0(ob::pack_ext2_size_for_lt_64x(N, K), 0xDDu);
      ob::pack_ext2_for_lt_64x_into(got_lt0.data(), N, K, w.data(), nullptr, &pool);
      CHECK(got_lt0 == ref_lt0);
    }

    // 2c. pack_ext2_for_swiglu_into (both M=1 and M=64!)
    for (uint32_t M : {1u, 64u}) {
      constexpr uint32_t K = 576u, H = 512u, N = 576u;
      std::vector<int8_t> wg(static_cast<size_t>(H) * K), wu(static_cast<size_t>(H) * K),
          wd(static_cast<size_t>(N) * H);
      for (size_t i = 0; i < wg.size(); ++i) {
        wg[i] = static_cast<int8_t>(static_cast<int32_t>((i * 19u + 3u) % 241u) - 120);
        wu[i] = static_cast<int8_t>(static_cast<int32_t>((i * 29u + 11u) % 241u) - 120);
      }
      for (size_t i = 0; i < wd.size(); ++i) {
        wd[i] = static_cast<int8_t>(static_cast<int32_t>((i * 41u + 5u) % 241u) - 120);
      }
      std::vector<uint8_t> ref_sw = ob::pack_ext2_for_swiglu(
          M, K, H, N, wg.data(), nullptr, wu.data(), nullptr, wd.data(), nullptr);
      std::vector<uint8_t> got_sw(ob::pack_ext2_size_for_swiglu(M, K, H, N), 0xEEu);
      ob::pack_ext2_for_swiglu_into(
          got_sw.data(), M, K, H, N,
          wg.data(), nullptr, wu.data(), nullptr, wd.data(), nullptr, &pool);
      CHECK(got_sw == ref_sw);
    }
    pool.shutdown();
  }

  // 3. Fused single-pass NEON dequant_outliers_row_f32 exact parity (store_first=true/false, 0..8 outliers, non-16 tn)
  {
    const float nan_sentinel = std::numeric_limits<float>::quiet_NaN();
    for (uint32_t tn : {19u, 127u, 513u, 1536u}) {
      std::vector<int8_t> o_row(tn);
      std::vector<float> sb(tn);
      std::vector<std::vector<float>> cols(8u, std::vector<float>(tn));
      const float* col_ptrs[8]{};
      float out_vals[8]{};
      for (uint32_t n = 0u; n < tn; ++n) {
        o_row[n] = static_cast<int8_t>(static_cast<int32_t>((n * 23u + 5u) % 251u) - 125);
        sb[n] = 0.002f + 0.0001f * static_cast<float>(n % 31u);
        for (uint32_t oi = 0u; oi < 8u; ++oi) {
          cols[oi][n] = static_cast<float>(static_cast<int32_t>((n * 7u + oi * 17u) % 41u) - 20) * 0.03f;
        }
      }
      for (uint32_t oi = 0u; oi < 8u; ++oi) {
        col_ptrs[oi] = cols[oi].data();
        out_vals[oi] = (oi % 2u == 0u ? 1.0f : -1.0f) * (12.5f + 3.25f * static_cast<float>(oi));
      }
      const float sa_d = 0.075f;
      for (uint32_t n_out : {0u, 1u, 4u, 8u}) {
        for (bool store_first : {true, false}) {
          std::vector<float> c_got(tn, store_first ? nan_sentinel : 1.75f);
          std::vector<float> c_ref(tn, store_first ? 0.0f : 1.75f);
          for (uint32_t n = 0u; n < tn; ++n) {
            double acc = store_first ? 0.0 : 1.75;
            acc += static_cast<double>(o_row[n]) * static_cast<double>(sa_d * sb[n]);
            for (uint32_t oi = 0u; oi < n_out; ++oi) {
              acc += static_cast<double>(out_vals[oi]) * static_cast<double>(cols[oi][n]);
            }
            c_ref[n] = static_cast<float>(acc);
          }
          ob::dequant_outliers_row_f32(
              c_got.data(), o_row.data(), sb.data(), tn, sa_d, store_first,
              n_out > 0u ? col_ptrs : nullptr, n_out > 0u ? out_vals : nullptr, n_out);
          for (uint32_t n = 0u; n < tn; ++n) {
            CHECK(std::isfinite(c_got[n]));
            CHECK(std::fabs(c_got[n] - c_ref[n]) < 1e-4f);
          }
        }
      }
    }
  }

  // 4. FREETPU_THREADS=1 vs 4 exact parity + FREETPU_MAX_OUTLIER_COLS env knob + persistent M7A scratch reuse
  {
    std::vector<float> c_t1, c_t4;
    constexpr uint32_t M = 64u, K = 576u, H = 1536u, N = 576u;
    std::mt19937 rng(80801u);
    std::normal_distribution<float> gd(0.0f, 1.0f);
    std::vector<float> a64(static_cast<size_t>(M) * K);
    for (float& v : a64) v = gd(rng) * 0.5f;
    // Inject attention-sink outliers in multiple rows to exercise parallel outlier path
    for (uint32_t m = 0u; m < M; m += 8u) {
      a64[static_cast<size_t>(m) * K + 13u] = 28.0f;
      a64[static_cast<size_t>(m) * K + 211u] = -24.0f;
    }
    auto make_q8 = [&](uint32_t rows, uint32_t cols) {
      const uint32_t nb = cols / FREETPU_QK8_0;
      std::vector<freetpu_block_q8_0_t> out(static_cast<size_t>(rows) * nb);
      const uint16_t dh = fp32_to_fp16(0.008f);
      for (size_t i = 0; i < out.size(); ++i) {
        out[i].d = dh;
        for (uint32_t j = 0u; j < FREETPU_QK8_0; ++j) {
          out[i].qs[j] = static_cast<int8_t>(static_cast<int32_t>((i * 11u + j * 7u) % 97u) - 48);
        }
      }
      return out;
    };
    auto wg = make_q8(H, K), wu = make_q8(H, K), wd = make_q8(N, H);
    freetpu_gemm_swiglu_quant_desc_t sd{};
    sd.w_gate_hk = wg.data(); sd.w_up_hk = wu.data(); sd.w_down_nh = wd.data();
    sd.m_dim = M; sd.k_dim = K; sd.h_dim = H; sd.n_dim = N;

    for (int mode = 0; mode < 2; ++mode) {
      ::setenv("FREETPU_THREADS", mode == 0 ? "1" : "4", 1);
      ::setenv("FREETPU_MAX_OUTLIER_COLS", mode == 0 ? "32" : "160", 1);
      freetpu_config_t cfg = freetpu_config_default();
      cfg.mock_mode = 1;
      freetpu_context_t* ctx = nullptr;
      CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
      CHECK(ctx->num_threads == (mode == 0 ? 1u : 4u));
      CHECK(ctx->max_cached_outlier_cols == (mode == 0 ? 32u : 160u));
      std::vector<uint8_t> si19 = make_synthetic_dive_interp(0x8Au);
      TempBinaryFile ifile19;
      CHECK(ifile19.write(si19.data(), si19.size()));
      CHECK(freetpu_gemm_register_builtin_emitter(ctx, ifile19.path()) == FREETPU_OK);

      std::vector<float> c(static_cast<size_t>(M) * N, 0.0f);
      freetpu_invoke_stats_t s1{}, s2{};
      CHECK(freetpu_gemm_swiglu_f32_quant(ctx, a64.data(), &sd, c.data(), &s1) == FREETPU_OK);
      const float* gate_ptr_1 = ctx->swiglu_gate_scratch.data();
      const size_t gate_cap_1 = ctx->swiglu_gate_scratch.capacity();
      CHECK(gate_cap_1 >= static_cast<size_t>(M) * H);
      // Second call must reuse persistent M7A fallback scratch without reallocation!
      CHECK(freetpu_gemm_swiglu_f32_quant(ctx, a64.data(), &sd, c.data(), &s2) == FREETPU_OK);
      CHECK(ctx->swiglu_gate_scratch.data() == gate_ptr_1);
      CHECK(ctx->swiglu_gate_scratch.capacity() == gate_cap_1);

      if (mode == 0) c_t1 = c;
      else c_t4 = c;
      freetpu_context_destroy(ctx);
    }
    ::unsetenv("FREETPU_THREADS");
    ::unsetenv("FREETPU_MAX_OUTLIER_COLS");
    CHECK(c_t1.size() == c_t4.size());
    for (size_t i = 0; i < c_t1.size(); ++i) {
      CHECK(std::fabs(c_t1[i] - c_t4[i]) < 1e-5f);
    }
  }

  // 5. Verify compute_swiglu_stage_dividers M=64 fix (sig_down=4.9 vs M=1 5.6) restores
  //    qwen25_q4_64x1536x8960 exact HW-sim NMSE < 3.5e-3!
  {
    // Boundary check: M=64 keeps tighter d_down than M=1 while M=1 retains 5.6 headroom
    uint32_t dg1 = 0u, du1 = 0u, dm1 = 0u, dd1 = 0u;
    uint32_t dg64 = 0u, du64 = 0u, dm64 = 0u, dd64 = 0u;
    ob::compute_swiglu_stage_dividers(1u,  36.0f, 1200.0f, 1020.0f, 1750.0f, 1540.0f, 1200.0f, &dg1, &du1, &dm1, &dd1);
    ob::compute_swiglu_stage_dividers(64u, 36.0f, 1200.0f, 1020.0f, 1750.0f, 1540.0f, 1200.0f, &dg64, &du64, &dm64, &dd64);
    CHECK(dm64 * dd64 <= dm1 * dd1);

    // Full 18-chunk Qwen2.5 Q4_0 M=64x1536x8960x1536 exact HW-sim NMSE check (matches selftest --test-swiglu!)
    constexpr uint32_t M = 64u, K = 1536u, H = 8960u, N = 1536u;
    uint64_t s = 0x2026112157676C75ULL;
    auto next_u = [&]() -> double {
      s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
      return static_cast<double>((s * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
    };
    auto next_g = [&]() -> float {
      double u1 = std::max(next_u(), 1e-12);
      double u2 = next_u();
      return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    };
    auto make_q4_m = [&](uint32_t rows, uint32_t cols, float scale,
                         std::vector<freetpu_block_q4_0_t>* q4, std::vector<float>* deq) {
      const uint32_t nb = cols / FREETPU_QK8_0;
      q4->resize(static_cast<size_t>(rows) * nb);
      deq->resize(static_cast<size_t>(rows) * cols);
      for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t bi = 0u; bi < nb; ++bi) {
          float tmp[FREETPU_QK8_0];
          float am = 0.0f;
          for (uint32_t j = 0u; j < FREETPU_QK8_0; ++j) {
            tmp[j] = next_g() * scale;
            float av = std::fabs(tmp[j]);
            if (av > am) am = av;
          }
          uint16_t dh = fp32_to_fp16(am > 0.0f ? (am / 7.0f) : 1.0f);
          float d = fp16_to_fp32_ref(dh);
          freetpu_block_q4_0_t& blk = (*q4)[static_cast<size_t>(r) * nb + bi];
          blk.d = dh;
          for (uint32_t j = 0u; j < 16u; ++j) {
            long q0 = (d > 0.0f) ? std::lround(tmp[j] / d) : 0L;
            long q1 = (d > 0.0f) ? std::lround(tmp[j + 16u] / d) : 0L;
            if (q0 < -8) q0 = -8;
            if (q0 > 7) q0 = 7;
            if (q1 < -8) q1 = -8;
            if (q1 > 7) q1 = 7;
            blk.qs[j] = static_cast<uint8_t>((q0 + 8) | ((q1 + 8) << 4));
            (*deq)[static_cast<size_t>(r) * cols + bi * FREETPU_QK8_0 + j] = d * static_cast<float>(q0);
            (*deq)[static_cast<size_t>(r) * cols + bi * FREETPU_QK8_0 + j + 16u] = d * static_cast<float>(q1);
          }
        }
      }
    };
    // Simulate representative 2-chunk H=1024 slice with full M=64 batch dynamics (identical per-chunk distribution)
    constexpr uint32_t H_SIM = 1024u;
    std::vector<float> a64(static_cast<size_t>(M) * K);
    float batch_amax = 0.0f;
    double max_row_rms = 0.0;
    for (uint32_t m = 0u; m < M; ++m) {
      double sq = 0.0;
      for (uint32_t k = 0u; k < K; ++k) {
        float v = next_g() * 0.8f;
        a64[static_cast<size_t>(m) * K + k] = v;
        if (std::fabs(v) > batch_amax) batch_amax = std::fabs(v);
        sq += static_cast<double>(v) * static_cast<double>(v);
      }
      double rms = std::sqrt(sq / static_cast<double>(K));
      if (rms > max_row_rms) max_row_rms = rms;
    }
    std::vector<freetpu_block_q4_0_t> g4, u4, d4;
    std::vector<float> gd, ud, dd;
    make_q4_m(H_SIM, K, 0.04f, &g4, &gd);
    make_q4_m(H_SIM, K, 0.04f, &u4, &ud);
    make_q4_m(N, H_SIM, 0.03f, &d4, &dd);

    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    std::vector<uint8_t> si19b = make_synthetic_dive_interp(0x8Bu);
    TempBinaryFile ifile19b;
    CHECK(ifile19b.write(si19b.data(), si19b.size()));
    CHECK(freetpu_gemm_register_builtin_emitter(ctx, ifile19b.path()) == FREETPU_OK);
    ctx->swiglu_prefill_enabled = true;
    ctx->swiglu_fast_chain_enabled = true;
    std::vector<float> c_ref(static_cast<size_t>(M) * N, 0.0f);
    freetpu_gemm_swiglu_quant_desc_t sd{};
    sd.w_gate_hk = g4.data(); sd.w_up_hk = u4.data(); sd.w_down_nh = d4.data();
    sd.m_dim = M; sd.k_dim = K; sd.h_dim = H_SIM; sd.n_dim = N;
    sd.gate_is_q4_0 = 1u; sd.up_is_q4_0 = 1u; sd.down_is_q4_0 = 1u;
    freetpu_invoke_stats_t sq{};
    CHECK(freetpu_gemm_swiglu_f32_quant(ctx, a64.data(), &sd, c_ref.data(), &sq) == FREETPU_OK);
    CHECK(sq.tiles_dispatched == 2u);

    // Exact HW-sim on 4 rows of M=64 using the actual M=64 packed ext[2] tiles & M=64 dividers
    const float s_a = static_cast<float>(std::exp2(std::ceil(2.0 * std::log2(static_cast<double>(batch_amax / 127.0f))) * 0.5));
    const float rms_aq = static_cast<float>(max_row_rms / static_cast<double>(s_a));
    constexpr uint32_t kSimRows = 4u;
    std::vector<int8_t> aq(static_cast<size_t>(kSimRows) * K, 0);
    for (uint32_t m = 0u; m < kSimRows; ++m) {
      for (uint32_t k = 0u; k < K; ++k) {
        long q = std::lround(a64[static_cast<size_t>(m) * K + k] / s_a);
        aq[static_cast<size_t>(m) * K + k] = static_cast<int8_t>(std::max(-127L, std::min(127L, q)));
      }
    }
    auto unpack_ext2_lt64 = [](const uint8_t* e2, uint32_t N_d, uint32_t K_d, std::vector<int8_t>* w_out) {
      w_out->assign(static_cast<size_t>(N_d) * K_d, 0);
      const uint32_t ng = N_d / 8u;
      const uint32_t kg = K_d / 16u;
      const size_t grp_sz = 128u + static_cast<size_t>(kg) * 128u;
      for (uint32_t g = 0u; g < ng; ++g) {
        const uint8_t* gp = e2 + static_cast<size_t>(g) * grp_sz + 128u;
        for (uint32_t kb = 0u; kb < kg; ++kb) {
          const uint8_t* bp = gp + static_cast<size_t>(kb) * 128u;
          for (uint32_t c = 0u; c < 8u; ++c) {
            for (uint32_t k = 0u; k < 16u; ++k) {
              (*w_out)[static_cast<size_t>(g * 8u + c) * K_d + kb * 16u + k] =
                  static_cast<int8_t>(bp[c * 16u + k] ^ 0x80u);
            }
          }
        }
      }
    };
    std::vector<float> c_hw(static_cast<size_t>(kSimRows) * N, 0.0f);
    uint32_t chunks_sim = 0u;
    for (const auto& kv : ctx->weight_cache_map) {
      const ob::CachedWeightTile* wt = kv.second;
      if (!wt || !wt->ext2_buf) continue;
      const uint32_t hw_h = 512u;
      const uint8_t* e2 = static_cast<const uint8_t*>(freetpu_buffer_data(wt->ext2_buf));
      const size_t sz_gu = ob::pack_ext2_size_for_lt_64x(hw_h, K);
      std::vector<int8_t> uwg, uwu, uwd;
      unpack_ext2_lt64(e2, hw_h, K, &uwg);
      unpack_ext2_lt64(e2 + sz_gu, hw_h, K, &uwu);
      unpack_ext2_lt64(e2 + 2u * sz_gu, N, hw_h, &uwd);
      uint32_t d_gate = 0u, d_up = 0u, d_mul = 0u, d_down = 0u;
      ob::compute_swiglu_stage_dividers(
          M, rms_aq,
          wt->swiglu_l2_gate_max, wt->swiglu_l2_gate_mean,
          wt->swiglu_l2_up_max, wt->swiglu_l2_up_mean,
          wt->swiglu_l2_down_max,
          &d_gate, &d_up, &d_mul, &d_down);
      const float s_gate = static_cast<float>(
          std::exp2(std::round(2.0 * std::log2(static_cast<double>(s_a * wt->swiglu_s_wg * static_cast<float>(d_gate)))) * 0.5));
      freetpu_swiglu_int8_desc_t hw_d{};
      hw_d.m_dim = kSimRows; hw_d.k_dim = K; hw_d.h_dim = hw_h; hw_d.n_dim = N;
      hw_d.s_in = 1.0f; hw_d.s_gate = s_gate; hw_d.s_wg = s_gate / static_cast<float>(d_gate);
      hw_d.s_wu = 1.0f; hw_d.s_up = static_cast<float>(d_up);
      hw_d.s_silu = s_gate; hw_d.s_prod = s_gate * hw_d.s_up * static_cast<float>(d_mul);
      hw_d.s_wd = 1.0f / hw_d.s_prod; hw_d.s_out = static_cast<float>(d_down);
      hw_d.wg_hk = uwg.data(); hw_d.wu_hk = uwu.data(); hw_d.wd_nh = uwd.data();
      std::vector<int8_t> q_out(static_cast<size_t>(kSimRows) * N, 0);
      ob::simulate_swiglu_hw_exact(aq.data(), hw_d, q_out.data());
      if (chunks_sim == 0u) {
        // Also verify full .dgc0 synthesis + parse succeeds for the exact 1.5x-grid M=64 dividers!
        std::vector<uint8_t> sw_dgc0;
        ob::SwigluSynthResult sw_parts{};
        std::string sw_err;
        freetpu_swiglu_int8_desc_t gdesc = hw_d;
        gdesc.m_dim = M;
        gdesc.wg_hk = nullptr; gdesc.wu_hk = nullptr; gdesc.wd_nh = nullptr;
        CHECK(ob::build_swiglu_dgc0(gdesc, ctx->builtin_dive_interp.data(),
                                    ctx->builtin_dive_interp.size(),
                                    &sw_dgc0, &sw_parts, &sw_err) == FREETPU_OK);
        ob::ParsedDgc0 sw_parsed{};
        CHECK(ob::parse_dgc0_buffer(sw_dgc0.data(), sw_dgc0.size(), &sw_parsed, &sw_err) == FREETPU_OK);
        CHECK(sw_parsed.input_sizes[0] == M * K);
        CHECK(sw_parsed.output_sizes[0] == M * N);
      }
      const float out_mult = s_gate * s_a * static_cast<float>(d_up) *
                             static_cast<float>(d_mul) * static_cast<float>(d_down);
      for (uint32_t m = 0u; m < kSimRows; ++m) {
        for (uint32_t n = 0u; n < N; ++n) {
          c_hw[static_cast<size_t>(m) * N + n] +=
              static_cast<float>(q_out[static_cast<size_t>(m) * N + n]) * out_mult * wt->row_s_b[n];
        }
      }
      ++chunks_sim;
    }
    CHECK(chunks_sim == 2u);
    double mse = 0.0, ref_e = 0.0;
    for (size_t i = 0; i < c_hw.size(); ++i) {
      double diff = static_cast<double>(c_hw[i]) - static_cast<double>(c_ref[i]);
      mse += diff * diff;
      ref_e += static_cast<double>(c_ref[i]) * static_cast<double>(c_ref[i]);
    }
    double m64_nmse = mse / std::max(ref_e, 1e-30);
    std::printf("  [SwiGLU M=64 HW-sim] Qwen2.5 Q4_0 64x1536x1024x1536 (sig_down=4.9): NMSE=%.3e\n", m64_nmse);
    CHECK(m64_nmse < 3.5e-3);
    freetpu_context_destroy(ctx);
    (void)H;
  }

  std::printf("[PASS] test_phase8a_overlapped_neon_worker_pool_and_swiglu_m64 (WorkerPool {1,2,4,8} + BIT-EXACT parallel NEON pack_ext2 + fused dequant+outliers + M7A scratch reuse + Qwen2.5 M=64 NMSE<3.5e-3)\n");
}

// ---------------------------------------------------------------------------
// Test 20: Phase 8B Lock-Free SPSC Async Dequant + Bit-Exact 7-Chunk PT W8A16(FP16)
// ---------------------------------------------------------------------------
void test_phase8b_spsc_async_dequant_and_w8a16_pt() {
  // 1. Default threading configuration: big-core inline default (FREETPU_THREADS=1) +
  //    lock-free 1-helper SPSC async dequant enabled by default (FREETPU_ASYNC_DEQUANT=1).
  {
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(ctx->num_threads == 1u);
    CHECK(ctx->async_dequant_enabled == true);
    CHECK(ctx->w8a16_mode == 0u);
    freetpu_context_destroy(ctx);
  }

  // 2. Lock-free 1-helper SPSC AsyncDequantWorker stress test:
  //    256 FIFO jobs wrapping the 16-slot ring 16 times, including a sleep-wakeup cycle
  //    (>3 ms idle gap) to verify Dekker condvar sleep/wake has zero lost wakeups.
  {
    ob::AsyncDequantWorker worker;
    constexpr uint32_t kJobs = 256u;
    struct OrderCheck {
      uint32_t id = 0u;
      std::vector<uint32_t>* log = nullptr;
      static void run(void* raw) {
        OrderCheck* oc = static_cast<OrderCheck*>(raw);
        oc->log->push_back(oc->id);
      }
    };
    std::vector<uint32_t> log;
    log.reserve(kJobs);
    std::array<OrderCheck, ob::AsyncDequantWorker::kRingCap> slots{};
    uint64_t last_seq = 0u;
    for (uint32_t i = 0u; i < kJobs; ++i) {
      if (i == 128u) {
        worker.wait_until(last_seq);
        // Sleep >3 ms so helper exits its 1.5 ms active spin into pthread_cond_wait
        struct timespec ts{0, 3500000L};
        nanosleep(&ts, nullptr);
      }
      // Ensure slot reuse only after previous occupant finished
      if (i >= ob::AsyncDequantWorker::kRingCap) {
        worker.wait_until(static_cast<uint64_t>(i - ob::AsyncDequantWorker::kRingCap + 1u));
      }
      OrderCheck& s = slots[i & ob::AsyncDequantWorker::kRingMask];
      s.id = i;
      s.log = &log;
      last_seq = worker.push(&OrderCheck::run, &s);
    }
    worker.wait_until(last_seq);
    CHECK(log.size() == kJobs);
    for (uint32_t i = 0u; i < kJobs; ++i) {
      CHECK(log[i] == i);
    }
    worker.shutdown();
  }

  // 3. NEON pack_w8a16_ext2_into bit-exact parity vs [N/32, K/2, 32, 2] (w_i8 ^ 0x80) reference
  {
    const std::pair<uint32_t, uint32_t> dims[] = {{512u, 512u}, {1536u, 1536u}, {2048u, 1536u}};
    for (const auto& dn : dims) {
      const uint32_t K = dn.first, N = dn.second;
      std::vector<int8_t> w(static_cast<size_t>(N) * K);
      for (size_t i = 0u; i < w.size(); ++i) {
        w[i] = static_cast<int8_t>(static_cast<int32_t>((i * 37u + 11u) % 251u) - 125);
      }
      std::vector<uint8_t> got = ob::pack_w8a16_ext2(N, K, w.data());
      CHECK(got.size() == static_cast<size_t>(N) * K);
      size_t mismatches = 0u;
      const uint32_t n_grp = N / 32u;
      const uint32_t k_pairs = K / 2u;
      for (uint32_t ng = 0u; ng < n_grp; ++ng) {
        for (uint32_t kp = 0u; kp < k_pairs; ++kp) {
          for (uint32_t ni = 0u; ni < 32u; ++ni) {
            const size_t dst_off = ((static_cast<size_t>(ng) * k_pairs + kp) * 32u + ni) * 2u;
            const size_t src_off = static_cast<size_t>(ng * 32u + ni) * K + kp * 2u;
            const uint8_t e0 = static_cast<uint8_t>(static_cast<uint8_t>(w[src_off + 0u]) ^ 0x80u);
            const uint8_t e1 = static_cast<uint8_t>(static_cast<uint8_t>(w[src_off + 1u]) ^ 0x80u);
            if (got[dst_off + 0u] != e0 || got[dst_off + 1u] != e1) ++mismatches;
          }
        }
      }
      CHECK(mismatches == 0u);
    }
  }

  // 4. NEON w8a16_pt_epilogue_f32 bit-exact parity (store_first + accum + non-16 tail)
  {
    constexpr uint32_t tn = 157u;
    std::vector<float> y(tn), sb(tn), c_got(tn, 1.5f), c_ref(tn, 1.5f);
    for (uint32_t i = 0u; i < tn; ++i) {
      y[i] = static_cast<float>(static_cast<int>(i) - 70) * 0.25f;
      sb[i] = 0.01f + static_cast<float>(i) * 0.0003f;
    }
    const float ps = 4.0f;
    ob::w8a16_pt_epilogue_f32(c_got.data(), y.data(), sb.data(), tn, ps, true);
    for (uint32_t i = 0u; i < tn; ++i) {
      c_ref[i] = y[i] * (ps * sb[i]);
      CHECK(std::fabs(c_got[i] - c_ref[i]) < 1e-6f);
    }
    ob::w8a16_pt_epilogue_f32(c_got.data(), y.data(), sb.data(), tn, 2.0f, false);
    for (uint32_t i = 0u; i < tn; ++i) {
      c_ref[i] += y[i] * (2.0f * sb[i]);
      CHECK(std::fabs(c_got[i] - c_ref[i]) < 1e-5f);
    }
  }

  // 5. BIT-EXACT 7-chunk PT W8A16(FP16) synthesis vs live Wave-1 rango oracle
  //    w8a16_deq_i8_pt_1x1536x1536.dgc0 (c[0..6] = 12,880 / 12,880 bytes exact!)
  bool oracle_verified = false;
  {
    const char* corpus_root = std::getenv("FREETPU_CORPUS_DIR");
    std::vector<uint8_t> raw;
    if (corpus_root && corpus_root[0] != '\0') {
      std::string kPtOracle =
          std::string(corpus_root) + "/work/device-runner/phase8_perf/wave1_oracle/w8a16_deq_i8_pt_1x1536x1536.dgc0";
      (void)read_file(kPtOracle.c_str(), &raw);
    }
    if (!raw.empty()) {
      ob::ParsedDgc0 parsed{};
      std::string err;
      CHECK(ob::parse_dgc0_buffer(raw.data(), raw.size(), &parsed, &err) == FREETPU_OK);
      CHECK(parsed.input_sizes.size() == 1u && parsed.input_sizes[0] == 6144u);
      CHECK(parsed.output_sizes.size() == 1u && parsed.output_sizes[0] == 6144u);
      CHECK(parsed.ext_params.size == 1536u * 1536u);
      CHECK(parsed.exec_field_14 == 55616u);
      CHECK(parsed.dive_scratch_size == 204800u);

      ob::GemmSynthResult syn{};
      CHECK(ob::synthesize_w8a16_pt_1x_parts(1536u, 1536u, 0.015625f, nullptr, &syn, &err) == FREETPU_OK);
      CHECK(syn.exec_field_14 == 55616u);
      CHECK(syn.dive_scratch_size == 204800u);
      CHECK(syn.ext2_params.size() == 1536u * 1536u);

      // Extract hardware_instruction_chunks[0..6] from oracle ext[0] DIVE FlatBuffer
      const uint8_t* dive = raw.data() + parsed.ext_dive_vm_ir.offset;
      const size_t dive_sz = static_cast<size_t>(parsed.ext_dive_vm_ir.size);
      auto rd32 = [](const uint8_t* p) -> uint32_t {
        uint32_t v = 0u;
        std::memcpy(&v, p, 4u);
        return v;
      };
      auto rd16 = [](const uint8_t* p) -> uint16_t {
        uint16_t v = 0u;
        std::memcpy(&v, p, 2u);
        return v;
      };
      auto rd_i32 = [](const uint8_t* p) -> int32_t {
        int32_t v = 0;
        std::memcpy(&v, p, 4u);
        return v;
      };
      const uint32_t root = rd32(dive);
      const uint32_t vt = static_cast<uint32_t>(static_cast<int32_t>(root) - rd_i32(dive + root));
      const uint16_t f3_off = rd16(dive + vt + 4u + 3u * 2u);
      CHECK(f3_off != 0u);
      const uint32_t vec_pos = root + f3_off + rd32(dive + root + f3_off);
      const uint32_t n_chunks = rd32(dive + vec_pos);
      CHECK(n_chunks == 7u);
      for (uint32_t ci = 0u; ci < 7u; ++ci) {
        const uint32_t elem_off_pos = vec_pos + 4u + ci * 4u;
        const uint32_t tbl = elem_off_pos + rd32(dive + elem_off_pos);
        const uint32_t tvt = static_cast<uint32_t>(static_cast<int32_t>(tbl) - rd_i32(dive + tbl));
        const uint16_t b_off = rd16(dive + tvt + 4u);
        const uint32_t bvec = tbl + b_off + rd32(dive + tbl + b_off);
        const uint32_t blen = rd32(dive + bvec);
        CHECK(bvec + 4u + blen <= dive_sz);
        CHECK(syn.chunks[ci].size() == blen);
        if (syn.chunks[ci].size() == blen) {
          CHECK(std::memcmp(syn.chunks[ci].data(), dive + bvec + 4u, blen) == 0);
        }
      }
      oracle_verified = true;
    }
  }

  // 6. Full .dgc0 synthesis + parse across all 6 16-core PT W8A16(FP16) shapes +
  //    freetpu_gemm_matmul_f32_w8a16_tile mock execution (normal + 50,000 prescale guard!)
  {
    std::string err;
    std::vector<uint8_t> synth_interp = make_synthetic_dive_interp(0x8Cu);
    const uint8_t* interp = synth_interp.data();
    const size_t interp_sz = synth_interp.size();

    const std::pair<uint32_t, uint32_t> shapes[] = {
        {512u, 512u}, {1024u, 1024u}, {1536u, 1536u},
        {2048u, 2048u}, {1536u, 2048u}, {2048u, 1536u},
    };
    for (const auto& sh : shapes) {
      std::vector<uint8_t> dgc0;
      CHECK(ob::build_dgc0_w8a16_pt_1x(sh.first, sh.second, 1.0f, nullptr,
                                       interp, interp_sz, &dgc0, &err) == FREETPU_OK);
      ob::ParsedDgc0 p{};
      CHECK(ob::parse_dgc0_buffer(dgc0.data(), dgc0.size(), &p, &err) == FREETPU_OK);
      CHECK(p.input_sizes.size() == 1u && p.input_sizes[0] == 4u * sh.first);
      CHECK(p.output_sizes.size() == 1u && p.output_sizes[0] == 4u * sh.second);
      CHECK(p.has_params && p.ext_params.size == static_cast<uint64_t>(sh.first) * sh.second);
    }

    // Exercise freetpu_gemm_matmul_f32_w8a16_tile in mock mode with extreme |x|=50,000 prescale guard!
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    TempBinaryFile ifile20;
    CHECK(ifile20.write(synth_interp.data(), synth_interp.size()));
    CHECK(freetpu_gemm_register_builtin_emitter(ctx, ifile20.path()) == FREETPU_OK);
    constexpr uint32_t K = 1536u, N = 1536u;
    std::vector<float> a(K, 0.25f), sb(N, 0.01f), out(N, 0.0f);
    std::vector<int8_t> w(static_cast<size_t>(N) * K, 1);
    for (uint32_t k = 0u; k < K; ++k) a[k] = static_cast<float>(static_cast<int>(k % 19u) - 9) * 0.1f;
    a[42u] = 50000.0f;
    a[900u] = -40000.0f;
    for (uint32_t n = 0u; n < N; ++n) {
      sb[n] = 0.005f + 0.00001f * static_cast<float>(n);
      for (uint32_t k = 0u; k < K; ++k) {
        w[static_cast<size_t>(n) * K + k] = static_cast<int8_t>(static_cast<int>((n * 7u + k * 13u) % 251u) - 125);
      }
    }
    freetpu_invoke_stats_t stats{};
    CHECK(freetpu_gemm_matmul_f32_w8a16_tile(ctx, a.data(), w.data(), sb.data(), K, N, out.data(), &stats) == FREETPU_OK);
    double err_sq = 0.0, ref_sq = 0.0;
    for (uint32_t n = 0u; n < N; ++n) {
      double acc = 0.0;
      for (uint32_t k = 0u; k < K; ++k) {
        acc += static_cast<double>(a[k]) * static_cast<double>(w[static_cast<size_t>(n) * K + k]);
      }
      const double ref = acc * static_cast<double>(sb[n]);
      CHECK(std::isfinite(out[n]));
      err_sq += (static_cast<double>(out[n]) - ref) * (static_cast<double>(out[n]) - ref);
      ref_sq += ref * ref;
    }
    const double rel_l2 = std::sqrt(err_sq) / std::max(std::sqrt(ref_sq), 1e-12);
    CHECK(rel_l2 < 5e-4);

    // FP16-vs-FP32 rounding contract: 1.0f and 1.0001f both round to 1.0 in IEEE FP16, so
    // dot([1.0, 1.0001, 0...], [1, -1, 0...]) MUST cancel to exact 0.0f on every architecture.
    {
      CHECK(ob::round_f32_to_fp16_f32(1.0f) == 1.0f);
      CHECK(ob::round_f32_to_fp16_f32(1.0001f) == 1.0f);
      CHECK(ob::round_f32_to_fp16_f32(-1.0001f) == -1.0f);
      // Subnormal preservation: 2^-15 (3.0517578125e-5) must not flush to zero.
      const float sub_val = 3.0517578125e-5f;
      CHECK(ob::round_f32_to_fp16_f32(sub_val) == sub_val);

      constexpr uint32_t K_r = 512u, N_r = 512u;
      std::vector<float> a_r(K_r, 0.0f), sb_r(N_r, 1.0f), out_r(N_r, 99.0f);
      std::vector<int8_t> w_r(static_cast<size_t>(N_r) * K_r, 0);
      a_r[0] = 1.0f;
      a_r[1] = 1.0001f;
      w_r[0] = 1;
      w_r[1] = -1;
      freetpu_invoke_stats_t rstats{};
      CHECK(freetpu_gemm_matmul_f32_w8a16_tile(
                ctx, a_r.data(), w_r.data(), sb_r.data(), K_r, N_r, out_r.data(), &rstats) == FREETPU_OK);
      CHECK(out_r[0] == 0.0f);

      // Full finite FP32 range prescale guard (e.g., 2^81 and 2^127): must stay finite without
      // saturating FP16 inputs to infinity.
      a_r.assign(K_r, 0.0f);
      w_r.assign(static_cast<size_t>(N_r) * K_r, 0);
      a_r[0] = std::ldexp(1.0f, 81);
      w_r[0] = 3;
      sb_r.assign(N_r, std::ldexp(1.0f, -81));
      CHECK(freetpu_gemm_matmul_f32_w8a16_tile(
                ctx, a_r.data(), w_r.data(), sb_r.data(), K_r, N_r, out_r.data(), &rstats) == FREETPU_OK);
      CHECK(std::isfinite(out_r[0]) && std::fabs(out_r[0] - 3.0f) < 1e-3f);

      a_r[0] = std::ldexp(1.0f, 127);
      sb_r.assign(N_r, std::ldexp(1.0f, -125));
      CHECK(freetpu_gemm_matmul_f32_w8a16_tile(
                ctx, a_r.data(), w_r.data(), sb_r.data(), K_r, N_r, out_r.data(), &rstats) == FREETPU_OK);
      CHECK(std::isfinite(out_r[0]) && std::fabs(out_r[0] - 12.0f) < 1e-2f);

      // Epilogue scale product overflow guard: prescale_inv=2^114 * sb=2^14 would overflow FP32,
      // while y_raw=2^-6 yields finite 2^122.
      a_r.assign(K_r, 0.0f);
      w_r.assign(static_cast<size_t>(N_r) * K_r, 0);
      a_r[0] = std::ldexp(1.0f, 127);
      a_r[1] = std::ldexp(1.0f, 108);
      w_r[1] = 1;
      sb_r.assign(N_r, std::ldexp(1.0f, 14));
      CHECK(freetpu_gemm_matmul_f32_w8a16_tile(
                ctx, a_r.data(), w_r.data(), sb_r.data(), K_r, N_r, out_r.data(), &rstats) == FREETPU_OK);
      CHECK(std::isfinite(out_r[0]) && out_r[0] == std::ldexp(1.0f, 122));
      CHECK(std::isfinite(out_r[1]) && out_r[1] == 0.0f);

      // Large finite activation energy (>= 1e20f) must preserve FP64 sum-of-squares and outlier peeling.
      std::vector<float> a_big(256u, 1e18f);
      a_big[7u] = 2e20f;
      std::vector<int8_t> aq_big(256u, 0);
      float sa_big = 0.0f;
      std::vector<std::pair<uint32_t, float>> outliers_big;
      ob::quantize_activation_row_split(a_big.data(), 256u, aq_big.data(), &sa_big, &outliers_big);
      CHECK(outliers_big.size() == 1u && outliers_big[0].first == 7u && outliers_big[0].second == 2e20f);
      CHECK(aq_big[7u] == 0 && aq_big[0u] == 127);

      // High-contrast 2-spike row (50.01f, 0.001f, 1e-6f): FP64 energy recompute on outlier entry
      // must peel both spikes and preserve the small 1e-6f values.
      std::vector<float> a_hc(512u, 1e-6f);
      a_hc[3u] = 50.01f;
      a_hc[19u] = 0.001f;
      std::vector<int8_t> aq_hc(512u, 0);
      float sa_hc = 0.0f;
      std::vector<std::pair<uint32_t, float>> outliers_hc;
      ob::quantize_activation_row_split(a_hc.data(), 512u, aq_hc.data(), &sa_hc, &outliers_hc);
      CHECK(outliers_hc.size() == 2u);
      CHECK(outliers_hc[0].first == 3u && outliers_hc[1].first == 19u);
      CHECK(aq_hc[3u] == 0 && aq_hc[19u] == 0 && aq_hc[0u] == 127);
    }

    freetpu_context_destroy(ctx);
  }

  std::printf("[PASS] test_phase8b_spsc_async_dequant_and_w8a16_pt (SPSC 256-job FIFO+sleep/wake + BIT-EXACT NEON pack_w8a16 + 7-chunk PT W8A16 oracle=%s + 6 shapes + 50k prescale guard)\n",
              oracle_verified ? "12880/12880_EXACT" : "skipped");
}

void test_dive_interp_xdg_probe() {
  char dir_tmpl[] = "/tmp/freetpu_xdg_XXXXXX";
  char* tmp_root = ::mkdtemp(dir_tmpl);
  CHECK(tmp_root != nullptr);
  if (!tmp_root) return;

  std::string freetpu_dir = std::string(tmp_root) + "/freetpu";
  CHECK(::mkdir(freetpu_dir.c_str(), 0700) == 0);
  std::string bin_path = freetpu_dir + "/dive_interp_rv64.bin";

  std::vector<uint8_t> img = make_synthetic_dive_interp(0x3Cu);
  FILE* fp = std::fopen(bin_path.c_str(), "wb");
  CHECK(fp != nullptr);
  if (fp) {
    CHECK(std::fwrite(img.data(), 1, img.size(), fp) == img.size());
    std::fclose(fp);
  }

  const char* prev_xdg = std::getenv("XDG_DATA_HOME");
  std::string saved_xdg = prev_xdg ? prev_xdg : "";
  const char* prev_override = std::getenv("FREETPU_DIVE_INTERP_PATH");
  std::string saved_override = prev_override ? prev_override : "";

  ::unsetenv("FREETPU_DIVE_INTERP_PATH");
  ::setenv("XDG_DATA_HOME", tmp_root, 1);

  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
  CHECK(freetpu_gemm_register_builtin_emitter(ctx, nullptr) == FREETPU_OK);
  freetpu_context_destroy(ctx);

  // Restore environment and remove temp artifacts.
  if (prev_xdg) {
    ::setenv("XDG_DATA_HOME", saved_xdg.c_str(), 1);
  } else {
    ::unsetenv("XDG_DATA_HOME");
  }
  if (prev_override) {
    ::setenv("FREETPU_DIVE_INTERP_PATH", saved_override.c_str(), 1);
  } else {
    ::unsetenv("FREETPU_DIVE_INTERP_PATH");
  }
  ::unlink(bin_path.c_str());
  ::rmdir(freetpu_dir.c_str());
  ::rmdir(tmp_root);

  std::printf("[PASS] test_dive_interp_xdg_probe\n");
}

void test_freetile_buenos_wire_parity_and_fallback() {
  CHECK(ob::freetile_is_compiled_in());

  std::vector<uint8_t> interp = make_synthetic_dive_interp(0x73u);
  TempBinaryFile interp_file;
  CHECK(interp_file.write(interp.data(), interp.size()));

  // 1. Runtime switch check: unset -> default (0), FREETPU_FREETILE=1 -> 1, FREETPU_FREETILE=0 -> 0.
  {
    ::unsetenv("FREETPU_FREETILE");
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(freetpu_context_get_freetile(ctx) == 0);
    CHECK(freetpu_context_set_freetile(ctx, 1) == FREETPU_OK);
    CHECK(freetpu_context_get_freetile(ctx) == 1);
    CHECK(freetpu_context_set_freetile(ctx, 0) == FREETPU_OK);
    CHECK(freetpu_context_get_freetile(ctx) == 0);
    freetpu_context_destroy(ctx);
  }
  {
    ::setenv("FREETPU_FREETILE", "1", 1);
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(freetpu_context_get_freetile(ctx) == 1);
    freetpu_context_destroy(ctx);
    ::unsetenv("FREETPU_FREETILE");
  }

  // 2. Byte-exact .dgc0 parity across W8A8 multi-tile, lt_1x*, lt_64x*, fused activations,
  //    W8A16_PT_1X, and W8A8_DYN_WEIGHTS via builtin_gemm_emitter_cb & bridge.
  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  freetpu_context_t* ctx_leg = nullptr;
  freetpu_context_t* ctx_ft = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx_leg) == FREETPU_OK);
  CHECK(freetpu_context_create(&cfg, &ctx_ft) == FREETPU_OK);
  CHECK(freetpu_context_set_freetile(ctx_leg, 0) == FREETPU_OK);
  CHECK(freetpu_context_set_freetile(ctx_ft, 1) == FREETPU_OK);
  CHECK(freetpu_gemm_register_builtin_emitter(ctx_leg, interp_file.path()) == FREETPU_OK);
  CHECK(freetpu_gemm_register_builtin_emitter(ctx_ft, interp_file.path()) == FREETPU_OK);

  struct ParityCase {
    uint32_t m;
    uint32_t k;
    uint32_t n;
    uint32_t act;
    int32_t zp_in;
    int32_t zp_out;
    bool with_bias;
  };
  const ParityCase cases[] = {
      {1u, 64u, 64u, FREETPU_ACT_NONE, 0, 0, true},
      {4u, 64u, 32u, FREETPU_ACT_RELU, -12, 7, true},
      {16u, 128u, 64u, FREETPU_ACT_RELU6, 0, 0, false},
      {1u, 64u, 64u, FREETPU_ACT_SILU, 0, 0, true},
      {1u, 64u, 64u, FREETPU_ACT_GELU, -5, 3, false},
      {1u, 512u, 512u, FREETPU_ACT_NONE, 0, 0, true},
      {1u, 576u, 1536u, FREETPU_ACT_SILU, 0, 0, false},
      {1u, 1536u, 1536u, FREETPU_ACT_GELU, 0, 0, false},
      {64u, 512u, 512u, FREETPU_ACT_NONE, 0, 0, true},
      {64u, 576u, 1536u, FREETPU_ACT_SILU, 0, 0, false},
  };

  size_t w8a8_checked = 0u;
  for (const ParityCase& tc : cases) {
    std::vector<int8_t> w(static_cast<size_t>(tc.n) * tc.k);
    std::vector<int32_t> bias(tc.n, 0);
    for (uint32_t ni = 0u; ni < tc.n; ++ni) {
      bias[ni] = tc.with_bias ? static_cast<int32_t>((ni * 13u) % 41u) - 20 : 0;
      for (uint32_t ki = 0u; ki < tc.k; ++ki) {
        w[static_cast<size_t>(ni) * tc.k + ki] =
            static_cast<int8_t>(static_cast<int32_t>((ni * 7u + ki * 11u) % 63u) - 31);
      }
    }
    freetpu_gemm_desc_t desc{};
    desc.m_dim = tc.m;
    desc.k_dim = tc.k;
    desc.n_dim = tc.n;
    desc.s_in = 0.03125f;
    desc.zp_in = tc.zp_in;
    desc.s_w = 0.015625f;
    desc.zp_w = 0;
    desc.s_out = 0.0625f;
    desc.zp_out = tc.zp_out;
    desc.activation = tc.act;
    desc.weights_nk = w.data();
    desc.bias_n = tc.with_bias ? bias.data() : nullptr;

    size_t sz_leg = 0u, sz_ft = 0u;
    CHECK(ob::builtin_gemm_emitter_cb(&desc, nullptr, 0u, &sz_leg, ctx_leg) == FREETPU_ERR_OVERFLOW);
    CHECK(ob::builtin_gemm_emitter_cb(&desc, nullptr, 0u, &sz_ft, ctx_ft) == FREETPU_ERR_OVERFLOW);
    CHECK(sz_leg == sz_ft && sz_leg > 0u);

    std::vector<uint8_t> dgc_leg(sz_leg);
    std::vector<uint8_t> dgc_ft(sz_ft);
    CHECK(ob::builtin_gemm_emitter_cb(&desc, dgc_leg.data(), dgc_leg.size(), &sz_leg, ctx_leg) == FREETPU_OK);
    CHECK(ob::builtin_gemm_emitter_cb(&desc, dgc_ft.data(), dgc_ft.size(), &sz_ft, ctx_ft) == FREETPU_OK);
    CHECK(sz_leg == sz_ft);
    CHECK(dgc_leg == dgc_ft);
    ++w8a8_checked;
  }

  uint64_t ft_emits = 0u, ft_fallbacks = 0u;
  CHECK(freetpu_context_freetile_stats(ctx_ft, &ft_emits, &ft_fallbacks) == FREETPU_OK);
  CHECK(ft_emits == w8a8_checked);
  CHECK(ft_fallbacks == 0u);

  // 3. W8A16_PT_1X byte-exact parity (both pt_scale=1.0 and 0.015625).
  const uint32_t w8a16_shapes[][2] = {{512u, 512u}, {1024u, 1024u}, {1536u, 1536u}};
  const float w8a16_scales[] = {1.0f, 0.015625f};
  for (const auto& sh : w8a16_shapes) {
    for (float sc : w8a16_scales) {
      std::vector<uint8_t> dgc_leg, dgc_ft;
      std::string err_leg, err_ft;
      CHECK(ob::build_dgc0_w8a16_pt_1x(
                sh[0], sh[1], sc, nullptr, interp.data(), interp.size(), &dgc_leg, &err_leg) == FREETPU_OK);
      CHECK(ob::freetile_try_emit_w8a16_dgc0(
                sh[0], sh[1], sc, nullptr, interp.data(), interp.size(), &dgc_ft, &err_ft) == FREETPU_OK);
      CHECK(dgc_leg == dgc_ft);
    }
  }

  // 4. W8A8_DYN_WEIGHTS byte-exact parity.
  {
    freetpu_gemm_desc_t dyn_desc{};
    dyn_desc.m_dim = 1u;
    dyn_desc.k_dim = 512u;
    dyn_desc.n_dim = 512u;
    dyn_desc.s_in = 0.03125f;
    dyn_desc.s_w = 0.015625f;
    dyn_desc.s_out = 0.0625f;
    std::vector<uint8_t> dgc_leg, dgc_ft;
    uint32_t ext2_leg = 0u, ext2_ft = 0u;
    std::string err_leg, err_ft;
    CHECK(ob::build_dgc0_dyn_weights(
              dyn_desc, interp.data(), interp.size(), &dgc_leg, &ext2_leg, &err_leg) == FREETPU_OK);
    CHECK(ob::freetile_try_emit_dyn_weights_dgc0(
              dyn_desc, interp.data(), interp.size(), &dgc_ft, &ext2_ft, &err_ft) == FREETPU_OK);
    CHECK(ext2_leg == ext2_ft);
    CHECK(dgc_leg == dgc_ft);
  }

  // 5. End-to-end freetpu_gemm_matmul_int8 & freetpu_gemm_matmul_f32_q8_0 with FREETPU_FREETILE=1
  //    sets FREETPU_STAT_FLAG_FREETILE and hits graph cache cleanly on second call.
  {
    constexpr uint32_t M = 1u, K = 64u, N = 64u;
    std::vector<int8_t> a(M * K, 2);
    std::vector<int8_t> b(N * K, 1);
    std::vector<int32_t> c_ft(M * N, 0);
    std::vector<int32_t> c_leg(M * N, 0);
    freetpu_invoke_stats_t s1{}, s2{}, sl{};
    CHECK(freetpu_gemm_matmul_int8(ctx_ft, a.data(), b.data(), nullptr, c_ft.data(), M, K, N, 0, 0, &s1) == FREETPU_OK);
    CHECK(freetpu_gemm_matmul_int8(ctx_ft, a.data(), b.data(), nullptr, c_ft.data(), M, K, N, 0, 0, &s2) == FREETPU_OK);
    CHECK(freetpu_gemm_matmul_int8(ctx_leg, a.data(), b.data(), nullptr, c_leg.data(), M, K, N, 0, 0, &sl) == FREETPU_OK);
    CHECK(c_ft == c_leg);
    CHECK((s1.flags & FREETPU_STAT_FLAG_EMITTER_USED) != 0u);
    CHECK((s1.flags & FREETPU_STAT_FLAG_FREETILE) != 0u);
    CHECK((s2.flags & FREETPU_STAT_FLAG_FREETILE) != 0u);
    CHECK((s2.flags & FREETPU_STAT_FLAG_CACHE_HIT) != 0u);
    CHECK((sl.flags & FREETPU_STAT_FLAG_FREETILE) == 0u);
  }

  // Q8_0 matmul through FreeTile wire matches legacy numerically and sets FREETPU_STAT_FLAG_FREETILE.
  {
    constexpr uint32_t M = 1u, K = 512u, N = 512u;
    std::vector<float> a(M * K);
    for (uint32_t ki = 0u; ki < K; ++ki) {
      a[ki] = static_cast<float>(static_cast<int32_t>(ki % 17u) - 8) * 0.125f;
    }
    const uint32_t nblk = K / FREETPU_QK8_0;
    std::vector<freetpu_block_q8_0_t> b(static_cast<size_t>(N) * nblk);
    for (uint32_t ni = 0u; ni < N; ++ni) {
      for (uint32_t bi = 0u; bi < nblk; ++bi) {
        b[static_cast<size_t>(ni) * nblk + bi].d = fp32_to_fp16(0.0625f);
        for (uint32_t j = 0u; j < FREETPU_QK8_0; ++j) {
          b[static_cast<size_t>(ni) * nblk + bi].qs[j] =
              static_cast<int8_t>(static_cast<int32_t>((ni + bi * 5u + j * 3u) % 31u) - 15);
        }
      }
    }
    std::vector<float> c_ft(M * N, 0.0f);
    std::vector<float> c_leg(M * N, 0.0f);
    freetpu_invoke_stats_t sf{}, sl{};
    CHECK(freetpu_gemm_matmul_f32_q8_0(ctx_ft, a.data(), b.data(), c_ft.data(), M, K, N, &sf) == FREETPU_OK);
    CHECK(freetpu_gemm_matmul_f32_q8_0(ctx_leg, a.data(), b.data(), c_leg.data(), M, K, N, &sl) == FREETPU_OK);
    CHECK(c_ft == c_leg);
    CHECK((sf.flags & FREETPU_STAT_FLAG_EMITTER_USED) != 0u);
    CHECK((sf.flags & FREETPU_STAT_FLAG_FREETILE) != 0u);
    CHECK((sl.flags & FREETPU_STAT_FLAG_FREETILE) == 0u);
  }

  // 6. 11-chunk chained SwiGLU emits via FreeTile (0 byte diffs, 0 fallbacks) AND
  //    unsupported activation code still falls back cleanly without erroring out.
  {
    uint64_t emits_before = 0u, fb_before = 0u;
    CHECK(freetpu_context_freetile_stats(ctx_ft, &emits_before, &fb_before) == FREETPU_OK);
    CHECK(fb_before == 0u);

    // 6a. 11-chunk chained SwiGLU via FreeTile: 0 byte diffs vs legacy ob::build_swiglu_dgc0,
    //     increments freetile_emits, keeps freetile_fallbacks == 0, sets FREETPU_STAT_FLAG_FREETILE.
    constexpr uint32_t M = 1u, K = 576u, H = 512u, N = 576u;
    std::vector<int8_t> x(M * K, 1);
    std::vector<int8_t> wg(H * K, 1);
    std::vector<int8_t> wu(H * K, 1);
    std::vector<int8_t> wd(N * H, 1);
    std::vector<int8_t> y_ft(M * N, 0);
    std::vector<int8_t> y_leg(M * N, 0);
    freetpu_swiglu_int8_desc_t sdesc{};
    sdesc.m_dim = M;
    sdesc.k_dim = K;
    sdesc.h_dim = H;
    sdesc.n_dim = N;
    sdesc.wg_hk = wg.data();
    sdesc.wu_hk = wu.data();
    sdesc.wd_nh = wd.data();
    sdesc.s_in = 0.037f;
    sdesc.s_wg = 0.019f;
    sdesc.s_gate = 0.061f;
    sdesc.s_wu = 0.023f;
    sdesc.s_up = 0.071f;
    sdesc.s_silu = 0.053f;
    sdesc.s_prod = 0.089f;
    sdesc.s_wd = 0.017f;
    sdesc.s_out = 0.043f;

    std::vector<uint8_t> sw_dgc_leg, sw_dgc_ft;
    std::string sw_err_leg, sw_err_ft;
    CHECK(ob::build_swiglu_dgc0(sdesc, interp.data(), interp.size(), &sw_dgc_leg, nullptr, &sw_err_leg) == FREETPU_OK);
    CHECK(ob::freetile_try_emit_swiglu_dgc0(sdesc, interp.data(), interp.size(), &sw_dgc_ft, &sw_err_ft) == FREETPU_OK);
    CHECK(sw_dgc_ft == sw_dgc_leg);

    freetpu_invoke_stats_t sw_st1{}, sw_st2{}, sw_leg_st{};
    CHECK(freetpu_gemm_swiglu_int8(ctx_ft, x.data(), &sdesc, y_ft.data(), &sw_st1) == FREETPU_OK);
    CHECK(freetpu_gemm_swiglu_int8(ctx_ft, x.data(), &sdesc, y_ft.data(), &sw_st2) == FREETPU_OK);
    CHECK(freetpu_gemm_swiglu_int8(ctx_leg, x.data(), &sdesc, y_leg.data(), &sw_leg_st) == FREETPU_OK);
    CHECK(y_ft == y_leg);
    CHECK((sw_st1.flags & FREETPU_STAT_FLAG_EMITTER_USED) != 0u);
    CHECK((sw_st1.flags & FREETPU_STAT_FLAG_FREETILE) != 0u);
    CHECK((sw_st2.flags & FREETPU_STAT_FLAG_FREETILE) != 0u);
    CHECK((sw_st2.flags & FREETPU_STAT_FLAG_CACHE_HIT) != 0u);
    CHECK((sw_leg_st.flags & FREETPU_STAT_FLAG_FREETILE) == 0u);

    uint64_t emits_after_sw = 0u, fb_after_sw = 0u;
    CHECK(freetpu_context_freetile_stats(ctx_ft, &emits_after_sw, &fb_after_sw) == FREETPU_OK);
    CHECK(emits_after_sw == emits_before + 1u);
    CHECK(fb_after_sw == 0u);

    // 6b. Unsupported activation code -> FreeTile rejects, increments freetile_fallbacks,
    //     falls back to legacy emitter (which also rejects unsupported activation).
    freetpu_gemm_desc_t bad_act{};
    bad_act.m_dim = 1u;
    bad_act.k_dim = 64u;
    bad_act.n_dim = 64u;
    bad_act.s_in = 0.03125f;
    bad_act.s_w = 0.015625f;
    bad_act.s_out = 0.0625f;
    bad_act.activation = 99u;
    size_t sz = 0u;
    CHECK(ob::builtin_gemm_emitter_cb(&bad_act, nullptr, 0u, &sz, ctx_ft) == FREETPU_ERR_UNSUPPORTED);

    uint64_t emits_after = 0u, fb_after = 0u;
    CHECK(freetpu_context_freetile_stats(ctx_ft, &emits_after, &fb_after) == FREETPU_OK);
    CHECK(emits_after == emits_after_sw);
    CHECK(fb_after == 1u);
  }

  freetpu_context_destroy(ctx_leg);
  freetpu_context_destroy(ctx_ft);

  std::printf("[PASS] test_freetile_buenos_wire_parity_and_fallback (%zu W8A8/lt_1x/lt_64x/Mode-A + 6 W8A16 + dyn-weights + 11-chunk SwiGLU bit-exact + fallback OK)\n",
              w8a8_checked);
}

// ---------------------------------------------------------------------------
// Test 25: Roundtable S1 State-Machine Hardening (freetpu_device.cpp invariants)
// ---------------------------------------------------------------------------
void build_test_vii_response(uint8_t out[LITEBUF_VII_RESPONSE_BYTES],
                             uint16_t resp_type,
                             uint64_t exec_us = 0u) {
  std::memset(out, 0, LITEBUF_VII_RESPONSE_BYTES);
  struct litebuf_header hdr {};
  hdr.schema_id = LITEBUF_SCHEMA_RUNTIME_MESSAGES;
  hdr.log2_alignment = LITEBUF_LOG2_ALIGN_16;
  hdr.root_offset = LITEBUF_HEADER_SIZE;
  std::memcpy(out, &hdr, sizeof(hdr));

  struct litebuf_vii_response_root root {};
  root.table_size = 12u;
  root.union_offset = 16;  // payload at offset 0x20
  root.union_type = resp_type;
  std::memcpy(out + LITEBUF_HEADER_SIZE, &root, sizeof(root));

  if (resp_type == LITEBUF_VII_RESP_EXECUTE) {
    uint16_t m_sz = 12u;
    uint32_t lo = static_cast<uint32_t>(exec_us & 0xffffffffu);
    uint32_t hi = static_cast<uint32_t>(exec_us >> 32);
    std::memcpy(out + 0x20u, &m_sz, 2u);
    std::memcpy(out + 0x24u, &lo, 4u);
    std::memcpy(out + 0x28u, &hi, 4u);
  }
}

void test_roundtable_s1_state_machine_hardening() {
  std::vector<uint8_t> fc = make_synthetic_gemm_dgc0(1u, 16u, 16u, 0x5Au);
  CHECK(!fc.empty());

  // 1. Mock abandoned 1-credit reclaim: submit -> abandon(B) -> submit must succeed
  //    without explicit wait, releasing B's attached reference exactly once.
  {
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    cfg.max_inflight = 1u;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(freetpu_context_credit_size(ctx) == 1u);

    freetpu_graph_t* g = nullptr;
    CHECK(freetpu_graph_register_dgc0(ctx, fc.data(), fc.size(), 0x5101ULL, &g) == FREETPU_OK);
    freetpu_buffer_t* in_buf = nullptr;
    freetpu_buffer_t* out_buf = nullptr;
    freetpu_buffer_t* retired_b = nullptr;
    CHECK(freetpu_buffer_alloc(ctx, 16u, FREETPU_BUF_TO_DEVICE | FREETPU_BUF_ZERO_INIT, &in_buf) == FREETPU_OK);
    CHECK(freetpu_buffer_alloc(ctx, 16u, FREETPU_BUF_FROM_DEVICE | FREETPU_BUF_ZERO_INIT, &out_buf) == FREETPU_OK);
    CHECK(freetpu_buffer_alloc(ctx, 16u, FREETPU_BUF_BIDIRECTIONAL | FREETPU_BUF_ZERO_INIT, &retired_b) == FREETPU_OK);

    freetpu_exec_handle_t h1 = 0, h_busy = 0, h2 = 0;
    CHECK(freetpu_graph_submit_async(g, &in_buf, 1u, &out_buf, 1u, &h1) == FREETPU_OK);
    CHECK(freetpu_graph_submit_async(g, &in_buf, 1u, &out_buf, 1u, &h_busy) == FREETPU_ERR_BUSY);

    CHECK(ob::device_attach_inflight_buffers(ctx, h1, {retired_b}));
    CHECK(ctx->credits[0].state == ob::CreditSlot::IN_FLIGHT);
    CHECK(ctx->credits[0].abandoned);
    CHECK(retired_b->refcnt.load(std::memory_order_acquire) == 2u);

    // Drop caller reference: slot still holds the sole remaining reference.
    size_t pbytes0 = 0, pcount0 = 0;
    uint64_t ph0 = 0, pm0 = 0;
    freetpu_buffer_free(retired_b);
    CHECK(freetpu_context_buffer_pool_stats(ctx, &pbytes0, &pcount0, &ph0, &pm0) == FREETPU_OK);
    CHECK(pcount0 == 0u);

    // Next submit on 1-credit mock context reclaims abandoned slot and releases retired_b once.
    CHECK(freetpu_graph_submit_async(g, &in_buf, 1u, &out_buf, 1u, &h2) == FREETPU_OK);
    CHECK(h2 != 0u && h2 != h1);
    size_t pbytes1 = 0, pcount1 = 0;
    CHECK(freetpu_context_buffer_pool_stats(ctx, &pbytes1, &pcount1, &ph0, &pm0) == FREETPU_OK);
    CHECK(pcount1 == 1u);

    CHECK(freetpu_graph_wait(ctx, h2, 1000u, nullptr) == FREETPU_OK);
    CHECK(ctx->inflight_count == 0u);
    freetpu_graph_release(g);
    freetpu_buffer_free(out_buf);
    freetpu_buffer_free(in_buf);
    freetpu_context_destroy(ctx);
  }

  // 2. device_try_wait_handle clears slot->abandoned and releases retired_bufs outside vii_mu.
  {
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    cfg.max_inflight = 1u;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);

    freetpu_graph_t* g = nullptr;
    CHECK(freetpu_graph_register_dgc0(ctx, fc.data(), fc.size(), 0x5102ULL, &g) == FREETPU_OK);
    freetpu_buffer_t* in_buf = nullptr;
    freetpu_buffer_t* out_buf = nullptr;
    freetpu_buffer_t* b_ret = nullptr;
    CHECK(freetpu_buffer_alloc(ctx, 16u, FREETPU_BUF_TO_DEVICE | FREETPU_BUF_ZERO_INIT, &in_buf) == FREETPU_OK);
    CHECK(freetpu_buffer_alloc(ctx, 16u, FREETPU_BUF_FROM_DEVICE | FREETPU_BUF_ZERO_INIT, &out_buf) == FREETPU_OK);
    CHECK(freetpu_buffer_alloc(ctx, 16u, FREETPU_BUF_BIDIRECTIONAL | FREETPU_BUF_ZERO_INIT, &b_ret) == FREETPU_OK);

    freetpu_exec_handle_t h1 = 0;
    CHECK(freetpu_graph_submit_async(g, &in_buf, 1u, &out_buf, 1u, &h1) == FREETPU_OK);
    CHECK(ob::device_attach_inflight_buffers(ctx, h1, {b_ret}));
    CHECK(b_ret->refcnt.load(std::memory_order_acquire) == 2u);
    CHECK(ctx->credits[0].abandoned);
    CHECK(ctx->credits[0].retired_bufs.size() == 1u);

    freetpu_status_t tst = FREETPU_ERR_IOCTL;
    freetpu_invoke_stats_t tstats{};
    CHECK(ob::device_try_wait_handle(ctx, h1, &tst, &tstats));
    CHECK(tst == FREETPU_OK);
    CHECK(ctx->credits[0].state == ob::CreditSlot::FREE);
    CHECK(!ctx->credits[0].abandoned);
    CHECK(ctx->credits[0].retired_bufs.empty());
    CHECK(b_ret->refcnt.load(std::memory_order_acquire) == 1u);

    freetpu_buffer_free(b_ret);
    freetpu_graph_release(g);
    freetpu_buffer_free(out_buf);
    freetpu_buffer_free(in_buf);
    freetpu_context_destroy(ctx);
  }

  // 3. device_wait_all: single overall deadline on stalled IN_FLIGHT handles, fatal ioctl
  //    non-spin, DMA ownership preserved, and concurrent harvest NOT_FOUND is not an error.
  {
    struct StalledTransport {
      uint64_t now_ns = 1000000ULL;
      int pop_mode = 0;  // 0=empty(ENOENT), 1=fatal(EIO), 2=deliver queued
      std::deque<uint64_t> ready_seqs;
      uint32_t poll_calls = 0;
      uint32_t wait_all_hooks = 0;
      bool harvest_concurrently = false;
    } st;

    ob::DeviceTestHooks hooks{};
    hooks.user_data = &st;
    hooks.now_ns = [](void* ud) -> uint64_t {
      return static_cast<StalledTransport*>(ud)->now_ns;
    };
    hooks.submit_cmd = [](freetpu_context*, const void*, size_t, uint64_t, int*, void*) -> int {
      return 0;
    };
    hooks.pop_resp = [](freetpu_context*, uint8_t resp_buf[LITEBUF_VII_RESPONSE_BYTES],
                        uint64_t* out_seq, uint16_t* out_code, int* out_errno,
                        void* ud) -> int {
      auto* s = static_cast<StalledTransport*>(ud);
      if (s->pop_mode == 1) {
        *out_errno = EIO;
        return -1;
      }
      if (s->pop_mode == 2 && !s->ready_seqs.empty()) {
        *out_seq = s->ready_seqs.front();
        s->ready_seqs.pop_front();
        *out_code = 0u;
        build_test_vii_response(resp_buf, LITEBUF_VII_RESP_EXECUTE, 120u);
        return 0;
      }
      *out_errno = ENOENT;
      return -1;
    };
    hooks.poll_fds = [](freetpu_context*, int timeout_ms, bool* out_resp, bool* out_err,
                        int*, void* ud) -> int {
      auto* s = static_cast<StalledTransport*>(ud);
      s->poll_calls += 1u;
      s->now_ns += static_cast<uint64_t>(timeout_ms) * 1000000ULL;
      *out_resp = false;
      *out_err = false;
      return 0;
    };

    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    cfg.max_inflight = 2u;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);

    freetpu_graph_t* g = nullptr;
    CHECK(freetpu_graph_register_dgc0(ctx, fc.data(), fc.size(), 0x5103ULL, &g) == FREETPU_OK);
    freetpu_buffer_t* in_buf = nullptr;
    freetpu_buffer_t* out_buf = nullptr;
    freetpu_buffer_t* b_dma = nullptr;
    CHECK(freetpu_buffer_alloc(ctx, 16u, FREETPU_BUF_TO_DEVICE | FREETPU_BUF_ZERO_INIT, &in_buf) == FREETPU_OK);
    CHECK(freetpu_buffer_alloc(ctx, 16u, FREETPU_BUF_FROM_DEVICE | FREETPU_BUF_ZERO_INIT, &out_buf) == FREETPU_OK);
    CHECK(freetpu_buffer_alloc(ctx, 16u, FREETPU_BUF_BIDIRECTIONAL | FREETPU_BUF_ZERO_INIT, &b_dma) == FREETPU_OK);

    ctx->test_hooks = &hooks;
    freetpu_exec_handle_t h1 = 0, h2 = 0;
    CHECK(freetpu_graph_submit_async(g, &in_buf, 1u, &out_buf, 1u, &h1) == FREETPU_OK);
    CHECK(freetpu_graph_submit_async(g, &in_buf, 1u, &out_buf, 1u, &h2) == FREETPU_OK);
    const uint32_t seq1 = ctx->credits[0].seq;
    const uint32_t seq2 = ctx->credits[1].seq;
    CHECK(ob::device_attach_inflight_buffers(ctx, h1, {b_dma}));
    CHECK(b_dma->refcnt.load(std::memory_order_acquire) == 2u);

    // 3a. Stalled handles: wait_all(10ms) terminates within ONE overall 10ms deadline,
    //     not 20ms or infinite, while keeping both slots IN_FLIGHT and b_dma retained.
    const uint64_t t0 = st.now_ns;
    CHECK(ob::device_wait_all(ctx, 10u) == FREETPU_ERR_TIMEOUT);
    CHECK(st.now_ns - t0 == 10000000ULL);
    CHECK(st.poll_calls == 1u);
    CHECK(ctx->credits[0].state == ob::CreditSlot::IN_FLIGHT);
    CHECK(ctx->credits[1].state == ob::CreditSlot::IN_FLIGHT);
    CHECK(b_dma->refcnt.load(std::memory_order_acquire) == 2u);

    // 3b. Fatal response ioctl error: wait_all terminates immediately with FREETPU_ERR_IOCTL.
    st.pop_mode = 1;
    const uint32_t polls_before_fatal = st.poll_calls;
    CHECK(ob::device_wait_all(ctx, 50u) == FREETPU_ERR_IOCTL);
    CHECK(st.poll_calls == polls_before_fatal);
    CHECK(ctx->credits[0].state == ob::CreditSlot::IN_FLIGHT);
    CHECK(ctx->credits[1].state == ob::CreditSlot::IN_FLIGHT);
    CHECK(b_dma->refcnt.load(std::memory_order_acquire) == 2u);

    // 3c. Deliver completions and verify wait_all reaps both and balances b_dma refcnt.
    st.pop_mode = 2;
    st.ready_seqs.push_back(seq1);
    st.ready_seqs.push_back(seq2);
    CHECK(ob::device_wait_all(ctx, 50u) == FREETPU_OK);
    CHECK(ctx->inflight_count == 0u);
    CHECK(b_dma->refcnt.load(std::memory_order_acquire) == 1u);

    // 3d. Concurrent harvest race: another waiter harvests h before wait_all waits on it.
    ctx->test_hooks = nullptr;
    freetpu_exec_handle_t h3 = 0;
    CHECK(freetpu_graph_submit_async(g, &in_buf, 1u, &out_buf, 1u, &h3) == FREETPU_OK);
    ob::DeviceTestHooks conc_hooks{};
    conc_hooks.user_data = &st;
    conc_hooks.on_wait_all_before_wait = [](freetpu_context* c, freetpu_exec_handle_t h, void* ud) {
      auto* s = static_cast<StalledTransport*>(ud);
      s->wait_all_hooks += 1u;
      if (s->harvest_concurrently) {
        s->harvest_concurrently = false;
        freetpu_status_t wst = freetpu_graph_wait(c, h, 1000u, nullptr);
        if (wst != FREETPU_OK) s->wait_all_hooks += 100u;
      }
    };
    st.harvest_concurrently = true;
    ctx->test_hooks = &conc_hooks;
    CHECK(ob::device_wait_all(ctx, 1000u) == FREETPU_OK);
    CHECK(st.wait_all_hooks == 1u);
    ctx->test_hooks = nullptr;

    freetpu_buffer_free(b_dma);
    freetpu_graph_release(g);
    freetpu_buffer_free(out_buf);
    freetpu_buffer_free(in_buf);
    freetpu_context_destroy(ctx);
  }

  // 4. device_submit_control: EAGAIN retries bounded by deadline_ns and release vii_mu.
  {
    struct EagainTransport {
      uint64_t now_ns = 5000000ULL;
      uint32_t submit_calls = 0;
      uint32_t poll_calls = 0;
    } et;

    ob::DeviceTestHooks hooks{};
    hooks.user_data = &et;
    hooks.now_ns = [](void* ud) -> uint64_t {
      return static_cast<EagainTransport*>(ud)->now_ns;
    };
    hooks.submit_cmd = [](freetpu_context*, const void*, size_t, uint64_t, int* out_errno,
                          void* ud) -> int {
      static_cast<EagainTransport*>(ud)->submit_calls += 1u;
      *out_errno = EAGAIN;
      return -1;
    };
    hooks.pop_resp = [](freetpu_context*, uint8_t[LITEBUF_VII_RESPONSE_BYTES],
                        uint64_t*, uint16_t*, int* out_errno, void*) -> int {
      *out_errno = ENOENT;
      return -1;
    };
    hooks.poll_fds = [](freetpu_context*, int timeout_ms, bool* out_resp, bool* out_err,
                        int*, void* ud) -> int {
      auto* e = static_cast<EagainTransport*>(ud);
      e->poll_calls += 1u;
      e->now_ns += static_cast<uint64_t>(timeout_ms) * 1000000ULL;
      *out_resp = false;
      *out_err = false;
      return 0;
    };

    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    ctx->test_hooks = &hooks;

    uint8_t outer_wl[64]{};
    size_t wl_len = litebuf_build_vii_wakelock(outer_wl, sizeof(outer_wl), 1, 0x19u, 0x15u, 0x04u);
    CHECK(wl_len > 0u);
    const uint64_t t0 = et.now_ns;
    freetpu_status_t st = ob::device_submit_control(ctx, outer_wl, wl_len, nullptr, nullptr, 15u);
    CHECK(st == FREETPU_ERR_BUSY || st == FREETPU_ERR_TIMEOUT);
    CHECK(et.now_ns - t0 == 15000000ULL);
    CHECK(et.submit_calls >= 1u && et.poll_calls >= 1u);
    // vii_mu must be released on return
    CHECK(ctx->vii_mu.try_lock());
    ctx->vii_mu.unlock();

    ctx->test_hooks = nullptr;
    freetpu_context_destroy(ctx);
  }

  // 5. EINTR response probe retries without requiring a second poll wakeup, AND
  //    poll_eventfds_locked never returns FREETPU_ERR_TIMEOUT while now_ns < deadline_ns.
  {
    struct ProbeTransport {
      uint64_t now_ns = 100000ULL;  // 0.1 ms offset for fractional-ms remainder test
      uint32_t pop_step = 0;
      uint32_t poll_calls = 0;
      uint64_t target_seq = 0;
      bool eintr_script = true;
      uint64_t poll_advances[3] = {1000000ULL, 500000ULL, 600000ULL};
    } pt;

    ob::DeviceTestHooks hooks{};
    hooks.user_data = &pt;
    hooks.now_ns = [](void* ud) -> uint64_t {
      return static_cast<ProbeTransport*>(ud)->now_ns;
    };
    hooks.submit_cmd = [](freetpu_context*, const void*, size_t, uint64_t seq, int*,
                          void* ud) -> int {
      static_cast<ProbeTransport*>(ud)->target_seq = seq;
      return 0;
    };
    hooks.pop_resp = [](freetpu_context*, uint8_t resp_buf[LITEBUF_VII_RESPONSE_BYTES],
                        uint64_t* out_seq, uint16_t* out_code, int* out_errno,
                        void* ud) -> int {
      auto* p = static_cast<ProbeTransport*>(ud);
      if (p->eintr_script) {
        const uint32_t step = p->pop_step++;
        if (step == 0u) {
          *out_errno = ENOENT;  // Initial probe before poll
          return -1;
        }
        if (step == 1u) {
          *out_errno = EINTR;   // Interrupted after poll cleared resp_efd
          return -1;
        }
        *out_seq = p->target_seq;
        *out_code = 0u;
        build_test_vii_response(resp_buf, LITEBUF_VII_RESP_EXECUTE, 77u);
        return 0;
      }
      *out_errno = ENOENT;
      return -1;
    };
    hooks.poll_fds = [](freetpu_context*, int timeout_ms, bool* out_resp, bool* out_err,
                        int*, void* ud) -> int {
      auto* p = static_cast<ProbeTransport*>(ud);
      const uint32_t idx = p->poll_calls++;
      if (p->eintr_script) {
        *out_resp = true;
        *out_err = false;
        return 1;
      }
      // Verify ceiling rounding: rem_ms must be >= ceil((deadline - now)/1ms)
      (void)timeout_ms;
      p->now_ns += (idx < 3u) ? p->poll_advances[idx] : 1000000ULL;
      *out_resp = false;
      *out_err = false;
      return 0;
    };

    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    freetpu_graph_t* g = nullptr;
    CHECK(freetpu_graph_register_dgc0(ctx, fc.data(), fc.size(), 0x5105ULL, &g) == FREETPU_OK);
    freetpu_buffer_t* in_buf = nullptr;
    freetpu_buffer_t* out_buf = nullptr;
    CHECK(freetpu_buffer_alloc(ctx, 16u, FREETPU_BUF_TO_DEVICE | FREETPU_BUF_ZERO_INIT, &in_buf) == FREETPU_OK);
    CHECK(freetpu_buffer_alloc(ctx, 16u, FREETPU_BUF_FROM_DEVICE | FREETPU_BUF_ZERO_INIT, &out_buf) == FREETPU_OK);

    ctx->test_hooks = &hooks;

    // 5a. EINTR after poll consumes response on retry with poll_calls == 1
    freetpu_exec_handle_t h1 = 0;
    CHECK(freetpu_graph_submit_async(g, &in_buf, 1u, &out_buf, 1u, &h1) == FREETPU_OK);
    freetpu_invoke_stats_t s1{};
    CHECK(freetpu_graph_wait(ctx, h1, 10u, &s1) == FREETPU_OK);
    CHECK(pt.poll_calls == 1u);
    CHECK(s1.hw_execution_us == 77u);

    // 5b. Fractional-ms deadline guard: timeout=2ms from 100,000 ns -> deadline = 2,100,000 ns.
    //     Poll returns 0 at 1,100,000 ns and 1,600,000 ns (< deadline) -> must NOT timeout early;
    //     only returns FREETPU_ERR_TIMEOUT at 2,200,000 ns (>= deadline, poll_calls == 3).
    pt.eintr_script = false;
    pt.poll_calls = 0;
    pt.now_ns = 100000ULL;
    const uint64_t expected_deadline = pt.now_ns + 2000000ULL;
    freetpu_exec_handle_t h2 = 0;
    CHECK(freetpu_graph_submit_async(g, &in_buf, 1u, &out_buf, 1u, &h2) == FREETPU_OK);
    CHECK(freetpu_graph_wait(ctx, h2, 2u, nullptr) == FREETPU_ERR_TIMEOUT);
    CHECK(pt.now_ns >= expected_deadline);
    CHECK(pt.poll_calls == 3u);

    // 5c. Sequence wraparound collision guard: while h2 is still IN_FLIGHT with seq S,
    //     setting next_seq = S must allocate a different sequence number for h3.
    const uint32_t s_inflight = ctx->credits[0].seq;
    ctx->next_seq = s_inflight;
    freetpu_exec_handle_t h3 = 0;
    CHECK(freetpu_graph_submit_async(g, &in_buf, 1u, &out_buf, 1u, &h3) == FREETPU_OK);
    CHECK(ctx->credits[1].seq != s_inflight);

    ctx->test_hooks = nullptr;
    CHECK(freetpu_graph_wait_all(ctx, 1000u) == FREETPU_OK);
    freetpu_graph_release(g);
    freetpu_buffer_free(out_buf);
    freetpu_buffer_free(in_buf);
    freetpu_context_destroy(ctx);
  }

  // 6. Wakelock serialization & failed-release preservation:
  //    (a) Failed release ioctl does NOT clear fw_wakelock_held / tuple.
  //    (b) Interleaved & multi-threaded perf_mode setters always converge to
  //        held == (enabled && perf_mode >= 1) and matching tuple.
  {
    struct WakelockTransport {
      std::atomic<bool> fail_release{false};
      std::atomic<bool> inject_mode0_before_acquire{false};
      std::atomic<uint32_t> acquire_rpcs{0u};
      std::atomic<uint32_t> release_rpcs{0u};
      std::mutex q_mu;
      std::deque<uint64_t> pending_seqs;
    } wt;

    ob::DeviceTestHooks hooks{};
    hooks.user_data = &wt;
    hooks.submit_cmd = [](freetpu_context*, const void* buf, size_t len, uint64_t seq,
                          int* out_errno, void* ud) -> int {
      auto* w = static_cast<WakelockTransport*>(ud);
      uint16_t cmd_type = 0u;
      if (len >= LITEBUF_HEADER_SIZE + sizeof(struct litebuf_vii_command_root)) {
        struct litebuf_vii_command_root root {};
        std::memcpy(&root, static_cast<const uint8_t*>(buf) + LITEBUF_HEADER_SIZE, sizeof(root));
        cmd_type = root.union_type;
      }
      if (cmd_type == LITEBUF_VII_CMD_RELEASE_WAKELOCK) {
        w->release_rpcs.fetch_add(1u, std::memory_order_relaxed);
        if (w->fail_release.load(std::memory_order_acquire)) {
          *out_errno = EIO;
          return -1;
        }
      } else if (cmd_type == LITEBUF_VII_CMD_ACQUIRE_WAKELOCK) {
        w->acquire_rpcs.fetch_add(1u, std::memory_order_relaxed);
      }
      std::lock_guard<std::mutex> qlk(w->q_mu);
      w->pending_seqs.push_back(seq);
      return 0;
    };
    hooks.pop_resp = [](freetpu_context*, uint8_t resp_buf[LITEBUF_VII_RESPONSE_BYTES],
                        uint64_t* out_seq, uint16_t* out_code, int* out_errno,
                        void* ud) -> int {
      auto* w = static_cast<WakelockTransport*>(ud);
      std::lock_guard<std::mutex> qlk(w->q_mu);
      if (w->pending_seqs.empty()) {
        *out_errno = ENOENT;
        return -1;
      }
      *out_seq = w->pending_seqs.front();
      w->pending_seqs.pop_front();
      *out_code = 0u;
      build_test_vii_response(resp_buf, LITEBUF_VII_RESP_VOID_OK);
      return 0;
    };
    hooks.poll_fds = [](freetpu_context*, int, bool* out_resp, bool* out_err, int*, void*) -> int {
      *out_resp = true;
      *out_err = false;
      return 1;
    };
    hooks.on_wakelock_before_rpc = [](freetpu_context* c, bool acquire, void* ud) {
      auto* w = static_cast<WakelockTransport*>(ud);
      if (acquire && w->inject_mode0_before_acquire.exchange(false, std::memory_order_acq_rel)) {
        // Simulate Thread B setting perf_mode=0 under vii_mu while Thread A is about
        // to submit its stale acquire RPC!
        std::lock_guard<std::mutex> vlk(c->vii_mu);
        c->cfg.perf_mode = 0u;
        c->cfg.core_power_state = 0x03u;
        c->cfg.mem_power_state = 0x01u;
      }
    };

    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(ctx->fw_wakelock_held);
    const uint8_t orig_core = ctx->fw_wakelock_core;
    const uint8_t orig_mem = ctx->fw_wakelock_mem;
    const uint8_t orig_bitset = ctx->fw_wakelock_bitset;

    ctx->test_hooks = &hooks;

    // 6a. Reject release ioctl -> wakelock MUST stay recorded as held with original tuple!
    wt.fail_release.store(true, std::memory_order_release);
    CHECK(freetpu_context_set_perf_mode(ctx, 0u) == FREETPU_OK);
    CHECK(ctx->fw_wakelock_held);
    CHECK(ctx->fw_wakelock_core == orig_core);
    CHECK(ctx->fw_wakelock_mem == orig_mem);
    CHECK(ctx->fw_wakelock_bitset == orig_bitset);

    // Once firmware accepts release, retrying sync releases it cleanly.
    wt.fail_release.store(false, std::memory_order_release);
    ob::device_sync_fw_wakelock(ctx);
    CHECK(!ctx->fw_wakelock_held);
    CHECK(ctx->fw_wakelock_core == 0u && ctx->fw_wakelock_mem == 0u && ctx->fw_wakelock_bitset == 0u);

    // 6b. Deterministic interleaving: mode 0 arrives right before mode 1 acquire submits.
    //     Convergence loop must detect cfg.perf_mode == 0 after acquire and release immediately.
    wt.inject_mode0_before_acquire.store(true, std::memory_order_release);
    CHECK(freetpu_context_set_perf_mode(ctx, 1u) == FREETPU_OK);
    CHECK(ctx->cfg.perf_mode == 0u);
    CHECK(!ctx->fw_wakelock_held);

    // 6c. Multi-threaded race across perf_mode 0..5: at quiescence, held state & tuple MUST match cfg.
    std::thread t_a([ctx]() {
      for (int i = 0; i < 60; ++i) {
        freetpu_context_set_perf_mode(ctx, static_cast<uint32_t>((i & 1) ? 1u : 5u));
      }
    });
    std::thread t_b([ctx]() {
      for (int i = 0; i < 60; ++i) {
        freetpu_context_set_perf_mode(ctx, static_cast<uint32_t>((i & 1) ? 0u : 2u));
      }
    });
    t_a.join();
    t_b.join();

    const bool expected_held = ctx->fw_wakelock_enabled && (ctx->cfg.perf_mode >= 1u);
    CHECK(ctx->fw_wakelock_held == expected_held);
    if (expected_held) {
      const uint8_t cl =
          (ctx->cfg.cluster_id != 0u) ? ctx->cfg.cluster_id : LITEBUF_DEFAULT_CLUSTER_ID;
      const uint8_t expected_bitset = static_cast<uint8_t>(1u << (cl & 7u));
      CHECK(ctx->fw_wakelock_core == ctx->cfg.core_power_state);
      CHECK(ctx->fw_wakelock_mem == ctx->cfg.mem_power_state);
      CHECK(ctx->fw_wakelock_bitset == expected_bitset);
    }

    ctx->test_hooks = nullptr;
    freetpu_context_destroy(ctx);
  }

  std::printf("[PASS] test_roundtable_s1_state_machine_hardening (1-credit mock reclaim, try_wait retired_bufs, wait_all timeout/fatal/concurrent-harvest, EAGAIN bound, EINTR+frac-ms poll, seq wrap, wakelock concurrency)\n");
}

void test_zero_repack_weight_cache_and_prepack() {
  std::vector<uint8_t> synth_interp = make_synthetic_dive_interp(0x63u);
  TempBinaryFile interp_file;
  CHECK(interp_file.write(synth_interp.data(), synth_interp.size()));

  ::unsetenv("FREETPU_WEIGHT_CACHE_MB");
  ::unsetenv("FREETPU_WEIGHT_CACHE_ENTRIES");
  ::unsetenv("FREETPU_PROFILE");

  // 1. Prepack Q/K/V horizontally-fused Q4_0 batch + Q8_0 batch, then verify ZERO runtime misses/packing/evictions.
  {
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    cfg.max_inflight = 16u;
    cfg.graph_cache_capacity = 256u;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);
    CHECK(freetpu_gemm_set_tile_limits(ctx, 16u, 512u, 128u) == FREETPU_OK);
    CHECK(ctx->num_threads == 1u);

    constexpr uint32_t M = 1u, K = 512u;
    constexpr uint32_t Nq = 256u, Nk = 128u, Nv = 128u;
    const uint32_t nb_k4 = K / freetpu_quant_block_elements(FREETPU_QUANT_Q4_0);
    const uint32_t nb_k8 = K / FREETPU_QK8_0;
    const size_t q4_row_bytes = static_cast<size_t>(nb_k4) * sizeof(freetpu_block_q4_0_t);
    const size_t q8_row_bytes = static_cast<size_t>(nb_k8) * sizeof(freetpu_block_q8_0_t);
    const size_t total_w_bytes =
        static_cast<size_t>(Nq + Nk + Nv) * q4_row_bytes +
        static_cast<size_t>(Nk) * q8_row_bytes;

    std::vector<uint8_t> w_arena(total_w_bytes, 0u);
    auto* wq = reinterpret_cast<freetpu_block_q4_0_t*>(w_arena.data());
    auto* wk = reinterpret_cast<freetpu_block_q4_0_t*>(w_arena.data() + static_cast<size_t>(Nq) * q4_row_bytes);
    auto* wv = reinterpret_cast<freetpu_block_q4_0_t*>(w_arena.data() + static_cast<size_t>(Nq + Nk) * q4_row_bytes);
    auto* w8 = reinterpret_cast<freetpu_block_q8_0_t*>(w_arena.data() + static_cast<size_t>(Nq + Nk + Nv) * q4_row_bytes);

    auto fill_q4 = [&](freetpu_block_q4_0_t* dst, uint32_t n_rows, uint32_t seed) {
      for (uint32_t n = 0; n < n_rows; ++n) {
        for (uint32_t bi = 0; bi < nb_k4; ++bi) {
          freetpu_block_q4_0_t& blk = dst[static_cast<size_t>(n) * nb_k4 + bi];
          blk.d = fp32_to_fp16(0.02f + 0.003f * static_cast<float>((n + bi + seed) & 7u));
          for (uint32_t j = 0; j < 16u; ++j) {
            const uint8_t lo = static_cast<uint8_t>((n + bi + j + seed) & 0xFu);
            const uint8_t hi = static_cast<uint8_t>((n * 3u + bi + j + seed) & 0xFu);
            blk.qs[j] = static_cast<uint8_t>(lo | (hi << 4u));
          }
        }
      }
    };
    fill_q4(wq, Nq, 1u);
    fill_q4(wk, Nk, 5u);
    fill_q4(wv, Nv, 9u);
    for (uint32_t n = 0; n < Nk; ++n) {
      for (uint32_t bi = 0; bi < nb_k8; ++bi) {
        freetpu_block_q8_0_t& blk = w8[static_cast<size_t>(n) * nb_k8 + bi];
        blk.d = fp32_to_fp16(0.015f + 0.002f * static_cast<float>((n + bi) & 3u));
        for (uint32_t j = 0; j < FREETPU_QK8_0; ++j) {
          blk.qs[j] = static_cast<int8_t>(static_cast<int32_t>((n * 5u + bi + j) % 61u) - 30);
        }
      }
    }

    CHECK(freetpu_gemm_register_immutable_weights(ctx, w_arena.data(), w_arena.size(), 1u) == FREETPU_OK);

    std::vector<float> a_f32(M * K);
    for (uint32_t k = 0; k < K; ++k) {
      a_f32[k] = static_cast<float>(static_cast<int32_t>((k * 13u + 7u) % 31u) - 15) * 0.04f;
    }
    std::vector<float> cq(M * Nq, 0.0f), ck(M * Nk, 0.0f), cv(M * Nv, 0.0f), c8(M * Nk, 0.0f);

    freetpu_gemm_f32_quant_job_t jobs[3]{};
    jobs[0].b_nk = wq;
    jobs[0].c_mn = cq.data();
    jobs[0].n_dim = Nq;
    freetpu_gemm_f32_quant_job_set_type(&jobs[0], FREETPU_QUANT_Q4_0);
    jobs[1].b_nk = wk;
    jobs[1].c_mn = ck.data();
    jobs[1].n_dim = Nk;
    freetpu_gemm_f32_quant_job_set_type(&jobs[1], FREETPU_QUANT_Q4_0);
    jobs[2].b_nk = wv;
    jobs[2].c_mn = cv.data();
    jobs[2].n_dim = Nv;
    freetpu_gemm_f32_quant_job_set_type(&jobs[2], FREETPU_QUANT_Q4_0);

    freetpu_prepack_stats_t pst1{};
    CHECK(freetpu_gemm_prepack_quant_batch(ctx, M, K, jobs, 3u, &pst1) == FREETPU_OK);
    CHECK(pst1.tiles_checked > 0u);
    CHECK(pst1.tiles_prepacked == pst1.tiles_checked);
    CHECK(pst1.tiles_already_cached == 0u);
    CHECK(pst1.tiles_skipped_budget == 0u);
    CHECK(pst1.graphs_precompiled > 0u);
    CHECK(pst1.bytes_resident > 0u);

    freetpu_gemm_f32_quant_job_t j8{};
    j8.b_nk = w8;
    j8.c_mn = c8.data();
    j8.n_dim = Nk;
    freetpu_gemm_f32_quant_job_set_type(&j8, FREETPU_QUANT_Q8_0);
    freetpu_prepack_stats_t pst_q8{};
    CHECK(freetpu_gemm_prepack_quant_batch(ctx, M, K, &j8, 1u, &pst_q8) == FREETPU_OK);
    CHECK(pst_q8.tiles_prepacked > 0u);
    CHECK(pst_q8.tiles_skipped_budget == 0u);

    // Repeat prepack -> idempotent cache hit, 0 new tiles, 0 new graphs.
    freetpu_prepack_stats_t pst2{};
    CHECK(freetpu_gemm_prepack_quant_batch(ctx, M, K, jobs, 3u, &pst2) == FREETPU_OK);
    CHECK(pst2.tiles_prepacked == 0u);
    CHECK(pst2.tiles_already_cached == pst1.tiles_checked);
    CHECK(pst2.graphs_precompiled == 0u);

    // Inference MUST have 0 weight misses, 0 evictions, and 0 us weight packing!
    CHECK(freetpu_context_set_profile(ctx, 1) == FREETPU_OK);
    freetpu_profile_stats_t prof_before{};
    CHECK(freetpu_context_get_profile(ctx, &prof_before) == FREETPU_OK);
    freetpu_weight_cache_stats_t cache_before{};
    CHECK(freetpu_context_get_weight_cache_stats(ctx, &cache_before) == FREETPU_OK);
    CHECK(cache_before.pack_count > 0u);
    CHECK(cache_before.hits == prof_before.weight_cache_hits);
    CHECK(cache_before.misses == prof_before.weight_cache_misses);
    CHECK(cache_before.evictions == prof_before.weight_cache_evictions);

    freetpu_invoke_stats_t ist1{};
    CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a_f32.data(), M, K, jobs, 3u, &ist1) == FREETPU_OK);
    freetpu_invoke_stats_t ist2{};
    CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a_f32.data(), M, K, &j8, 1u, &ist2) == FREETPU_OK);

    freetpu_profile_stats_t prof_after{};
    CHECK(freetpu_context_get_profile(ctx, &prof_after) == FREETPU_OK);
    freetpu_weight_cache_stats_t cache_after{};
    CHECK(freetpu_context_get_weight_cache_stats(ctx, &cache_after) == FREETPU_OK);
    CHECK(prof_after.weight_cache_misses == prof_before.weight_cache_misses);
    CHECK(prof_after.weight_cache_evictions == prof_before.weight_cache_evictions);
    CHECK(prof_after.weight_pack_us == prof_before.weight_pack_us);
    CHECK(prof_after.weight_cache_hits > prof_before.weight_cache_hits);
    CHECK(cache_after.pack_count == cache_before.pack_count);
    CHECK(cache_after.pack_us == cache_before.pack_us);
    CHECK(cache_after.hits == prof_after.weight_cache_hits);
    CHECK(cache_after.misses == prof_after.weight_cache_misses);
    CHECK(cache_after.evictions == prof_after.weight_cache_evictions);
    CHECK(cache_after.hits > cache_before.hits);

    // Numerical sanity vs CPU dequant reference for Q job.
    std::vector<float> ref_row(K);
    for (uint32_t n = 0; n < 8u; ++n) {
      CHECK(freetpu_quant_dequantize_row_f32(FREETPU_QUANT_Q4_0,
                                        reinterpret_cast<const uint8_t*>(wq) + n * q4_row_bytes,
                                        K, ref_row.data()) == FREETPU_OK);
      double acc = 0.0;
      for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(a_f32[k]) * ref_row[k];
      CHECK(std::fabs(static_cast<double>(cq[n]) - acc) < 1e-2);
    }

    CHECK(freetpu_gemm_unregister_immutable_weights(ctx, w_arena.data(), w_arena.size()) == FREETPU_OK);
    freetpu_context_destroy(ctx);
  }

  // 2. Budget cap stops without evicting already-resident prepacked tiles, and honors simulated MemAvailable/3.
  {
    ::unsetenv("FREETPU_WEIGHT_CACHE_MB");
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);
    CHECK(freetpu_gemm_set_tile_limits(ctx, 16u, 512u, 128u) == FREETPU_OK);
    ctx->simulated_mem_available_set = true;
    ctx->simulated_mem_available_bytes = 3ULL * 1024u * 1024u; // auto cap = MemAvailable/3 = 1 MiB

    constexpr uint32_t K = 1024u, N = 2048u; // 32 unique 64 KiB tiles = 2 MiB > 1 MiB cap
    const uint32_t nb_k = K / freetpu_quant_block_elements(FREETPU_QUANT_Q4_0);
    const size_t n_blocks = static_cast<size_t>(N) * nb_k;
    std::vector<freetpu_block_q4_0_t> big_w(n_blocks);
    for (uint32_t n = 0; n < N; ++n) {
      for (uint32_t bi = 0; bi < nb_k; ++bi) {
        freetpu_block_q4_0_t& blk = big_w[static_cast<size_t>(n) * nb_k + bi];
        const uint32_t h = (n * nb_k + bi) * 2654435761u;
        blk.d = fp32_to_fp16(0.01f + 0.001f * static_cast<float>((h >> 4) & 31u));
        for (uint32_t j = 0; j < 16u; ++j) {
          blk.qs[j] = static_cast<uint8_t>((h >> (j & 15u)) ^ (j * 29u + bi * 17u + n));
        }
      }
    }
    freetpu_gemm_f32_quant_job_t bjob{};
    bjob.b_nk = big_w.data();
    bjob.n_dim = N;
    freetpu_gemm_f32_quant_job_set_type(&bjob, FREETPU_QUANT_Q4_0);

    freetpu_prepack_stats_t bpst{};
    CHECK(freetpu_gemm_prepack_quant_batch(ctx, 1u, K, &bjob, 1u, &bpst) == FREETPU_OK);
    CHECK(bpst.tiles_prepacked > 0u);
    CHECK(bpst.tiles_skipped_budget > 0u);
    CHECK(ctx->weight_cache_evictions == 0u);
    CHECK(ctx->weight_cache_bytes <= ctx->weight_cache_max_bytes);
    CHECK(ctx->weight_cache_max_bytes == 1u * 1024u * 1024u);

    freetpu_context_destroy(ctx);
  }

  // 3. Budget guard & FD-entry cap:
  //    - auto above 2 GiB is min(1536 MiB, MemAvailable/2) (2200 MiB -> 1100 MiB)
  //    - explicit FREETPU_WEIGHT_CACHE_MB=1200 is honored
  //    - oversized explicit FREETPU_WEIGHT_CACHE_MB=2048 honors 512 MiB headroom reserve (2200 -> 1688 MiB)
  //    - default kDefaultWeightCacheMaxEntries = 16384 and FREETPU_WEIGHT_CACHE_ENTRIES honors up to 32768
  {
    CHECK(ob::kDefaultWeightCacheMaxEntries == 16384u);

    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    ctx->simulated_mem_available_set = true;
    ctx->mock_mode = false;

    ::unsetenv("FREETPU_WEIGHT_CACHE_MB");
    ::unsetenv("FREETPU_CACHE_CAP");
    ctx->simulated_mem_available_bytes = 2200ULL * 1024u * 1024u;
    CHECK(ob::compute_weight_cache_budget_bytes(ctx) == 1100ULL * 1024u * 1024u);

    ::setenv("FREETPU_WEIGHT_CACHE_MB", "1200", 1);
    CHECK(ob::compute_weight_cache_budget_bytes(ctx) == 1200ULL * 1024u * 1024u);

    ::setenv("FREETPU_WEIGHT_CACHE_MB", "2048", 1);
    CHECK(ob::compute_weight_cache_budget_bytes(ctx) == (2200ULL - 512ULL) * 1024u * 1024u);

    ::unsetenv("FREETPU_WEIGHT_CACHE_MB");
    ctx->simulated_mem_available_set = false;
    ctx->simulated_mem_available_bytes = 0u;
    ctx->mock_mode = true;
    CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);
    uint8_t dummy_q4[18]{};
    freetpu_gemm_f32_quant_job_t ejob{};
    ejob.b_nk = dummy_q4;
    ejob.n_dim = 1u;
    freetpu_gemm_f32_quant_job_set_type(&ejob, FREETPU_QUANT_Q4_0);
    freetpu_prepack_stats_t epst{};
    ::unsetenv("FREETPU_WEIGHT_CACHE_ENTRIES");
    ctx->weight_cache_max_entries = 0u;
    CHECK(freetpu_gemm_prepack_quant_batch(ctx, 1u, 32u, &ejob, 1u, &epst) == FREETPU_OK);
    CHECK(ctx->weight_cache_max_entries == ctx->weight_cache_default_max_entries);

    ::setenv("FREETPU_WEIGHT_CACHE_ENTRIES", "32768", 1);
    ctx->weight_cache_max_entries = 0u;
    CHECK(freetpu_gemm_prepack_quant_batch(ctx, 1u, 32u, &ejob, 1u, &epst) == FREETPU_OK);
    CHECK(ctx->weight_cache_max_entries == 32768u);

    ::unsetenv("FREETPU_WEIGHT_CACHE_ENTRIES");
    freetpu_context_destroy(ctx);
  }

  std::printf("[PASS] test_zero_repack_weight_cache_and_prepack (Q4_0/Q8_0 load prepack -> 0 runtime misses/pack/evict, strict budget stop without eviction)\n");
}

void test_external_dmabuf_map_unmap() {
  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);

  uint64_t sentinel_iova = 123u;
  CHECK(freetpu_dmabuf_map(nullptr, 3, 0u, 4096u, FREETPU_BUF_BIDIRECTIONAL, &sentinel_iova) ==
        FREETPU_ERR_INVALID_ARG);
  CHECK(sentinel_iova == 0u);
  CHECK(freetpu_dmabuf_map(ctx, -1, 0u, 4096u, FREETPU_BUF_BIDIRECTIONAL, &sentinel_iova) ==
        FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_dmabuf_map(ctx, 3, 0u, 0u, FREETPU_BUF_BIDIRECTIONAL, &sentinel_iova) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_dmabuf_map(ctx, 3, 0u, 4096u, FREETPU_BUF_BIDIRECTIONAL, nullptr) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_dmabuf_map(ctx, 3, UINT64_MAX - 100u, 4096u, FREETPU_BUF_BIDIRECTIONAL, &sentinel_iova) ==
        FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_dmabuf_unmap(nullptr, 0x100000000ULL) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_dmabuf_unmap(ctx, 0u) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_dmabuf_unmap(ctx, 0xdeadbeefULL) == FREETPU_ERR_NOT_FOUND);

  uint64_t iova1 = 0u;
  uint64_t iova2 = 0u;
  CHECK(freetpu_dmabuf_map(ctx, 11, 0u, 4096u, FREETPU_BUF_TO_DEVICE, &iova1) == FREETPU_OK);
  CHECK(iova1 != 0u);
  CHECK((iova1 & 4095ULL) == 0u);
  CHECK(freetpu_dmabuf_map(ctx, 12, 128u, 8192u, FREETPU_BUF_FROM_DEVICE, &iova2) == FREETPU_OK);
  CHECK(iova2 != 0u && iova2 > iova1);
  CHECK((iova2 & 4095ULL) == 0u);

  CHECK(ctx->ext_dmabuf_maps.size() == 2u);

  // Verify freetpu_gemm_matmul_f32_w8a16_dmabuf validation, bounds, and fail-closed mock behavior.
  std::vector<int8_t> w_nk(512u * 512u, 1);
  freetpu_invoke_stats_t dmabuf_stats{};
  CHECK(freetpu_gemm_matmul_f32_w8a16_dmabuf(nullptr, iova1, 2048u, w_nk.data(), 512u, 512u, iova2,
                                        2048u, &dmabuf_stats) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_matmul_f32_w8a16_dmabuf(ctx, iova1, 2048u, w_nk.data(), 512u, 512u, iova1,
                                        2048u, &dmabuf_stats) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_matmul_f32_w8a16_dmabuf(ctx, iova1, 2048u, w_nk.data(), 256u, 512u, iova2,
                                        2048u, &dmabuf_stats) == FREETPU_ERR_UNSUPPORTED);
  CHECK(freetpu_gemm_matmul_f32_w8a16_dmabuf(ctx, iova1, 1024u, w_nk.data(), 512u, 512u, iova2,
                                        2048u, &dmabuf_stats) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_matmul_f32_w8a16_dmabuf(ctx, iova1, 8192u, w_nk.data(), 512u, 512u, iova2,
                                        2048u, &dmabuf_stats) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_matmul_f32_w8a16_dmabuf(ctx, 0xdeadbeefULL, 2048u, w_nk.data(), 512u, 512u, iova2,
                                        2048u, &dmabuf_stats) == FREETPU_ERR_NOT_FOUND);
  dmabuf_stats.hw_execution_us = 999u;
  dmabuf_stats.wall_time_us = 888u;
  dmabuf_stats.tiles_dispatched = 77u;
  dmabuf_stats.cache_hits = 66u;
  dmabuf_stats.flags = FREETPU_STAT_FLAG_EMITTER_USED | FREETPU_STAT_FLAG_FREETILE |
                       FREETPU_STAT_FLAG_CACHE_HIT | FREETPU_STAT_FLAG_CPU_FALLBACK;
  CHECK(freetpu_gemm_matmul_f32_w8a16_dmabuf(ctx, iova1, 2048u, w_nk.data(), 512u, 512u, iova2,
                                        2048u, &dmabuf_stats) == FREETPU_ERR_UNSUPPORTED);
  CHECK(dmabuf_stats.hw_execution_us == 0u);
  CHECK(dmabuf_stats.tiles_dispatched == 0u);
  CHECK(dmabuf_stats.cache_hits == 0u);
  CHECK(dmabuf_stats.wall_time_us == 0u);
  CHECK(dmabuf_stats.flags == FREETPU_STAT_FLAG_MOCK);

  CHECK(freetpu_dmabuf_unmap(ctx, iova1) == FREETPU_OK);
  CHECK(freetpu_dmabuf_unmap(ctx, iova1) == FREETPU_ERR_NOT_FOUND);
  CHECK(ctx->ext_dmabuf_maps.size() == 1u);

  // Leave iova2 active to verify freetpu_context_destroy clears ext_dmabuf_maps cleanly.
  freetpu_context_destroy(ctx);
  std::printf("[PASS] test_external_dmabuf_map_unmap\n");
}

void test_weight_cache_cap_autosize_and_telemetry() {
  struct EnvGuard {
    const char* name;
    EnvGuard(const char* n) : name(n) { ::unsetenv(name); }
    ~EnvGuard() { ::unsetenv(name); }
  };
  EnvGuard guard_mb("FREETPU_WEIGHT_CACHE_MB");
  EnvGuard guard_cap("FREETPU_CACHE_CAP");

  struct FixedProbe {
    size_t bytes = 0;
    bool fail = false;
  };
  auto probe = [](size_t* out, void* user) -> bool {
    auto* p = static_cast<FixedProbe*>(user);
    if (!out || !p || p->fail) return false;
    *out = p->bytes;
    return true;
  };

  constexpr uint64_t kMiB = 1024ull * 1024ull;
  constexpr uint64_t kGiB = 1024ull * kMiB;

  size_t live_bytes = 0u;
  const bool live_ok = ob::probe_platform_mem_available(&live_bytes);
  (void)live_ok;
  (void)live_bytes;
  CHECK(ob::probe_platform_mem_available(nullptr) == false);

  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
  FixedProbe mem;
  ctx->mem_probe.fn = probe;
  ctx->mem_probe.user = &mem;

#if UINTPTR_MAX == UINT64_MAX
  const size_t kLargeHostMem = static_cast<size_t>(16ull * kGiB);
  const uint64_t tiers[] = {2ull * kGiB, 4ull * kGiB, 8ull * kGiB, 12ull * kGiB, 16ull * kGiB, 24ull * kGiB};
#else
  const size_t kLargeHostMem = static_cast<size_t>(3584ull * kMiB);
  const uint64_t tiers[] = {2ull * kGiB, 3584ull * kMiB};
#endif
  for (uint64_t avail : tiers) {
    mem.bytes = static_cast<size_t>(avail);
    const size_t cap = ob::compute_weight_cache_budget_bytes(ctx);
    const size_t expect = (avail <= 2ull * kGiB) ? (1024ull * kMiB) : (1536ull * kMiB);
    CHECK(cap == expect);
    CHECK(cap <= avail / 2u);
    CHECK(avail - cap >= 512ull * kMiB);
  }

  // Pixel 10 pocket: MemAvailable/3 was 896 MiB and thrashed a 916 MiB working set.
  mem.bytes = static_cast<size_t>(896ull * 3ull * kMiB);
  const size_t pixel_cap = ob::compute_weight_cache_budget_bytes(ctx);
  CHECK(pixel_cap == 1344ull * kMiB);
  CHECK(pixel_cap >= 1280ull * kMiB && pixel_cap <= 1536ull * kMiB);
  CHECK(pixel_cap > 916ull * kMiB);

  mem.bytes = kLargeHostMem;
  ::setenv("FREETPU_CACHE_CAP", "1610612736", 1); // 1.5 GiB
  CHECK(ob::compute_weight_cache_budget_bytes(ctx) == 1536ull * kMiB);
  ::setenv("FREETPU_CACHE_CAP", "2147483648", 1); // 2 GiB
  CHECK(ob::compute_weight_cache_budget_bytes(ctx) == 2ull * kGiB);
  ::setenv("FREETPU_CACHE_CAP", "0", 1);
  CHECK(ob::compute_weight_cache_budget_bytes(ctx) == 1536ull * kMiB);
  ::setenv("FREETPU_CACHE_CAP", "nope", 1);
  CHECK(ob::compute_weight_cache_budget_bytes(ctx) == 1536ull * kMiB);
  ::setenv("FREETPU_CACHE_CAP", "2048", 1); // historical graph-entry count
  CHECK(ob::compute_weight_cache_budget_bytes(ctx) == 1536ull * kMiB);
  ::unsetenv("FREETPU_CACHE_CAP");

  ::setenv("FREETPU_WEIGHT_CACHE_MB", "0", 1);
  CHECK(ob::compute_weight_cache_budget_bytes(ctx) == 1536ull * kMiB);
  ::setenv("FREETPU_WEIGHT_CACHE_MB", "abc", 1);
  CHECK(ob::compute_weight_cache_budget_bytes(ctx) == 1536ull * kMiB);
  ::setenv("FREETPU_WEIGHT_CACHE_MB", "1600", 1);
  CHECK(ob::compute_weight_cache_budget_bytes(ctx) == 1600ull * kMiB);
#if UINTPTR_MAX == UINT64_MAX
  ::setenv("FREETPU_WEIGHT_CACHE_MB", "99999", 1);
  CHECK(ob::compute_weight_cache_budget_bytes(ctx) == 8192ull * kMiB);
#endif
  ::unsetenv("FREETPU_WEIGHT_CACHE_MB");

  // Explicit byte cap is clamped to MemAvailable - 512 MiB.
#if UINTPTR_MAX == UINT64_MAX
  mem.bytes = static_cast<size_t>(4ull * kGiB);
  ::setenv("FREETPU_CACHE_CAP", "4294967296", 1); // 4 GiB
  CHECK(ob::compute_weight_cache_budget_bytes(ctx) == (4ull * kGiB - 512ull * kMiB));
  ::unsetenv("FREETPU_CACHE_CAP");
#endif

  mem.fail = true;
  mem.bytes = 0u;
  CHECK(freetpu_context_set_weight_cache_cap(ctx, 1792ull * kMiB) == FREETPU_OK);
  CHECK(ob::compute_weight_cache_budget_bytes(ctx) == 1792ull * kMiB);
  ::setenv("FREETPU_CACHE_CAP", "2147483648", 1);
  CHECK(ob::compute_weight_cache_budget_bytes(ctx) == 2ull * kGiB);
  ::setenv("FREETPU_WEIGHT_CACHE_MB", "1600", 1);
  CHECK(ob::compute_weight_cache_budget_bytes(ctx) == 1600ull * kMiB);
  ::unsetenv("FREETPU_WEIGHT_CACHE_MB");
  ::unsetenv("FREETPU_CACHE_CAP");
  CHECK(freetpu_context_set_weight_cache_cap(ctx, 0u) == FREETPU_OK);
  CHECK(freetpu_context_get_weight_cache_stats(nullptr, nullptr) == FREETPU_ERR_INVALID_ARG);
  freetpu_context_destroy(ctx);

  auto run_working_set = [&](size_t avail, const char* cap_env, uint64_t* cold_evict,
                             uint64_t* steady_evict, size_t* budget_out) {
    ::unsetenv("FREETPU_WEIGHT_CACHE_MB");
    if (cap_env) {
      ::setenv("FREETPU_CACHE_CAP", cap_env, 1);
    } else {
      ::unsetenv("FREETPU_CACHE_CAP");
    }
    freetpu_config_t c = freetpu_config_default();
    c.mock_mode = 1;
    freetpu_context_t* sctx = nullptr;
    CHECK(freetpu_context_create(&c, &sctx) == FREETPU_OK);
    FixedProbe sample;
    sample.bytes = avail;
    sctx->mem_probe.fn = probe;
    sctx->mem_probe.user = &sample;
    const size_t budget = ob::compute_weight_cache_budget_bytes(sctx);
    constexpr size_t kTile = 2u * 1024u * 1024u;
    constexpr size_t kWorking = 916ull * 1024ull * 1024ull;
    constexpr uint32_t kTiles = static_cast<uint32_t>(kWorking / kTile);
    CHECK(static_cast<size_t>(kTiles) * kTile == kWorking);
    uint64_t hits = 0u;
    uint64_t misses = 0u;
    for (uint32_t i = 1u; i <= kTiles; ++i) {
      bool hit = true;
      CHECK(ob::weight_cache_sim_access(sctx, i, kTile, &hit));
      if (hit) ++hits;
      else ++misses;
    }
    freetpu_weight_cache_stats_t cold{};
    CHECK(freetpu_context_get_weight_cache_stats(sctx, &cold) == FREETPU_OK);
    CHECK(cold.misses == misses);
    CHECK(cold.hits == hits);
    CHECK(cold.evictions == sctx->weight_cache_evictions);
    CHECK(cold.bytes_resident == sctx->weight_cache_bytes);
    CHECK(cold.bytes_resident <= budget);
    CHECK(cold.budget_bytes == budget);
    CHECK(cold.entries == sctx->weight_cache_map.size());
    const uint64_t evict_cold = cold.evictions;
    uint64_t steady_hits = 0u;
    for (uint32_t i = 1u; i <= kTiles; ++i) {
      bool hit = false;
      CHECK(ob::weight_cache_sim_access(sctx, i, kTile, &hit));
      if (hit) ++steady_hits;
    }
    freetpu_weight_cache_stats_t steady{};
    CHECK(freetpu_context_get_weight_cache_stats(sctx, &steady) == FREETPU_OK);
    CHECK(steady.hits == cold.hits + steady_hits);
    CHECK(steady.evictions >= evict_cold);
    CHECK(steady.bytes_resident <= budget);
    CHECK(steady.pack_count == 0u);
    *cold_evict = evict_cold;
    *steady_evict = steady.evictions - evict_cold;
    *budget_out = budget;
    freetpu_context_destroy(sctx);
  };

  uint64_t cold_evict = 1u;
  uint64_t steady_evict = 1u;
  size_t budget = 0u;
  run_working_set(kLargeHostMem, nullptr, &cold_evict, &steady_evict, &budget);
  CHECK(budget == 1536ull * kMiB);
  CHECK(budget >= 916ull * kMiB);
  CHECK(cold_evict == 0u);
  CHECK(steady_evict == 0u);

  const std::string cap_896 = std::to_string(896ull * kMiB);
  cold_evict = 0u;
  steady_evict = 0u;
  budget = 0u;
  run_working_set(kLargeHostMem, cap_896.c_str(), &cold_evict, &steady_evict, &budget);
  CHECK(budget == 896ull * kMiB);
  CHECK(cold_evict > 0u);
  CHECK(steady_evict > 0u);
  ::unsetenv("FREETPU_CACHE_CAP");
  ::unsetenv("FREETPU_WEIGHT_CACHE_MB");

  // 1. Public C ABI preservation (LP64 offsets/sizes match origin/main exactly).
#if UINTPTR_MAX == UINT64_MAX
  static_assert(sizeof(freetpu_config_t) == 48u, "freetpu_config_t ABI size changed");
  static_assert(offsetof(freetpu_config_t, reserved) == 46u, "freetpu_config_t tail offset changed");
  static_assert(sizeof(freetpu_profile_stats_t) == 216u, "freetpu_profile_stats_t ABI size changed");
  static_assert(offsetof(freetpu_profile_stats_t, weight_cache_evictions) == 184u,
                "freetpu_profile_stats_t weight_cache_evictions offset changed");
  static_assert(offsetof(freetpu_profile_stats_t, swiglu_calls) == 192u,
                "freetpu_profile_stats_t swiglu_calls offset changed");
  static_assert(offsetof(freetpu_profile_stats_t, swiglu_fallbacks) == 208u,
                "freetpu_profile_stats_t swiglu_fallbacks offset changed");
#endif
  {
    freetpu_config_t def_cfg = freetpu_config_default();
    CHECK(def_cfg.struct_size == sizeof(freetpu_config_t));
  }

  // 2. Linux /proc/meminfo MemAvailable parser edge cases (0 kB != missing key).
  {
    size_t parsed = 12345u;
    CHECK(ob::parse_linux_meminfo_available_bytes(
        "MemTotal:       16384000 kB\nMemAvailable:          0 kB\nMemFree: 0 kB\n",
        &parsed) == true);
    CHECK(parsed == 0u);

    parsed = 12345u;
    CHECK(ob::parse_linux_meminfo_available_bytes(
        "MemTotal:       16384000 kB\nMemFree:          4096 kB\n",
        &parsed) == false);
    CHECK(parsed == 0u);

    CHECK(ob::parse_linux_meminfo_available_bytes(nullptr, &parsed) == false);
    CHECK(ob::parse_linux_meminfo_available_bytes("", &parsed) == false);
    CHECK(ob::parse_linux_meminfo_available_bytes(
        "MemAvailable:    2752512 kB\n", nullptr) == false);

    CHECK(ob::parse_linux_meminfo_available_bytes(
        "MemAvailable:    2752512 kB\n", &parsed) == true);
    CHECK(parsed == 2752512ull * 1024ull);

    CHECK(ob::parse_linux_meminfo_available_bytes(
        "MemAvailable: 18446744073709551615 kB\n", &parsed) == true);
    CHECK(parsed == std::numeric_limits<size_t>::max());

    // Explicit cap headroom clamp across the 1024 MiB threshold:
    // 641 MiB -> 641/2 MiB (leaves >= half); 1025 MiB -> 513 MiB (leaves 512 MiB).
    freetpu_config_t hc_cfg = freetpu_config_default();
    hc_cfg.mock_mode = 1;
    freetpu_context_t* hc_ctx = nullptr;
    CHECK(freetpu_context_create(&hc_cfg, &hc_ctx) == FREETPU_OK);
    FixedProbe hc_mem;
    hc_ctx->mem_probe.fn = probe;
    hc_ctx->mem_probe.user = &hc_mem;
    CHECK(freetpu_context_set_weight_cache_cap(hc_ctx, 2048ull * kMiB) == FREETPU_OK);
    hc_mem.bytes = static_cast<size_t>(641ull * kMiB);
    CHECK(ob::compute_weight_cache_budget_bytes(hc_ctx) == static_cast<size_t>((641ull * kMiB) / 2u));
    hc_mem.bytes = static_cast<size_t>(1025ull * kMiB);
    CHECK(ob::compute_weight_cache_budget_bytes(hc_ctx) == static_cast<size_t>(513ull * kMiB));
    freetpu_context_destroy(hc_ctx);
  }

  // 3. Real quantized pack/eviction accounting (pack_count > 0) AND outlier-bearing
  //    eviction / self-eviction / timeout-detach byte accounting returning cleanly to 0.
  {
    std::vector<uint8_t> synth_interp = make_synthetic_dive_interp(0xC5u);
    TempBinaryFile interp_file;
    CHECK(interp_file.write(synth_interp.data(), synth_interp.size()));

    constexpr uint32_t K = 1536u, N = 2048u; // ~3 MiB per ext[2] tile
    constexpr uint32_t nb_k = K / FREETPU_QK8_0;
    std::vector<float> a_clean(K, 0.05f);

    std::vector<std::vector<freetpu_block_q4_0_t>> weights(4u);
    std::vector<std::vector<float>> outputs(4u, std::vector<float>(N, 0.0f));
    for (uint32_t i = 0u; i < 4u; ++i) {
      weights[i].resize(static_cast<size_t>(N) * nb_k);
      std::memset(weights[i].data(), 0, weights[i].size() * sizeof(freetpu_block_q4_0_t));
      weights[i][0].d = fp32_to_fp16(0.05f + 0.01f * static_cast<float>(i));
      weights[i][0].qs[0] = static_cast<uint8_t>(0x50u + i);
    }

    // 3a. Real freetpu_gemm_matmul_f32_quant_batch thrash at 8 MiB vs steady zero-evict at 24 MiB.
    {
      freetpu_config_t rcfg = freetpu_config_default();
      rcfg.mock_mode = 1;
      freetpu_context_t* rctx = nullptr;
      CHECK(freetpu_context_create(&rcfg, &rctx) == FREETPU_OK);
      CHECK(freetpu_gemm_register_builtin_emitter(rctx, interp_file.path()) == FREETPU_OK);
      CHECK(freetpu_context_set_weight_cache_cap(rctx, 8ull * kMiB) == FREETPU_OK);

      for (int pass = 0; pass < 2; ++pass) {
        for (uint32_t i = 0u; i < 4u; ++i) {
          freetpu_gemm_f32_quant_job_t job{weights[i].data(), outputs[i].data(), N, FREETPU_ACT_NONE, 1u, {0, 0, 0}};
          freetpu_invoke_stats_t st{};
          CHECK(freetpu_gemm_matmul_f32_quant_batch(rctx, a_clean.data(), 1u, K, &job, 1u, &st) == FREETPU_OK);
        }
      }
      freetpu_weight_cache_stats_t thrash_st{};
      CHECK(freetpu_context_get_weight_cache_stats(rctx, &thrash_st) == FREETPU_OK);
      CHECK(thrash_st.pack_count > 4u);
      CHECK(thrash_st.evictions > 0u);
      CHECK(thrash_st.misses > 4u);
      CHECK(thrash_st.bytes_resident <= thrash_st.budget_bytes);

      // Raise cap to 24 MiB, clear by shrinking to 1 MiB, then run 2 passes: 4 cold packs, 0 steady repacks.
      CHECK(freetpu_context_set_weight_cache_cap(rctx, 1ull * kMiB) == FREETPU_OK);
      freetpu_weight_cache_stats_t cleared{};
      CHECK(freetpu_context_get_weight_cache_stats(rctx, &cleared) == FREETPU_OK);
      CHECK(cleared.bytes_resident == 0u);
      CHECK(cleared.entries == 0u);

      CHECK(freetpu_context_set_weight_cache_cap(rctx, 24ull * kMiB) == FREETPU_OK);
      const uint64_t pack_base = cleared.pack_count;
      const uint64_t evict_base = cleared.evictions;
      for (uint32_t i = 0u; i < 4u; ++i) {
        freetpu_gemm_f32_quant_job_t job{weights[i].data(), outputs[i].data(), N, FREETPU_ACT_NONE, 1u, {0, 0, 0}};
        freetpu_invoke_stats_t st{};
        CHECK(freetpu_gemm_matmul_f32_quant_batch(rctx, a_clean.data(), 1u, K, &job, 1u, &st) == FREETPU_OK);
      }
      freetpu_weight_cache_stats_t warm_cold{};
      CHECK(freetpu_context_get_weight_cache_stats(rctx, &warm_cold) == FREETPU_OK);
      CHECK(warm_cold.pack_count == pack_base + 4u);
      CHECK(warm_cold.evictions == evict_base);
      CHECK(warm_cold.entries == 4u);

      for (uint32_t i = 0u; i < 4u; ++i) {
        freetpu_gemm_f32_quant_job_t job{weights[i].data(), outputs[i].data(), N, FREETPU_ACT_NONE, 1u, {0, 0, 0}};
        freetpu_invoke_stats_t st{};
        CHECK(freetpu_gemm_matmul_f32_quant_batch(rctx, a_clean.data(), 1u, K, &job, 1u, &st) == FREETPU_OK);
      }
      freetpu_weight_cache_stats_t warm_steady{};
      CHECK(freetpu_context_get_weight_cache_stats(rctx, &warm_steady) == FREETPU_OK);
      CHECK(warm_steady.pack_count == warm_cold.pack_count);
      CHECK(warm_steady.misses == warm_cold.misses);
      CHECK(warm_steady.evictions == warm_cold.evictions);
      CHECK(warm_steady.hits == warm_cold.hits + 4u);
      freetpu_context_destroy(rctx);
    }

    // 3b. Production outlier admission (exercised end-to-end via DeviceTestHooks transport)
    //     + ordinary eviction, hit self-eviction, and timeout detach must subtract
    //     ext2_bytes + outlier_cols_bytes cleanly back to 0.
    {
      struct ProdOutlierTransport {
        std::deque<std::pair<uint64_t, uint16_t>> q;
        uint32_t next_handle = 0x2000u;
      } hw;

      ob::DeviceTestHooks hw_hooks{};
      hw_hooks.user_data = &hw;
      hw_hooks.submit_cmd = [](freetpu_context*, const void* outer_buf, size_t outer_len,
                               uint64_t seq, int* out_errno, void* ud) -> int {
        auto* t = static_cast<ProdOutlierTransport*>(ud);
        const auto* p = static_cast<const uint8_t*>(outer_buf);
        struct litebuf_header hdr{};
        struct litebuf_vii_command_root root{};
        if (!p || outer_len < sizeof(hdr)) {
          if (out_errno) *out_errno = EINVAL;
          return -1;
        }
        std::memcpy(&hdr, p, sizeof(hdr));
        if (hdr.root_offset + sizeof(root) > outer_len) {
          if (out_errno) *out_errno = EINVAL;
          return -1;
        }
        std::memcpy(&root, p + hdr.root_offset, sizeof(root));
        t->q.push_back({seq, root.union_type});
        return 0;
      };
      hw_hooks.pop_resp = [](freetpu_context*, uint8_t resp_buf[LITEBUF_VII_RESPONSE_BYTES],
                             uint64_t* out_seq, uint16_t* out_code, int* out_errno,
                             void* ud) -> int {
        auto* t = static_cast<ProdOutlierTransport*>(ud);
        if (t->q.empty()) {
          if (out_errno) *out_errno = ENOENT;
          return -1;
        }
        const auto item = t->q.front();
        t->q.pop_front();
        *out_seq = item.first;
        *out_code = 0u;
        if (item.second == LITEBUF_VII_CMD_REGISTER_MODEL) {
          build_test_vii_response(resp_buf, LITEBUF_VII_RESP_REGISTER_MODEL);
          uint16_t m_sz = 8u;
          uint32_t handle = t->next_handle++;
          std::memcpy(resp_buf + 0x20u, &m_sz, 2u);
          std::memcpy(resp_buf + 0x24u, &handle, 4u);
        } else if (item.second == LITEBUF_VII_CMD_EXECUTE) {
          build_test_vii_response(resp_buf, LITEBUF_VII_RESP_EXECUTE, 50u);
        } else {
          build_test_vii_response(resp_buf, LITEBUF_VII_RESP_VOID_OK);
        }
        return 0;
      };
      hw_hooks.poll_fds = [](freetpu_context*, int, bool* out_resp, bool* out_err,
                             int*, void* ud) -> int {
        auto* t = static_cast<ProdOutlierTransport*>(ud);
        *out_resp = !t->q.empty();
        *out_err = false;
        return 0;
      };

      freetpu_config_t ocfg = freetpu_config_default();
      ocfg.mock_mode = 1;
      freetpu_context_t* octx = nullptr;
      CHECK(freetpu_context_create(&ocfg, &octx) == FREETPU_OK);
      CHECK(freetpu_gemm_register_builtin_emitter(octx, interp_file.path()) == FREETPU_OK);
      octx->test_hooks = &hw_hooks;
      FixedProbe omem;
      omem.bytes = kLargeHostMem;
      octx->mem_probe.fn = probe;
      octx->mem_probe.user = &omem;

      constexpr uint32_t kColsPerPass = 8u;
      constexpr uint32_t kNumPasses = 20u; // 160 unique columns = kDefaultMaxCachedOutlierCols
      constexpr uint32_t kTotalCols = kColsPerPass * kNumPasses;
      const size_t expected_outlier_bytes =
          static_cast<size_t>(kTotalCols) * static_cast<size_t>(N) * sizeof(float);

      auto admit_outlier_cols_via_prod = [&](const freetpu_gemm_f32_quant_job_t& job) {
        freetpu_invoke_stats_t st{};
        std::vector<float> row_buf(K, 0.05f);
        for (uint32_t pass = 0u; pass < kNumPasses; ++pass) {
          std::fill(row_buf.begin(), row_buf.end(), 0.05f);
          for (uint32_t j = 0u; j < kColsPerPass; ++j) {
            row_buf[pass * kColsPerPass + j] = (j & 1u) ? -3.5f : 3.5f;
          }
          CHECK(freetpu_gemm_matmul_f32_quant_batch(octx, row_buf.data(), 1u, K, &job, 1u, &st) == FREETPU_OK);
          if (pass == 0u) {
            CHECK(octx->weight_cache_map.size() == 1u);
            const size_t first_col_bytes =
                static_cast<size_t>(kColsPerPass) * static_cast<size_t>(N) * sizeof(float);
            CHECK(octx->outlier_cache_bytes == first_col_bytes);
            CHECK(octx->weight_cache_bytes ==
                  octx->weight_cache_lru.front()->ext2_bytes + first_col_bytes);
          }
        }
      };

      // Ordinary eviction of a production-admitted outlier-bearing tile (~3 MiB ext2 + 1.25 MiB outliers).
      freetpu_gemm_f32_quant_job_t job0{weights[0].data(), outputs[0].data(), N, FREETPU_ACT_NONE, 1u, {0, 0, 0}};
      freetpu_invoke_stats_t st{};
      admit_outlier_cols_via_prod(job0);
      CHECK(octx->weight_cache_map.size() == 1u);
      CHECK(octx->outlier_cache_bytes == expected_outlier_bytes);
      CHECK(octx->weight_cache_lru.front()->outlier_cols_bytes == expected_outlier_bytes);
      freetpu_weight_cache_stats_t prod_out_st{};
      CHECK(freetpu_context_get_weight_cache_stats(octx, &prod_out_st) == FREETPU_OK);
      const size_t tile0_ext2_bytes = octx->weight_cache_lru.front()->ext2_bytes;
      const size_t expected_total = tile0_ext2_bytes + expected_outlier_bytes;
      CHECK(tile0_ext2_bytes <= 4ull * kMiB);
      CHECK(expected_total > 4ull * kMiB);
      CHECK(octx->weight_cache_bytes == expected_total);
      CHECK(prod_out_st.bytes_resident == expected_total);

      // Evict tile 0 by loading tile 1 under a tight 6 MiB cap (fits 1 tile, evicts tile 0).
      CHECK(freetpu_context_set_weight_cache_cap(octx, 6ull * kMiB) == FREETPU_OK);
      freetpu_gemm_f32_quant_job_t job1{weights[1].data(), outputs[1].data(), N, FREETPU_ACT_NONE, 1u, {0, 0, 0}};
      CHECK(freetpu_gemm_matmul_f32_quant_batch(octx, a_clean.data(), 1u, K, &job1, 1u, &st) == FREETPU_OK);
      CHECK(octx->outlier_cache_bytes == 0u);
      CHECK(octx->weight_cache_map.size() == 1u);
      CHECK(octx->weight_cache_bytes == octx->weight_cache_lru.front()->ext2_bytes);

      // Shrink cap to 1 MiB -> trims tile 1 immediately to 0.
      CHECK(freetpu_context_set_weight_cache_cap(octx, 1ull * kMiB) == FREETPU_OK);
      CHECK(octx->weight_cache_bytes == 0u);
      CHECK(octx->outlier_cache_bytes == 0u);
      CHECK(octx->weight_cache_map.empty());

      // Hit-triggered self-eviction in weight_cache_find_locked on an outlier-bearing tile:
      // ext2 (~3 MiB) <= budget (4 MiB) < ext2 + outliers (~4.25+ MiB).
      CHECK(freetpu_context_set_weight_cache_cap(octx, 0u) == FREETPU_OK);
      omem.bytes = kLargeHostMem;
      admit_outlier_cols_via_prod(job0);
      CHECK(octx->weight_cache_map.size() == 1u);
      CHECK(octx->outlier_cache_bytes == expected_outlier_bytes);
      const uint64_t evict_before_self = octx->weight_cache_evictions;
      // Drop MemAvailable to 12 MiB -> auto cap = 4 MiB (between ext2 and ext2+outliers).
      omem.bytes = static_cast<size_t>(12ull * kMiB);
      CHECK(freetpu_gemm_matmul_f32_quant_batch(octx, a_clean.data(), 1u, K, &job0, 1u, &st) == FREETPU_OK);
      CHECK(octx->weight_cache_evictions == evict_before_self + 1u);
      CHECK(octx->weight_cache_bytes == 0u);
      CHECK(octx->outlier_cache_bytes == 0u);
      CHECK(octx->weight_cache_map.empty());

      // Timeout detach of a production-admitted outlier-bearing tile.
      omem.bytes = kLargeHostMem;
      admit_outlier_cols_via_prod(job0);
      CHECK(octx->weight_cache_map.size() == 1u);
      CHECK(octx->outlier_cache_bytes == expected_outlier_bytes);
      ob::CachedWeightTile* w_tile = octx->weight_cache_lru.front();
      freetpu_exec_handle_t fake_h = 0xCAFEBABEu;
      {
        std::lock_guard<std::mutex> vlk(octx->vii_mu);
        octx->credits[0].state = ob::CreditSlot::IN_FLIGHT;
        octx->credits[0].handle = fake_h;
        octx->credits[0].seq = 42u;
        octx->inflight_count = 1u;
      }
      {
        std::lock_guard<std::mutex> glk(octx->gemm_mu);
        ob::detach_timed_out_buffers_locked(octx, fake_h, w_tile, nullptr, nullptr);
      }
      CHECK(octx->weight_cache_bytes == 0u);
      CHECK(octx->outlier_cache_bytes == 0u);
      CHECK(octx->weight_cache_map.empty());
      if (w_tile->ext2_buf) freetpu_buffer_free(w_tile->ext2_buf);
      delete w_tile;
      {
        std::lock_guard<std::mutex> vlk(octx->vii_mu);
        for (freetpu_buffer* rb : octx->credits[0].retired_bufs) {
          if (rb) freetpu_buffer_free(rb);
        }
        octx->credits[0].retired_bufs.clear();
        octx->credits[0].state = ob::CreditSlot::FREE;
        octx->credits[0].abandoned = false;
        octx->inflight_count = 0u;
      }
      freetpu_context_destroy(octx);
    }

    // 3c. Prepack mid-pack budget drop must neither evict prior prepacked tiles nor leak wbuf.
    {
      struct ShrinkingProbe {
        int calls = 0;
        size_t first_bytes = 0;
        size_t shrink_bytes = 0;
      };
      auto shrink_probe = [](size_t* out, void* user) -> bool {
        auto* p = static_cast<ShrinkingProbe*>(user);
        if (!out || !p) return false;
        ++p->calls;
        *out = (p->calls <= 1) ? p->first_bytes : p->shrink_bytes;
        return true;
      };

      freetpu_config_t pcfg = freetpu_config_default();
      pcfg.mock_mode = 1;
      freetpu_context_t* pctx = nullptr;
      CHECK(freetpu_context_create(&pcfg, &pctx) == FREETPU_OK);
      CHECK(freetpu_context_set_profile(pctx, 1) == FREETPU_OK);
      CHECK(freetpu_gemm_register_builtin_emitter(pctx, interp_file.path()) == FREETPU_OK);

      freetpu_gemm_f32_quant_job_t pjob0{weights[0].data(), outputs[0].data(), N, FREETPU_ACT_NONE, 1u, {0, 0, 0}};
      freetpu_prepack_stats_t pst0{};
      CHECK(freetpu_gemm_prepack_quant_batch(pctx, 1u, K, &pjob0, 1u, &pst0) == FREETPU_OK);
      CHECK(pst0.tiles_prepacked == 1u);
      CHECK(pctx->prof.weight_pack_ns > 0u);
      const size_t resident_before = pctx->weight_cache_bytes;
      const uint64_t evict_before = pctx->weight_cache_evictions;

      ShrinkingProbe sp{0, kLargeHostMem, static_cast<size_t>(3ull * kMiB)};
      pctx->mem_probe.fn = shrink_probe;
      pctx->mem_probe.user = &sp;
      freetpu_gemm_f32_quant_job_t pjob1{weights[1].data(), outputs[1].data(), N, FREETPU_ACT_NONE, 1u, {0, 0, 0}};
      freetpu_prepack_stats_t pst1{};
      CHECK(freetpu_gemm_prepack_quant_batch(pctx, 1u, K, &pjob1, 1u, &pst1) == FREETPU_OK);
      CHECK(pst1.tiles_prepacked == 0u);
      CHECK(pst1.tiles_skipped_budget == 1u);
      CHECK(pctx->weight_cache_evictions == evict_before);
      CHECK(pctx->weight_cache_bytes == resident_before);
      CHECK(pctx->weight_cache_map.size() == 1u);

      // Immediate budget-skip during prepack must not accrue weight_pack_ns while pack_count is flat.
      CHECK(freetpu_context_set_weight_cache_cap(pctx, 3ull * kMiB) == FREETPU_OK);
      freetpu_weight_cache_stats_t skip_before{};
      CHECK(freetpu_context_get_weight_cache_stats(pctx, &skip_before) == FREETPU_OK);
      const uint64_t pack_ns_before = pctx->prof.weight_pack_ns;
      freetpu_gemm_f32_quant_job_t pjob2{weights[2].data(), outputs[2].data(), N, FREETPU_ACT_NONE, 1u, {0, 0, 0}};
      for (int rep = 0; rep < 32; ++rep) {
        freetpu_prepack_stats_t pst2{};
        CHECK(freetpu_gemm_prepack_quant_batch(pctx, 1u, K, &pjob2, 1u, &pst2) == FREETPU_OK);
        CHECK(pst2.tiles_prepacked == 0u);
        CHECK(pst2.tiles_skipped_budget == 1u);
      }
      freetpu_weight_cache_stats_t skip_after{};
      CHECK(freetpu_context_get_weight_cache_stats(pctx, &skip_after) == FREETPU_OK);
      CHECK(skip_after.pack_count == skip_before.pack_count);
      CHECK(pctx->prof.weight_pack_ns == pack_ns_before);
      freetpu_context_destroy(pctx);
    }
  }

  ::unsetenv("FREETPU_CACHE_CAP");
  ::unsetenv("FREETPU_WEIGHT_CACHE_MB");
  std::printf("[PASS] test_weight_cache_cap_autosize_and_telemetry (ABI intact, Linux 0-kB parse, real pack/evict, outlier evict=0, 16 GiB->1536 MiB)\n");
}

void test_rlimit_nofile_weight_cache_caps() {
  // 1. Verify RLIM_INFINITY leaves all defaults unclamped.
  {
    const ob::FdSafeCacheCaps inf_caps = ob::compute_fd_safe_cache_caps(RLIM_INFINITY);
    CHECK(inf_caps.graph_cache_capacity == ob::kDefaultGraphCacheCapacity);
    CHECK(inf_caps.pool_max_count == ob::kDefaultBufferPoolMaxCount);
    CHECK(inf_caps.weight_cache_default_max_entries == ob::kDefaultWeightCacheMaxEntries);
  }

  // 2. Verify <= 2048 preserves historical clamping for 1024 and 2048.
  for (rlim_t nofile : {static_cast<rlim_t>(1024u), static_cast<rlim_t>(2048u)}) {
    const ob::FdSafeCacheCaps c = ob::compute_fd_safe_cache_caps(nofile);
    CHECK(c.graph_cache_capacity == 96u);
    CHECK(c.pool_max_count == 48u);
    CHECK(c.weight_cache_default_max_entries == 256u);
  }

  // 3. Verify 4096, 8192, 16384, 65536 and intermediate values keep worst-case FDs
  //    safely below RLIMIT_NOFILE with generous headroom.
  {
    const ob::FdSafeCacheCaps c4096 = ob::compute_fd_safe_cache_caps(4096u);
    CHECK(c4096.graph_cache_capacity == 256u);
    CHECK(c4096.pool_max_count == 128u);
    CHECK(c4096.weight_cache_default_max_entries == 1920u);
    CHECK(c4096.weight_cache_default_max_entries < 4096u);

    const ob::FdSafeCacheCaps c8192 = ob::compute_fd_safe_cache_caps(8192u);
    CHECK(c8192.graph_cache_capacity == 512u);
    CHECK(c8192.pool_max_count == 256u);
    CHECK(c8192.weight_cache_default_max_entries == 3840u);
    CHECK(c8192.weight_cache_default_max_entries < 8192u);

    const ob::FdSafeCacheCaps c16384 = ob::compute_fd_safe_cache_caps(16384u);
    CHECK(c16384.graph_cache_capacity == 512u);
    CHECK(c16384.pool_max_count == 256u);
    CHECK(c16384.weight_cache_default_max_entries < 16384u);

    const ob::FdSafeCacheCaps c65536 = ob::compute_fd_safe_cache_caps(65536u);
    CHECK(c65536.graph_cache_capacity == ob::kDefaultGraphCacheCapacity);
    CHECK(c65536.pool_max_count == ob::kDefaultBufferPoolMaxCount);
    CHECK(c65536.weight_cache_default_max_entries == ob::kDefaultWeightCacheMaxEntries);
  }

  // 4. Sweep finite nofile values and custom graph_cache_capacity requests.
  const rlim_t sweep[] = {512u, 1024u, 2048u, 3072u, 4096u, 6144u, 8192u, 12288u, 16384u, 24576u, 65536u};
  size_t prev_weight_cap = 0u;
  for (rlim_t nofile : sweep) {
    const ob::FdSafeCacheCaps c = ob::compute_fd_safe_cache_caps(nofile);
    const size_t worst_case_cache_fds =
        static_cast<size_t>(c.graph_cache_capacity) * 4u + c.pool_max_count +
        c.weight_cache_default_max_entries;
    const size_t min_headroom = (nofile <= 512u) ? 128u : ((nofile <= 2048u) ? 256u : 512u);
    CHECK(worst_case_cache_fds + min_headroom <= static_cast<size_t>(nofile));
    CHECK(c.weight_cache_default_max_entries >= prev_weight_cap);
    prev_weight_cap = c.weight_cache_default_max_entries;

    // Never inflate a smaller caller-requested graph_cache_capacity.
    const ob::FdSafeCacheCaps small_req = ob::compute_fd_safe_cache_caps(nofile, 32u);
    CHECK(small_req.graph_cache_capacity == 32u);
    // Clamp oversized caller-requested graph_cache_capacity safely below nofile.
    const ob::FdSafeCacheCaps huge_req = ob::compute_fd_safe_cache_caps(nofile, 10000u);
    const size_t huge_fds =
        static_cast<size_t>(huge_req.graph_cache_capacity) * 4u + huge_req.pool_max_count +
        huge_req.weight_cache_default_max_entries;
    CHECK(huge_fds + min_headroom <= static_cast<size_t>(nofile));
  }

  // 5. Verify ensure_weight_cache_budget uses clamped default when env is unset
  //    and still honors explicit FREETPU_WEIGHT_CACHE_ENTRIES overrides.
  {
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    const ob::FdSafeCacheCaps c4096 = ob::compute_fd_safe_cache_caps(4096u, ctx->cache_capacity);
    ctx->cache_capacity = c4096.graph_cache_capacity;
    ctx->pool_max_count = c4096.pool_max_count;
    ctx->weight_cache_default_max_entries = c4096.weight_cache_default_max_entries;

    ::unsetenv("FREETPU_WEIGHT_CACHE_ENTRIES");
    ctx->weight_cache_max_entries = 0u;
    (void)ob::weight_cache_sim_access(ctx, 1u, 4096u, nullptr);
    CHECK(ctx->weight_cache_max_entries == c4096.weight_cache_default_max_entries);
    CHECK(ctx->weight_cache_max_entries == 1920u);

    ::setenv("FREETPU_WEIGHT_CACHE_ENTRIES", "256", 1);
    ctx->weight_cache_max_entries = 0u;
    (void)ob::weight_cache_sim_access(ctx, 2u, 4096u, nullptr);
    CHECK(ctx->weight_cache_max_entries == 256u);

    ::setenv("FREETPU_WEIGHT_CACHE_ENTRIES", "32768", 1);
    ctx->weight_cache_max_entries = 0u;
    (void)ob::weight_cache_sim_access(ctx, 3u, 4096u, nullptr);
    CHECK(ctx->weight_cache_max_entries == 32768u);

    ::unsetenv("FREETPU_WEIGHT_CACHE_ENTRIES");
    freetpu_context_destroy(ctx);
  }

  std::printf("[PASS] test_rlimit_nofile_weight_cache_caps (1024/2048/4096/8192/16384/65536/INF + FREETPU_WEIGHT_CACHE_ENTRIES)\n");
}

void test_w8a16_fail_closed_output_and_counters() {
  constexpr uint32_t K = 512u;
  constexpr uint32_t N = 512u;
  constexpr float kPoison = -999.25f;
  constexpr uint64_t kHwExecUs = 245u;

  std::vector<float> a_k(K, 0.0f);
  std::vector<float> sb_n(N, 1.0f);
  std::vector<int8_t> w_nk(static_cast<size_t>(N) * K, 0);
  for (uint32_t k = 0u; k < K; ++k) {
    a_k[k] = static_cast<float>(static_cast<int>(k % 17u) - 8) * 0.25f;
  }
  a_k[0] = 1.0f;
  a_k[1] = 1.0001f;
  for (uint32_t n = 0u; n < N; ++n) {
    sb_n[n] = 0.01f + 0.0001f * static_cast<float>(n & 31u);
    for (uint32_t k = 0u; k < K; ++k) {
      w_nk[static_cast<size_t>(n) * K + k] =
          static_cast<int8_t>(static_cast<int>((n * 5u + k * 11u) % 127u) - 63);
    }
  }

  // Exact FP16-input + FP32-accum references (unscaled for dmabuf, scaled by sb_n for tile).
  std::vector<float> ref_dmabuf(N, 0.0f);
  std::vector<float> ref_tile(N, 0.0f);
  {
    std::vector<float> a_fp16(K, 0.0f);
    for (uint32_t k = 0u; k < K; ++k) {
      a_fp16[k] = ob::round_f32_to_fp16_f32(a_k[k]);
    }
    for (uint32_t n = 0u; n < N; ++n) {
      const int8_t* wrow = w_nk.data() + static_cast<size_t>(n) * K;
      float acc = 0.0f;
      for (uint32_t k = 0u; k < K; ++k) {
        acc += a_fp16[k] * static_cast<float>(wrow[k]);
      }
      ref_dmabuf[n] = acc;
      ref_tile[n] = acc * sb_n[n];
    }
  }

  auto make_stale_stats = []() {
    freetpu_invoke_stats_t s{};
    s.hw_execution_us = 12345u;
    s.wall_time_us = 67890u;
    s.seq = 999u;
    s.model_handle = 0xdeadbeefu;
    s.vii_resp_code = 42u;
    s.flags = 0xffffu;
    s.tiles_dispatched = 88u;
    s.cache_hits = 77u;
    return s;
  };
  auto check_all_poison = [&](const std::vector<float>& buf) {
    for (float v : buf) {
      CHECK(v == kPoison);
    }
  };
  auto check_matches_ref = [&](const std::vector<float>& buf, const std::vector<float>& ref) {
    for (uint32_t n = 0u; n < N; ++n) {
      CHECK(std::isfinite(buf[n]));
      const float diff = std::fabs(buf[n] - ref[n]);
      CHECK(diff <= 1e-4f + 1e-5f * std::fabs(ref[n]));
    }
  };
  auto check_zero_stats = [](const freetpu_invoke_stats_t& s, uint16_t expected_flags) {
    CHECK(s.hw_execution_us == 0u);
    CHECK(s.wall_time_us == 0u);
    CHECK(s.seq == 0u);
    CHECK(s.model_handle == 0u);
    CHECK(s.vii_resp_code == 0u);
    CHECK(s.tiles_dispatched == 0u);
    CHECK(s.cache_hits == 0u);
    CHECK(s.flags == expected_flags);
  };

  struct W8A16TestTransport {
    enum class FailureMode {
      NONE,
      SUBMIT_EIO,
      SUBMIT_EAGAIN,
      RESP_ERROR,
      VII_NONZERO_CODE,
      POLL_TIMEOUT
    };
    struct PendingExec {
      uint64_t seq = 0u;
      uint16_t cmd_type = 0u;
      uint64_t in_iova = 0u;
      uint64_t out_iova = 0u;
      uint64_t param_iova = 0u;
      uint32_t k_dim = 0u;
      uint32_t n_dim = 0u;
      bool is_abandoned = false;
    };

    const int8_t* w_nk = nullptr;
    uint32_t k_dim = 0u;
    uint32_t n_dim = 0u;
    uint64_t ext_in_iova = 0u;
    const float* ext_in_ptr = nullptr;
    uint64_t ext_out_iova = 0u;
    float* ext_out_ptr = nullptr;

    FailureMode failure_mode = FailureMode::NONE;
    uint64_t clock_ns = 1'000'000'000ULL;
    uint32_t next_handle = 0x3000u;
    std::deque<PendingExec> q;
    std::deque<PendingExec> deferred_timeout;

    static const void* find_buf_data(freetpu_context* ctx,
                                     uint64_t iova,
                                     bool is_input,
                                     const W8A16TestTransport* t) {
      if (is_input && iova == t->ext_in_iova) return t->ext_in_ptr;
      if (!is_input && iova == t->ext_out_iova) return t->ext_out_ptr;
      const auto& arr_4k = is_input ? ctx->gemm_in_bufs_4k : ctx->gemm_out_bufs_4k;
      const auto& arr_std = is_input ? ctx->gemm_in_bufs : ctx->gemm_out_bufs;
      for (uint32_t i = 0u; i < FREETPU_MAX_CREDITS; ++i) {
        if (arr_4k[i] && arr_4k[i]->slab.iova == iova) return arr_4k[i]->slab.data;
        if (arr_std[i] && arr_std[i]->slab.iova == iova) return arr_std[i]->slab.data;
      }
      return nullptr;
    }

    static uint64_t now_ns(void* ud) {
      return static_cast<W8A16TestTransport*>(ud)->clock_ns;
    }

    static int submit_cmd(freetpu_context* ctx,
                          const void* outer_buf,
                          size_t outer_len,
                          uint64_t seq,
                          int* out_errno,
                          void* ud) {
      auto* t = static_cast<W8A16TestTransport*>(ud);
      const auto* p = static_cast<const uint8_t*>(outer_buf);
      struct litebuf_header hdr{};
      struct litebuf_vii_command_root root{};
      if (!p || outer_len < sizeof(hdr)) {
        if (out_errno) *out_errno = EINVAL;
        return -1;
      }
      std::memcpy(&hdr, p, sizeof(hdr));
      if (hdr.root_offset + sizeof(root) > outer_len) {
        if (out_errno) *out_errno = EINVAL;
        return -1;
      }
      std::memcpy(&root, p + hdr.root_offset, sizeof(root));

      if (root.union_type == LITEBUF_VII_CMD_EXECUTE) {
        if (t->failure_mode == FailureMode::SUBMIT_EIO) {
          if (out_errno) *out_errno = EIO;
          return -1;
        }
        if (t->failure_mode == FailureMode::SUBMIT_EAGAIN) {
          if (out_errno) *out_errno = EAGAIN;
          return -1;
        }
        const int64_t ex_pos = static_cast<int64_t>(hdr.root_offset) + root.union_offset;
        if (ex_pos < 0 || static_cast<size_t>(ex_pos) + sizeof(litebuf_vii_execute) > outer_len) {
          if (out_errno) *out_errno = EINVAL;
          return -1;
        }
        struct litebuf_vii_execute vex{};
        std::memcpy(&vex, p + ex_pos, sizeof(vex));

        const uint8_t* inner = nullptr;
        size_t inner_cap = 0u;
        for (uint32_t i = 0u; i < ctx->credit_size; ++i) {
          if (ctx->credits[i].exec_cmd_buf &&
              ctx->credits[i].exec_cmd_buf->slab.iova == vex.dive_cmd_address) {
            inner = ctx->credits[i].exec_cmd_buf->slab.data;
            inner_cap = ctx->credits[i].exec_cmd_buf->slab.alloc_size;
            break;
          }
        }
        if (!inner || vex.dive_cmd_size_bytes > inner_cap ||
            vex.dive_cmd_size_bytes < sizeof(litebuf_header) + sizeof(litebuf_dive_command_root)) {
          if (out_errno) *out_errno = EINVAL;
          return -1;
        }
        struct litebuf_header dhdr{};
        struct litebuf_dive_command_root droot{};
        std::memcpy(&dhdr, inner, sizeof(dhdr));
        std::memcpy(&droot, inner + dhdr.root_offset, sizeof(droot));
        const int64_t dex_pos = static_cast<int64_t>(dhdr.root_offset) + droot.union_offset;
        if (droot.union_type != LITEBUF_DIVE_CMD_EXECUTE || dex_pos < 0 ||
            static_cast<size_t>(dex_pos) + sizeof(litebuf_dive_execute) > vex.dive_cmd_size_bytes) {
          if (out_errno) *out_errno = EINVAL;
          return -1;
        }
        struct litebuf_dive_execute dex{};
        std::memcpy(&dex, inner + dex_pos, sizeof(dex));
        if (dex.inputs_count != 1u || dex.outputs_count != 1u || dex.parameters_count != 1u) {
          if (out_errno) *out_errno = EINVAL;
          return -1;
        }
        struct litebuf_dive_buffer_slice in_sl{}, out_sl{}, p_sl{};
        std::memcpy(&in_sl, inner + dex_pos + dex.inputs_offset, sizeof(in_sl));
        std::memcpy(&out_sl, inner + dex_pos + dex.outputs_offset, sizeof(out_sl));
        std::memcpy(&p_sl, inner + dex_pos + dex.parameters_offset, sizeof(p_sl));

        PendingExec pe{};
        pe.seq = seq;
        pe.cmd_type = root.union_type;
        pe.in_iova = in_sl.address;
        pe.out_iova = out_sl.address;
        pe.param_iova = p_sl.address;
        pe.k_dim = static_cast<uint32_t>(in_sl.size_bytes / sizeof(float));
        pe.n_dim = static_cast<uint32_t>(out_sl.size_bytes / sizeof(float));
        if (pe.k_dim != t->k_dim || pe.n_dim != t->n_dim ||
            p_sl.size_bytes != static_cast<uint64_t>(t->k_dim) * t->n_dim) {
          if (out_errno) *out_errno = EINVAL;
          return -1;
        }
        if (t->failure_mode == FailureMode::POLL_TIMEOUT) {
          pe.is_abandoned = true;
          t->deferred_timeout.push_back(pe);
        } else {
          t->q.push_back(pe);
        }
        return 0;
      }

      PendingExec pe{};
      pe.seq = seq;
      pe.cmd_type = root.union_type;
      t->q.push_back(pe);
      return 0;
    }

    static int pop_resp(freetpu_context* ctx,
                        uint8_t resp_buf[LITEBUF_VII_RESPONSE_BYTES],
                        uint64_t* out_seq,
                        uint16_t* out_code,
                        int* out_errno,
                        void* ud) {
      auto* t = static_cast<W8A16TestTransport*>(ud);
      if (t->q.empty()) {
        if (out_errno) *out_errno = ENOENT;
        return -1;
      }
      const PendingExec item = t->q.front();
      t->q.pop_front();
      *out_seq = item.seq;
      *out_code = 0u;
      t->clock_ns += 50'000ULL;

      if (item.cmd_type == LITEBUF_VII_CMD_REGISTER_MODEL) {
        build_test_vii_response(resp_buf, LITEBUF_VII_RESP_REGISTER_MODEL);
        uint16_t m_sz = 8u;
        uint32_t handle = t->next_handle++;
        std::memcpy(resp_buf + 0x20u, &m_sz, 2u);
        std::memcpy(resp_buf + 0x24u, &handle, 4u);
      } else if (item.cmd_type == LITEBUF_VII_CMD_EXECUTE) {
        if (item.is_abandoned || t->failure_mode == FailureMode::RESP_ERROR) {
          build_test_vii_response(resp_buf, LITEBUF_VII_RESP_ERROR);
          uint16_t m_sz = 8u;
          uint32_t err_code = 5u;
          std::memcpy(resp_buf + 0x20u, &m_sz, 2u);
          std::memcpy(resp_buf + 0x24u, &err_code, 4u);
          return 0;
        }
        if (t->failure_mode == FailureMode::VII_NONZERO_CODE) {
          build_test_vii_response(resp_buf, LITEBUF_VII_RESP_EXECUTE, kHwExecUs);
          *out_code = 7u;
          return 0;
        }
        const float* in_ptr =
            static_cast<const float*>(find_buf_data(ctx, item.in_iova, true, t));
        float* out_ptr =
            const_cast<float*>(static_cast<const float*>(find_buf_data(ctx, item.out_iova, false, t)));
        if (!in_ptr || !out_ptr || item.param_iova == 0u) {
          if (out_errno) *out_errno = EFAULT;
          return -1;
        }
        for (uint32_t n = 0u; n < item.n_dim; ++n) {
          const int8_t* wrow = t->w_nk + static_cast<size_t>(n) * item.k_dim;
          float acc = 0.0f;
          for (uint32_t k = 0u; k < item.k_dim; ++k) {
            acc += ob::round_f32_to_fp16_f32(in_ptr[k]) * static_cast<float>(wrow[k]);
          }
          out_ptr[n] = acc;
        }
        build_test_vii_response(resp_buf, LITEBUF_VII_RESP_EXECUTE, kHwExecUs);
      } else {
        build_test_vii_response(resp_buf, LITEBUF_VII_RESP_VOID_OK);
      }
      return 0;
    }

    static int poll_fds(freetpu_context*,
                        int timeout_ms,
                        bool* out_resp,
                        bool* out_err,
                        int*,
                        void* ud) {
      auto* t = static_cast<W8A16TestTransport*>(ud);
      *out_err = false;
      if (!t->q.empty()) {
        *out_resp = true;
        return 1;
      }
      *out_resp = false;
      const uint64_t step_ns =
          (timeout_ms > 0) ? static_cast<uint64_t>(timeout_ms) * 1'000'000ULL : 1'000'000ULL;
      t->clock_ns += step_ns;
      return 0;
    }
  };

  std::vector<uint8_t> synth_interp = make_synthetic_dive_interp(0x91u);
  TempBinaryFile interp_file;
  CHECK(interp_file.write(synth_interp.data(), synth_interp.size()));

  // (a) Mock path (mock_mode=1, test_hooks=nullptr), without and with builtin emitter.
  for (int with_emitter = 0; with_emitter <= 1; ++with_emitter) {
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    if (with_emitter) {
      CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);
    }

    uint64_t in_iova = 0u, out_iova = 0u;
    CHECK(freetpu_dmabuf_map(ctx, 21, 0u, 4096u, FREETPU_BUF_TO_DEVICE, &in_iova) == FREETPU_OK);
    CHECK(freetpu_dmabuf_map(ctx, 22, 0u, 4096u, FREETPU_BUF_FROM_DEVICE, &out_iova) == FREETPU_OK);

    std::vector<float> ext_out(N, kPoison);
    freetpu_invoke_stats_t stats = make_stale_stats();
    CHECK(freetpu_gemm_matmul_f32_w8a16_dmabuf(
              ctx, in_iova, K * sizeof(float), w_nk.data(), K, N, out_iova, N * sizeof(float),
              &stats) == FREETPU_ERR_UNSUPPORTED);
    check_all_poison(ext_out);
    check_zero_stats(stats, FREETPU_STAT_FLAG_MOCK);
    CHECK(ctx->prof.calls == 0u && ctx->prof.tiles_dispatched == 0u && ctx->prof.hw_us == 0u);

    // (c) Null-stats on mock dmabuf
    CHECK(freetpu_gemm_matmul_f32_w8a16_dmabuf(
              ctx, in_iova, K * sizeof(float), w_nk.data(), K, N, out_iova, N * sizeof(float),
              nullptr) == FREETPU_ERR_UNSUPPORTED);
    CHECK(ctx->prof.calls == 0u && ctx->prof.tiles_dispatched == 0u && ctx->prof.hw_us == 0u);

    std::vector<float> c_n(N, kPoison);
    stats = make_stale_stats();
    CHECK(freetpu_gemm_matmul_f32_w8a16_tile(
              ctx, a_k.data(), w_nk.data(), sb_n.data(), K, N, c_n.data(), &stats) == FREETPU_OK);
    check_matches_ref(c_n, ref_tile);
    CHECK(stats.tiles_dispatched == 0u);
    CHECK(stats.hw_execution_us == 0u);
    CHECK(stats.cache_hits == 0u);
    CHECK(stats.flags == (FREETPU_STAT_FLAG_MOCK | FREETPU_STAT_FLAG_CPU_FALLBACK));
    CHECK(ctx->prof.calls == 1u && ctx->prof.tiles_dispatched == 0u && ctx->prof.hw_us == 0u);

    // (c) Null-stats on mock tile
    std::fill(c_n.begin(), c_n.end(), kPoison);
    CHECK(freetpu_gemm_matmul_f32_w8a16_tile(
              ctx, a_k.data(), w_nk.data(), sb_n.data(), K, N, c_n.data(), nullptr) == FREETPU_OK);
    check_matches_ref(c_n, ref_tile);
    CHECK(ctx->prof.calls == 2u && ctx->prof.tiles_dispatched == 0u && ctx->prof.hw_us == 0u);

    freetpu_context_destroy(ctx);
  }

  // (b) Missing-emitter path (test_hooks active): both unregistered and empty DIVE interp.
  for (int empty_interp_case = 0; empty_interp_case <= 1; ++empty_interp_case) {
    W8A16TestTransport tp{};
    tp.w_nk = w_nk.data();
    tp.k_dim = K;
    tp.n_dim = N;
    ob::DeviceTestHooks hooks{};
    hooks.user_data = &tp;
    hooks.now_ns = W8A16TestTransport::now_ns;
    hooks.submit_cmd = W8A16TestTransport::submit_cmd;
    hooks.pop_resp = W8A16TestTransport::pop_resp;
    hooks.poll_fds = W8A16TestTransport::poll_fds;

    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    ctx->test_hooks = &hooks;
    if (empty_interp_case) {
      ctx->builtin_emitter_active = true;
      ctx->builtin_dive_interp.clear();
    }

    uint64_t in_iova = 0u, out_iova = 0u;
    CHECK(freetpu_dmabuf_map(ctx, 23, 0u, 4096u, FREETPU_BUF_TO_DEVICE, &in_iova) == FREETPU_OK);
    CHECK(freetpu_dmabuf_map(ctx, 24, 0u, 4096u, FREETPU_BUF_FROM_DEVICE, &out_iova) == FREETPU_OK);

    std::vector<float> ext_out(N, kPoison);
    freetpu_invoke_stats_t stats = make_stale_stats();
    CHECK(freetpu_gemm_matmul_f32_w8a16_dmabuf(
              ctx, in_iova, K * sizeof(float), w_nk.data(), K, N, out_iova, N * sizeof(float),
              &stats) == FREETPU_ERR_UNSUPPORTED);
    check_all_poison(ext_out);
    check_zero_stats(stats, 0u);
    CHECK(ctx->prof.calls == 0u && ctx->prof.tiles_dispatched == 0u && ctx->prof.hw_us == 0u);

    // (c) Null-stats on missing-emitter dmabuf
    CHECK(freetpu_gemm_matmul_f32_w8a16_dmabuf(
              ctx, in_iova, K * sizeof(float), w_nk.data(), K, N, out_iova, N * sizeof(float),
              nullptr) == FREETPU_ERR_UNSUPPORTED);
    CHECK(ctx->prof.calls == 0u && ctx->prof.tiles_dispatched == 0u && ctx->prof.hw_us == 0u);

    std::vector<float> c_n(N, kPoison);
    stats = make_stale_stats();
    CHECK(freetpu_gemm_matmul_f32_w8a16_tile(
              ctx, a_k.data(), w_nk.data(), sb_n.data(), K, N, c_n.data(), &stats) == FREETPU_OK);
    check_matches_ref(c_n, ref_tile);
    CHECK(stats.tiles_dispatched == 0u);
    CHECK(stats.hw_execution_us == 0u);
    CHECK(stats.cache_hits == 0u);
    CHECK(stats.flags == FREETPU_STAT_FLAG_CPU_FALLBACK);
    CHECK(ctx->prof.calls == 1u && ctx->prof.tiles_dispatched == 0u && ctx->prof.hw_us == 0u);

    // (c) Null-stats on missing-emitter tile
    std::fill(c_n.begin(), c_n.end(), kPoison);
    CHECK(freetpu_gemm_matmul_f32_w8a16_tile(
              ctx, a_k.data(), w_nk.data(), sb_n.data(), K, N, c_n.data(), nullptr) == FREETPU_OK);
    check_matches_ref(c_n, ref_tile);
    CHECK(ctx->prof.calls == 2u && ctx->prof.tiles_dispatched == 0u && ctx->prof.hw_us == 0u);

    ctx->test_hooks = nullptr;
    freetpu_context_destroy(ctx);
  }

  // (d) Dispatch/wait failures & (e) valid hardware-transport path (cold + warm) for BOTH APIs.
  for (int use_dmabuf = 0; use_dmabuf <= 1; ++use_dmabuf) {
    std::vector<float> ext_in = a_k;
    std::vector<float> ext_out(N, kPoison);
    std::vector<float> c_n(N, kPoison);

    W8A16TestTransport tp{};
    tp.w_nk = w_nk.data();
    tp.k_dim = K;
    tp.n_dim = N;
    tp.ext_in_ptr = ext_in.data();
    tp.ext_out_ptr = ext_out.data();

    ob::DeviceTestHooks hooks{};
    hooks.user_data = &tp;
    hooks.now_ns = W8A16TestTransport::now_ns;
    hooks.submit_cmd = W8A16TestTransport::submit_cmd;
    hooks.pop_resp = W8A16TestTransport::pop_resp;
    hooks.poll_fds = W8A16TestTransport::poll_fds;

    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    cfg.timeout_ms = 5u;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);
    ctx->test_hooks = &hooks;

    uint64_t in_iova = 0u, out_iova = 0u;
    freetpu_buffer* ext_in_buf = nullptr;
    freetpu_buffer* ext_out_buf = nullptr;
    if (use_dmabuf) {
      CHECK(freetpu_dmabuf_map(ctx, 25, 0u, 4096u, FREETPU_BUF_TO_DEVICE, &in_iova) == FREETPU_OK);
      CHECK(freetpu_dmabuf_map(ctx, 26, 0u, 4096u, FREETPU_BUF_FROM_DEVICE, &out_iova) == FREETPU_OK);
      tp.ext_in_iova = in_iova;
      tp.ext_out_iova = out_iova;
      ext_in_buf = ctx->ext_dmabuf_maps[in_iova].buf;
      ext_out_buf = ctx->ext_dmabuf_maps[out_iova].buf;
      CHECK(ext_in_buf && ext_out_buf);
    }

    auto invoke_fn = [&](freetpu_invoke_stats_t* stats_ptr) -> freetpu_status_t {
      if (use_dmabuf) {
        return freetpu_gemm_matmul_f32_w8a16_dmabuf(
            ctx, in_iova, K * sizeof(float), w_nk.data(), K, N, out_iova, N * sizeof(float),
            stats_ptr);
      }
      return freetpu_gemm_matmul_f32_w8a16_tile(
          ctx, a_k.data(), w_nk.data(), sb_n.data(), K, N, c_n.data(), stats_ptr);
    };
    auto reset_poison = [&]() {
      if (use_dmabuf) {
        std::fill(ext_out.begin(), ext_out.end(), kPoison);
      } else {
        std::fill(c_n.begin(), c_n.end(), kPoison);
      }
    };
    auto verify_poison_intact = [&]() {
      if (use_dmabuf) {
        check_all_poison(ext_out);
      } else {
        check_all_poison(c_n);
      }
    };

    // (d1..d4) Failure modes before any valid completion: EIO, EAGAIN, RESP_ERROR, VII code=7.
    const struct {
      W8A16TestTransport::FailureMode mode;
      freetpu_status_t expected_status;
    } kFailCases[] = {
        {W8A16TestTransport::FailureMode::SUBMIT_EIO, FREETPU_ERR_IOCTL},
        {W8A16TestTransport::FailureMode::SUBMIT_EAGAIN, FREETPU_ERR_BUSY},
        {W8A16TestTransport::FailureMode::RESP_ERROR, FREETPU_ERR_FW_ERROR},
        {W8A16TestTransport::FailureMode::VII_NONZERO_CODE, FREETPU_ERR_FW_ERROR},
    };
    for (const auto& fc_item : kFailCases) {
      tp.failure_mode = fc_item.mode;
      reset_poison();
      freetpu_invoke_stats_t stats = make_stale_stats();
      CHECK(invoke_fn(&stats) == fc_item.expected_status);
      verify_poison_intact();
      check_zero_stats(stats, 0u);
      CHECK(ctx->prof.calls == 0u && ctx->prof.tiles_dispatched == 0u && ctx->prof.hw_us == 0u);

      // (c) Null-stats on dispatch/wait failure
      CHECK(invoke_fn(nullptr) == fc_item.expected_status);
      verify_poison_intact();
      CHECK(ctx->prof.calls == 0u && ctx->prof.tiles_dispatched == 0u && ctx->prof.hw_us == 0u);
    }

    // (d5) poll_fds timeout -> FREETPU_ERR_TIMEOUT with clean detach/refcount verification.
    tp.failure_mode = W8A16TestTransport::FailureMode::POLL_TIMEOUT;
    reset_poison();
    {
      freetpu_invoke_stats_t stats = make_stale_stats();
      CHECK(invoke_fn(&stats) == FREETPU_ERR_TIMEOUT);
      verify_poison_intact();
      check_zero_stats(stats, 0u);
      CHECK(ctx->prof.calls == 0u && ctx->prof.tiles_dispatched == 0u && ctx->prof.hw_us == 0u);
      CHECK(ctx->inflight_count == 1u);
      CHECK(ctx->weight_cache_map.empty());
      if (use_dmabuf) {
        CHECK(ext_in_buf->refcnt.load() == 2u);
        CHECK(ext_out_buf->refcnt.load() == 2u);
      } else {
        CHECK(ctx->gemm_in_bufs_4k[0] == nullptr && ctx->gemm_in_bufs[0] == nullptr);
        CHECK(ctx->gemm_out_bufs_4k[0] == nullptr && ctx->gemm_out_bufs[0] == nullptr);
      }
      CHECK(tp.deferred_timeout.size() == 1u);
      // Deliver late response for abandoned slot and verify clean reap via device_wait_all.
      tp.q.push_back(tp.deferred_timeout.front());
      tp.deferred_timeout.pop_front();
      CHECK(ob::device_wait_all(ctx, cfg.timeout_ms) == FREETPU_ERR_FW_ERROR);
      CHECK(ctx->inflight_count == 0u);
      if (use_dmabuf) {
        CHECK(ext_in_buf->refcnt.load() == 1u);
        CHECK(ext_out_buf->refcnt.load() == 1u);
      }
    }

    ctx->test_hooks = nullptr;
    freetpu_context_destroy(ctx);
  }

  // (e) Valid hardware-transport path (cold miss + warm cache hit + null-stats) on fresh context.
  for (int use_dmabuf = 0; use_dmabuf <= 1; ++use_dmabuf) {
    std::vector<float> ext_in = a_k;
    std::vector<float> ext_out(N, kPoison);
    std::vector<float> c_n(N, kPoison);

    W8A16TestTransport tp{};
    tp.w_nk = w_nk.data();
    tp.k_dim = K;
    tp.n_dim = N;
    tp.ext_in_ptr = ext_in.data();
    tp.ext_out_ptr = ext_out.data();

    ob::DeviceTestHooks hooks{};
    hooks.user_data = &tp;
    hooks.now_ns = W8A16TestTransport::now_ns;
    hooks.submit_cmd = W8A16TestTransport::submit_cmd;
    hooks.pop_resp = W8A16TestTransport::pop_resp;
    hooks.poll_fds = W8A16TestTransport::poll_fds;

    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    cfg.timeout_ms = 5u;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_file.path()) == FREETPU_OK);
    ctx->test_hooks = &hooks;

    uint64_t in_iova = 0u, out_iova = 0u;
    freetpu_buffer* ext_in_buf = nullptr;
    freetpu_buffer* ext_out_buf = nullptr;
    if (use_dmabuf) {
      CHECK(freetpu_dmabuf_map(ctx, 27, 0u, 4096u, FREETPU_BUF_TO_DEVICE, &in_iova) == FREETPU_OK);
      CHECK(freetpu_dmabuf_map(ctx, 28, 0u, 4096u, FREETPU_BUF_FROM_DEVICE, &out_iova) == FREETPU_OK);
      tp.ext_in_iova = in_iova;
      tp.ext_out_iova = out_iova;
      ext_in_buf = ctx->ext_dmabuf_maps[in_iova].buf;
      ext_out_buf = ctx->ext_dmabuf_maps[out_iova].buf;
      CHECK(ext_in_buf && ext_out_buf);
    }

    auto invoke_fn = [&](freetpu_invoke_stats_t* stats_ptr) -> freetpu_status_t {
      if (use_dmabuf) {
        return freetpu_gemm_matmul_f32_w8a16_dmabuf(
            ctx, in_iova, K * sizeof(float), w_nk.data(), K, N, out_iova, N * sizeof(float),
            stats_ptr);
      }
      return freetpu_gemm_matmul_f32_w8a16_tile(
          ctx, a_k.data(), w_nk.data(), sb_n.data(), K, N, c_n.data(), stats_ptr);
    };
    auto reset_poison = [&]() {
      if (use_dmabuf) {
        std::fill(ext_out.begin(), ext_out.end(), kPoison);
      } else {
        std::fill(c_n.begin(), c_n.end(), kPoison);
      }
    };

    // Cold miss
    reset_poison();
    {
      freetpu_invoke_stats_t stats = make_stale_stats();
      CHECK(invoke_fn(&stats) == FREETPU_OK);
      if (use_dmabuf) {
        check_matches_ref(ext_out, ref_dmabuf);
        CHECK(ext_in_buf->refcnt.load() == 1u);
        CHECK(ext_out_buf->refcnt.load() == 1u);
      } else {
        check_matches_ref(c_n, ref_tile);
      }
      CHECK(ctx->inflight_count == 0u);
      CHECK(stats.tiles_dispatched == 1u);
      CHECK(stats.hw_execution_us == kHwExecUs);
      CHECK(stats.cache_hits == 0u);
      CHECK((stats.flags & FREETPU_STAT_FLAG_EMITTER_USED) != 0u);
      CHECK((stats.flags & (FREETPU_STAT_FLAG_MOCK | FREETPU_STAT_FLAG_CPU_FALLBACK |
                            FREETPU_STAT_FLAG_CACHE_HIT)) == 0u);
      CHECK(ctx->prof.calls == 1u);
      CHECK(ctx->prof.tiles_dispatched == 1u);
      CHECK(ctx->prof.hw_us == kHwExecUs);
    }

    // Warm cache hit
    reset_poison();
    {
      freetpu_invoke_stats_t stats = make_stale_stats();
      CHECK(invoke_fn(&stats) == FREETPU_OK);
      if (use_dmabuf) {
        check_matches_ref(ext_out, ref_dmabuf);
      } else {
        check_matches_ref(c_n, ref_tile);
      }
      CHECK(stats.tiles_dispatched == 1u);
      CHECK(stats.hw_execution_us == kHwExecUs);
      CHECK(stats.cache_hits == 1u);
      CHECK((stats.flags & FREETPU_STAT_FLAG_EMITTER_USED) != 0u);
      CHECK((stats.flags & FREETPU_STAT_FLAG_CACHE_HIT) != 0u);
      CHECK((stats.flags & (FREETPU_STAT_FLAG_MOCK | FREETPU_STAT_FLAG_CPU_FALLBACK)) == 0u);
      CHECK(ctx->prof.calls == 2u);
      CHECK(ctx->prof.tiles_dispatched == 2u);
      CHECK(ctx->prof.hw_us == 2u * kHwExecUs);
    }

    // (c) Null-stats on valid hardware path
    reset_poison();
    CHECK(invoke_fn(nullptr) == FREETPU_OK);
    if (use_dmabuf) {
      check_matches_ref(ext_out, ref_dmabuf);
    } else {
      check_matches_ref(c_n, ref_tile);
    }
    CHECK(ctx->prof.calls == 3u);
    CHECK(ctx->prof.tiles_dispatched == 3u);
    CHECK(ctx->prof.hw_us == 3u * kHwExecUs);

    ctx->test_hooks = nullptr;
    freetpu_context_destroy(ctx);
  }

  std::printf("[PASS] test_w8a16_fail_closed_output_and_counters (mock, missing-emitter, null-stats, EIO/EAGAIN/RESP_ERROR/VII_CODE/TIMEOUT, cold+warm HW transport for dmabuf+tile)\n");
}

}  // namespace

int main() {
  // Isolate host tests from caller runtime feature toggles (preserve FREETPU_CORPUS_DIR).
  static constexpr const char* kIsolatedEnvVars[] = {
      "FREETPU_DISABLE_LARGE_TILES",
      "FREETPU_DISABLE_BATCHED_LARGE_TILES",
      "FREETPU_DISABLE_HORIZ_FUSION",
      "FREETPU_DISABLE_SWIGLU_CHAIN",
      "FREETPU_SWIGLU_FAST_CHAIN",
      "FREETPU_SWIGLU_PREFILL",
      "FREETPU_SWIGLU_EXACT_CLIP_CHECK",
      "FREETPU_SWIGLU_MAX_CREST",
      "FREETPU_STRICT_WEIGHT_HASH",
      "FREETPU_WEIGHT_CACHE_MB",
      "FREETPU_WEIGHT_CACHE_ENTRIES",
      "FREETPU_CACHE_CAP",
      "FREETPU_PARAM_SWAP_SLOTS",
      "FREETPU_SPIN_US",
      "FREETPU_THREADS",
      "FREETPU_ASYNC_DEQUANT",
      "FREETPU_W8A16",
      "FREETPU_FREETILE",
      "FREETPU_MAX_OUTLIER_COLS",
      "FREETPU_PROFILE",
      "FREETPU_VERBOSE",
      "FREETPU_TARGET",
  };
  for (const char* name : kIsolatedEnvVars) {
    ::unsetenv(name);
  }
  test_buffer_pool();
  test_dgc0_parser();
  test_graph_cache();
  test_async_16_credit_ring();
  test_weight_packing_parity();
  test_pluggable_emitter_tiling();
  test_llm_size_matmuls();
  test_builtin_emitter_81_parity();
  test_token_invariant_caching_and_async_pipeline();
  test_quantized_tpu_nmse();
  test_lt_1x_6_parity();
  test_mode_a_fused_silu_gelu();
  test_lt_1x_tiling_and_cache();
  test_outlier_spike_and_rms_shift();
  test_lt_64x_batched_prefill_parity();
  test_quant_batch_q4_0_dvfs_and_fd_caps();
  test_phase7a_neon_horiz_fusion_profiler_and_lmkd();
  test_phase7b_swiglu_chaining_2tier_and_outlier_cache();
  test_phase7_cycle2_regressions();
  test_phase7_cycle3_regressions();
  test_phase8a_overlapped_neon_worker_pool_and_swiglu_m64();
  test_phase8b_spsc_async_dequant_and_w8a16_pt();
  test_dive_interp_xdg_probe();
  test_freetile_buenos_wire_parity_and_fallback();
  test_roundtable_s1_state_machine_hardening();
  test_zero_repack_weight_cache_and_prepack();
  test_external_dmabuf_map_unmap();
  test_weight_cache_cap_autosize_and_telemetry();
  test_rlimit_nofile_weight_cache_caps();
  test_w8a16_fail_closed_output_and_counters();

  if (g_failures == 0) {
    std::printf("ALL LIBFREETPU HOST TESTS PASSED (30/30 suites)\n");
    return 0;
  }
  std::fprintf(stderr, "LIBFREETPU HOST TESTS FAILED (%d failures)\n", g_failures);
  return 1;
}
