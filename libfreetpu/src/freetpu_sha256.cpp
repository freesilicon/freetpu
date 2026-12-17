#include "freetpu_internal.h"

#include <cstring>
#include <ctime>

#if defined(__aarch64__) && \
    (defined(__ARM_FEATURE_SHA2) || defined(__ARM_FEATURE_CRYPTO)) && \
    (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__) && \
    !defined(FREETPU_SHA256_FORCE_PORTABLE)
#include <arm_neon.h>
#define FREETPU_SHA256_USE_ARMV8_SHA2 1
#else
#define FREETPU_SHA256_USE_ARMV8_SHA2 0
#endif

namespace ob {

uint64_t monotonic_now_ns() {
  struct timespec ts {};
  ::clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
         static_cast<uint64_t>(ts.tv_nsec);
}

void set_last_error(freetpu_context* ctx, const std::string& msg) {
  if (!ctx) return;
  std::lock_guard<std::mutex> lk(ctx->err_mu);
  ctx->last_error = msg;
}

namespace {

constexpr uint32_t kSha256K[64] = {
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
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

#if FREETPU_SHA256_USE_ARMV8_SHA2

inline uint32x4_t sha256_load_be_u32x4(const uint8_t* p) {
  return vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p)));
}

inline void sha256_round4(uint32x4_t& abcd, uint32x4_t& efgh, uint32x4_t msg, uint32x4_t k) {
  const uint32x4_t t = vaddq_u32(msg, k);
  const uint32x4_t abcd_prev = abcd;
  abcd = vsha256hq_u32(abcd, efgh, t);
  efgh = vsha256h2q_u32(efgh, abcd_prev, t);
}

inline uint32x4_t sha256_sched4(uint32x4_t w0, uint32x4_t w1, uint32x4_t w2, uint32x4_t w3) {
  return vsha256su1q_u32(vsha256su0q_u32(w0, w1), w2, w3);
}

void sha256_transform_blocks(uint32_t state[8], const uint8_t* data, size_t num_blocks) {
  uint32x4_t abcd = vld1q_u32(state);
  uint32x4_t efgh = vld1q_u32(state + 4);

  for (size_t b = 0; b < num_blocks; ++b) {
    const uint8_t* blk = data + b * 64u;
    const uint32x4_t abcd_save = abcd;
    const uint32x4_t efgh_save = efgh;

    uint32x4_t m0 = sha256_load_be_u32x4(blk + 0);
    uint32x4_t m1 = sha256_load_be_u32x4(blk + 16);
    uint32x4_t m2 = sha256_load_be_u32x4(blk + 32);
    uint32x4_t m3 = sha256_load_be_u32x4(blk + 48);

    // Rounds 0..47: execute 4 rounds + advance rolling message schedule
    for (int r = 0; r < 48; r += 16) {
      sha256_round4(abcd, efgh, m0, vld1q_u32(kSha256K + r + 0));
      m0 = sha256_sched4(m0, m1, m2, m3);
      sha256_round4(abcd, efgh, m1, vld1q_u32(kSha256K + r + 4));
      m1 = sha256_sched4(m1, m2, m3, m0);
      sha256_round4(abcd, efgh, m2, vld1q_u32(kSha256K + r + 8));
      m2 = sha256_sched4(m2, m3, m0, m1);
      sha256_round4(abcd, efgh, m3, vld1q_u32(kSha256K + r + 12));
      m3 = sha256_sched4(m3, m0, m1, m2);
    }

    // Rounds 48..63: final 16 rounds (no further schedule expansion needed)
    sha256_round4(abcd, efgh, m0, vld1q_u32(kSha256K + 48));
    sha256_round4(abcd, efgh, m1, vld1q_u32(kSha256K + 52));
    sha256_round4(abcd, efgh, m2, vld1q_u32(kSha256K + 56));
    sha256_round4(abcd, efgh, m3, vld1q_u32(kSha256K + 60));

    abcd = vaddq_u32(abcd, abcd_save);
    efgh = vaddq_u32(efgh, efgh_save);
  }

  vst1q_u32(state, abcd);
  vst1q_u32(state + 4, efgh);
}

#else

inline uint32_t rotr32(uint32_t x, uint32_t n) {
  return (x >> n) | (x << (32u - n));
}

inline uint32_t load_be32(const uint8_t* p) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && \
    (defined(__GNUC__) || defined(__clang__))
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return __builtin_bswap32(v);
#else
  return (static_cast<uint32_t>(p[0]) << 24) |
         (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8) |
         static_cast<uint32_t>(p[3]);
#endif
}

inline void sha256_round(uint32_t a, uint32_t b, uint32_t c, uint32_t& d,
                         uint32_t e, uint32_t f, uint32_t g, uint32_t& h,
                         uint32_t k, uint32_t w) {
  const uint32_t s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
  const uint32_t ch = (e & f) ^ ((~e) & g);
  const uint32_t t1 = h + s1 + ch + k + w;
  const uint32_t s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
  const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
  d += t1;
  h = t1 + s0 + maj;
}

inline uint32_t sha256_sched_next(uint32_t w[16], uint32_t i) {
  const uint32_t w15 = w[(i + 1u) & 15u];
  const uint32_t w2 = w[(i + 14u) & 15u];
  const uint32_t s0 = rotr32(w15, 7u) ^ rotr32(w15, 18u) ^ (w15 >> 3u);
  const uint32_t s1 = rotr32(w2, 17u) ^ rotr32(w2, 19u) ^ (w2 >> 10u);
  const uint32_t next = w[i & 15u] + s0 + w[(i + 9u) & 15u] + s1;
  w[i & 15u] = next;
  return next;
}

void sha256_transform_blocks(uint32_t state[8], const uint8_t* data, size_t num_blocks) {
  for (size_t blk = 0; blk < num_blocks; ++blk) {
    const uint8_t* p = data + blk * 64u;
    uint32_t w[16];
    for (uint32_t i = 0; i < 16u; ++i) {
      w[i] = load_be32(p + i * 4u);
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

    // Rounds 0..15 (direct message words, unrolled by 8 to eliminate state-register copies)
    for (uint32_t i = 0; i < 16u; i += 8u) {
      sha256_round(a, b, c, d, e, f, g, h, kSha256K[i + 0u], w[i + 0u]);
      sha256_round(h, a, b, c, d, e, f, g, kSha256K[i + 1u], w[i + 1u]);
      sha256_round(g, h, a, b, c, d, e, f, kSha256K[i + 2u], w[i + 2u]);
      sha256_round(f, g, h, a, b, c, d, e, kSha256K[i + 3u], w[i + 3u]);
      sha256_round(e, f, g, h, a, b, c, d, kSha256K[i + 4u], w[i + 4u]);
      sha256_round(d, e, f, g, h, a, b, c, kSha256K[i + 5u], w[i + 5u]);
      sha256_round(c, d, e, f, g, h, a, b, kSha256K[i + 6u], w[i + 6u]);
      sha256_round(b, c, d, e, f, g, h, a, kSha256K[i + 7u], w[i + 7u]);
    }

    // Rounds 16..63 (rolling 16-word schedule, unrolled by 8)
    for (uint32_t i = 16u; i < 64u; i += 8u) {
      sha256_round(a, b, c, d, e, f, g, h, kSha256K[i + 0u], sha256_sched_next(w, i + 0u));
      sha256_round(h, a, b, c, d, e, f, g, kSha256K[i + 1u], sha256_sched_next(w, i + 1u));
      sha256_round(g, h, a, b, c, d, e, f, kSha256K[i + 2u], sha256_sched_next(w, i + 2u));
      sha256_round(f, g, h, a, b, c, d, e, kSha256K[i + 3u], sha256_sched_next(w, i + 3u));
      sha256_round(e, f, g, h, a, b, c, d, kSha256K[i + 4u], sha256_sched_next(w, i + 4u));
      sha256_round(d, e, f, g, h, a, b, c, kSha256K[i + 5u], sha256_sched_next(w, i + 5u));
      sha256_round(c, d, e, f, g, h, a, b, kSha256K[i + 6u], sha256_sched_next(w, i + 6u));
      sha256_round(b, c, d, e, f, g, h, a, kSha256K[i + 7u], sha256_sched_next(w, i + 7u));
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
  }
}

#endif  // FREETPU_SHA256_USE_ARMV8_SHA2

}  // namespace

void sha256_compute(const void* data, size_t len, uint8_t out[32]) {
  if (!out) return;
  if (len > 0u && !data) {
    std::memset(out, 0, 32u);
    return;
  }

  uint32_t state[8] = {
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
  };

  const uint8_t* p = static_cast<const uint8_t*>(data);
  const size_t full_blocks = len / 64u;
  if (full_blocks > 0u) {
    sha256_transform_blocks(state, p, full_blocks);
  }

  uint8_t tail[128]{};
  const size_t rem = len % 64u;
  if (rem > 0u) {
    std::memcpy(tail, p + full_blocks * 64u, rem);
  }
  tail[rem] = 0x80u;

  const size_t tail_blocks = (rem < 56u) ? 1u : 2u;
  const size_t total_tail = tail_blocks * 64u;
  const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
  for (int i = 0; i < 8; ++i) {
    tail[total_tail - 1u - static_cast<size_t>(i)] =
        static_cast<uint8_t>((bit_len >> (i * 8)) & 0xffu);
  }

  sha256_transform_blocks(state, tail, tail_blocks);

  for (int i = 0; i < 8; ++i) {
    out[i * 4 + 0] = static_cast<uint8_t>((state[i] >> 24) & 0xffu);
    out[i * 4 + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xffu);
    out[i * 4 + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xffu);
    out[i * 4 + 3] = static_cast<uint8_t>(state[i] & 0xffu);
  }
}

}  // namespace ob
