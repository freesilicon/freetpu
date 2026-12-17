/*
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#include "freetpu/aot_guard.hpp"

#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int g_tests_run = 0;
int g_tests_failed = 0;

#define CHECK(expr)                                                          \
    do {                                                                     \
        if (!(expr)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,     \
                         #expr);                                             \
            return false;                                                    \
        }                                                                    \
    } while (0)

#define RUN_TEST(fn)                                                         \
    do {                                                                     \
        ++g_tests_run;                                                       \
        if ((fn)()) {                                                        \
            std::printf("[PASS] %s\n", #fn);                                 \
        } else {                                                             \
            ++g_tests_failed;                                                \
            std::printf("[FAIL] %s\n", #fn);                                 \
        }                                                                    \
    } while (0)

bool test_sha256_nist_vectors() {
    struct Vector {
        const char* input;
        const char* expected_hex;
    };
    const Vector vectors[] = {
        {"",
         "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {"abc",
         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
        {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
         "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
    };

    for (const auto& vec : vectors) {
        std::string input_str(vec.input);
        uint8_t digest[FTPU_SHA256_DIGEST_SIZE]{};
        char hex[FTPU_SHA256_HEX_SIZE]{};
        ftpu_sha256_hash(input_str.data(), input_str.size(), digest);
        ftpu_sha256_hex(digest, hex);
        CHECK(std::strcmp(hex, vec.expected_hex) == 0);

        // Verify byte-by-byte streaming and C++17 RAII wrapper match.
        freetpu::Sha256Hasher hasher;
        for (char ch : input_str) {
            const auto b = static_cast<uint8_t>(ch);
            hasher.update(freetpu::Span<const uint8_t>(&b, 1U));
        }
        freetpu::Digest cpp_digest = hasher.finalize();
        CHECK(freetpu::Sha256Hasher::to_hex(cpp_digest) == vec.expected_hex);
        CHECK(ftpu_aot_digest_equal(digest, cpp_digest.data()));
    }

    // Verify irregular chunking across 64-byte block boundaries.
    const std::string two_blocks =
        "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    freetpu::Sha256Hasher chunked;
    chunked.update(std::string_view(two_blocks).substr(0U, 13U));
    chunked.update(std::string_view(two_blocks).substr(13U, 42U));
    chunked.update(std::string_view(two_blocks).substr(55U));
    CHECK(freetpu::Sha256Hasher::to_hex(chunked.finalize()) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    return true;
}

bool test_5input_cache_key_prevents_false_hits() {
    std::vector<uint8_t> graph(512U);
    for (std::size_t i = 0U; i < graph.size(); ++i) {
        graph[i] = static_cast<uint8_t>((i * 17U) ^ 0x5AU);
    }

    std::vector<uint8_t> weights(4096U);
    for (std::size_t i = 0U; i < weights.size(); ++i) {
        weights[i] = static_cast<uint8_t>((i * 37U) ^ 0xA5U);
    }

    const std::string compiler_v4 = "edgetpu-compiler-2026.05.11-0.4";
    const std::string compiler_v5 = "edgetpu-compiler-2026.05.11-0.5";
    const std::string profile_g6 = "tensor-g6-v1";
    const std::string profile_g6_rev2 = "tensor-g6-v2";

    freetpu::CompileOptions opts_base{};
    opts_base.execution_preference = 2U;
    opts_base.priority = 100;
    opts_base.flags = 0x01U;
    opts_base.extra_options = "sram_limit_mib=4";

    auto key_base = freetpu::AotCacheGuard::compute_key_from_buffers(
        graph, weights, compiler_v4, profile_g6, opts_base);
    CHECK(key_base.ok());

    // Deterministic repeatability via both convenience and explicit 5-input spec.
    auto g_dig = freetpu::AotCacheGuard::digest_graph(graph);
    auto w_dig = freetpu::AotCacheGuard::digest_weights(weights);
    auto b_dig = freetpu::AotCacheGuard::digest_bytes(weights);
    CHECK(g_dig.ok() && w_dig.ok() && b_dig.ok());
    CHECK(freetpu::AotCacheGuard::digests_equal(w_dig.value, b_dig.value));

    freetpu::AotCacheKeySpec spec{};
    spec.graph_digest = g_dig.value;
    spec.weights_digest = w_dig.value;
    spec.compiler_version = compiler_v4;
    spec.target_profile = profile_g6;
    spec.compile_options = opts_base;
    auto key_from_spec = freetpu::AotCacheGuard::compute_key(spec);
    CHECK(key_from_spec.ok());
    CHECK(freetpu::AotCacheGuard::digests_equal(key_base.value,
                                                key_from_spec.value));

    // 1. Mutating graph[0] ^= 1 must produce a distinct key.
    std::vector<uint8_t> mutated_graph = graph;
    mutated_graph[0] ^= 0x01U;
    auto key_graph = freetpu::AotCacheGuard::compute_key_from_buffers(
        mutated_graph, weights, compiler_v4, profile_g6, opts_base);
    CHECK(key_graph.ok());
    CHECK(!freetpu::AotCacheGuard::digests_equal(key_base.value,
                                                 key_graph.value));

    // 2. Mutating weights[0] ^= 1 must produce a distinct key.
    std::vector<uint8_t> mutated_weights = weights;
    mutated_weights[0] ^= 0x01U;
    auto key_weights = freetpu::AotCacheGuard::compute_key_from_buffers(
        graph, mutated_weights, compiler_v4, profile_g6, opts_base);
    CHECK(key_weights.ok());
    CHECK(!freetpu::AotCacheGuard::digests_equal(key_base.value,
                                                 key_weights.value));

    // 3. Changing compiler_version must isolate the key.
    auto key_compiler = freetpu::AotCacheGuard::compute_key_from_buffers(
        graph, weights, compiler_v5, profile_g6, opts_base);
    CHECK(key_compiler.ok());
    CHECK(!freetpu::AotCacheGuard::digests_equal(key_base.value,
                                                 key_compiler.value));

    // 4. Changing target_profile must isolate the key.
    auto key_profile = freetpu::AotCacheGuard::compute_key_from_buffers(
        graph, weights, compiler_v4, profile_g6_rev2, opts_base);
    CHECK(key_profile.ok());
    CHECK(!freetpu::AotCacheGuard::digests_equal(key_base.value,
                                                 key_profile.value));

    // 5a. Changing compile_options.execution_preference must isolate the key.
    freetpu::CompileOptions opts_pref = opts_base;
    opts_pref.execution_preference = 0U;
    auto key_pref = freetpu::AotCacheGuard::compute_key_from_buffers(
        graph, weights, compiler_v4, profile_g6, opts_pref);
    CHECK(key_pref.ok());
    CHECK(!freetpu::AotCacheGuard::digests_equal(key_base.value,
                                                 key_pref.value));

    // 5b. Changing compile_options.priority must isolate the key.
    freetpu::CompileOptions opts_prio = opts_base;
    opts_prio.priority = 110;
    auto key_prio = freetpu::AotCacheGuard::compute_key_from_buffers(
        graph, weights, compiler_v4, profile_g6, opts_prio);
    CHECK(key_prio.ok());
    CHECK(!freetpu::AotCacheGuard::digests_equal(key_base.value,
                                                 key_prio.value));

    // 5c. Changing compile_options.flags must isolate the key.
    freetpu::CompileOptions opts_flags = opts_base;
    opts_flags.flags = 0x02U;
    auto key_flags = freetpu::AotCacheGuard::compute_key_from_buffers(
        graph, weights, compiler_v4, profile_g6, opts_flags);
    CHECK(key_flags.ok());
    CHECK(!freetpu::AotCacheGuard::digests_equal(key_base.value,
                                                 key_flags.value));

    // 5d. Changing compile_options.extra_options must isolate the key.
    freetpu::CompileOptions opts_extra = opts_base;
    opts_extra.extra_options = "sram_limit_mib=2";
    auto key_extra = freetpu::AotCacheGuard::compute_key_from_buffers(
        graph, weights, compiler_v4, profile_g6, opts_extra);
    CHECK(key_extra.ok());
    CHECK(!freetpu::AotCacheGuard::digests_equal(key_base.value,
                                                 key_extra.value));

    // Swapping graph and weights digests must produce a distinct key.
    freetpu::AotCacheKeySpec swapped_spec = spec;
    swapped_spec.graph_digest = w_dig.value;
    swapped_spec.weights_digest = g_dig.value;
    auto key_swapped = freetpu::AotCacheGuard::compute_key(swapped_spec);
    CHECK(key_swapped.ok());
    CHECK(!freetpu::AotCacheGuard::digests_equal(key_base.value,
                                                 key_swapped.value));

    // Empty compiler_version or target_profile must fail closed.
    auto empty_ver = freetpu::AotCacheGuard::compute_key_from_buffers(
        graph, weights, "", profile_g6, opts_base);
    CHECK(empty_ver.status == FTPU_AOT_ERR_INVALID_ARG);
    auto empty_prof = freetpu::AotCacheGuard::compute_key_from_buffers(
        graph, weights, compiler_v4, "", opts_base);
    CHECK(empty_prof.status == FTPU_AOT_ERR_INVALID_ARG);

    // NULL vs "" extra_options canonicalize identically.
    freetpu::CompileOptions opts_null = opts_base;
    opts_null.extra_options.clear();
    auto key_empty_extra = freetpu::AotCacheGuard::compute_key_from_buffers(
        graph, weights, compiler_v4, profile_g6, opts_null);
    CHECK(key_empty_extra.ok());
    uint8_t c_key[FTPU_SHA256_DIGEST_SIZE]{};
    ftpu_aot_compile_options_t c_opts{};
    c_opts.execution_preference = opts_base.execution_preference;
    c_opts.priority = opts_base.priority;
    c_opts.flags = opts_base.flags;
    c_opts.extra_options = nullptr;
    CHECK(ftpu_aot_compute_cache_key_from_buffers(
              graph.data(), graph.size(), weights.data(), weights.size(),
              compiler_v4.c_str(), profile_g6.c_str(), &c_opts, c_key) ==
          FTPU_AOT_OK);
    CHECK(ftpu_aot_digest_equal(key_empty_extra.value.data(), c_key));

    // Constant-time comparison checks NULL safety and trailing-byte diffs.
    CHECK(!ftpu_aot_digest_equal(nullptr, key_base.value.data()));
    CHECK(!ftpu_aot_digest_equal(key_base.value.data(), nullptr));
    freetpu::Digest tail_flip = key_base.value;
    tail_flip[FTPU_SHA256_DIGEST_SIZE - 1U] ^= 0x01U;
    CHECK(!freetpu::AotCacheGuard::digests_equal(key_base.value, tail_flip));

    // Invalid C-API arguments fail cleanly.
    uint8_t dummy[FTPU_SHA256_DIGEST_SIZE]{};
    CHECK(ftpu_aot_digest_bytes(nullptr, 16U, dummy) ==
          FTPU_AOT_ERR_INVALID_ARG);
    CHECK(ftpu_aot_digest_weights(nullptr, 16U, dummy) ==
          FTPU_AOT_ERR_INVALID_ARG);
    CHECK(ftpu_aot_digest_graph(nullptr, 16U, dummy) ==
          FTPU_AOT_ERR_INVALID_ARG);
    CHECK(ftpu_aot_compute_cache_key_from_buffers(
              graph.data(), graph.size(), weights.data(), weights.size(),
              nullptr, profile_g6.c_str(), &c_opts, dummy) ==
          FTPU_AOT_ERR_INVALID_ARG);
    CHECK(ftpu_aot_compute_cache_key_from_buffers(
              graph.data(), graph.size(), weights.data(), weights.size(),
              compiler_v4.c_str(), nullptr, &c_opts, dummy) ==
          FTPU_AOT_ERR_INVALID_ARG);
    return true;
}

bool test_container_envelope_validation() {
    const std::vector<uint8_t> graph = {0x01U, 0x02U, 0x03U, 0x04U};
    const std::vector<uint8_t> weights = {0x10U, 0x20U, 0x30U, 0x40U};
    const std::string compiler = "edgetpu-compiler-2026.05.11-0.5";
    const std::string profile = "tensor-g6-v1";
    freetpu::CompileOptions opts{};
    opts.execution_preference = 2U;
    opts.priority = 100;
    opts.flags = 0x05U;

    auto key = freetpu::AotCacheGuard::compute_key_from_buffers(
        graph, weights, compiler, profile, opts);
    CHECK(key.ok());

    const std::vector<uint8_t> payload = {0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02};
    const std::vector<uint8_t> metadata = {0xAA, 0xBB, 0xCC};

    auto encoded = freetpu::AotCacheGuard::encode_container(
        compiler, profile, key.value, opts, payload, metadata);
    CHECK(encoded.ok());
    CHECK(encoded.bytes.size() ==
          4U + FTPU_AOT_HEADER_FIXED_SIZE + compiler.size() + profile.size() +
              payload.size() + metadata.size());

    // Valid round-trip with strict runtime expectations.
    auto view = freetpu::AotCacheGuard::validate_container(
        encoded.bytes, compiler, profile, key.value, opts.execution_preference,
        opts.priority, opts.flags);
    CHECK(view.ok());
    CHECK(view.compiler_version == compiler);
    CHECK(view.target_profile == profile);
    CHECK(freetpu::AotCacheGuard::digests_equal(view.cache_key, key.value));
    CHECK(view.execution_preference == opts.execution_preference);
    CHECK(view.priority == opts.priority);
    CHECK(view.flags == opts.flags);
    CHECK(view.payload.size() == payload.size());
    CHECK(std::memcmp(view.payload.data(), payload.data(), payload.size()) ==
          0);
    CHECK(view.metadata.size() == metadata.size());
    CHECK(std::memcmp(view.metadata.data(), metadata.data(), metadata.size()) ==
          0);

    // Compiler version mismatch caught.
    auto ver_mismatch = freetpu::AotCacheGuard::validate_container(
        encoded.bytes, std::string("edgetpu-compiler-2026.05.11-0.4"), profile,
        key.value, opts.execution_preference, opts.priority, opts.flags);
    CHECK(ver_mismatch.status == FTPU_AOT_ERR_COMPILER_MISMATCH);

    // Target profile mismatch caught.
    auto prof_mismatch = freetpu::AotCacheGuard::validate_container(
        encoded.bytes, compiler, std::string("tensor-g6-v2"), key.value,
        opts.execution_preference, opts.priority, opts.flags);
    CHECK(prof_mismatch.status == FTPU_AOT_ERR_PROFILE_MISMATCH);

    // Cache key mismatch caught.
    freetpu::Digest bad_key = key.value;
    bad_key[0] ^= 0x80U;
    auto key_mismatch = freetpu::AotCacheGuard::validate_container(
        encoded.bytes, compiler, profile, bad_key, opts.execution_preference,
        opts.priority, opts.flags);
    CHECK(key_mismatch.status == FTPU_AOT_ERR_KEY_MISMATCH);

    // Preference / priority / flags mismatch caught.
    CHECK(freetpu::AotCacheGuard::validate_container(
              encoded.bytes, compiler, profile, key.value, 0U, opts.priority,
              opts.flags)
              .status == FTPU_AOT_ERR_POLICY_MISMATCH);
    CHECK(freetpu::AotCacheGuard::validate_container(
              encoded.bytes, compiler, profile, key.value,
              opts.execution_preference, 110, opts.flags)
              .status == FTPU_AOT_ERR_POLICY_MISMATCH);
    CHECK(freetpu::AotCacheGuard::validate_container(
              encoded.bytes, compiler, profile, key.value,
              opts.execution_preference, opts.priority, 0x09U)
              .status == FTPU_AOT_ERR_POLICY_MISMATCH);

    // Truncated container at header / payload / metadata boundaries.
    for (std::size_t trunc : {std::size_t{2U}, std::size_t{10U},
                              encoded.bytes.size() - 1U}) {
        auto res = freetpu::AotCacheGuard::validate_container(
            freetpu::Span<const uint8_t>(encoded.bytes.data(), trunc));
        CHECK(res.status == FTPU_AOT_ERR_TRUNCATED);
    }

    // Trailing unparsed bytes rejected.
    std::vector<uint8_t> with_trailing = encoded.bytes;
    with_trailing.push_back(0x00U);
    CHECK(freetpu::AotCacheGuard::validate_container(with_trailing).status ==
          FTPU_AOT_ERR_BOUNDS);

    // Corrupted magic byte rejected.
    std::vector<uint8_t> bad_magic = encoded.bytes;
    bad_magic[4] ^= 0x01U;
    CHECK(freetpu::AotCacheGuard::validate_container(bad_magic).status ==
          FTPU_AOT_ERR_BAD_MAGIC);

    // Unsupported format version rejected.
    std::vector<uint8_t> bad_ver = encoded.bytes;
    bad_ver[8] = 0x09U;
    CHECK(freetpu::AotCacheGuard::validate_container(bad_ver).status ==
          FTPU_AOT_ERR_UNSUPPORTED_VERSION);

    // Non-zero reserved header field rejected.
    std::vector<uint8_t> bad_reserved = encoded.bytes;
    bad_reserved[4U + 10U] = 0x01U;
    CHECK(freetpu::AotCacheGuard::validate_container(bad_reserved).status ==
          FTPU_AOT_ERR_MALFORMED_HEADER);

    // Embedded control byte inside compiler_version or target_profile rejected.
    std::vector<uint8_t> bad_compiler = encoded.bytes;
    bad_compiler[4U + FTPU_AOT_HEADER_FIXED_SIZE] = '\n';
    CHECK(freetpu::AotCacheGuard::validate_container(bad_compiler).status ==
          FTPU_AOT_ERR_MALFORMED_HEADER);

    std::vector<uint8_t> bad_profile = encoded.bytes;
    bad_profile[4U + FTPU_AOT_HEADER_FIXED_SIZE + compiler.size()] = '\r';
    CHECK(freetpu::AotCacheGuard::validate_container(bad_profile).status ==
          FTPU_AOT_ERR_MALFORMED_HEADER);

    // Out-of-range hdr_len rejected.
    std::vector<uint8_t> bad_hdr_len = encoded.bytes;
    bad_hdr_len[0] = 16U;
    bad_hdr_len[1] = 0U;
    bad_hdr_len[2] = 0U;
    bad_hdr_len[3] = 0U;
    CHECK(freetpu::AotCacheGuard::validate_container(bad_hdr_len).status ==
          FTPU_AOT_ERR_BOUNDS);

    // Buffer-too-small guard in C encode API.
    ftpu_aot_cache_header_t c_hdr{};
    std::memcpy(c_hdr.compiler_version, compiler.data(), compiler.size());
    std::memcpy(c_hdr.target_profile, profile.data(), profile.size());
    std::memcpy(c_hdr.cache_key, key.value.data(), FTPU_SHA256_DIGEST_SIZE);
    uint8_t tiny[8]{};
    size_t written = 0U;
    CHECK(ftpu_aot_encode_container(&c_hdr, payload.data(), payload.size(),
                                    metadata.data(), metadata.size(), tiny,
                                    sizeof(tiny), &written) ==
          FTPU_AOT_ERR_BUFFER_TOO_SMALL);
    return true;
}

class MockAotCompilerStore {
public:
    static constexpr double kColdCompileUs = 532.0;
    static constexpr double kWarmCacheLoadUs = 20.0;

    struct CompileOutcome {
        bool ok = false;
        bool cache_hit = false;
        freetpu::Digest cache_key{};
        freetpu::Digest payload_digest{};
        std::vector<uint8_t> payload;
        double modeled_latency_us = 0.0;
        double measured_wall_us = 0.0;
    };

    CompileOutcome compile_or_load(freetpu::Span<const uint8_t> graph,
                                   freetpu::Span<const uint8_t> weights,
                                   const std::string& compiler_version,
                                   const std::string& target_profile,
                                   const freetpu::CompileOptions& options) {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        CompileOutcome out{};

        auto key_res = freetpu::AotCacheGuard::compute_key_from_buffers(
            graph, weights, compiler_version, target_profile, options);
        if (!key_res.ok()) {
            return out;
        }
        out.cache_key = key_res.value;
        const std::string key_hex = freetpu::Sha256Hasher::to_hex(out.cache_key);

        auto it = store_.find(key_hex);
        if (it != store_.end()) {
            auto view = freetpu::AotCacheGuard::validate_container(
                it->second, compiler_version, target_profile, out.cache_key,
                options.execution_preference, options.priority, options.flags);
            if (view.ok()) {
                out.ok = true;
                out.cache_hit = true;
                out.payload.assign(view.payload.begin(), view.payload.end());
                out.payload_digest = freetpu::Sha256Hasher::hash(out.payload);
                out.modeled_latency_us = kWarmCacheLoadUs;
                ++hit_count_;
                const auto t1 = Clock::now();
                out.measured_wall_us =
                    std::chrono::duration<double, std::micro>(t1 - t0).count();
                return out;
            }
            // Invalid/corrupted entry triggers clean recompile.
            store_.erase(it);
        }

        ++miss_count_;
        ++compile_count_;

        // Deterministic mock compiled executable payload bound to all 5 inputs.
        freetpu::Sha256Hasher payload_hasher;
        payload_hasher.update("FREETPU_COMPILED_EXECUTABLE_V2");
        payload_hasher.update(out.cache_key);
        payload_hasher.update(graph);
        payload_hasher.update(weights);
        const freetpu::Digest body_dig = payload_hasher.finalize();

        out.payload.resize(256U);
        for (std::size_t i = 0U; i < out.payload.size(); ++i) {
            out.payload[i] = static_cast<uint8_t>(
                body_dig[i % FTPU_SHA256_DIGEST_SIZE] ^
                static_cast<uint8_t>(i * 13U));
        }
        out.payload_digest = freetpu::Sha256Hasher::hash(out.payload);

        const std::string meta_str =
            compiler_version + "|" + target_profile + "|" + key_hex;
        auto encoded = freetpu::AotCacheGuard::encode_container(
            compiler_version, target_profile, out.cache_key, options,
            out.payload, freetpu::as_bytes(meta_str));
        if (!encoded.ok()) {
            return out;
        }
        store_[key_hex] = encoded.bytes;

        out.ok = true;
        out.cache_hit = false;
        out.modeled_latency_us = kColdCompileUs;
        const auto t1 = Clock::now();
        out.measured_wall_us =
            std::chrono::duration<double, std::micro>(t1 - t0).count();
        return out;
    }

    void inject_raw(const freetpu::Digest& key,
                    std::vector<uint8_t> container_bytes) {
        store_[freetpu::Sha256Hasher::to_hex(key)] = std::move(container_bytes);
    }

    std::size_t compile_count() const noexcept { return compile_count_; }
    std::size_t hit_count() const noexcept { return hit_count_; }
    std::size_t miss_count() const noexcept { return miss_count_; }
    std::size_t entry_count() const noexcept { return store_.size(); }

private:
    std::unordered_map<std::string, std::vector<uint8_t>> store_;
    std::size_t compile_count_ = 0U;
    std::size_t hit_count_ = 0U;
    std::size_t miss_count_ = 0U;
};

bool test_warm_hit_speedup_and_changed_weight_miss() {
    std::vector<uint8_t> graph(1024U);
    for (std::size_t i = 0U; i < graph.size(); ++i) {
        graph[i] = static_cast<uint8_t>((i * 29U) ^ 0x33U);
    }
    std::vector<uint8_t> weights(8192U);
    for (std::size_t i = 0U; i < weights.size(); ++i) {
        weights[i] = static_cast<uint8_t>((i * 53U) ^ 0xC7U);
    }

    const std::string compiler = "edgetpu-compiler-2026.05.11-0.5";
    const std::string profile = "tensor-g6-v1";
    freetpu::CompileOptions opts{};
    opts.execution_preference = 2U;
    opts.priority = 100;
    opts.flags = 0x01U;
    opts.extra_options = "opt_level=3";

    MockAotCompilerStore store;

    // 1. Cold compile populates the AOT cache.
    auto cold = store.compile_or_load(graph, weights, compiler, profile, opts);
    CHECK(cold.ok);
    CHECK(!cold.cache_hit);
    CHECK(store.compile_count() == 1U);
    CHECK(store.miss_count() == 1U);
    CHECK(store.hit_count() == 0U);
    CHECK(store.entry_count() == 1U);

    // 2. Warm cache hit returns identical payload & digest with ~26.6x speedup.
    auto warm = store.compile_or_load(graph, weights, compiler, profile, opts);
    CHECK(warm.ok);
    CHECK(warm.cache_hit);
    CHECK(store.compile_count() == 1U);
    CHECK(store.miss_count() == 1U);
    CHECK(store.hit_count() == 1U);
    CHECK(freetpu::AotCacheGuard::digests_equal(cold.cache_key, warm.cache_key));
    CHECK(freetpu::AotCacheGuard::digests_equal(cold.payload_digest,
                                                warm.payload_digest));
    CHECK(cold.payload == warm.payload);

    const double speedup = cold.modeled_latency_us / warm.modeled_latency_us;
    CHECK(speedup >= 20.0);
    CHECK(std::fabs(speedup - 26.6) < 0.05);

    std::printf("  [INFO] cold=%.1f us warm=%.1f us speedup=%.2fx "
                "(wall cold=%.2f us warm=%.2f us)\n",
                cold.modeled_latency_us, warm.modeled_latency_us, speedup,
                cold.measured_wall_us, warm.measured_wall_us);

    // 3. Mutating weights[0] ^= 1 MUST force a clean cache miss and recompile
    //    instead of serving the stale cached executable.
    std::vector<uint8_t> mutated_weights = weights;
    mutated_weights[0] ^= 0x01U;
    auto weight_miss = store.compile_or_load(graph, mutated_weights, compiler,
                                             profile, opts);
    CHECK(weight_miss.ok);
    CHECK(!weight_miss.cache_hit);
    CHECK(store.compile_count() == 2U);
    CHECK(store.miss_count() == 2U);
    CHECK(store.entry_count() == 2U);
    CHECK(!freetpu::AotCacheGuard::digests_equal(cold.cache_key,
                                                 weight_miss.cache_key));
    CHECK(!freetpu::AotCacheGuard::digests_equal(cold.payload_digest,
                                                 weight_miss.payload_digest));
    CHECK(cold.payload != weight_miss.payload);

    // Warm hit on the mutated weights returns the newly compiled executable.
    auto weight_warm = store.compile_or_load(graph, mutated_weights, compiler,
                                             profile, opts);
    CHECK(weight_warm.ok);
    CHECK(weight_warm.cache_hit);
    CHECK(store.compile_count() == 2U);
    CHECK(store.hit_count() == 2U);
    CHECK(freetpu::AotCacheGuard::digests_equal(weight_miss.payload_digest,
                                                weight_warm.payload_digest));

    // 4. Mutating graph[0] ^= 1, compiler_version, target_profile, and options
    //    each force clean cache misses.
    std::vector<uint8_t> mutated_graph = graph;
    mutated_graph[0] ^= 0x01U;
    auto graph_miss = store.compile_or_load(mutated_graph, weights, compiler,
                                            profile, opts);
    CHECK(graph_miss.ok && !graph_miss.cache_hit);
    CHECK(store.compile_count() == 3U);

    auto compiler_miss = store.compile_or_load(
        graph, weights, "edgetpu-compiler-2026.05.11-0.6", profile, opts);
    CHECK(compiler_miss.ok && !compiler_miss.cache_hit);
    CHECK(store.compile_count() == 4U);

    auto profile_miss = store.compile_or_load(graph, weights, compiler,
                                              "tensor-g6-v2", opts);
    CHECK(profile_miss.ok && !profile_miss.cache_hit);
    CHECK(store.compile_count() == 5U);

    freetpu::CompileOptions opts_changed = opts;
    opts_changed.flags = 0x02U;
    auto opts_miss = store.compile_or_load(graph, weights, compiler, profile,
                                           opts_changed);
    CHECK(opts_miss.ok && !opts_miss.cache_hit);
    CHECK(store.compile_count() == 6U);

    // 5. Simulate an external stale container placed under a different key:
    //    strict validate_container inside store rejects it and recompiles cleanly.
    std::vector<uint8_t> stale_target_weights = weights;
    stale_target_weights[1] ^= 0x80U;
    auto target_key = freetpu::AotCacheGuard::compute_key_from_buffers(
        graph, stale_target_weights, compiler, profile, opts);
    CHECK(target_key.ok());
    auto stale_container = freetpu::AotCacheGuard::encode_container(
        compiler, profile, cold.cache_key, opts, cold.payload,
        freetpu::as_bytes("stale"));
    CHECK(stale_container.ok());
    store.inject_raw(target_key.value, stale_container.bytes);

    auto defended = store.compile_or_load(graph, stale_target_weights, compiler,
                                          profile, opts);
    CHECK(defended.ok);
    CHECK(!defended.cache_hit);
    CHECK(store.compile_count() == 7U);
    CHECK(!freetpu::AotCacheGuard::digests_equal(cold.payload_digest,
                                                 defended.payload_digest));
    return true;
}

bool test_tensor_footprint_and_overflow_safety() {
    CHECK(ftpu_dtype_byte_width(FTPU_DTYPE_INT8) == 1U);
    CHECK(ftpu_dtype_byte_width(FTPU_DTYPE_FP16) == 2U);
    CHECK(ftpu_dtype_byte_width(FTPU_DTYPE_INT32) == 4U);
    CHECK(ftpu_dtype_byte_width(FTPU_DTYPE_FP32) == 4U);

    // Exact [1, 19206, 90] footprint in INT8 and FP32.
    auto int8_t = freetpu::TensorSpec::make({1U, 19206U, 90U}, FTPU_DTYPE_INT8);
    auto fp32_t = freetpu::TensorSpec::make({1U, 19206U, 90U}, FTPU_DTYPE_FP32);
    CHECK(int8_t.byte_size() == 1728540ULL);
    CHECK(fp32_t.byte_size() == 6914160ULL);
    CHECK(*fp32_t.byte_size() > FTPU_DEFAULT_SRAM_BUDGET_BYTES);

    // Scalar (rank 0) and zero-dimension tensor.
    auto scalar = freetpu::TensorSpec::make({}, FTPU_DTYPE_FP32);
    CHECK(scalar.byte_size() == 4ULL);
    auto empty_t = freetpu::TensorSpec::make({1U, 0U, 90U}, FTPU_DTYPE_FP32);
    CHECK(empty_t.byte_size() == 0ULL);

    // Overflow checks in dimensions and dtype multiplication.
    auto mul_overflow = freetpu::TensorSpec::make(
        {UINT64_MAX / 2ULL + 1ULL, 2ULL}, FTPU_DTYPE_INT8);
    ftpu_tensor_desc_t c_desc{};
    CHECK(mul_overflow.to_c_desc(&c_desc) == FTPU_SRAM_OK);
    uint64_t out_bytes = 0U;
    CHECK(ftpu_tensor_byte_size(&c_desc, &out_bytes) == FTPU_SRAM_ERR_OVERFLOW);

    auto width_overflow =
        freetpu::TensorSpec::make({UINT64_MAX / 2ULL}, FTPU_DTYPE_FP32);
    CHECK(width_overflow.to_c_desc(&c_desc) == FTPU_SRAM_OK);
    CHECK(ftpu_tensor_byte_size(&c_desc, &out_bytes) == FTPU_SRAM_ERR_OVERFLOW);

    // Partitioner fails closed if any op has working-set overflow.
    std::vector<freetpu::OpSpec> bad_graph = {
        freetpu::OpSpec{0U, FTPU_OP_GENERIC, true, {width_overflow}, {fp32_t}},
    };
    freetpu::SramPartitioner part;
    auto res = part.partition(bad_graph);
    CHECK(res.status == FTPU_SRAM_ERR_OVERFLOW);
    return true;
}

bool test_sram_budget_boundaries() {
    // Strictly < 4 MiB: 4,194,303 B fits; 4,194,304 B (4 MiB) triggers cut.
    auto fits_in =
        freetpu::TensorSpec::make({2097151ULL}, FTPU_DTYPE_INT8); // 2,097,151
    auto fits_out =
        freetpu::TensorSpec::make({2097152ULL}, FTPU_DTYPE_INT8); // 2,097,152
    // Working set = 4,194,303 B < 4,194,304 B
    auto exact_in = freetpu::TensorSpec::make({2097152ULL}, FTPU_DTYPE_INT8);
    auto exact_out = freetpu::TensorSpec::make({2097152ULL}, FTPU_DTYPE_INT8);
    // Working set = 4,194,304 B == 4 MiB (not < 4 MiB)

    std::vector<freetpu::OpSpec> ops = {
        freetpu::OpSpec{0U, FTPU_OP_GENERIC, true, {fits_in}, {fits_out}},
        freetpu::OpSpec{1U, FTPU_OP_GENERIC, true, {exact_in}, {exact_out}},
    };

    freetpu::SramPartitioner part(FTPU_DEFAULT_SRAM_BUDGET_BYTES, true);
    auto res = part.partition(ops);
    CHECK(res.ok());
    CHECK(res.plan.edgetpu_start_op == 0U);
    CHECK(res.plan.edgetpu_end_op_exclusive == 1U);
    CHECK(res.plan.delegated_op_count == 1U);
    CHECK(res.plan.peak_delegated_working_set_bytes == 4194303ULL);
    CHECK(res.plan.trigger_op_index == 1U);
    CHECK(res.plan.trigger_op_bytes == FTPU_DEFAULT_SRAM_BUDGET_BYTES);
    CHECK(res.plan.reason == FTPU_CUT_SRAM_EXCEEDED);
    CHECK(res.op_targets[0] == FTPU_TARGET_EDGETPU);
    CHECK(res.op_targets[1] == FTPU_TARGET_CPU_SME2);

    // Configurable tighter budget (2 MiB) catches ops that fit under 4 MiB.
    freetpu::SramPartitioner tight(2ULL * 1024ULL * 1024ULL, false);
    auto tight_res = tight.partition(ops);
    CHECK(tight_res.ok());
    CHECK(tight_res.plan.delegated_op_count == 0U);
    CHECK(tight_res.plan.tail_backend == FTPU_TARGET_CPU_NEON);
    CHECK(tight_res.op_targets[0] == FTPU_TARGET_CPU_NEON);
    CHECK(tight_res.op_targets[1] == FTPU_TARGET_CPU_NEON);
    return true;
}

bool test_efficientdet_tail_cascade_cut_and_routing() {
    // Reconstruct the 267-op detection model topology:
    //   op[0]:       QUANTIZE (UINT8 -> INT8, CPU-only)
    //   op[1..250]:  backbone + BiFPN + box/class heads (INT8 < 4 MiB)
    //   op[251..259]: 9x RESHAPE ending in [1,40,40,810] -> [1,14400,90] INT8
    //   op[260]:     5-way CONCATENATION -> [1, 19206, 90] INT8
    //   op[261]:     LOGISTIC [1, 19206, 90] INT8
    //   op[262]:     DEQUANTIZE [1, 19206, 90] INT8 -> FP32 (6,914,160 B > 4 MiB)
    //   op[263..265]: tail box decoding / reshape FP32 ops
    //   op[266]:     TFLite_Detection_PostProcess
    std::vector<freetpu::OpSpec> graph;
    graph.reserve(267U);

    auto u8_input =
        freetpu::TensorSpec::make({1U, 320U, 320U, 3U}, FTPU_DTYPE_UINT8);
    auto i8_input =
        freetpu::TensorSpec::make({1U, 320U, 320U, 3U}, FTPU_DTYPE_INT8);
    graph.push_back(
        freetpu::OpSpec{0U, FTPU_OP_QUANTIZE, false, {u8_input}, {i8_input}});

    auto hidden_i8 =
        freetpu::TensorSpec::make({1U, 40U, 40U, 64U}, FTPU_DTYPE_INT8);
    for (uint32_t i = 1U; i <= 250U; ++i) {
        graph.push_back(
            freetpu::OpSpec{i, FTPU_OP_GENERIC, true, {hidden_i8}, {hidden_i8}});
    }

    auto reshape_in =
        freetpu::TensorSpec::make({1U, 40U, 40U, 810U}, FTPU_DTYPE_INT8);
    auto reshape_out =
        freetpu::TensorSpec::make({1U, 14400U, 90U}, FTPU_DTYPE_INT8);
    for (uint32_t i = 251U; i <= 259U; ++i) {
        graph.push_back(freetpu::OpSpec{i, FTPU_OP_RESHAPE, true, {reshape_in},
                                        {reshape_out}});
    }

    // 5-way CONCATENATION: 14400 + 3600 + 900 + 225 + 81 = 19206 anchors.
    auto c0 = freetpu::TensorSpec::make({1U, 14400U, 90U}, FTPU_DTYPE_INT8);
    auto c1 = freetpu::TensorSpec::make({1U, 3600U, 90U}, FTPU_DTYPE_INT8);
    auto c2 = freetpu::TensorSpec::make({1U, 900U, 90U}, FTPU_DTYPE_INT8);
    auto c3 = freetpu::TensorSpec::make({1U, 225U, 90U}, FTPU_DTYPE_INT8);
    auto c4 = freetpu::TensorSpec::make({1U, 81U, 90U}, FTPU_DTYPE_INT8);
    auto wide_i8 =
        freetpu::TensorSpec::make({1U, 19206U, 90U}, FTPU_DTYPE_INT8);
    auto wide_fp32 =
        freetpu::TensorSpec::make({1U, 19206U, 90U}, FTPU_DTYPE_FP32);

    graph.push_back(freetpu::OpSpec{
        260U, FTPU_OP_CONCATENATION, true, {c0, c1, c2, c3, c4}, {wide_i8}});
    graph.push_back(
        freetpu::OpSpec{261U, FTPU_OP_LOGISTIC, true, {wide_i8}, {wide_i8}});
    graph.push_back(freetpu::OpSpec{
        262U, FTPU_OP_DEQUANTIZE, true, {wide_i8}, {wide_fp32}});

    auto box_fp32 = freetpu::TensorSpec::make({1U, 19206U, 4U}, FTPU_DTYPE_FP32);
    for (uint32_t i = 263U; i <= 265U; ++i) {
        graph.push_back(
            freetpu::OpSpec{i, FTPU_OP_GENERIC, true, {box_fp32}, {box_fp32}});
    }
    graph.push_back(freetpu::OpSpec{
        266U, FTPU_OP_DETECTION_POSTPROCESS, false, {box_fp32}, {box_fp32}});

    // ARM64 with SME2: cuts before op[260], delegating ops 1..259 and routing
    // ops 260..266 to CPU/SME2.
    freetpu::SramPartitioner sme2_part(FTPU_DEFAULT_SRAM_BUDGET_BYTES, true);
    auto sme2_res = sme2_part.partition(graph);
    CHECK(sme2_res.ok());
    CHECK(sme2_res.plan.total_ops == 267U);
    CHECK(sme2_res.plan.edgetpu_start_op == 1U);
    CHECK(sme2_res.plan.edgetpu_end_op_exclusive == 260U);
    CHECK(sme2_res.plan.delegated_op_count == 259U);
    CHECK(sme2_res.plan.tail_start_op == 260U);
    CHECK(sme2_res.plan.tail_backend == FTPU_TARGET_CPU_SME2);
    CHECK(sme2_res.plan.trigger_op_index == 262U);
    CHECK(sme2_res.plan.trigger_op_bytes == 1728540ULL + 6914160ULL);
    CHECK(sme2_res.plan.peak_delegated_working_set_bytes == 2592000ULL);
    CHECK(sme2_res.plan.peak_delegated_working_set_bytes <
          FTPU_DEFAULT_SRAM_BUDGET_BYTES);
    CHECK(sme2_res.plan.reason == FTPU_CUT_TAIL_CASCADE_BEFORE_SRAM);
    CHECK(std::strcmp(ftpu_target_backend_name(sme2_res.plan.tail_backend),
                      "CPU/SME2") == 0);
    CHECK(sme2_res.op_targets[0] == FTPU_TARGET_CPU_SME2);
    CHECK(sme2_res.op_targets[1] == FTPU_TARGET_EDGETPU);
    CHECK(sme2_res.op_targets[259] == FTPU_TARGET_EDGETPU);
    CHECK(sme2_res.op_targets[260] == FTPU_TARGET_CPU_SME2);
    CHECK(sme2_res.op_targets[261] == FTPU_TARGET_CPU_SME2);
    CHECK(sme2_res.op_targets[262] == FTPU_TARGET_CPU_SME2);
    CHECK(sme2_res.op_targets[266] == FTPU_TARGET_CPU_SME2);

    // ARM64 without SME2: same prefix cut, tail routed to CPU/NEON.
    freetpu::SramPartitioner neon_part(FTPU_DEFAULT_SRAM_BUDGET_BYTES, false);
    auto neon_res = neon_part.partition(graph);
    CHECK(neon_res.ok());
    CHECK(neon_res.plan.edgetpu_end_op_exclusive == 260U);
    CHECK(neon_res.plan.tail_backend == FTPU_TARGET_CPU_NEON);
    CHECK(std::strcmp(ftpu_target_backend_name(neon_res.plan.tail_backend),
                      "CPU/NEON") == 0);
    CHECK(neon_res.op_targets[260] == FTPU_TARGET_CPU_NEON);
    CHECK(neon_res.op_targets[266] == FTPU_TARGET_CPU_NEON);

    // If op[0] is also EdgeTPU-supported, delegated prefix is ops 0..259.
    graph[0].hal_supported = true;
    auto full_prefix_res = sme2_part.partition(graph);
    CHECK(full_prefix_res.ok());
    CHECK(full_prefix_res.plan.edgetpu_start_op == 0U);
    CHECK(full_prefix_res.plan.edgetpu_end_op_exclusive == 260U);
    CHECK(full_prefix_res.plan.delegated_op_count == 260U);

    std::printf("  [INFO] prefix=[%u..%u) delegated=%u tail_start=%u "
                "peak_ws=%" PRIu64 " B trigger_ws=%" PRIu64 " B\n",
                full_prefix_res.plan.edgetpu_start_op,
                full_prefix_res.plan.edgetpu_end_op_exclusive,
                full_prefix_res.plan.delegated_op_count,
                full_prefix_res.plan.tail_start_op,
                full_prefix_res.plan.peak_delegated_working_set_bytes,
                full_prefix_res.plan.trigger_op_bytes);
    return true;
}

bool test_small_dequantize_stays_delegated() {
    auto small_i8 = freetpu::TensorSpec::make({1U, 100U, 10U}, FTPU_DTYPE_INT8);
    auto small_fp32 =
        freetpu::TensorSpec::make({1U, 100U, 10U}, FTPU_DTYPE_FP32);
    std::vector<freetpu::OpSpec> graph = {
        freetpu::OpSpec{0U, FTPU_OP_GENERIC, true, {small_i8}, {small_i8}},
        freetpu::OpSpec{
            1U, FTPU_OP_DEQUANTIZE, true, {small_i8}, {small_fp32}},
    };

    freetpu::SramPartitioner part(FTPU_DEFAULT_SRAM_BUDGET_BYTES, true);
    auto res = part.partition(graph);
    CHECK(res.ok());
    CHECK(res.plan.delegated_op_count == 2U);
    CHECK(res.plan.reason == FTPU_CUT_NONE);
    CHECK(res.op_targets[0] == FTPU_TARGET_EDGETPU);
    CHECK(res.op_targets[1] == FTPU_TARGET_EDGETPU);
    return true;
}

bool test_all_cpu_graph_post_cut_overflow_and_sha_guards() {
    auto small_i8 = freetpu::TensorSpec::make({1U, 64U, 8U}, FTPU_DTYPE_INT8);
    auto huge_fp32 = freetpu::TensorSpec::make({1U, 19206U, 90U}, FTPU_DTYPE_FP32);

    // 1. All-CPU graph must report empty [0..0) EdgeTPU prefix and tail_start_op == 0.
    std::vector<freetpu::OpSpec> all_cpu = {
        freetpu::OpSpec{0U, FTPU_OP_QUANTIZE, false, {small_i8}, {small_i8}},
        freetpu::OpSpec{1U, FTPU_OP_DETECTION_POSTPROCESS, false, {small_i8}, {small_i8}},
    };
    freetpu::SramPartitioner sme2_part(FTPU_DEFAULT_SRAM_BUDGET_BYTES, true);
    auto cpu_res = sme2_part.partition(all_cpu);
    CHECK(cpu_res.ok());
    CHECK(cpu_res.plan.total_ops == 2U);
    CHECK(cpu_res.plan.edgetpu_start_op == 0U);
    CHECK(cpu_res.plan.edgetpu_end_op_exclusive == 0U);
    CHECK(cpu_res.plan.delegated_op_count == 0U);
    CHECK(cpu_res.plan.tail_start_op == 0U);
    CHECK(cpu_res.plan.trigger_op_index == 0U);
    CHECK(cpu_res.plan.trigger_op_bytes == 1024ULL);
    CHECK(cpu_res.plan.peak_delegated_working_set_bytes == 0ULL);
    CHECK(cpu_res.plan.reason == FTPU_CUT_UNSUPPORTED_OP);
    CHECK(cpu_res.op_targets[0] == FTPU_TARGET_CPU_SME2);
    CHECK(cpu_res.op_targets[1] == FTPU_TARGET_CPU_SME2);

    // 2. Leading CPU op followed by oversize TPU op keeps tail_start_op == 1 and delegated == 0.
    std::vector<freetpu::OpSpec> lead_cpu_then_big = {
        freetpu::OpSpec{0U, FTPU_OP_QUANTIZE, false, {small_i8}, {small_i8}},
        freetpu::OpSpec{1U, FTPU_OP_DEQUANTIZE, true, {small_i8}, {huge_fp32}},
    };
    auto big_res = sme2_part.partition(lead_cpu_then_big);
    CHECK(big_res.ok());
    CHECK(big_res.plan.delegated_op_count == 0U);
    CHECK(big_res.plan.tail_start_op == 1U);
    CHECK(big_res.plan.trigger_op_index == 1U);
    CHECK(big_res.plan.reason == FTPU_CUT_SRAM_EXCEEDED);
    CHECK(big_res.op_targets[0] == FTPU_TARGET_CPU_SME2);
    CHECK(big_res.op_targets[1] == FTPU_TARGET_CPU_SME2);

    // 3. Overflow after a cut point must still fail closed.
    auto ov_tensor = freetpu::TensorSpec::make({UINT64_MAX / 2ULL + 1ULL, 2ULL}, FTPU_DTYPE_INT8);
    std::vector<freetpu::OpSpec> post_cut_ov = {
        freetpu::OpSpec{0U, FTPU_OP_GENERIC, true, {small_i8}, {huge_fp32}},
        freetpu::OpSpec{1U, FTPU_OP_GENERIC, true, {ov_tensor}, {small_i8}},
    };
    CHECK(sme2_part.partition(post_cut_ov).status == FTPU_SRAM_ERR_OVERFLOW);

    // 4. Empty graph returns clean zeroed plan.
    auto empty_res = sme2_part.partition(std::vector<freetpu::OpSpec>{});
    CHECK(empty_res.ok());
    CHECK(empty_res.plan.total_ops == 0U);
    CHECK(empty_res.plan.reason == FTPU_CUT_NONE);

    // 5. Corrupted sha256 buf_len >= 64 must not write out of bounds.
    ftpu_sha256_ctx_t bad_ctx{};
    bad_ctx.buf_len = 64U;
    uint8_t out_dig[FTPU_SHA256_DIGEST_SIZE]{};
    const uint8_t msg[4] = {1U, 2U, 3U, 4U};
    ftpu_sha256_update(&bad_ctx, msg, sizeof(msg));
    ftpu_sha256_final(&bad_ctx, out_dig);
    CHECK(bad_ctx.buf_len == 64U);
    return true;
}

} // namespace

int main() {
    RUN_TEST(test_sha256_nist_vectors);
    RUN_TEST(test_5input_cache_key_prevents_false_hits);
    RUN_TEST(test_container_envelope_validation);
    RUN_TEST(test_warm_hit_speedup_and_changed_weight_miss);
    RUN_TEST(test_tensor_footprint_and_overflow_safety);
    RUN_TEST(test_sram_budget_boundaries);
    RUN_TEST(test_efficientdet_tail_cascade_cut_and_routing);
    RUN_TEST(test_small_dequantize_stays_delegated);
    RUN_TEST(test_all_cpu_graph_post_cut_overflow_and_sha_guards);

    std::printf("Summary: %d/%d tests passed\n",
                g_tests_run - g_tests_failed, g_tests_run);
    return (g_tests_failed == 0) ? 0 : 1;
}
