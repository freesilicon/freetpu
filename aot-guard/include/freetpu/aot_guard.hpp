/*
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef FREETPU_AOT_GUARD_HPP
#define FREETPU_AOT_GUARD_HPP

#include "freetpu/aot_cache_guard.h"
#include "freetpu/sram_partitioner.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace freetpu {

using Digest = std::array<uint8_t, FTPU_SHA256_DIGEST_SIZE>;

/**
 * Lightweight C++17 non-owning contiguous span view.
 */
template <typename T>
class Span {
public:
    using element_type = T;
    using value_type = std::remove_cv_t<T>;
    using size_type = std::size_t;
    using pointer = T*;
    using const_pointer = const T*;
    using iterator = T*;
    using const_iterator = const T*;

    constexpr Span() noexcept : data_(nullptr), size_(0U) {}
    constexpr Span(pointer ptr, size_type count) noexcept
        : data_(ptr), size_(count) {}

    template <std::size_t N>
    constexpr Span(T (&arr)[N]) noexcept : data_(arr), size_(N) {}

    template <typename U,
              std::size_t N,
              typename = std::enable_if_t<
                  std::is_convertible_v<U (*)[], T (*)[]>>>
    constexpr Span(std::array<U, N>& arr) noexcept
        : data_(arr.data()), size_(N) {}

    template <typename U,
              std::size_t N,
              typename = std::enable_if_t<
                  std::is_convertible_v<const U (*)[], T (*)[]>>>
    constexpr Span(const std::array<U, N>& arr) noexcept
        : data_(arr.data()), size_(N) {}

    template <typename U,
              typename Alloc,
              typename = std::enable_if_t<
                  std::is_convertible_v<U (*)[], T (*)[]>>>
    Span(std::vector<U, Alloc>& vec) noexcept
        : data_(vec.data()), size_(vec.size()) {}

    template <typename U,
              typename Alloc,
              typename = std::enable_if_t<
                  std::is_convertible_v<const U (*)[], T (*)[]>>>
    Span(const std::vector<U, Alloc>& vec) noexcept
        : data_(vec.data()), size_(vec.size()) {}

    [[nodiscard]] constexpr pointer data() const noexcept { return data_; }
    [[nodiscard]] constexpr size_type size() const noexcept { return size_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return size_ == 0U; }
    [[nodiscard]] constexpr iterator begin() const noexcept { return data_; }
    [[nodiscard]] constexpr iterator end() const noexcept {
        return data_ + size_;
    }

    [[nodiscard]] constexpr T& operator[](size_type index) const noexcept {
        return data_[index];
    }

    [[nodiscard]] constexpr Span<T> subspan(size_type offset,
                                            size_type count) const noexcept {
        if (offset > size_) {
            return Span<T>();
        }
        size_type avail = size_ - offset;
        return Span<T>(data_ + offset, count < avail ? count : avail);
    }

private:
    pointer data_;
    size_type size_;
};

[[nodiscard]] inline Span<const uint8_t> as_bytes(
    std::string_view text) noexcept {
    return Span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

/**
 * RAII streaming FIPS 180-4 SHA-256 hasher that scrubs its state on scope exit.
 */
class Sha256Hasher {
public:
    Sha256Hasher() noexcept : finalized_(false) { ftpu_sha256_init(&ctx_); }

    Sha256Hasher(const Sha256Hasher&) = delete;
    Sha256Hasher& operator=(const Sha256Hasher&) = delete;

    Sha256Hasher(Sha256Hasher&& other) noexcept
        : ctx_(other.ctx_), finalized_(other.finalized_) {
        other.finalized_ = true;
        ftpu_sha256_init(&other.ctx_);
    }

    Sha256Hasher& operator=(Sha256Hasher&& other) noexcept {
        if (this != &other) {
            scrub();
            ctx_ = other.ctx_;
            finalized_ = other.finalized_;
            other.finalized_ = true;
            ftpu_sha256_init(&other.ctx_);
        }
        return *this;
    }

    ~Sha256Hasher() noexcept { scrub(); }

    Sha256Hasher& update(Span<const uint8_t> bytes) noexcept {
        if (!finalized_ && !bytes.empty()) {
            ftpu_sha256_update(&ctx_, bytes.data(), bytes.size());
        }
        return *this;
    }

    Sha256Hasher& update(std::string_view text) noexcept {
        return update(as_bytes(text));
    }

    [[nodiscard]] Digest finalize() noexcept {
        Digest out{};
        if (!finalized_) {
            ftpu_sha256_final(&ctx_, out.data());
            finalized_ = true;
        }
        return out;
    }

    [[nodiscard]] static Digest hash(Span<const uint8_t> bytes) noexcept {
        Digest out{};
        ftpu_sha256_hash(bytes.data(), bytes.size(), out.data());
        return out;
    }

    [[nodiscard]] static Digest hash(std::string_view text) noexcept {
        return hash(as_bytes(text));
    }

    [[nodiscard]] static std::string to_hex(const Digest& digest) {
        std::array<char, FTPU_SHA256_HEX_SIZE> buf{};
        ftpu_sha256_hex(digest.data(), buf.data());
        return std::string(buf.data(), FTPU_SHA256_HEX_SIZE - 1U);
    }

private:
    void scrub() noexcept {
        if (!finalized_) {
            Digest scratch{};
            ftpu_sha256_final(&ctx_, scratch.data());
            finalized_ = true;
        }
    }

    ftpu_sha256_ctx_t ctx_{};
    bool finalized_;
};

struct CompileOptions {
    uint32_t execution_preference = 0U;
    int32_t priority = 100;
    uint32_t flags = 0U;
    std::string extra_options;
};

struct AotCacheKeySpec {
    Digest graph_digest{};
    Digest weights_digest{};
    std::string compiler_version;
    std::string target_profile;
    CompileOptions compile_options{};
};

struct DigestResult {
    ftpu_aot_status_t status = FTPU_AOT_OK;
    Digest value{};

    [[nodiscard]] bool ok() const noexcept { return status == FTPU_AOT_OK; }
};

struct EncodeResult {
    ftpu_aot_status_t status = FTPU_AOT_OK;
    std::vector<uint8_t> bytes;

    [[nodiscard]] bool ok() const noexcept { return status == FTPU_AOT_OK; }
};

struct ContainerView {
    ftpu_aot_status_t status = FTPU_AOT_OK;
    std::string compiler_version;
    std::string target_profile;
    Digest cache_key{};
    uint32_t execution_preference = 0U;
    int32_t priority = 0;
    uint32_t flags = 0U;
    Span<const uint8_t> payload;
    Span<const uint8_t> metadata;

    [[nodiscard]] bool ok() const noexcept { return status == FTPU_AOT_OK; }
};

/**
 * C++17 wrapper for 5-input content-addressed AOT cache keying and container validation.
 */
class AotCacheGuard {
public:
    [[nodiscard]] static DigestResult digest_bytes(
        Span<const uint8_t> bytes) noexcept {
        DigestResult res{};
        res.status = ftpu_aot_digest_bytes(bytes.data(), bytes.size(),
                                           res.value.data());
        return res;
    }

    [[nodiscard]] static DigestResult digest_weights(
        Span<const uint8_t> weights) noexcept {
        DigestResult res{};
        res.status = ftpu_aot_digest_weights(weights.data(), weights.size(),
                                             res.value.data());
        return res;
    }

    [[nodiscard]] static DigestResult digest_graph(
        Span<const uint8_t> graph) noexcept {
        DigestResult res{};
        res.status = ftpu_aot_digest_graph(graph.data(), graph.size(),
                                           res.value.data());
        return res;
    }

    [[nodiscard]] static DigestResult compute_key(
        const AotCacheKeySpec& spec) noexcept {
        DigestResult res{};
        ftpu_aot_cache_key_spec_t c_spec{};
        std::memcpy(c_spec.graph_digest, spec.graph_digest.data(),
                    FTPU_SHA256_DIGEST_SIZE);
        std::memcpy(c_spec.weights_digest, spec.weights_digest.data(),
                    FTPU_SHA256_DIGEST_SIZE);
        c_spec.compiler_version = spec.compiler_version.c_str();
        c_spec.target_profile = spec.target_profile.c_str();
        c_spec.compile_options.execution_preference =
            spec.compile_options.execution_preference;
        c_spec.compile_options.priority = spec.compile_options.priority;
        c_spec.compile_options.flags = spec.compile_options.flags;
        c_spec.compile_options.extra_options =
            spec.compile_options.extra_options.empty()
                ? nullptr
                : spec.compile_options.extra_options.c_str();
        res.status = ftpu_aot_compute_cache_key(&c_spec, res.value.data());
        return res;
    }

    [[nodiscard]] static DigestResult compute_key_from_buffers(
        Span<const uint8_t> graph,
        Span<const uint8_t> weights,
        const std::string& compiler_version,
        const std::string& target_profile,
        const CompileOptions& options = {}) noexcept {
        DigestResult res{};
        ftpu_aot_compile_options_t c_opts{};
        c_opts.execution_preference = options.execution_preference;
        c_opts.priority = options.priority;
        c_opts.flags = options.flags;
        c_opts.extra_options = options.extra_options.empty()
                                   ? nullptr
                                   : options.extra_options.c_str();
        res.status = ftpu_aot_compute_cache_key_from_buffers(
            graph.data(), graph.size(), weights.data(), weights.size(),
            compiler_version.c_str(), target_profile.c_str(), &c_opts,
            res.value.data());
        return res;
    }

    [[nodiscard]] static bool digests_equal(const Digest& a,
                                            const Digest& b) noexcept {
        return ftpu_aot_digest_equal(a.data(), b.data());
    }

    [[nodiscard]] static EncodeResult encode_container(
        std::string_view compiler_version,
        std::string_view target_profile,
        const Digest& cache_key,
        const CompileOptions& options,
        Span<const uint8_t> payload,
        Span<const uint8_t> metadata) {
        EncodeResult res{};
        if (compiler_version.empty() ||
            compiler_version.size() > FTPU_AOT_MAX_VERSION_LEN ||
            target_profile.empty() ||
            target_profile.size() > FTPU_AOT_MAX_PROFILE_LEN) {
            res.status = FTPU_AOT_ERR_MALFORMED_HEADER;
            return res;
        }

        size_t total_size = 0U;
        res.status = ftpu_aot_container_encoded_size(
            compiler_version.size(), target_profile.size(), payload.size(),
            metadata.size(), &total_size);
        if (!res.ok()) {
            return res;
        }

        ftpu_aot_cache_header_t hdr{};
        hdr.magic = FTPU_AOT_CACHE_MAGIC;
        hdr.format_version = FTPU_AOT_CACHE_FORMAT_VERSION;
        hdr.compiler_version_len =
            static_cast<uint16_t>(compiler_version.size());
        hdr.target_profile_len = static_cast<uint16_t>(target_profile.size());
        hdr.reserved = 0U;
        std::memcpy(hdr.compiler_version, compiler_version.data(),
                    compiler_version.size());
        hdr.compiler_version[compiler_version.size()] = '\0';
        std::memcpy(hdr.target_profile, target_profile.data(),
                    target_profile.size());
        hdr.target_profile[target_profile.size()] = '\0';
        std::memcpy(hdr.cache_key, cache_key.data(), FTPU_SHA256_DIGEST_SIZE);
        hdr.execution_preference = options.execution_preference;
        hdr.priority = options.priority;
        hdr.flags = options.flags;

        res.bytes.resize(total_size);
        size_t written = 0U;
        res.status = ftpu_aot_encode_container(
            &hdr, payload.data(), payload.size(), metadata.data(),
            metadata.size(), res.bytes.data(), res.bytes.size(), &written);
        if (!res.ok()) {
            res.bytes.clear();
        } else {
            res.bytes.resize(written);
        }
        return res;
    }

    [[nodiscard]] static ContainerView validate_container(
        Span<const uint8_t> container,
        std::optional<std::string> expected_compiler_version = std::nullopt,
        std::optional<std::string> expected_target_profile = std::nullopt,
        std::optional<Digest> expected_cache_key = std::nullopt,
        std::optional<uint32_t> expected_execution_preference = std::nullopt,
        std::optional<int32_t> expected_priority = std::nullopt,
        std::optional<uint32_t> expected_flags = std::nullopt) {
        ContainerView out{};
        ftpu_aot_cache_expectation_t exp{};
        bool has_exp = false;

        if (expected_compiler_version.has_value()) {
            exp.expected_compiler_version = expected_compiler_version->c_str();
            has_exp = true;
        }
        if (expected_target_profile.has_value()) {
            exp.expected_target_profile = expected_target_profile->c_str();
            has_exp = true;
        }
        if (expected_cache_key.has_value()) {
            exp.expected_cache_key = expected_cache_key->data();
            has_exp = true;
        }
        if (expected_execution_preference.has_value()) {
            exp.check_execution_preference = true;
            exp.expected_execution_preference = *expected_execution_preference;
            has_exp = true;
        }
        if (expected_priority.has_value()) {
            exp.check_priority = true;
            exp.expected_priority = *expected_priority;
            has_exp = true;
        }
        if (expected_flags.has_value()) {
            exp.check_flags = true;
            exp.expected_flags = *expected_flags;
            has_exp = true;
        }

        ftpu_aot_container_view_t c_view{};
        out.status = ftpu_aot_validate_container(
            container.data(), container.size(), has_exp ? &exp : nullptr,
            &c_view);
        if (!out.ok()) {
            return out;
        }

        out.compiler_version.assign(c_view.header.compiler_version,
                                    c_view.header.compiler_version_len);
        out.target_profile.assign(c_view.header.target_profile,
                                  c_view.header.target_profile_len);
        std::memcpy(out.cache_key.data(), c_view.header.cache_key,
                    FTPU_SHA256_DIGEST_SIZE);
        out.execution_preference = c_view.header.execution_preference;
        out.priority = c_view.header.priority;
        out.flags = c_view.header.flags;
        out.payload = container.subspan(c_view.payload_offset, c_view.payload_size);
        out.metadata =
            container.subspan(c_view.metadata_offset, c_view.metadata_size);
        return out;
    }
};

/**
 * C++17 tensor specification for SRAM footprint analysis.
 */
struct TensorSpec {
    std::vector<uint64_t> dims;
    ftpu_dtype_t dtype = FTPU_DTYPE_INT8;

    [[nodiscard]] static TensorSpec make(std::initializer_list<uint64_t> shape,
                                         ftpu_dtype_t element_dtype) {
        return TensorSpec{std::vector<uint64_t>(shape), element_dtype};
    }

    [[nodiscard]] ftpu_sram_status_t to_c_desc(
        ftpu_tensor_desc_t* out) const noexcept {
        if (out == nullptr || dims.size() > FTPU_MAX_TENSOR_DIMS) {
            return FTPU_SRAM_ERR_INVALID_ARG;
        }
        *out = ftpu_tensor_desc_t{};
        out->rank = static_cast<uint32_t>(dims.size());
        out->dtype = dtype;
        for (std::size_t i = 0U; i < dims.size(); ++i) {
            out->dims[i] = dims[i];
        }
        return FTPU_SRAM_OK;
    }

    [[nodiscard]] std::optional<uint64_t> byte_size() const noexcept {
        ftpu_tensor_desc_t desc{};
        if (to_c_desc(&desc) != FTPU_SRAM_OK) {
            return std::nullopt;
        }
        uint64_t bytes = 0U;
        if (ftpu_tensor_byte_size(&desc, &bytes) != FTPU_SRAM_OK) {
            return std::nullopt;
        }
        return bytes;
    }
};

struct OpSpec {
    uint32_t op_index = 0U;
    ftpu_op_kind_t kind = FTPU_OP_GENERIC;
    bool hal_supported = true;
    std::vector<TensorSpec> inputs;
    std::vector<TensorSpec> outputs;
};

struct PartitionResult {
    ftpu_sram_status_t status = FTPU_SRAM_OK;
    ftpu_partition_plan_t plan{};
    std::vector<ftpu_target_backend_t> op_targets;

    [[nodiscard]] bool ok() const noexcept { return status == FTPU_SRAM_OK; }
};

/**
 * C++17 wrapper for < 4 MiB EdgeTPU on-chip SRAM subgraph partitioning.
 */
class SramPartitioner {
public:
    explicit SramPartitioner(
        uint64_t sram_budget_bytes = FTPU_DEFAULT_SRAM_BUDGET_BYTES,
        bool has_sme2 = false,
        bool peel_tail_cascades = true) noexcept {
        config_.sram_budget_bytes = sram_budget_bytes;
        config_.has_sme2 = has_sme2;
        config_.peel_tail_cascades = peel_tail_cascades;
    }

    [[nodiscard]] const ftpu_partition_config_t& config() const noexcept {
        return config_;
    }

    [[nodiscard]] PartitionResult partition(
        Span<const ftpu_op_desc_t> ops) const {
        PartitionResult res{};
        res.op_targets.resize(ops.size());
        res.status = ftpu_partition_graph(
            ops.data(), ops.size(), &config_, &res.plan,
            ops.empty() ? nullptr : res.op_targets.data(),
            res.op_targets.size());
        if (!res.ok()) {
            res.op_targets.clear();
        }
        return res;
    }

    [[nodiscard]] PartitionResult partition(Span<const OpSpec> ops) const {
        PartitionResult res{};
        std::vector<std::vector<ftpu_tensor_desc_t>> input_storage(ops.size());
        std::vector<std::vector<ftpu_tensor_desc_t>> output_storage(ops.size());
        std::vector<ftpu_op_desc_t> c_ops(ops.size());

        for (std::size_t i = 0U; i < ops.size(); ++i) {
            input_storage[i].resize(ops[i].inputs.size());
            for (std::size_t j = 0U; j < ops[i].inputs.size(); ++j) {
                ftpu_sram_status_t rc =
                    ops[i].inputs[j].to_c_desc(&input_storage[i][j]);
                if (rc != FTPU_SRAM_OK) {
                    res.status = rc;
                    return res;
                }
            }
            output_storage[i].resize(ops[i].outputs.size());
            for (std::size_t j = 0U; j < ops[i].outputs.size(); ++j) {
                ftpu_sram_status_t rc =
                    ops[i].outputs[j].to_c_desc(&output_storage[i][j]);
                if (rc != FTPU_SRAM_OK) {
                    res.status = rc;
                    return res;
                }
            }

            c_ops[i].op_index = ops[i].op_index;
            c_ops[i].kind = ops[i].kind;
            c_ops[i].hal_supported = ops[i].hal_supported;
            c_ops[i].inputs = input_storage[i].empty()
                                  ? nullptr
                                  : input_storage[i].data();
            c_ops[i].num_inputs = input_storage[i].size();
            c_ops[i].outputs = output_storage[i].empty()
                                   ? nullptr
                                   : output_storage[i].data();
            c_ops[i].num_outputs = output_storage[i].size();
        }

        return partition(Span<const ftpu_op_desc_t>(c_ops));
    }

private:
    ftpu_partition_config_t config_{};
};

} // namespace freetpu

#endif // FREETPU_AOT_GUARD_HPP
