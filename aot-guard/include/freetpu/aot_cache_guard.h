/*
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef FREETPU_AOT_CACHE_GUARD_H
#define FREETPU_AOT_CACHE_GUARD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** SHA-256 digest length in bytes. */
#define FTPU_SHA256_DIGEST_SIZE 32U

/** Hex-encoded SHA-256 buffer size in bytes (64 hex chars + NUL). */
#define FTPU_SHA256_HEX_SIZE 65U

/** Clean-room AOT cache container header magic ("FTAC" little-endian). */
#define FTPU_AOT_CACHE_MAGIC 0x43415446U

/** Current clean-room AOT cache container header format version. */
#define FTPU_AOT_CACHE_FORMAT_VERSION 2U

/** Maximum compiler/runtime version string length (excluding NUL). */
#define FTPU_AOT_MAX_VERSION_LEN 127U

/** Maximum EdgeTPU hardware target profile string length (excluding NUL). */
#define FTPU_AOT_MAX_PROFILE_LEN 127U

/** Maximum extra compile-options string length (excluding NUL). */
#define FTPU_AOT_MAX_EXTRA_OPTIONS_LEN 1024U

/** Maximum serialized header length accepted by the bounds validator. */
#define FTPU_AOT_MAX_HEADER_LEN 4096U

/** Fixed encoded size of header fields preceding variable-length strings. */
#define FTPU_AOT_HEADER_FIXED_SIZE 72U

/**
 * Streaming FIPS 180-4 SHA-256 context.
 */
typedef struct ftpu_sha256_ctx {
    uint32_t state[8];
    uint64_t total_bytes;
    uint8_t buffer[64];
    size_t buf_len;
} ftpu_sha256_ctx_t;

/**
 * Status codes returned by aot_cache_guard functions.
 */
typedef enum ftpu_aot_status {
    FTPU_AOT_OK = 0,
    FTPU_AOT_ERR_INVALID_ARG = -1,
    FTPU_AOT_ERR_TRUNCATED = -2,
    FTPU_AOT_ERR_BOUNDS = -3,
    FTPU_AOT_ERR_BAD_MAGIC = -4,
    FTPU_AOT_ERR_UNSUPPORTED_VERSION = -5,
    FTPU_AOT_ERR_MALFORMED_HEADER = -6,
    FTPU_AOT_ERR_COMPILER_MISMATCH = -7,
    FTPU_AOT_ERR_PROFILE_MISMATCH = -8,
    FTPU_AOT_ERR_KEY_MISMATCH = -9,
    FTPU_AOT_ERR_POLICY_MISMATCH = -10,
    FTPU_AOT_ERR_BUFFER_TOO_SMALL = -11
} ftpu_aot_status_t;

/**
 * Canonical compilation options hashed into the 5-input AOT cache key.
 */
typedef struct ftpu_aot_compile_options {
    uint32_t execution_preference;
    int32_t priority;
    uint32_t flags;
    const char *extra_options;
} ftpu_aot_compile_options_t;

/**
 * Inputs for computing a 5-input content-addressed EdgeTPU AOT cache key:
 *   1. graph_digest[32]   (SHA-256 of serialized graph topology / op list)
 *   2. weights_digest[32] (SHA-256 of model weights)
 *   3. compiler_version   (non-empty compiler/runtime version string)
 *   4. target_profile     (non-empty EdgeTPU target profile, e.g. "tensor-g6-v1")
 *   5. compile_options    (execution_preference, priority, flags, extra_options)
 */
typedef struct ftpu_aot_cache_key_spec {
    uint8_t graph_digest[FTPU_SHA256_DIGEST_SIZE];
    uint8_t weights_digest[FTPU_SHA256_DIGEST_SIZE];
    const char *compiler_version;
    const char *target_profile;
    ftpu_aot_compile_options_t compile_options;
} ftpu_aot_cache_key_spec_t;

/**
 * Clean-room decoded metadata header for an AOT cache container:
 *   [uint32_le hdr_len][header_bytes][payload_bytes][metadata_bytes]
 */
typedef struct ftpu_aot_cache_header {
    uint32_t magic;
    uint16_t format_version;
    uint16_t compiler_version_len;
    uint16_t target_profile_len;
    uint16_t reserved;
    char compiler_version[FTPU_AOT_MAX_VERSION_LEN + 1U];
    char target_profile[FTPU_AOT_MAX_PROFILE_LEN + 1U];
    uint8_t cache_key[FTPU_SHA256_DIGEST_SIZE];
    uint32_t execution_preference;
    int32_t priority;
    uint32_t flags;
    uint64_t payload_size;
    uint64_t metadata_size;
} ftpu_aot_cache_header_t;

/**
 * Optional runtime policy expectations enforced during container validation.
 */
typedef struct ftpu_aot_cache_expectation {
    const char *expected_compiler_version;
    const char *expected_target_profile;
    const uint8_t *expected_cache_key;
    bool check_execution_preference;
    uint32_t expected_execution_preference;
    bool check_priority;
    int32_t expected_priority;
    bool check_flags;
    uint32_t expected_flags;
} ftpu_aot_cache_expectation_t;

/**
 * Validated offsets and header metadata inside an AOT cache container.
 */
typedef struct ftpu_aot_container_view {
    ftpu_aot_cache_header_t header;
    uint32_t hdr_len;
    size_t payload_offset;
    size_t payload_size;
    size_t metadata_offset;
    size_t metadata_size;
} ftpu_aot_container_view_t;

/* ---- FIPS 180-4 SHA-256 ---- */

void ftpu_sha256_init(ftpu_sha256_ctx_t *ctx);
void ftpu_sha256_update(ftpu_sha256_ctx_t *ctx, const void *data, size_t len);
void ftpu_sha256_final(ftpu_sha256_ctx_t *ctx,
                       uint8_t out_digest[FTPU_SHA256_DIGEST_SIZE]);
void ftpu_sha256_hash(const void *data,
                      size_t len,
                      uint8_t out_digest[FTPU_SHA256_DIGEST_SIZE]);
void ftpu_sha256_hex(const uint8_t digest[FTPU_SHA256_DIGEST_SIZE],
                     char out_hex[FTPU_SHA256_HEX_SIZE]);

/* ---- Content-Addressed 5-Input AOT Cache Keying ---- */

/**
 * Returns a human-readable static string for a status code.
 */
const char *ftpu_aot_status_str(ftpu_aot_status_t status);

/**
 * Returns default canonical compilation options (pref=0, prio=100, flags=0).
 */
ftpu_aot_compile_options_t ftpu_aot_compile_options_default(void);

/**
 * Digests an arbitrary byte buffer into a 32-byte SHA-256 digest.
 */
ftpu_aot_status_t ftpu_aot_digest_bytes(
    const void *data,
    size_t data_len,
    uint8_t out_digest[FTPU_SHA256_DIGEST_SIZE]);

/**
 * Digests raw model weights into a 32-byte SHA-256 digest.
 */
ftpu_aot_status_t ftpu_aot_digest_weights(
    const void *weights,
    size_t weights_len,
    uint8_t out_digest[FTPU_SHA256_DIGEST_SIZE]);

/**
 * Digests serialized graph topology / op list into a 32-byte SHA-256 digest.
 */
ftpu_aot_status_t ftpu_aot_digest_graph(
    const void *graph,
    size_t graph_len,
    uint8_t out_digest[FTPU_SHA256_DIGEST_SIZE]);

/**
 * Computes a domain-separated, length-prefixed 32-byte SHA-256 cache key over
 * all 5 inputs: (graph_digest, weights_digest, compiler_version,
 * target_profile, compile_options).
 */
ftpu_aot_status_t ftpu_aot_compute_cache_key(
    const ftpu_aot_cache_key_spec_t *spec,
    uint8_t out_token[FTPU_SHA256_DIGEST_SIZE]);

/**
 * Convenience helper: digests raw graph and weights buffers and computes the
 * 5-input 32-byte cache key.
 */
ftpu_aot_status_t ftpu_aot_compute_cache_key_from_buffers(
    const void *graph,
    size_t graph_len,
    const void *weights,
    size_t weights_len,
    const char *compiler_version,
    const char *target_profile,
    const ftpu_aot_compile_options_t *compile_options,
    uint8_t out_token[FTPU_SHA256_DIGEST_SIZE]);

/**
 * Constant-time comparison of two 32-byte SHA-256 digests.
 * Returns false if either pointer is NULL.
 */
bool ftpu_aot_digest_equal(const uint8_t a[FTPU_SHA256_DIGEST_SIZE],
                           const uint8_t b[FTPU_SHA256_DIGEST_SIZE]);

/* ---- Clean-Room Container Envelope Encoding & Validation ---- */

/**
 * Computes total encoded byte size for a clean-room AOT cache container,
 * checking for integer overflow.
 */
ftpu_aot_status_t ftpu_aot_container_encoded_size(size_t compiler_version_len,
                                                  size_t target_profile_len,
                                                  size_t payload_size,
                                                  size_t metadata_size,
                                                  size_t *out_total_size);

/**
 * Encodes [uint32_le hdr_len][header_bytes][payload_bytes][metadata_bytes]
 * into out_buf. payload_size / metadata_size inside header are populated from
 * the explicit size arguments.
 */
ftpu_aot_status_t ftpu_aot_encode_container(
    const ftpu_aot_cache_header_t *header,
    const void *payload,
    size_t payload_size,
    const void *metadata,
    size_t metadata_size,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_written);

/**
 * Validates bounds, magic, format version, string syntax, and optional
 * runtime expectations on a clean-room AOT cache container.
 */
ftpu_aot_status_t ftpu_aot_validate_container(
    const void *container,
    size_t container_size,
    const ftpu_aot_cache_expectation_t *expectation,
    ftpu_aot_container_view_t *out_view);

#ifdef __cplusplus
}
#endif

#endif /* FREETPU_AOT_CACHE_GUARD_H */
