/*
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#include "freetpu/aot_cache_guard.h"

#include <string.h>

static void write_le16(uint8_t *dst, uint16_t v)
{
    dst[0] = (uint8_t)(v & 0xFFU);
    dst[1] = (uint8_t)((v >> 8) & 0xFFU);
}

static void write_le32(uint8_t *dst, uint32_t v)
{
    dst[0] = (uint8_t)(v & 0xFFU);
    dst[1] = (uint8_t)((v >> 8) & 0xFFU);
    dst[2] = (uint8_t)((v >> 16) & 0xFFU);
    dst[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static void write_le64(uint8_t *dst, uint64_t v)
{
    size_t i;
    for (i = 0U; i < 8U; ++i) {
        dst[i] = (uint8_t)((v >> (8U * i)) & 0xFFU);
    }
}

static uint16_t read_le16(const uint8_t *src)
{
    return (uint16_t)((uint16_t)src[0] | ((uint16_t)src[1] << 8));
}

static uint32_t read_le32(const uint8_t *src)
{
    return ((uint32_t)src[0]) |
           ((uint32_t)src[1] << 8) |
           ((uint32_t)src[2] << 16) |
           ((uint32_t)src[3] << 24);
}

static uint64_t read_le64(const uint8_t *src)
{
    uint64_t v = 0U;
    size_t i;
    for (i = 0U; i < 8U; ++i) {
        v |= ((uint64_t)src[i]) << (8U * i);
    }
    return v;
}

static void sha256_update_le32(ftpu_sha256_ctx_t *ctx, uint32_t v)
{
    uint8_t buf[4];
    write_le32(buf, v);
    ftpu_sha256_update(ctx, buf, sizeof(buf));
}

static void sha256_update_lp_bytes(ftpu_sha256_ctx_t *ctx,
                                   const void *data,
                                   uint32_t len)
{
    sha256_update_le32(ctx, len);
    if (len > 0U) {
        ftpu_sha256_update(ctx, data, (size_t)len);
    }
}

static void sha256_update_lp_u32(ftpu_sha256_ctx_t *ctx, uint32_t value)
{
    uint8_t buf[4];
    write_le32(buf, value);
    sha256_update_lp_bytes(ctx, buf, sizeof(buf));
}

static bool is_valid_utf8_label(const uint8_t *bytes, size_t len, size_t max_len)
{
    size_t i = 0U;

    if (bytes == NULL || len == 0U || len > max_len) {
        return false;
    }

    while (i < len) {
        uint8_t b = bytes[i];
        /* Reject NUL and ASCII control characters (0x00..0x1F, 0x7F). */
        if (b < 0x20U || b == 0x7FU) {
            return false;
        }
        if (b < 0x80U) {
            i += 1U;
            continue;
        }
        /* Validate UTF-8 multi-byte sequences strictly. */
        if ((b & 0xE0U) == 0xC0U) {
            if (i + 1U >= len || b < 0xC2U || (bytes[i + 1U] & 0xC0U) != 0x80U) {
                return false;
            }
            i += 2U;
        } else if ((b & 0xF0U) == 0xE0U) {
            uint8_t b1;
            if (i + 2U >= len) {
                return false;
            }
            b1 = bytes[i + 1U];
            if ((b1 & 0xC0U) != 0x80U || (bytes[i + 2U] & 0xC0U) != 0x80U) {
                return false;
            }
            if ((b == 0xE0U && b1 < 0xA0U) || (b == 0xEDU && b1 >= 0xA0U)) {
                return false;
            }
            i += 3U;
        } else if ((b & 0xF8U) == 0xF0U) {
            uint8_t b1;
            if (i + 3U >= len || b > 0xF4U) {
                return false;
            }
            b1 = bytes[i + 1U];
            if ((b1 & 0xC0U) != 0x80U || (bytes[i + 2U] & 0xC0U) != 0x80U ||
                (bytes[i + 3U] & 0xC0U) != 0x80U) {
                return false;
            }
            if ((b == 0xF0U && b1 < 0x90U) || (b == 0xF4U && b1 >= 0x90U)) {
                return false;
            }
            i += 4U;
        } else {
            return false;
        }
    }

    return true;
}

static size_t bounded_cstr_len(const char *buf, size_t max_len)
{
    size_t len = 0U;
    while (len <= max_len && buf[len] != '\0') {
        ++len;
    }
    return len;
}

const char *ftpu_aot_status_str(ftpu_aot_status_t status)
{
    switch (status) {
    case FTPU_AOT_OK:
        return "OK";
    case FTPU_AOT_ERR_INVALID_ARG:
        return "INVALID_ARG";
    case FTPU_AOT_ERR_TRUNCATED:
        return "TRUNCATED";
    case FTPU_AOT_ERR_BOUNDS:
        return "BOUNDS";
    case FTPU_AOT_ERR_BAD_MAGIC:
        return "BAD_MAGIC";
    case FTPU_AOT_ERR_UNSUPPORTED_VERSION:
        return "UNSUPPORTED_VERSION";
    case FTPU_AOT_ERR_MALFORMED_HEADER:
        return "MALFORMED_HEADER";
    case FTPU_AOT_ERR_COMPILER_MISMATCH:
        return "COMPILER_MISMATCH";
    case FTPU_AOT_ERR_PROFILE_MISMATCH:
        return "PROFILE_MISMATCH";
    case FTPU_AOT_ERR_KEY_MISMATCH:
        return "KEY_MISMATCH";
    case FTPU_AOT_ERR_POLICY_MISMATCH:
        return "POLICY_MISMATCH";
    case FTPU_AOT_ERR_BUFFER_TOO_SMALL:
        return "BUFFER_TOO_SMALL";
    default:
        return "UNKNOWN";
    }
}

ftpu_aot_compile_options_t ftpu_aot_compile_options_default(void)
{
    ftpu_aot_compile_options_t opts;
    opts.execution_preference = 0U;
    opts.priority = 100;
    opts.flags = 0U;
    opts.extra_options = NULL;
    return opts;
}

ftpu_aot_status_t ftpu_aot_digest_bytes(
    const void *data,
    size_t data_len,
    uint8_t out_digest[FTPU_SHA256_DIGEST_SIZE])
{
    if (out_digest == NULL) {
        return FTPU_AOT_ERR_INVALID_ARG;
    }
    if (data == NULL && data_len > 0U) {
        return FTPU_AOT_ERR_INVALID_ARG;
    }

    ftpu_sha256_hash(data, data_len, out_digest);
    return FTPU_AOT_OK;
}

ftpu_aot_status_t ftpu_aot_digest_weights(
    const void *weights,
    size_t weights_len,
    uint8_t out_digest[FTPU_SHA256_DIGEST_SIZE])
{
    return ftpu_aot_digest_bytes(weights, weights_len, out_digest);
}

ftpu_aot_status_t ftpu_aot_digest_graph(
    const void *graph,
    size_t graph_len,
    uint8_t out_digest[FTPU_SHA256_DIGEST_SIZE])
{
    return ftpu_aot_digest_bytes(graph, graph_len, out_digest);
}

ftpu_aot_status_t ftpu_aot_compute_cache_key(
    const ftpu_aot_cache_key_spec_t *spec,
    uint8_t out_token[FTPU_SHA256_DIGEST_SIZE])
{
    static const char domain_tag[] = "freetpu.aot.cache_key.v2";
    ftpu_sha256_ctx_t ctx;
    size_t compiler_len;
    size_t profile_len;
    size_t extra_len = 0U;
    const char *extra_opts;

    if (spec == NULL || out_token == NULL ||
        spec->compiler_version == NULL || spec->target_profile == NULL) {
        return FTPU_AOT_ERR_INVALID_ARG;
    }

    compiler_len = strlen(spec->compiler_version);
    profile_len = strlen(spec->target_profile);
    if (!is_valid_utf8_label((const uint8_t *)spec->compiler_version,
                             compiler_len, FTPU_AOT_MAX_VERSION_LEN) ||
        !is_valid_utf8_label((const uint8_t *)spec->target_profile,
                             profile_len, FTPU_AOT_MAX_PROFILE_LEN)) {
        return FTPU_AOT_ERR_INVALID_ARG;
    }

    extra_opts = spec->compile_options.extra_options;
    if (extra_opts != NULL) {
        extra_len = strlen(extra_opts);
        if (extra_len > FTPU_AOT_MAX_EXTRA_OPTIONS_LEN) {
            return FTPU_AOT_ERR_INVALID_ARG;
        }
    }

    ftpu_sha256_init(&ctx);

    /* Explicit domain separation tag including trailing NUL byte. */
    ftpu_sha256_update(&ctx, domain_tag, sizeof(domain_tag));

    /* 1. Length-prefixed graph topology digest (32 bytes). */
    sha256_update_lp_bytes(&ctx, spec->graph_digest, FTPU_SHA256_DIGEST_SIZE);

    /* 2. Length-prefixed model weights digest (32 bytes). */
    sha256_update_lp_bytes(&ctx, spec->weights_digest, FTPU_SHA256_DIGEST_SIZE);

    /* 3. Length-prefixed compiler/runtime version string. */
    sha256_update_lp_bytes(&ctx, spec->compiler_version,
                           (uint32_t)compiler_len);

    /* 4. Length-prefixed EdgeTPU hardware target profile string. */
    sha256_update_lp_bytes(&ctx, spec->target_profile, (uint32_t)profile_len);

    /* 5. Length-prefixed canonical compile options. */
    sha256_update_lp_u32(&ctx, spec->compile_options.execution_preference);
    sha256_update_lp_u32(&ctx, (uint32_t)spec->compile_options.priority);
    sha256_update_lp_u32(&ctx, spec->compile_options.flags);
    sha256_update_lp_bytes(&ctx, (extra_len > 0U) ? extra_opts : "",
                           (uint32_t)extra_len);

    ftpu_sha256_final(&ctx, out_token);
    return FTPU_AOT_OK;
}

ftpu_aot_status_t ftpu_aot_compute_cache_key_from_buffers(
    const void *graph,
    size_t graph_len,
    const void *weights,
    size_t weights_len,
    const char *compiler_version,
    const char *target_profile,
    const ftpu_aot_compile_options_t *compile_options,
    uint8_t out_token[FTPU_SHA256_DIGEST_SIZE])
{
    ftpu_aot_cache_key_spec_t spec;
    ftpu_aot_status_t rc;

    if (compiler_version == NULL || target_profile == NULL ||
        out_token == NULL) {
        return FTPU_AOT_ERR_INVALID_ARG;
    }

    memset(&spec, 0, sizeof(spec));
    rc = ftpu_aot_digest_graph(graph, graph_len, spec.graph_digest);
    if (rc != FTPU_AOT_OK) {
        return rc;
    }

    rc = ftpu_aot_digest_weights(weights, weights_len, spec.weights_digest);
    if (rc != FTPU_AOT_OK) {
        return rc;
    }

    spec.compiler_version = compiler_version;
    spec.target_profile = target_profile;
    spec.compile_options = (compile_options != NULL)
                               ? *compile_options
                               : ftpu_aot_compile_options_default();
    return ftpu_aot_compute_cache_key(&spec, out_token);
}

bool ftpu_aot_digest_equal(const uint8_t a[FTPU_SHA256_DIGEST_SIZE],
                           const uint8_t b[FTPU_SHA256_DIGEST_SIZE])
{
    const volatile uint8_t *va = (const volatile uint8_t *)a;
    const volatile uint8_t *vb = (const volatile uint8_t *)b;
    uint8_t diff = 0U;
    size_t i;

    if (a == NULL || b == NULL) {
        return false;
    }

    for (i = 0U; i < FTPU_SHA256_DIGEST_SIZE; ++i) {
        diff |= (uint8_t)(va[i] ^ vb[i]);
    }
    return diff == 0U;
}

ftpu_aot_status_t ftpu_aot_container_encoded_size(size_t compiler_version_len,
                                                  size_t target_profile_len,
                                                  size_t payload_size,
                                                  size_t metadata_size,
                                                  size_t *out_total_size)
{
    size_t hdr_len;
    size_t total;

    if (out_total_size == NULL) {
        return FTPU_AOT_ERR_INVALID_ARG;
    }
    if (compiler_version_len == 0U ||
        compiler_version_len > FTPU_AOT_MAX_VERSION_LEN ||
        target_profile_len == 0U ||
        target_profile_len > FTPU_AOT_MAX_PROFILE_LEN) {
        return FTPU_AOT_ERR_INVALID_ARG;
    }

    hdr_len = FTPU_AOT_HEADER_FIXED_SIZE + compiler_version_len +
              target_profile_len;
    if (hdr_len > FTPU_AOT_MAX_HEADER_LEN) {
        return FTPU_AOT_ERR_BOUNDS;
    }

    total = 4U + hdr_len;
    if (payload_size > SIZE_MAX - total) {
        return FTPU_AOT_ERR_BOUNDS;
    }
    total += payload_size;

    if (metadata_size > SIZE_MAX - total) {
        return FTPU_AOT_ERR_BOUNDS;
    }
    total += metadata_size;

    *out_total_size = total;
    return FTPU_AOT_OK;
}

ftpu_aot_status_t ftpu_aot_encode_container(
    const ftpu_aot_cache_header_t *header,
    const void *payload,
    size_t payload_size,
    const void *metadata,
    size_t metadata_size,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_written)
{
    size_t compiler_len;
    size_t profile_len;
    size_t hdr_len;
    size_t total_size;
    ftpu_aot_status_t rc;
    uint8_t *hdr_ptr;
    size_t offset;

    if (header == NULL || out_buf == NULL || out_written == NULL) {
        return FTPU_AOT_ERR_INVALID_ARG;
    }
    if ((payload == NULL && payload_size > 0U) ||
        (metadata == NULL && metadata_size > 0U)) {
        return FTPU_AOT_ERR_INVALID_ARG;
    }

    compiler_len =
        bounded_cstr_len(header->compiler_version, FTPU_AOT_MAX_VERSION_LEN);
    profile_len =
        bounded_cstr_len(header->target_profile, FTPU_AOT_MAX_PROFILE_LEN);

    if (!is_valid_utf8_label((const uint8_t *)header->compiler_version,
                             compiler_len, FTPU_AOT_MAX_VERSION_LEN) ||
        !is_valid_utf8_label((const uint8_t *)header->target_profile,
                             profile_len, FTPU_AOT_MAX_PROFILE_LEN)) {
        return FTPU_AOT_ERR_MALFORMED_HEADER;
    }

    rc = ftpu_aot_container_encoded_size(compiler_len, profile_len,
                                         payload_size, metadata_size,
                                         &total_size);
    if (rc != FTPU_AOT_OK) {
        return rc;
    }
    if (out_cap < total_size) {
        return FTPU_AOT_ERR_BUFFER_TOO_SMALL;
    }

    hdr_len = FTPU_AOT_HEADER_FIXED_SIZE + compiler_len + profile_len;

    /* [uint32_le hdr_len] */
    write_le32(out_buf, (uint32_t)hdr_len);

    /* [header_bytes] */
    hdr_ptr = out_buf + 4U;
    write_le32(hdr_ptr + 0U, FTPU_AOT_CACHE_MAGIC);
    write_le16(hdr_ptr + 4U, FTPU_AOT_CACHE_FORMAT_VERSION);
    write_le16(hdr_ptr + 6U, (uint16_t)compiler_len);
    write_le16(hdr_ptr + 8U, (uint16_t)profile_len);
    write_le16(hdr_ptr + 10U, 0U);
    memcpy(hdr_ptr + 12U, header->cache_key, FTPU_SHA256_DIGEST_SIZE);
    write_le32(hdr_ptr + 44U, header->execution_preference);
    write_le32(hdr_ptr + 48U, (uint32_t)header->priority);
    write_le32(hdr_ptr + 52U, header->flags);
    write_le64(hdr_ptr + 56U, (uint64_t)payload_size);
    write_le64(hdr_ptr + 64U, (uint64_t)metadata_size);
    memcpy(hdr_ptr + FTPU_AOT_HEADER_FIXED_SIZE, header->compiler_version,
           compiler_len);
    memcpy(hdr_ptr + FTPU_AOT_HEADER_FIXED_SIZE + compiler_len,
           header->target_profile, profile_len);

    /* [payload_bytes] */
    offset = 4U + hdr_len;
    if (payload_size > 0U) {
        memcpy(out_buf + offset, payload, payload_size);
        offset += payload_size;
    }

    /* [metadata_bytes] */
    if (metadata_size > 0U) {
        memcpy(out_buf + offset, metadata, metadata_size);
        offset += metadata_size;
    }

    *out_written = offset;
    return FTPU_AOT_OK;
}

ftpu_aot_status_t ftpu_aot_validate_container(
    const void *container,
    size_t container_size,
    const ftpu_aot_cache_expectation_t *expectation,
    ftpu_aot_container_view_t *out_view)
{
    const uint8_t *buf = (const uint8_t *)container;
    const uint8_t *hdr_ptr;
    uint32_t hdr_len;
    uint32_t magic;
    uint16_t format_version;
    uint16_t compiler_len;
    uint16_t profile_len;
    uint16_t reserved;
    uint64_t payload_u64;
    uint64_t metadata_u64;
    size_t remaining;
    size_t payload_offset;
    size_t metadata_offset;
    ftpu_aot_container_view_t view;

    if (container == NULL || out_view == NULL) {
        return FTPU_AOT_ERR_INVALID_ARG;
    }

    if (container_size < 4U) {
        return FTPU_AOT_ERR_TRUNCATED;
    }

    hdr_len = read_le32(buf);
    if (hdr_len < FTPU_AOT_HEADER_FIXED_SIZE || hdr_len > FTPU_AOT_MAX_HEADER_LEN) {
        return FTPU_AOT_ERR_BOUNDS;
    }

    if ((size_t)hdr_len > container_size - 4U) {
        return FTPU_AOT_ERR_TRUNCATED;
    }

    hdr_ptr = buf + 4U;
    magic = read_le32(hdr_ptr + 0U);
    if (magic != FTPU_AOT_CACHE_MAGIC) {
        return FTPU_AOT_ERR_BAD_MAGIC;
    }

    format_version = read_le16(hdr_ptr + 4U);
    if (format_version != FTPU_AOT_CACHE_FORMAT_VERSION) {
        return FTPU_AOT_ERR_UNSUPPORTED_VERSION;
    }

    compiler_len = read_le16(hdr_ptr + 6U);
    profile_len = read_le16(hdr_ptr + 8U);
    reserved = read_le16(hdr_ptr + 10U);
    if (reserved != 0U || compiler_len == 0U ||
        compiler_len > FTPU_AOT_MAX_VERSION_LEN || profile_len == 0U ||
        profile_len > FTPU_AOT_MAX_PROFILE_LEN) {
        return FTPU_AOT_ERR_MALFORMED_HEADER;
    }
    if ((uint32_t)FTPU_AOT_HEADER_FIXED_SIZE + (uint32_t)compiler_len +
            (uint32_t)profile_len != hdr_len) {
        return FTPU_AOT_ERR_MALFORMED_HEADER;
    }
    if (!is_valid_utf8_label(hdr_ptr + FTPU_AOT_HEADER_FIXED_SIZE,
                             (size_t)compiler_len, FTPU_AOT_MAX_VERSION_LEN) ||
        !is_valid_utf8_label(
            hdr_ptr + FTPU_AOT_HEADER_FIXED_SIZE + (size_t)compiler_len,
            (size_t)profile_len, FTPU_AOT_MAX_PROFILE_LEN)) {
        return FTPU_AOT_ERR_MALFORMED_HEADER;
    }

    payload_u64 = read_le64(hdr_ptr + 56U);
    metadata_u64 = read_le64(hdr_ptr + 64U);
    if (payload_u64 > (uint64_t)SIZE_MAX || metadata_u64 > (uint64_t)SIZE_MAX) {
        return FTPU_AOT_ERR_BOUNDS;
    }

    remaining = container_size - 4U - (size_t)hdr_len;
    if ((size_t)payload_u64 > remaining) {
        return FTPU_AOT_ERR_TRUNCATED;
    }
    if ((size_t)metadata_u64 > remaining - (size_t)payload_u64) {
        return FTPU_AOT_ERR_TRUNCATED;
    }
    if ((size_t)metadata_u64 < remaining - (size_t)payload_u64) {
        return FTPU_AOT_ERR_BOUNDS;
    }

    memset(&view, 0, sizeof(view));
    view.hdr_len = hdr_len;
    view.header.magic = magic;
    view.header.format_version = format_version;
    view.header.compiler_version_len = compiler_len;
    view.header.target_profile_len = profile_len;
    view.header.reserved = reserved;
    memcpy(view.header.compiler_version, hdr_ptr + FTPU_AOT_HEADER_FIXED_SIZE,
           (size_t)compiler_len);
    view.header.compiler_version[compiler_len] = '\0';
    memcpy(view.header.target_profile,
           hdr_ptr + FTPU_AOT_HEADER_FIXED_SIZE + (size_t)compiler_len,
           (size_t)profile_len);
    view.header.target_profile[profile_len] = '\0';
    memcpy(view.header.cache_key, hdr_ptr + 12U, FTPU_SHA256_DIGEST_SIZE);
    view.header.execution_preference = read_le32(hdr_ptr + 44U);
    view.header.priority = (int32_t)read_le32(hdr_ptr + 48U);
    view.header.flags = read_le32(hdr_ptr + 52U);
    view.header.payload_size = payload_u64;
    view.header.metadata_size = metadata_u64;

    payload_offset = 4U + (size_t)hdr_len;
    metadata_offset = payload_offset + (size_t)payload_u64;
    view.payload_offset = payload_offset;
    view.payload_size = (size_t)payload_u64;
    view.metadata_offset = metadata_offset;
    view.metadata_size = (size_t)metadata_u64;

    if (expectation != NULL) {
        if (expectation->expected_compiler_version != NULL) {
            size_t exp_len = strlen(expectation->expected_compiler_version);
            if (exp_len != (size_t)compiler_len ||
                memcmp(view.header.compiler_version,
                       expectation->expected_compiler_version,
                       (size_t)compiler_len) != 0) {
                return FTPU_AOT_ERR_COMPILER_MISMATCH;
            }
        }
        if (expectation->expected_target_profile != NULL) {
            size_t exp_len = strlen(expectation->expected_target_profile);
            if (exp_len != (size_t)profile_len ||
                memcmp(view.header.target_profile,
                       expectation->expected_target_profile,
                       (size_t)profile_len) != 0) {
                return FTPU_AOT_ERR_PROFILE_MISMATCH;
            }
        }
        if (expectation->expected_cache_key != NULL) {
            if (!ftpu_aot_digest_equal(view.header.cache_key,
                                       expectation->expected_cache_key)) {
                return FTPU_AOT_ERR_KEY_MISMATCH;
            }
        }
        if (expectation->check_execution_preference &&
            view.header.execution_preference !=
                expectation->expected_execution_preference) {
            return FTPU_AOT_ERR_POLICY_MISMATCH;
        }
        if (expectation->check_priority &&
            view.header.priority != expectation->expected_priority) {
            return FTPU_AOT_ERR_POLICY_MISMATCH;
        }
        if (expectation->check_flags &&
            view.header.flags != expectation->expected_flags) {
            return FTPU_AOT_ERR_POLICY_MISMATCH;
        }
    }

    *out_view = view;
    return FTPU_AOT_OK;
}
