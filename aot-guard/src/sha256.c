/*
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#include "freetpu/aot_cache_guard.h"

#include <string.h>

static uint32_t load_be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) |
           ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) |
           (uint32_t)p[3];
}

static void store_be32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static void store_be64(uint8_t *p, uint64_t v)
{
    p[0] = (uint8_t)(v >> 56);
    p[1] = (uint8_t)(v >> 48);
    p[2] = (uint8_t)(v >> 40);
    p[3] = (uint8_t)(v >> 32);
    p[4] = (uint8_t)(v >> 24);
    p[5] = (uint8_t)(v >> 16);
    p[6] = (uint8_t)(v >> 8);
    p[7] = (uint8_t)v;
}

static uint32_t rotr32(uint32_t x, uint32_t n)
{
    return (x >> n) | (x << (32U - n));
}

static void sha256_compress(uint32_t state[8], const uint8_t block[64])
{
    static const uint32_t k[64] = {
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
        0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
        0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
        0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
        0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
        0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
        0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
        0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
        0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
        0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
        0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
        0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
        0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
        0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
        0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
        0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
    };

    uint32_t w[64];
    size_t i;

    for (i = 0U; i < 16U; ++i) {
        w[i] = load_be32(block + (i * 4U));
    }
    for (i = 16U; i < 64U; ++i) {
        uint32_t s0 = rotr32(w[i - 15U], 7U) ^ rotr32(w[i - 15U], 18U) ^
                      (w[i - 15U] >> 3);
        uint32_t s1 = rotr32(w[i - 2U], 17U) ^ rotr32(w[i - 2U], 19U) ^
                      (w[i - 2U] >> 10);
        w[i] = w[i - 16U] + s0 + w[i - 7U] + s1;
    }

    uint32_t a = state[0];
    uint32_t b = state[1];
    uint32_t c = state[2];
    uint32_t d = state[3];
    uint32_t e = state[4];
    uint32_t f = state[5];
    uint32_t g = state[6];
    uint32_t h = state[7];

    for (i = 0U; i < 64U; ++i) {
        uint32_t S1 = rotr32(e, 6U) ^ rotr32(e, 11U) ^ rotr32(e, 25U);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + k[i] + w[i];
        uint32_t S0 = rotr32(a, 2U) ^ rotr32(a, 13U) ^ rotr32(a, 22U);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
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

static void secure_zero(void *ptr, size_t len)
{
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    size_t i;
    for (i = 0U; i < len; ++i) {
        p[i] = 0U;
    }
}

void ftpu_sha256_init(ftpu_sha256_ctx_t *ctx)
{
    if (ctx == NULL) {
        return;
    }
    ctx->state[0] = 0x6a09e667U;
    ctx->state[1] = 0xbb67ae85U;
    ctx->state[2] = 0x3c6ef372U;
    ctx->state[3] = 0xa54ff53aU;
    ctx->state[4] = 0x510e527fU;
    ctx->state[5] = 0x9b05688cU;
    ctx->state[6] = 0x1f83d9abU;
    ctx->state[7] = 0x5be0cd19U;
    ctx->total_bytes = 0U;
    ctx->buf_len = 0U;
    memset(ctx->buffer, 0, sizeof(ctx->buffer));
}

void ftpu_sha256_update(ftpu_sha256_ctx_t *ctx, const void *data, size_t len)
{
    const uint8_t *bytes = (const uint8_t *)data;
    size_t offset = 0U;

    if (ctx == NULL || len == 0U || bytes == NULL || ctx->buf_len >= 64U) {
        return;
    }

    ctx->total_bytes += (uint64_t)len;

    if (ctx->buf_len > 0U) {
        size_t need = 64U - ctx->buf_len;
        if (len < need) {
            memcpy(ctx->buffer + ctx->buf_len, bytes, len);
            ctx->buf_len += len;
            return;
        }
        memcpy(ctx->buffer + ctx->buf_len, bytes, need);
        sha256_compress(ctx->state, ctx->buffer);
        ctx->buf_len = 0U;
        offset += need;
    }

    while (offset + 64U <= len) {
        sha256_compress(ctx->state, bytes + offset);
        offset += 64U;
    }

    if (offset < len) {
        size_t rem = len - offset;
        memcpy(ctx->buffer, bytes + offset, rem);
        ctx->buf_len = rem;
    }
}

void ftpu_sha256_final(ftpu_sha256_ctx_t *ctx,
                       uint8_t out_digest[FTPU_SHA256_DIGEST_SIZE])
{
    uint64_t total_bits;
    size_t i;

    if (ctx == NULL || out_digest == NULL || ctx->buf_len >= 64U) {
        return;
    }

    total_bits = ctx->total_bytes << 3;
    ctx->buffer[ctx->buf_len++] = 0x80U;

    if (ctx->buf_len > 56U) {
        while (ctx->buf_len < 64U) {
            ctx->buffer[ctx->buf_len++] = 0x00U;
        }
        sha256_compress(ctx->state, ctx->buffer);
        ctx->buf_len = 0U;
    }

    while (ctx->buf_len < 56U) {
        ctx->buffer[ctx->buf_len++] = 0x00U;
    }

    store_be64(ctx->buffer + 56U, total_bits);
    sha256_compress(ctx->state, ctx->buffer);

    for (i = 0U; i < 8U; ++i) {
        store_be32(out_digest + (i * 4U), ctx->state[i]);
    }

    secure_zero(ctx, sizeof(*ctx));
}

void ftpu_sha256_hash(const void *data,
                      size_t len,
                      uint8_t out_digest[FTPU_SHA256_DIGEST_SIZE])
{
    ftpu_sha256_ctx_t ctx;
    if (out_digest == NULL) {
        return;
    }
    ftpu_sha256_init(&ctx);
    ftpu_sha256_update(&ctx, data, len);
    ftpu_sha256_final(&ctx, out_digest);
}

void ftpu_sha256_hex(const uint8_t digest[FTPU_SHA256_DIGEST_SIZE],
                     char out_hex[FTPU_SHA256_HEX_SIZE])
{
    static const char hex_digits[] = "0123456789abcdef";
    size_t i;

    if (digest == NULL || out_hex == NULL) {
        return;
    }

    for (i = 0U; i < FTPU_SHA256_DIGEST_SIZE; ++i) {
        out_hex[i * 2U] = hex_digits[(digest[i] >> 4) & 0x0FU];
        out_hex[(i * 2U) + 1U] = hex_digits[digest[i] & 0x0FU];
    }
    out_hex[FTPU_SHA256_HEX_SIZE - 1U] = '\0';
}
