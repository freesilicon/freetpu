/*
 * Minimal C11 example demonstrating libfreetpu initialization and INT8 GEMM
 * in offline host mock mode (no /dev/edgetpu-soc device required).
 */
#include <freetpu.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;

  freetpu_context_t* ctx = NULL;
  freetpu_status_t st = freetpu_context_create(&cfg, &ctx);
  if (st != FREETPU_OK || ctx == NULL) {
    fprintf(stderr, "freetpu_context_create failed: %s\n", freetpu_status_string(st));
    return EXIT_FAILURE;
  }

  const uint32_t M = 1u;
  const uint32_t K = 32u;
  const uint32_t N = 16u;

  int8_t  a[1u * 32u];
  int8_t  b[16u * 32u];
  int32_t c[1u * 16u];

  for (uint32_t k = 0; k < K; ++k) {
    a[k] = 2;
  }
  for (uint32_t n = 0; n < N; ++n) {
    for (uint32_t k = 0; k < K; ++k) {
      b[n * K + k] = (int8_t)(n + 1u);
    }
    c[n] = 0;
  }

  freetpu_invoke_stats_t stats;
  st = freetpu_gemm_matmul_int8(ctx, a, b, NULL, c, M, K, N, 0, 0, &stats);
  if (st != FREETPU_OK) {
    fprintf(stderr, "freetpu_gemm_matmul_int8 failed: %s (%s)\n",
            freetpu_status_string(st), freetpu_context_last_error(ctx));
    freetpu_context_destroy(ctx);
    return EXIT_FAILURE;
  }

  for (uint32_t n = 0; n < N; ++n) {
    const int32_t expected = (int32_t)(2u * K * (n + 1u));
    if (c[n] != expected) {
      fprintf(stderr, "mismatch at c[%u]: got %d, expected %d\n", n, c[n], expected);
      freetpu_context_destroy(ctx);
      return EXIT_FAILURE;
    }
  }

  printf("freetpu %u.%u.%u mock=%d gemm 1x32x16 OK (c[0]=%d, c[15]=%d)\n",
         FREETPU_API_VERSION_MAJOR,
         FREETPU_API_VERSION_MINOR,
         FREETPU_API_VERSION_PATCH,
         freetpu_context_is_mock(ctx),
         c[0],
         c[15]);

  freetpu_context_destroy(ctx);
  return EXIT_SUCCESS;
}
