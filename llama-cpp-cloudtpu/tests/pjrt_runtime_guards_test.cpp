// Host-only checks for mock PJRT shape overflow, device-local HBM accounting,
// and execute failure cleanup. No device access.
#include "pjrt_runtime.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <new>
#include <string>
#include <vector>

namespace {

int g_fails = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL %s:%d %s\n", "pjrt_runtime_guards_test.cpp", line, expr);
        ++g_fails;
    }
}

#define CHECK(cond) check(static_cast<bool>(cond), #cond, __LINE__)

cloudtpu::RuntimeConfig mock_cfg(cloudtpu::MockTopologyProfile profile, bool scramble) {
    cloudtpu::RuntimeConfig cfg;
    cfg.mock_mode = true;
    cfg.mock_profile = profile;
    cfg.mock_scramble_device_order = scramble;
    return cfg;
}

size_t free_bytes(cloudtpu::PjrtRuntime& rt, int device) {
    size_t free_b = 0;
    CHECK(rt.query_memory_stats(device, &free_b, nullptr));
    return free_b;
}

void test_shape_overflow_rejects() {
    cloudtpu::PjrtBuffer wide;
    wide.dtype = cloudtpu::PjrtDType::F32;
    wide.dims = {4, 5};
    CHECK(wide.num_elements() == 20u);
    CHECK(wide.num_bytes() == 80u);

    bool elems_threw = false;
    cloudtpu::PjrtBuffer wrapped;
    wrapped.dtype = cloudtpu::PjrtDType::F32;
    wrapped.dims = {int64_t{1} << 40, int64_t{1} << 40};
    try {
        const size_t n = wrapped.num_elements();
        std::fprintf(stderr, "wrapped element count returned %zu\n", n);
    } catch (const std::overflow_error&) {
        elems_threw = true;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "wrapped elements threw %s\n", ex.what());
    }
    CHECK(elems_threw);

    bool bytes_threw = false;
    try {
        const size_t n = cloudtpu::pjrt_dtype_nbytes(cloudtpu::PjrtDType::F32, (SIZE_MAX / 4u) + 1u);
        std::fprintf(stderr, "dtype nbytes returned %zu\n", n);
    } catch (const std::overflow_error&) {
        bytes_threw = true;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "dtype nbytes threw %s\n", ex.what());
    }
    CHECK(bytes_threw);

    // Byte sizes that fit in size_t even when element_count * bits exceeds size_t.
    const size_t f32_high = (SIZE_MAX / 8u) + 1u;
    CHECK(cloudtpu::pjrt_dtype_nbytes(cloudtpu::PjrtDType::F32, f32_high) == f32_high * 4u);
    CHECK(cloudtpu::pjrt_dtype_nbytes(cloudtpu::PjrtDType::F32, SIZE_MAX / 4u) == (SIZE_MAX / 4u) * 4u);
#if SIZE_MAX >= UINT64_MAX
    CHECK(cloudtpu::pjrt_dtype_nbytes(cloudtpu::PjrtDType::F32, size_t{1} << 59) == (size_t{1} << 61));
#endif
    CHECK(cloudtpu::pjrt_dtype_nbytes(cloudtpu::PjrtDType::S4, SIZE_MAX) == (SIZE_MAX / 2u) + (SIZE_MAX % 2u));
    CHECK(cloudtpu::pjrt_dtype_nbytes(cloudtpu::PjrtDType::U8, SIZE_MAX) == SIZE_MAX);
    CHECK(cloudtpu::pjrt_dtype_nbytes(cloudtpu::PjrtDType::S64, SIZE_MAX / 8u) == (SIZE_MAX / 8u) * 8u);
    bool s64_threw = false;
    try {
        (void)cloudtpu::pjrt_dtype_nbytes(cloudtpu::PjrtDType::S64, (SIZE_MAX / 8u) + 1u);
    } catch (const std::overflow_error&) {
        s64_threw = true;
    }
    CHECK(s64_threw);

    cloudtpu::PjrtBuffer empty_ord;
    empty_ord.dtype = cloudtpu::PjrtDType::F32;
    empty_ord.dims = {INT64_MAX, 3, 0};
    CHECK(empty_ord.num_elements() == 0u);
    CHECK(empty_ord.num_bytes() == 0u);

    bool host_threw = false;
    try {
        const size_t n = cloudtpu::pjrt_host_nbytes(cloudtpu::PjrtDType::F32, (SIZE_MAX / 4u) + 1u);
        std::fprintf(stderr, "host nbytes returned %zu\n", n);
    } catch (const std::overflow_error&) {
        host_threw = true;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "host nbytes threw %s\n", ex.what());
    }
    CHECK(host_threw);

    cloudtpu::PjrtRuntime rt;
    rt.init(mock_cfg(cloudtpu::MockTopologyProfile::V5E_1, false));
    const size_t before = free_bytes(rt, 0);
    const float src[2] = {1.0f, 2.0f};

    bool huge_pjrt = false;
    try {
        auto buf = rt.buffer_from_host(0, src, cloudtpu::PjrtDType::F32, {(int64_t{1} << 62) + 1});
        std::fprintf(stderr, "huge buffer_from_host succeeded bytes=%zu dim=%lld\n",
                     buf->num_bytes(), static_cast<long long>(buf->dims[0]));
    } catch (const cloudtpu::PjrtError&) {
        huge_pjrt = true;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "huge buffer_from_host threw %s\n", ex.what());
    }
    CHECK(huge_pjrt);
    CHECK(free_bytes(rt, 0) == before);

    bool neg_pjrt = false;
    try {
        rt.buffer_from_host(0, src, cloudtpu::PjrtDType::F32, {-1});
    } catch (const cloudtpu::PjrtError&) {
        neg_pjrt = true;
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "negative dim threw std::bad_alloc\n");
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "negative dim threw %s\n", ex.what());
    }
    CHECK(neg_pjrt);
    CHECK(free_bytes(rt, 0) == before);

    auto ok = rt.buffer_from_host(0, src, cloudtpu::PjrtDType::F32, {2});
    CHECK(ok->num_elements() == 2u);
    CHECK(ok->num_bytes() == 8u);
    float dst[2] = {};
    rt.buffer_to_host(ok->handle.get(), dst, sizeof(dst));
    CHECK(dst[0] == 1.0f && dst[1] == 2.0f);
    ok.reset();
    CHECK(free_bytes(rt, 0) == before);
    rt.shutdown();
}

void test_scrambled_output_charges_assigned_device() {
    cloudtpu::PjrtRuntime rt;
    rt.init(mock_cfg(cloudtpu::MockTopologyProfile::TPU7X_1T, true));
    CHECK(rt.device_count() == 2);
    CHECK(rt.device_info(0).id == 0);
    CHECK(rt.device_info(1).id == 1);
    const size_t free0 = free_bytes(rt, 0);
    const size_t free1 = free_bytes(rt, 1);
    CHECK(free0 == free1);

    const char* mlir =
        "func.func @main() -> tensor<4xf32> {\n"
        "  %v0 = stablehlo.constant dense<1.0> : tensor<4xf32>\n"
        "  return %v0 : tensor<4xf32>\n"
        "}\n";
    const auto opts = rt.make_spmd_compile_options(1, 0);
    auto exec = rt.compile_or_get("guard-const4", mlir, 0, opts);
    std::vector<cloudtpu::PjrtBufferPtr> outputs;
    rt.execute(exec, 0, nullptr, 0, outputs, {cloudtpu::PjrtDType::F32}, {{4}}, true);
    CHECK(outputs.size() == 1u);
    const size_t used0 = free_bytes(rt, 0);
    const size_t used1 = free_bytes(rt, 1);
    CHECK(used0 + 16u == free0);
    CHECK(used1 == free1);
    outputs.clear();
    exec.reset();
    CHECK(free_bytes(rt, 0) == free0);
    CHECK(free_bytes(rt, 1) == free1);

    cloudtpu::PjrtCompileOptions bad_opts = opts;
    bad_opts.device_assignment_ids = {int64_t{1} << 32};
    bool bad_dev_threw = false;
    try {
        (void)rt.compile_or_get("guard-wrapped-dev", mlir, 0, bad_opts);
    } catch (const cloudtpu::PjrtError&) {
        bad_dev_threw = true;
    }
    CHECK(bad_dev_threw);
    rt.shutdown();
}

void test_execute_error_releases_published_output() {
    cloudtpu::PjrtRuntime rt;
    rt.init(mock_cfg(cloudtpu::MockTopologyProfile::V5E_1, false));
    const size_t before = free_bytes(rt, 0);
    const char* mlir =
        "func.func @main() -> (tensor<4xf32>, tensor<4xf32>) {\n"
        "  %v0 = stablehlo.constant dense<1.0> : tensor<4xf32>\n"
        "  return %v0, %missing : tensor<4xf32>, tensor<4xf32>\n"
        "}\n";
    auto exec = rt.compile_or_get("guard-missing-return", mlir, 0, {});
    std::vector<cloudtpu::PjrtBufferPtr> outputs;
    bool threw = false;
    try {
        rt.execute(exec, 0, nullptr, 0, outputs,
                   {cloudtpu::PjrtDType::F32, cloudtpu::PjrtDType::F32}, {{4}, {4}}, true);
        std::fprintf(stderr, "missing return execute produced %zu outputs\n", outputs.size());
    } catch (const cloudtpu::PjrtError&) {
        threw = true;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "missing return execute threw %s\n", ex.what());
    }
    CHECK(threw);
    CHECK(outputs.empty());
    outputs.clear();
    exec.reset();
    CHECK(free_bytes(rt, 0) == before);
    rt.shutdown();
}

}  // namespace

int main() {
    test_shape_overflow_rejects();
    test_scrambled_output_charges_assigned_device();
    test_execute_error_releases_published_output();
    if (g_fails != 0) {
        std::fprintf(stderr, "pjrt_runtime_guards_test: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("pjrt_runtime_guards_test: ok\n");
    return 0;
}
