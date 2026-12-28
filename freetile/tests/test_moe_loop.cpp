// SPDX-License-Identifier: Apache-2.0
// Header layout and pass trace of the multi-expert MoE loop contract.
// These tests cover host code only: no device program reads the header yet.

#include "freetile/moe_loop.h"

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstring>

namespace {

static_assert(sizeof(moe_loop_header) == 528u, "header size");
static_assert(alignof(moe_loop_header) == 8u, "header alignment");
static_assert(offsetof(moe_loop_header, version) == 0u, "version");
static_assert(offsetof(moe_loop_header, pass_count) == 4u, "pass_count");
static_assert(offsetof(moe_loop_header, input_stride) == 8u, "input_stride");
static_assert(offsetof(moe_loop_header, output_stride) == 12u, "output_stride");
static_assert(offsetof(moe_loop_header, weight_offset) == 16u, "weight_offset");
static_assert(MOE_MAX_PASSES == 64u, "pass limit");

int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

using Passes = std::array<moe_loop_pass, MOE_MAX_PASSES>;

constexpr uint64_t kUntouched = ~0ULL;

// 64 passes of a 1x512x512 INT8 GEMM exactly fill the input and output, over 4 experts.
constexpr moe_loop_layout kLayout = {64u * 512u, 512u, 264192u, 512u, 4u * 264192u, 64u * 512u};

moe_loop_header make_header(uint32_t pass_count) {
    moe_loop_header h{};
    h.version = MOE_LOOP_VERSION;
    h.pass_count = pass_count;
    h.input_stride = 512u;
    h.output_stride = 512u;
    for (uint32_t i = 0u; i < MOE_MAX_PASSES; ++i) h.weight_offset[i] = (i % 4u) * 264192u;
    return h;
}

uint32_t plan(const moe_loop_header& h, const moe_loop_layout& l, Passes* out) {
    out->fill({kUntouched, kUntouched, kUntouched});
    return moe_loop_plan(&h, &l, out->data());
}

bool rejected(const moe_loop_header& h, const moe_loop_layout& l = kLayout) {
    Passes p;
    if (plan(h, l, &p) != 0u) return false;
    for (const moe_loop_pass& pass : p) {
        if (pass.input_offset != kUntouched || pass.weight_offset != kUntouched ||
            pass.output_offset != kUntouched) {
            return false;
        }
    }
    return true;
}

void test_wire_bytes() {
    moe_loop_header h{};
    h.version = 1u;
    h.pass_count = 2u;
    h.input_stride = 0x01020304u;
    h.output_stride = 0x05060708u;
    h.weight_offset[0] = 0x1122334455667740ULL;
    const uint8_t expected[24] = {1, 0, 0, 0, 2, 0, 0, 0, 4, 3, 2, 1, 8, 7, 6, 5,
                                  0x40, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11};
    CHECK(std::memcmp(&h, expected, sizeof(expected)) == 0);
}

void test_traces() {
    Passes p;
    for (uint32_t count : {1u, 2u, 63u, 64u}) {
        const moe_loop_header h = make_header(count);
        CHECK(plan(h, kLayout, &p) == count);
        for (uint32_t i = 0u; i < count; ++i) {
            CHECK(p[i].input_offset == i * 512u);
            CHECK(p[i].weight_offset == (i % 4u) * 264192u);  // experts repeat
            CHECK(p[i].output_offset == i * 512u);
        }
        for (uint32_t i = count; i < MOE_MAX_PASSES; ++i) CHECK(p[i].input_offset == kUntouched);
    }

    moe_loop_header h = make_header(64u);
    h.input_stride = 0u;  // broadcast
    CHECK(plan(h, kLayout, &p) == 64u);
    CHECK(p[0].input_offset == 0u && p[63].input_offset == 0u && p[63].output_offset == 63u * 512u);
}

void test_header_guards() {
    CHECK(rejected(moe_loop_header{}));
    CHECK(rejected(make_header(0u)));
    CHECK(rejected(make_header(65u)));
    CHECK(rejected(make_header(UINT32_MAX)));

    moe_loop_header h = make_header(1u);
    h.version = 0u;
    CHECK(rejected(h));
    h.version = 2u;
    CHECK(rejected(h));
}

void test_weight_guards() {
    // A bad offset in the last pass rejects the earlier passes too.
    for (uint64_t bad : {uint64_t{1u}, uint64_t{32u}, uint64_t{3u * 264192u + 64u},
                         uint64_t{4u * 264192u}, UINT64_MAX - 63u, UINT64_MAX}) {
        moe_loop_header h = make_header(8u);
        h.weight_offset[7] = bad;
        CHECK(rejected(h));
        h.pass_count = 7u;  // offsets past pass_count are ignored
        Passes p;
        CHECK(plan(h, kLayout, &p) == 7u);
    }
}

void test_stride_and_layout_guards() {
    moe_loop_header h = make_header(64u);
    h.input_stride = 513u;  // last input would reach into the header
    CHECK(rejected(h));
    h = make_header(64u);
    h.output_stride = 513u;
    CHECK(rejected(h));
    h = make_header(2u);
    h.input_stride = UINT32_MAX;
    CHECK(rejected(h));
    h = make_header(2u);
    h.output_stride = UINT32_MAX;
    CHECK(rejected(h));

    for (uint64_t moe_loop_layout::*bytes : {&moe_loop_layout::input_bytes, &moe_loop_layout::weight_bytes,
                                             &moe_loop_layout::output_bytes}) {
        for (uint64_t bad : {uint64_t{0u}, UINT64_MAX}) {
            moe_loop_layout l = kLayout;
            l.*bytes = bad;
            CHECK(rejected(make_header(1u), l));
        }
    }
    moe_loop_layout l = kLayout;
    l.header_offset += 8u;
    CHECK(rejected(make_header(1u), l));
}

}  // namespace

int main() {
    test_wire_bytes();
    test_traces();
    test_header_guards();
    test_weight_guards();
    test_stride_and_layout_guards();
    if (g_failures != 0) return 1;
    std::printf("PASS: MoE loop header and pass trace\n");
    return 0;
}
