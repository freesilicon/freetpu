// SPDX-License-Identifier: Apache-2.0
#include "freetile/select_tree_lut.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace freetile {

const std::array<int8_t, 16> kValuesIq4Nl = {-127, -104, -83, -65, -49, -35, -22, -10,
                                              1,   13,   25,  38,  53,  69,  89,  113};

namespace {
constexpr std::array<float, 16> kIq4 = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f,    13.0f,   25.0f,  38.0f,  53.0f,  69.0f,  89.0f,  113.0f};
// NormalFloat4 codebook (Dettmers et al., QLoRA), float32 values.
constexpr std::array<float, 16> kNf4 = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955618668f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f};
// OCP FP4 E2M1: nibble bits [sign|exp1 exp0|mantissa].
constexpr std::array<float, 16> kFp4 = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

uint16_t load_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

// Verify wire offsets match the packed GGUF structs without casting raw byte buffers.
static_assert(offsetof(BlockIq4Nl, d) == 0u && offsetof(BlockIq4Nl, qs) == 2u,
              "BlockIq4Nl wire offsets mismatch");
static_assert(offsetof(BlockIq4Xs, d) == 0u && offsetof(BlockIq4Xs, scales_h) == 2u &&
                  offsetof(BlockIq4Xs, scales_l) == 4u && offsetof(BlockIq4Xs, qs) == 8u,
              "BlockIq4Xs wire offsets mismatch");

size_t checked_mul_size(size_t a, size_t b, const char* ctx) {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
        throw std::overflow_error(ctx);
    }
    return a * b;
}

inline float lut4(uint32_t idx, const float* t, bool tree) {
    return tree ? select_tree4_f32(idx & 0xFu, t) : t[idx & 0xFu];
}
std::ostringstream classic_stream() { std::ostringstream o; o.imbue(std::locale::classic()); return o; }
std::string f32_literal(float v) {
    if (!std::isfinite(v)) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        auto o = classic_stream();
        o << "0x" << std::uppercase << std::hex << std::setw(8) << std::setfill('0') << bits;
        return o.str();
    }
    auto o = classic_stream();
    o << std::scientific << std::setprecision(8) << v;
    return o.str();
}

void dequant_subblock_nibble16(const uint8_t* qs, float scale, uint32_t want,
                               const float* t, bool tree, float* y) {
    const uint32_t lo = want < 16u ? want : 16u;
    for (uint32_t j = 0; j < lo; ++j) {
        y[j] = scale * lut4(qs[j] & 0xFu, t, tree);
    }
    for (uint32_t j = 16u; j < want; ++j) {
        y[j] = scale * lut4(qs[j - 16u] >> 4, t, tree);
    }
}
std::string tensor_type(const std::vector<int64_t>& dims, const char* elem) {
    auto o = classic_stream();
    o << "tensor<";
    for (int64_t d : dims) o << d << "x";
    o << elem << ">";
    return o.str();
}
} // namespace

const char* codebook4_name(Codebook4 cb) {
    switch (cb) {
        case Codebook4::IQ4_NL: return "iq4_nl";
        case Codebook4::IQ4_XS: return "iq4_xs";
        case Codebook4::NF4: return "nf4";
        case Codebook4::FP4_E2M1: return "fp4_e2m1";
    }
    return "unknown";
}

const std::array<float, 16>& codebook4_table_f32(Codebook4 cb) {
    switch (cb) {
        case Codebook4::IQ4_NL:
        case Codebook4::IQ4_XS: return kIq4;
        case Codebook4::NF4: return kNf4;
        case Codebook4::FP4_E2M1: return kFp4;
    }
    return kIq4;
}

float select_tree_f32(uint32_t idx, const float* table, uint32_t bits) {
    if (bits == 0 || bits > 4) throw std::invalid_argument("select_tree_f32: bits must be 1..4");
    float level[16];
    const uint32_t n = 1u << bits;
    for (uint32_t i = 0; i < n; ++i) level[i] = table[i];
    uint32_t count = n;
    for (uint32_t b = 0; b < bits; ++b) {
        const uint32_t bit = (idx >> b) & 1u;
        count /= 2;
        for (uint32_t i = 0; i < count; ++i)
            level[i] = select_f32(bit, level[2 * i + 1], level[2 * i]);
    }
    return level[0];
}

float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1Fu, frac = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) { bits = sign << 31; }
        else { // subnormal: normalize
            uint32_t f = frac; int e = -14;
            while ((f & 0x400u) == 0) { f <<= 1; --e; }
            bits = (sign << 31) | (static_cast<uint32_t>(e + 127) << 23) | ((f & 0x3FFu) << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = (sign << 31) | (0xFFu << 23) | (frac << 13);
    } else {
        bits = (sign << 31) | ((exp - 15 + 127) << 23) | (frac << 13);
    }
    float out; std::memcpy(&out, &bits, 4); return out;
}

void dequant_packed_codebook4_row(Codebook4 cb, const void* blocks, uint32_t k,
                                  float* out, bool tree) {
    if (k == 0) return;
    if (!blocks || !out) throw std::invalid_argument("dequant_packed_codebook4_row: null pointer");
    const auto* raw = static_cast<const uint8_t*>(blocks);
    const float* t = codebook4_table_f32(cb).data();
    const size_t nb = static_cast<size_t>((k - 1u) / 32u) + 1u;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + b * sizeof(BlockCodebook4);
        const float d = fp16_to_f32(load_u16_le(blk));
        const size_t base = b * 32u;
        const uint32_t want = static_cast<uint32_t>(
            std::min<size_t>(32u, static_cast<size_t>(k) - base));
        dequant_subblock_nibble16(blk + 2u, d, want, t, tree, out + base);
    }
}

void dequant_iq4_nl_row(const void* blocks, uint32_t k, float* out, bool tree) {
    dequant_packed_codebook4_row(Codebook4::IQ4_NL, blocks, k, out, tree);
}

void dequant_iq4_xs_row(const void* blocks, uint32_t k, float* out, bool tree) {
    if (k == 0) return;
    if (!blocks || !out) throw std::invalid_argument("dequant_iq4_xs_row: null pointer");
    const auto* raw = static_cast<const uint8_t*>(blocks);
    const float* t = codebook4_table_f32(Codebook4::IQ4_XS).data();
    const size_t nsb = static_cast<size_t>((k - 1u) / 256u) + 1u;
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = raw + sb * sizeof(BlockIq4Xs);
        const float d = fp16_to_f32(load_u16_le(blk));
        const uint16_t scales_h = load_u16_le(blk + 2u);
        const uint8_t* scales_l = blk + 4u;
        const uint8_t* qs = blk + 8u;
        const size_t sb_base = sb * 256u;
        const uint32_t sb_rem = static_cast<uint32_t>(
            std::min<size_t>(256u, static_cast<size_t>(k) - sb_base));
        for (uint32_t ib = 0; ib < 8; ++ib) {
            const uint32_t base = ib * 32u;
            if (base >= sb_rem) break;
            const uint32_t want = std::min<uint32_t>(32u, sb_rem - base);
            const int32_t ls = static_cast<int32_t>(
                ((scales_l[ib / 2] >> (4u * (ib & 1u))) & 0x0Fu) |
                (((scales_h >> (2u * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            dequant_subblock_nibble16(qs + ib * 16u, dl, want, t, tree,
                                      out + sb_base + base);
        }
    }
}

void dequant_codebook4_row(Codebook4 cb, const uint8_t* nibbles, const float* scales32,
                           uint32_t k, float* out, bool tree) {
    if (k == 0) return;
    if (!nibbles || !scales32 || !out) throw std::invalid_argument("dequant_codebook4_row: null pointer");
    const float* t = codebook4_table_f32(cb).data();
    for (uint32_t i = 0; i < k; ++i) {
        const uint8_t byte = nibbles[i / 2];
        const uint32_t idx = (i & 1u) ? (byte >> 4) : (byte & 0xFu);
        out[i] = scales32[i / 32] * lut4(idx, t, tree);
    }
}

void iq4xs_dequant_matmul(const float* a_mk, const void* w_blocks_nk, float* c_mn,
                          uint32_t m, uint32_t k, uint32_t n, bool tree) {
    if (m == 0 || n == 0) return;
    const size_t mn = checked_mul_size(m, n, "iq4xs_dequant_matmul: M*N overflow");
    (void)checked_mul_size(mn, sizeof(float), "iq4xs_dequant_matmul: C bytes overflow");
    if (k == 0) {
        if (!c_mn) throw std::invalid_argument("iq4xs_dequant_matmul: null c_mn");
        std::fill_n(c_mn, mn, 0.0f);
        return;
    }
    if (!a_mk || !w_blocks_nk || !c_mn) throw std::invalid_argument("iq4xs_dequant_matmul: null pointer");
    // Allow non-multiple K with ceil(K/256)*136 row stride; partial tails are
    // handled by dequant_iq4_xs_row.
    const size_t nsb = static_cast<size_t>((k - 1u) / 256u) + 1u;
    const size_t row_bytes = checked_mul_size(nsb, sizeof(BlockIq4Xs), "iq4xs_dequant_matmul: row_bytes overflow");
    (void)checked_mul_size(n, row_bytes, "iq4xs_dequant_matmul: W bytes overflow");
    const size_t mk = checked_mul_size(m, k, "iq4xs_dequant_matmul: A elems overflow");
    (void)checked_mul_size(mk, sizeof(float), "iq4xs_dequant_matmul: A bytes overflow");
    std::vector<float> wrow(k);
    for (uint32_t ni = 0; ni < n; ++ni) {
        dequant_iq4_xs_row(static_cast<const uint8_t*>(w_blocks_nk) + static_cast<size_t>(ni) * row_bytes, k,
                           wrow.data(), tree);
        for (uint32_t mi = 0; mi < m; ++mi) {
            const float* a = a_mk + static_cast<size_t>(mi) * k;
            float acc = 0.0f;
            {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
                for (uint32_t ki = 0; ki < k; ++ki) acc += a[ki] * wrow[ki];
            }
            c_mn[static_cast<size_t>(mi) * n + ni] = acc;
        }
    }
}

const char* codebook_backend_name(CodebookTargetBackend backend) {
    switch (backend) {
        case CodebookTargetBackend::CLOUD_TPU_SELECT_TREE: return "cloud_tpu_select_tree";
        case CodebookTargetBackend::ARM_SME2_LUTI4: return "arm_sme2_luti4";
        case CodebookTargetBackend::QUALCOMM_HVX_VLUT: return "qualcomm_hvx_vlut";
        case CodebookTargetBackend::POWERVR_VOLCANIC_SELECT_TREE: return "powervr_volcanic_select_tree";
    }
    return "unknown";
}

CodebookDequantOp plan_codebook_dequant_op(QuantFormat fmt,
                                           int64_t rows,
                                           int64_t cols,
                                           CodebookTargetBackend backend) {
    const uint32_t bits = quant_codebook_bits(fmt);
    if (bits == 0u) {
        throw std::invalid_argument("plan_codebook_dequant_op: format is not a codebook quant");
    }
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("plan_codebook_dequant_op: rows and cols must be positive");
    }
    const uint64_t ur = static_cast<uint64_t>(rows);
    const uint64_t uc = static_cast<uint64_t>(cols);
    if (ur > std::numeric_limits<size_t>::max() || uc > std::numeric_limits<size_t>::max()) {
        throw std::overflow_error("plan_codebook_dequant_op: dimension exceeds size_t");
    }
    const size_t elems = checked_mul_size(static_cast<size_t>(ur), static_cast<size_t>(uc),
                                          "plan_codebook_dequant_op: weight_elements overflow");
    const size_t f32_bytes = checked_mul_size(elems, sizeof(float),
                                              "plan_codebook_dequant_op: vmem_f32_bytes overflow");
    CodebookDequantOp op;
    op.format = fmt;
    op.index_bits = bits;
    op.select_ops = select_tree_select_count(bits);
    op.block_size = quant_block_size(fmt);
    op.rows = rows;
    op.cols = cols;
    op.backend = backend;
    switch (backend) {
        case CodebookTargetBackend::CLOUD_TPU_SELECT_TREE:
            op.target_primitive = "stablehlo.select_tree";
            break;
        case CodebookTargetBackend::ARM_SME2_LUTI4:
            op.target_primitive = (bits <= 2u) ? "sme2.luti2" : "sme2.luti4";
            break;
        case CodebookTargetBackend::QUALCOMM_HVX_VLUT:
            op.target_primitive = "hvx.vlut";
            break;
        case CodebookTargetBackend::POWERVR_VOLCANIC_SELECT_TREE:
            op.target_primitive = "volcanic.select_tree";
            break;
    }
    op.weight_elements = elems;
    op.vmem_f32_bytes = f32_bytes;
    op.v5e_gather_cliff_zone = (elems <= kV5eGatherCliffMaxElems);
    return op;
}

std::string emit_stablehlo_select_tree_lut(const std::string& idx_ssa,
                                           const std::vector<int64_t>& dims,
                                           const float* table,
                                           uint32_t bits,
                                           const char* label,
                                           int ssa_start,
                                           std::string* out_ssa,
                                           int* next_ssa) {
    if (idx_ssa.empty()) throw std::invalid_argument("emit_stablehlo_select_tree_lut: idx_ssa empty");
    if (!table) throw std::invalid_argument("emit_stablehlo_select_tree_lut: table null");
    if (bits == 0u || bits > 4u) {
        throw std::invalid_argument("emit_stablehlo_select_tree_lut: bits must be 1..4");
    }
    if (ssa_start < 0 || ssa_start > std::numeric_limits<int>::max() - 64) {
        throw std::invalid_argument("emit_stablehlo_select_tree_lut: ssa_start out of range");
    }
    if (dims.empty()) throw std::invalid_argument("emit_stablehlo_select_tree_lut: dims empty");
    size_t elems = 1;
    for (int64_t d : dims) {
        if (d <= 0) throw std::invalid_argument("emit_stablehlo_select_tree_lut: dims must be positive");
        const uint64_t ud = static_cast<uint64_t>(d);
        if (ud > std::numeric_limits<size_t>::max()) {
            throw std::overflow_error("emit_stablehlo_select_tree_lut: dimension exceeds size_t");
        }
        elems = checked_mul_size(elems, static_cast<size_t>(ud),
                                 "emit_stablehlo_select_tree_lut: element count overflow");
    }
    (void)checked_mul_size(elems, sizeof(float), "emit_stablehlo_select_tree_lut: byte extent overflow");
    const std::string ui32_t = tensor_type(dims, "ui32");
    const std::string pred_t = tensor_type(dims, "i1");
    const std::string f32_t = tensor_type(dims, "f32");
    auto body = classic_stream();
    int next = ssa_start;
    auto fresh = [&]() { return "%sel" + std::to_string(next++); };
    const uint32_t n_entries = 1u << bits;
    const uint32_t n_selects = select_tree_select_count(bits);
    body << "    // freetpu#43 branchless VREG select-tree LUT ("
         << (label ? label : "custom") << ", " << bits << "-bit): "
         << n_selects << " selects, 0 gather\n";
    // Bit predicates b0..b_{bits-1} = ((idx >> b) & 1) != 0.
    std::string pred[4];
    const std::string zero = fresh();
    const std::string one = fresh();
    body << "    " << zero << " = stablehlo.constant dense<0> : " << ui32_t << "\n";
    body << "    " << one << " = stablehlo.constant dense<1> : " << ui32_t << "\n";
    for (uint32_t b = 0; b < bits; ++b) {
        std::string shifted = idx_ssa;
        if (b > 0u) {
            const std::string sh = fresh(), shamt = fresh();
            body << "    " << shamt << " = stablehlo.constant dense<" << b << "> : " << ui32_t << "\n";
            body << "    " << sh << " = stablehlo.shift_right_logical " << idx_ssa << ", " << shamt
                 << " : " << ui32_t << "\n";
            shifted = sh;
        }
        const std::string bitv = fresh();
        body << "    " << bitv << " = stablehlo.and " << shifted << ", " << one << " : " << ui32_t << "\n";
        pred[b] = fresh();
        body << "    " << pred[b] << " = stablehlo.compare NE, " << bitv << ", " << zero
             << ", UNSIGNED : (" << ui32_t << ", " << ui32_t << ") -> " << pred_t << "\n";
    }
    // Leaves: 2^bits splat constants, then binary reduction of selects.
    std::vector<std::string> level;
    level.reserve(n_entries);
    for (uint32_t i = 0; i < n_entries; ++i) {
        const std::string c = fresh();
        body << "    " << c << " = stablehlo.constant dense<" << f32_literal(table[i])
             << "> : " << f32_t << "\n";
        level.push_back(c);
    }
    for (uint32_t b = 0; b < bits; ++b) {
        std::vector<std::string> up;
        for (size_t i = 0; i + 1 < level.size(); i += 2) {
            const std::string s = fresh();
            body << "    " << s << " = \"stablehlo.select\"(" << pred[b] << ", " << level[i + 1]
                 << ", " << level[i] << ") : (" << pred_t << ", " << f32_t << ", " << f32_t
                 << ") -> " << f32_t << "\n";
            up.push_back(s);
        }
        level = std::move(up);
    }
    if (out_ssa) *out_ssa = level[0];
    if (next_ssa) *next_ssa = next;
    return body.str();
}

std::string emit_stablehlo_select_tree_lut4(const std::string& idx_ssa,
                                            const std::vector<int64_t>& dims, Codebook4 cb,
                                            int ssa_start, std::string* out_ssa,
                                            int* next_ssa) {
    const auto& table = codebook4_table_f32(cb);
    return emit_stablehlo_select_tree_lut(idx_ssa, dims, table.data(), 4u,
                                          codebook4_name(cb), ssa_start, out_ssa, next_ssa);
}

size_t count_mlir_ops(const std::string& mlir, const std::string& needle) {
    if (needle.empty()) return 0;
    size_t count = 0, pos = 0;
    while ((pos = mlir.find(needle, pos)) != std::string::npos) { ++count; pos += needle.size(); }
    return count;
}

} // namespace freetile
