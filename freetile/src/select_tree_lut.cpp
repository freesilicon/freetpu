// SPDX-License-Identifier: Apache-2.0
#include "freetile/select_tree_lut.hpp"

#include <cstring>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace freetile {

const std::array<int8_t, 16> kValuesIq4Nl = {-127, -104, -83, -65, -49, -35, -22, -10,
                                              1,   13,   25,  38,  53,  69,  89,  113};

namespace {
std::array<float, 16> iq4_table() {
    std::array<float, 16> t{};
    for (size_t i = 0; i < 16; ++i) t[i] = static_cast<float>(kValuesIq4Nl[i]);
    return t;
}
const std::array<float, 16> kIq4 = iq4_table();
// NormalFloat4 codebook (Dettmers et al., QLoRA), float32 values.
const std::array<float, 16> kNf4 = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955618668f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f};
// OCP FP4 E2M1: nibble bits [sign|exp1 exp0|mantissa].
const std::array<float, 16> kFp4 = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

uint16_t load_u16(const void* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline float lut4(uint32_t idx, const float* t, bool tree) {
    return tree ? select_tree4_f32(idx & 0xFu, t) : t[idx & 0xFu];
}
std::ostringstream classic_stream() { std::ostringstream o; o.imbue(std::locale::classic()); return o; }
std::string f32_literal(float v) {
    auto o = classic_stream();
    o << std::scientific << std::setprecision(8) << v;
    return o.str();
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

void dequant_iq4_nl_row(const void* blocks, uint32_t k, float* out, bool tree) {
    if (!blocks || !out) throw std::invalid_argument("dequant_iq4_nl_row: null pointer");
    if (k == 0) return;
    const auto* blks = static_cast<const BlockIq4Nl*>(blocks);
    const float* t = codebook4_table_f32(Codebook4::IQ4_NL).data();
    const uint32_t nb_full = k / 32;
    const uint32_t rem = k % 32;
    for (uint32_t b = 0; b < nb_full; ++b) {
        const float d = fp16_to_f32(load_u16(&blks[b].d));
        float* y = out + b * 32;
        for (uint32_t j = 0; j < 16; ++j) {
            const uint8_t byte = blks[b].qs[j];
            y[j] = d * lut4(byte & 0xFu, t, tree);
            y[j + 16] = d * lut4(byte >> 4, t, tree);
        }
    }
    if (rem) {
        const uint32_t b = nb_full;
        const float d = fp16_to_f32(load_u16(&blks[b].d));
        float* y = out + b * 32;
        const uint32_t take = rem < 16 ? rem : 16;
        for (uint32_t j = 0; j < take; ++j) {
            const uint8_t byte = blks[b].qs[j];
            y[j] = d * lut4(byte & 0xFu, t, tree);
        }
        if (rem > 16) {
            const uint32_t hi = rem - 16;
            for (uint32_t j = 0; j < hi; ++j) {
                const uint8_t byte = blks[b].qs[j];
                y[16 + j] = d * lut4(byte >> 4, t, tree);
            }
        }
    }
}

void dequant_iq4_xs_row(const void* blocks, uint32_t k, float* out, bool tree) {
    if (!blocks || !out) throw std::invalid_argument("dequant_iq4_xs_row: null pointer");
    if (k == 0) return;
    const auto* blks = static_cast<const BlockIq4Xs*>(blocks);
    const float* t = codebook4_table_f32(Codebook4::IQ4_XS).data();
    const uint32_t nsb_full = k / 256;
    const uint32_t rem256 = k % 256;
    for (uint32_t sb = 0; sb < nsb_full; ++sb) {
        const BlockIq4Xs& blk = blks[sb];
        const float d = fp16_to_f32(load_u16(&blk.d));
        const uint16_t scales_h = load_u16(&blk.scales_h);
        const uint8_t* qs = blk.qs;
        float* y = out + sb * 256;
        for (uint32_t ib = 0; ib < 8; ++ib) {
            const int32_t ls = static_cast<int32_t>(
                ((blk.scales_l[ib / 2] >> (4u * (ib & 1u))) & 0x0Fu) |
                (((scales_h >> (2u * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            for (uint32_t j = 0; j < 16; ++j) {
                const uint8_t byte = qs[j];
                y[j] = dl * lut4(byte & 0xFu, t, tree);
                y[j + 16] = dl * lut4(byte >> 4, t, tree);
            }
            y += 32; qs += 16;
        }
    }
    if (rem256) {
        const uint32_t sb = nsb_full;
        const BlockIq4Xs& blk = blks[sb];
        const float d = fp16_to_f32(load_u16(&blk.d));
        const uint16_t scales_h = load_u16(&blk.scales_h);
        const uint8_t* qs = blk.qs;
        float* y = out + sb * 256;
        for (uint32_t ib = 0; ib < 8; ++ib) {
            const uint32_t base = ib * 32;
            if (base >= rem256) break;
            const uint32_t want = rem256 - base < 32 ? rem256 - base : 32;
            const int32_t ls = static_cast<int32_t>(
                ((blk.scales_l[ib / 2] >> (4u * (ib & 1u))) & 0x0Fu) |
                (((scales_h >> (2u * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t* qib = qs + ib * 16;
            if (want <= 16) {
                for (uint32_t j = 0; j < want; ++j) {
                    const uint8_t byte = qib[j];
                    y[j] = dl * lut4(byte & 0xFu, t, tree);
                }
            } else {
                for (uint32_t j = 0; j < 16; ++j) {
                    const uint8_t byte = qib[j];
                    y[j] = dl * lut4(byte & 0xFu, t, tree);
                }
                const uint32_t hi = want - 16;
                for (uint32_t j = 0; j < hi; ++j) {
                    const uint8_t byte = qib[j];
                    y[16 + j] = dl * lut4(byte >> 4, t, tree);
                }
            }
            y += 32;
        }
    }
}

void dequant_codebook4_row(Codebook4 cb, const uint8_t* nibbles, const float* scales32,
                           uint32_t k, float* out, bool tree) {
    if (!nibbles || !scales32 || !out) throw std::invalid_argument("dequant_codebook4_row: null pointer");
    if (k == 0) return;
    const float* t = codebook4_table_f32(cb).data();
    for (uint32_t i = 0; i < k; ++i) {
        const uint8_t byte = nibbles[i / 2];
        const uint32_t idx = (i & 1u) ? (byte >> 4) : (byte & 0xFu);
        out[i] = scales32[i / 32] * lut4(idx, t, tree);
    }
}

void iq4xs_dequant_matmul(const float* a_mk, const void* w_blocks_nk, float* c_mn,
                          uint32_t m, uint32_t k, uint32_t n, bool tree) {
    if (!a_mk || !w_blocks_nk || !c_mn) throw std::invalid_argument("iq4xs_dequant_matmul: null pointer");
    if (m == 0 || n == 0 || k == 0) return;
    if (k % 256 != 0) {
        // Allow non-multiple K but require correct ceil row stride; partial tails are
        // handled by dequant_iq4_xs_row. This keeps the byte layout ceil(K/256)*136.
    }
    const size_t nsb = (static_cast<size_t>(k) + 255u) / 256u;
    const size_t row_bytes = nsb * sizeof(BlockIq4Xs);
    std::vector<float> wrow(k);
    for (uint32_t ni = 0; ni < n; ++ni) {
        dequant_iq4_xs_row(static_cast<const uint8_t*>(w_blocks_nk) + ni * row_bytes, k,
                           wrow.data(), tree);
        for (uint32_t mi = 0; mi < m; ++mi) {
            const float* a = a_mk + static_cast<size_t>(mi) * k;
            float acc = 0.0f;
            for (uint32_t ki = 0; ki < k; ++ki) acc += a[ki] * wrow[ki];
            c_mn[static_cast<size_t>(mi) * n + ni] = acc;
        }
    }
}

std::string emit_stablehlo_select_tree_lut4(const std::string& idx_ssa,
                                            const std::vector<int64_t>& dims, Codebook4 cb,
                                            int ssa_start, std::string* out_ssa) {
    if (dims.empty()) throw std::invalid_argument("emit_stablehlo_select_tree_lut4: dims empty");
    for (int64_t d : dims)
        if (d <= 0) throw std::invalid_argument("emit_stablehlo_select_tree_lut4: dims must be positive");
    const std::string ui32_t = tensor_type(dims, "ui32");
    const std::string pred_t = tensor_type(dims, "i1");
    const std::string f32_t = tensor_type(dims, "f32");
    auto body = classic_stream();
    int next = ssa_start;
    auto fresh = [&]() { return "%sel" + std::to_string(next++); };
    body << "    // freetpu#43 branchless VREG select-tree LUT (" << codebook4_name(cb)
         << "): 15 selects, 0 gather\n";
    // Bit predicates b0..b3 = ((idx >> b) & 1) != 0.
    std::string pred[4];
    const std::string zero = fresh();
    body << "    " << zero << " = stablehlo.constant dense<0> : " << ui32_t << "\n";
    for (int b = 0; b < 4; ++b) {
        std::string bits = idx_ssa;
        if (b > 0) {
            const std::string sh = fresh(), shamt = fresh();
            body << "    " << shamt << " = stablehlo.constant dense<" << b << "> : " << ui32_t << "\n";
            body << "    " << sh << " = stablehlo.shift_right_logical " << idx_ssa << ", " << shamt
                 << " : " << ui32_t << "\n";
            bits = sh;
        }
        const std::string one = fresh(), bitv = fresh();
        body << "    " << one << " = stablehlo.constant dense<1> : " << ui32_t << "\n";
        body << "    " << bitv << " = stablehlo.and " << bits << ", " << one << " : " << ui32_t << "\n";
        pred[b] = fresh();
        body << "    " << pred[b] << " = stablehlo.compare NE, " << bitv << ", " << zero
             << ", UNSIGNED : (" << ui32_t << ", " << ui32_t << ") -> " << pred_t << "\n";
    }
    // Leaves: 16 splat constants, then 8->4->2->1 selects.
    const auto& table = codebook4_table_f32(cb);
    std::vector<std::string> level;
    for (int i = 0; i < 16; ++i) {
        const std::string c = fresh();
        body << "    " << c << " = stablehlo.constant dense<" << f32_literal(table[static_cast<size_t>(i)])
             << "> : " << f32_t << "\n";
        level.push_back(c);
    }
    for (int b = 0; b < 4; ++b) {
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
    return body.str();
}

size_t count_mlir_ops(const std::string& mlir, const std::string& needle) {
    if (needle.empty()) return 0;
    size_t count = 0, pos = 0;
    while ((pos = mlir.find(needle, pos)) != std::string::npos) { ++count; pos += needle.size(); }
    return count;
}

} // namespace freetile
