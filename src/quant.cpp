#include "qwen4/quant.hpp"
#include "iq_tables.inl"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen4 {
namespace {

bool g_ggml_act_quant = false;

void prepare_ggml_activation(GgmlType weight_type, const float* x, float* x_out, int64_t n) {
    if (weight_type == GgmlType::F32 || weight_type == GgmlType::F16) {
        std::memcpy(x_out, x, static_cast<size_t>(n) * sizeof(float));
        return;
    }
    if (weight_type == GgmlType::BF16) {
        for (int64_t i = 0; i < n; ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &x[i], sizeof(u));
            if ((u & 0x7FFFFFFFu) <= 0x7F800000u) {
                u = (u + ((u >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
            }
            std::memcpy(&x_out[i], &u, sizeof(u));
        }
        return;
    }
    if (weight_type == GgmlType::Q8_0 || weight_type == GgmlType::Q4_0 ||
        weight_type == GgmlType::Q5_0 || weight_type == GgmlType::Q5_1 ||
        weight_type == GgmlType::IQ4_NL) {
        for (int64_t b = 0; b < n; b += 32) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                amax = std::max(amax, std::fabs(x[b + j]));
            }
            const float d_f32 = amax / 127.0f;
            const float id = (d_f32 != 0.0f) ? (1.0f / d_f32) : 0.0f;
            const float d_f16 = fp16_to_fp32(fp32_to_fp16(d_f32));
            for (int j = 0; j < 32; ++j) {
                const int q = std::clamp(static_cast<int>(std::lroundf(x[b + j] * id)), -127, 127);
                x_out[b + j] = d_f16 * static_cast<float>(q);
            }
        }
        return;
    }
    // 256-element K/IQ quants use Q8_K activations matching ggml-quants.c quantize_row_q8_K_ref
    for (int64_t b = 0; b < n; b += 256) {
        float max_v = 0.0f;
        float amax = 0.0f;
        for (int j = 0; j < 256; ++j) {
            const float ax = std::fabs(x[b + j]);
            if (ax > amax) {
                amax = ax;
                max_v = x[b + j];
            }
        }
        if (amax == 0.0f) {
            std::fill(x_out + b, x_out + b + 256, 0.0f);
            continue;
        }
        const float iscale = -127.0f / max_v;
        const float d = 1.0f / iscale;
        for (int j = 0; j < 256; ++j) {
            const int q = std::min(127, static_cast<int>(std::lroundf(iscale * x[b + j])));
            x_out[b + j] = d * static_cast<float>(q);
        }
    }
}

inline uint16_t read_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline float bits_to_float(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void dequant_block_q4_0(const uint8_t* b, float* out) {
    const float d = fp16_to_fp32(read_u16(b));
    for (int j = 0; j < 16; ++j) {
        out[j]      = static_cast<float>(static_cast<int>(b[2 + j] & 0xF) - 8) * d;
        out[j + 16] = static_cast<float>(static_cast<int>(b[2 + j] >> 4) - 8) * d;
    }
}

void dequant_block_q5_0(const uint8_t* b, float* out) {
    const float d = fp16_to_fp32(read_u16(b));
    const uint32_t qh = read_u32(b + 2);
    for (int j = 0; j < 16; ++j) {
        const int xh0 = static_cast<int>((qh >> j) & 1u) << 4;
        const int xh1 = static_cast<int>((qh >> (j + 16)) & 1u) << 4;
        const int x0 = (b[6 + j] & 0xF) | xh0;
        const int x1 = (b[6 + j] >> 4) | xh1;
        out[j]      = static_cast<float>(x0 - 16) * d;
        out[j + 16] = static_cast<float>(x1 - 16) * d;
    }
}

void dequant_block_q5_1(const uint8_t* b, float* out) {
    const float d = fp16_to_fp32(read_u16(b));
    const float m = fp16_to_fp32(read_u16(b + 2));
    const uint32_t qh = read_u32(b + 4);
    for (int j = 0; j < 16; ++j) {
        const int xh0 = static_cast<int>((qh >> j) & 1u) << 4;
        const int xh1 = static_cast<int>((qh >> (j + 16)) & 1u) << 4;
        const int x0 = (b[8 + j] & 0xF) | xh0;
        const int x1 = (b[8 + j] >> 4) | xh1;
        out[j]      = static_cast<float>(x0) * d + m;
        out[j + 16] = static_cast<float>(x1) * d + m;
    }
}

void dequant_block_q8_0(const uint8_t* b, float* out) {
    const float d = fp16_to_fp32(read_u16(b));
    for (int j = 0; j < 32; ++j) {
        out[j] = static_cast<float>(static_cast<int8_t>(b[2 + j])) * d;
    }
}

void dequant_block_iq4_nl(const uint8_t* b, float* out) {
    const float d = fp16_to_fp32(read_u16(b));
    for (int j = 0; j < 16; ++j) {
        out[j]      = d * static_cast<float>(iq_tables::kvalues_iq4nl[b[2 + j] & 0xF]);
        out[j + 16] = d * static_cast<float>(iq_tables::kvalues_iq4nl[b[2 + j] >> 4]);
    }
}

void dequant_block_q3_K(const uint8_t* b, float* out) {
    const uint8_t* hmask = b;
    const uint8_t* qs = b + 32;
    const uint8_t* sc = b + 96;
    const float d = fp16_to_fp32(read_u16(b + 108));

    int u[16];
    for (int t = 0; t < 16; ++t) {
        const int low4 = (t < 8) ? (sc[t] & 15) : (sc[t - 8] >> 4);
        const int high2 = (sc[8 + (t & 3)] >> (2 * (t >> 2))) & 3;
        u[t] = low4 + 16 * high2;
    }
    for (int h = 0; h < 2; ++h) {
        for (int s = 0; s < 4; ++s) {
            for (int l = 0; l < 32; ++l) {
                const int e = 128 * h + 32 * s + l;
                const int lo = (qs[32 * h + l] >> (2 * s)) & 3;
                const int hb = (hmask[l] >> (4 * h + s)) & 1;
                const int q = hb ? lo : (lo - 4);
                const float dl = d * static_cast<float>(u[e >> 4] - 32);
                out[e] = dl * static_cast<float>(q);
            }
        }
    }
}

void dequant_block_q4_K(const uint8_t* b, float* out) {
    const float d = fp16_to_fp32(read_u16(b));
    const float dmin = fp16_to_fp32(read_u16(b + 2));
    const uint8_t* scales = b + 4;
    const uint8_t* q = b + 16;

    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc = 0, m = 0;
        get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = dmin * static_cast<float>(m);
        get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * static_cast<float>(sc);
        const float m2 = dmin * static_cast<float>(m);

        for (int l = 0; l < 32; ++l) {
            out[j + l]      = d1 * static_cast<float>(q[l] & 0xF) - m1;
            out[j + 32 + l] = d2 * static_cast<float>(q[l] >> 4)  - m2;
        }
        q += 32;
        is += 2;
    }
}

void dequant_block_q5_K(const uint8_t* b, float* out) {
    const float d = fp16_to_fp32(read_u16(b));
    const float dmin = fp16_to_fp32(read_u16(b + 2));
    const uint8_t* scales = b + 4;
    const uint8_t* qh = b + 16;
    const uint8_t* ql = b + 48;

    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc = 0, m = 0;
        get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = dmin * static_cast<float>(m);
        get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * static_cast<float>(sc);
        const float m2 = dmin * static_cast<float>(m);

        for (int l = 0; l < 32; ++l) {
            const int q0 = (ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0);
            const int q1 = (ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0);
            out[j + l]      = d1 * static_cast<float>(q0) - m1;
            out[j + 32 + l] = d2 * static_cast<float>(q1) - m2;
        }
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

void dequant_block_q6_K(const uint8_t* b, float* out) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
    const float d = fp16_to_fp32(read_u16(b + 208));

    float* y = out;
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = static_cast<int8_t>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = static_cast<int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0]  = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

void dequant_block_iq2_xxs(const uint8_t* b, float* out) {
    const float d = fp16_to_fp32(read_u16(b));
    const uint8_t* qs = b + 2;
    float* y = out;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t aux0 = read_u32(qs + 8 * ib32 + 0);
        const uint32_t aux1 = read_u32(qs + 8 * ib32 + 4);
        const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t grid_idx = static_cast<uint8_t>((aux0 >> (8 * l)) & 0xFFu);
            const uint64_t grid_val = iq_tables::iq2xxs_grid[grid_idx];
            const uint8_t signs = iq_tables::ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
            for (int j = 0; j < 8; ++j) {
                const uint8_t g = static_cast<uint8_t>((grid_val >> (8 * j)) & 0xFFu);
                const float s = (signs & iq_tables::kmask_iq2xs[j]) ? -1.0f : 1.0f;
                y[j] = db * static_cast<float>(g) * s;
            }
            y += 8;
        }
    }
}

void dequant_block_iq2_xs(const uint8_t* b, float* out) {
    const float d = fp16_to_fp32(read_u16(b));
    const uint8_t* qs = b + 2;      // 32 uint16_t = 64 bytes
    const uint8_t* scales = b + 66; // 8 bytes
    float* y = out;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db0 = d * (0.5f + static_cast<float>(scales[ib32] & 0xF)) * 0.25f;
        const float db1 = d * (0.5f + static_cast<float>(scales[ib32] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = read_u16(qs + 2 * (4 * ib32 + l));
            const uint64_t grid_val = iq_tables::iq2xs_grid[q & 511u];
            const uint8_t signs = iq_tables::ksigns_iq2xs[q >> 9];
            const float dl = (l < 2) ? db0 : db1;
            for (int j = 0; j < 8; ++j) {
                const uint8_t g = static_cast<uint8_t>((grid_val >> (8 * j)) & 0xFFu);
                const float s = (signs & iq_tables::kmask_iq2xs[j]) ? -1.0f : 1.0f;
                y[j] = dl * static_cast<float>(g) * s;
            }
            y += 8;
        }
    }
}

void dequant_block_iq2_s(const uint8_t* b, float* out) {
    const float d = fp16_to_fp32(read_u16(b));
    const uint8_t* qs = b + 2;
    const uint8_t* signs = qs + 32;
    const uint8_t* qh = b + 66;
    const uint8_t* scales = b + 74;
    float* y = out;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db0 = d * (0.5f + static_cast<float>(scales[ib32] & 0xF)) * 0.25f;
        const float db1 = d * (0.5f + static_cast<float>(scales[ib32] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? db0 : db1;
            const uint32_t idx = static_cast<uint32_t>(qs[l]) |
                                 ((static_cast<uint32_t>(qh[ib32]) << (8 - 2 * l)) & 0x300u);
            const uint64_t grid_val = iq_tables::iq2s_grid[idx];
            for (int j = 0; j < 8; ++j) {
                const uint8_t g = static_cast<uint8_t>((grid_val >> (8 * j)) & 0xFFu);
                const float s = (signs[l] & iq_tables::kmask_iq2xs[j]) ? -1.0f : 1.0f;
                y[j] = dl * static_cast<float>(g) * s;
            }
            y += 8;
        }
        qs += 4;
        signs += 4;
    }
}

void dequant_block_iq3_xxs(const uint8_t* b, float* out) {
    const float d = fp16_to_fp32(read_u16(b));
    const uint8_t* qs = b + 2;
    const uint8_t* scales_and_signs = qs + 64;
    float* y = out;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t aux32 = read_u32(scales_and_signs + 4 * ib32);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = iq_tables::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            const uint32_t g1 = iq_tables::iq3xxs_grid[qs[2 * l + 0]];
            const uint32_t g2 = iq_tables::iq3xxs_grid[qs[2 * l + 1]];
            for (int j = 0; j < 4; ++j) {
                const uint8_t v1 = static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu);
                const uint8_t v2 = static_cast<uint8_t>((g2 >> (8 * j)) & 0xFFu);
                y[j + 0] = db * static_cast<float>(v1) * ((signs & iq_tables::kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                y[j + 4] = db * static_cast<float>(v2) * ((signs & iq_tables::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
            }
            y += 8;
        }
        qs += 8;
    }
}

void dequant_block_iq3_s(const uint8_t* b, float* out) {
    const float d = fp16_to_fp32(read_u16(b));
    const uint8_t* qs = b + 2;
    const uint8_t* qh = b + 66;
    const uint8_t* signs = b + 74;
    const uint8_t* scales = b + 106;
    float* y = out;
    for (int ib32 = 0; ib32 < 8; ib32 += 2) {
        const float db1 = d * static_cast<float>(1 + 2 * (scales[ib32 / 2] & 0xF));
        const float db2 = d * static_cast<float>(1 + 2 * (scales[ib32 / 2] >> 4));
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx1 = static_cast<uint32_t>(qs[2 * l + 0]) | ((static_cast<uint32_t>(qh[0]) << (8 - 2 * l)) & 256u);
            const uint32_t idx2 = static_cast<uint32_t>(qs[2 * l + 1]) | ((static_cast<uint32_t>(qh[0]) << (7 - 2 * l)) & 256u);
            const uint32_t g1 = iq_tables::iq3s_grid[idx1];
            const uint32_t g2 = iq_tables::iq3s_grid[idx2];
            for (int j = 0; j < 4; ++j) {
                const uint8_t v1 = static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu);
                const uint8_t v2 = static_cast<uint8_t>((g2 >> (8 * j)) & 0xFFu);
                y[j + 0] = db1 * static_cast<float>(v1) * ((signs[l] & iq_tables::kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                y[j + 4] = db1 * static_cast<float>(v2) * ((signs[l] & iq_tables::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
            }
            y += 8;
        }
        qs += 8;
        signs += 4;
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx1 = static_cast<uint32_t>(qs[2 * l + 0]) | ((static_cast<uint32_t>(qh[1]) << (8 - 2 * l)) & 256u);
            const uint32_t idx2 = static_cast<uint32_t>(qs[2 * l + 1]) | ((static_cast<uint32_t>(qh[1]) << (7 - 2 * l)) & 256u);
            const uint32_t g1 = iq_tables::iq3s_grid[idx1];
            const uint32_t g2 = iq_tables::iq3s_grid[idx2];
            for (int j = 0; j < 4; ++j) {
                const uint8_t v1 = static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu);
                const uint8_t v2 = static_cast<uint8_t>((g2 >> (8 * j)) & 0xFFu);
                y[j + 0] = db2 * static_cast<float>(v1) * ((signs[l] & iq_tables::kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                y[j + 4] = db2 * static_cast<float>(v2) * ((signs[l] & iq_tables::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
            }
            y += 8;
        }
        qh += 2;
        qs += 8;
        signs += 4;
    }
}

void dequant_block_iq1_s(const uint8_t* b, float* out) {
    const float d = fp16_to_fp32(read_u16(b));
    const uint8_t* qs = b + 2;
    const uint8_t* qh_bytes = b + 34;
    float* y = out;
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t qh = read_u16(qh_bytes + 2 * ib);
        const float dl = d * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
        const float delta = (qh & 0x8000u) ? -iq_tables::kIq1sDelta : iq_tables::kIq1sDelta;
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = static_cast<uint32_t>(qs[l]) | (((static_cast<uint32_t>(qh) >> (3 * l)) & 7u) << 8);
            const uint64_t grid_val = iq_tables::iq1s_grid[idx];
            for (int j = 0; j < 8; ++j) {
                const int8_t gv = static_cast<int8_t>((grid_val >> (8 * j)) & 0xFFu);
                y[j] = dl * (static_cast<float>(gv) + delta);
            }
            y += 8;
        }
        qs += 4;
    }
}

void dequant_block_iq1_m(const uint8_t* b, float* out) {
    const uint8_t* qs = b;
    const uint8_t* qh = b + 32;
    const uint8_t* sc_bytes = b + 48;

    const uint16_t sc0 = read_u16(sc_bytes + 0);
    const uint16_t sc1 = read_u16(sc_bytes + 2);
    const uint16_t sc2 = read_u16(sc_bytes + 4);
    const uint16_t sc3 = read_u16(sc_bytes + 6);
    const uint16_t sc[4] = {sc0, sc1, sc2, sc3};

    const uint16_t d_u16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                                                 ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
    const float d = fp16_to_fp32(d_u16);

    float* y = out;
    uint16_t idx[4];
    float delta[4];

    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t sc_word = sc[ib / 2];
        const float dl1 = d * static_cast<float>(2 * ((sc_word >> (6 * (ib % 2) + 0)) & 0x7u) + 1);
        const float dl2 = d * static_cast<float>(2 * ((sc_word >> (6 * (ib % 2) + 3)) & 0x7u) + 1);

        idx[0] = static_cast<uint16_t>(qs[0] | ((static_cast<uint32_t>(qh[0]) << 8) & 0x700u));
        idx[1] = static_cast<uint16_t>(qs[1] | ((static_cast<uint32_t>(qh[0]) << 4) & 0x700u));
        idx[2] = static_cast<uint16_t>(qs[2] | ((static_cast<uint32_t>(qh[1]) << 8) & 0x700u));
        idx[3] = static_cast<uint16_t>(qs[3] | ((static_cast<uint32_t>(qh[1]) << 4) & 0x700u));
        delta[0] = (qh[0] & 0x08u) ? -iq_tables::kIq1sDelta : iq_tables::kIq1sDelta;
        delta[1] = (qh[0] & 0x80u) ? -iq_tables::kIq1sDelta : iq_tables::kIq1sDelta;
        delta[2] = (qh[1] & 0x08u) ? -iq_tables::kIq1sDelta : iq_tables::kIq1sDelta;
        delta[3] = (qh[1] & 0x80u) ? -iq_tables::kIq1sDelta : iq_tables::kIq1sDelta;

        for (int l = 0; l < 2; ++l) {
            const uint64_t grid_val = iq_tables::iq1s_grid[idx[l]];
            for (int j = 0; j < 8; ++j) {
                const int8_t gv = static_cast<int8_t>((grid_val >> (8 * j)) & 0xFFu);
                y[j] = dl1 * (static_cast<float>(gv) + delta[l]);
            }
            y += 8;
        }
        for (int l = 2; l < 4; ++l) {
            const uint64_t grid_val = iq_tables::iq1s_grid[idx[l]];
            for (int j = 0; j < 8; ++j) {
                const int8_t gv = static_cast<int8_t>((grid_val >> (8 * j)) & 0xFFu);
                y[j] = dl2 * (static_cast<float>(gv) + delta[l]);
            }
            y += 8;
        }
        qs += 4;
        qh += 2;
    }
}

void dequant_block_iq4_xs(const uint8_t* b, float* out) {
    const float d = fp16_to_fp32(read_u16(b));
    const uint16_t sh = read_u16(b + 2);
    const uint8_t* sl = b + 4;
    const uint8_t* qs = b + 8;

    float* y = out;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[j + 0]  = dl * static_cast<float>(iq_tables::kvalues_iq4nl[qs[j] & 0xF]);
            y[j + 16] = dl * static_cast<float>(iq_tables::kvalues_iq4nl[qs[j] >> 4]);
        }
        y += 32;
        qs += 16;
    }
}

} // namespace

const char* ggml_type_name(GgmlType type) {
    switch (type) {
        case GgmlType::F32:     return "F32";
        case GgmlType::F16:     return "F16";
        case GgmlType::Q4_0:    return "Q4_0";
        case GgmlType::Q4_1:    return "Q4_1";
        case GgmlType::Q5_0:    return "Q5_0";
        case GgmlType::Q5_1:    return "Q5_1";
        case GgmlType::Q8_0:    return "Q8_0";
        case GgmlType::Q8_1:    return "Q8_1";
        case GgmlType::Q2_K:    return "Q2_K";
        case GgmlType::Q3_K:    return "Q3_K";
        case GgmlType::Q4_K:    return "Q4_K";
        case GgmlType::Q5_K:    return "Q5_K";
        case GgmlType::Q6_K:    return "Q6_K";
        case GgmlType::Q8_K:    return "Q8_K";
        case GgmlType::IQ2_XXS: return "IQ2_XXS";
        case GgmlType::IQ2_XS:  return "IQ2_XS";
        case GgmlType::IQ3_XXS: return "IQ3_XXS";
        case GgmlType::IQ1_S:   return "IQ1_S";
        case GgmlType::IQ4_NL:  return "IQ4_NL";
        case GgmlType::IQ3_S:   return "IQ3_S";
        case GgmlType::IQ2_S:   return "IQ2_S";
        case GgmlType::IQ4_XS:  return "IQ4_XS";
        case GgmlType::I8:      return "I8";
        case GgmlType::I16:     return "I16";
        case GgmlType::I32:     return "I32";
        case GgmlType::I64:     return "I64";
        case GgmlType::F64:     return "F64";
        case GgmlType::IQ1_M:   return "IQ1_M";
        case GgmlType::BF16:    return "BF16";
        default:                return "UNKNOWN";
    }
}

uint32_t ggml_block_size(GgmlType type) {
    switch (type) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:
        case GgmlType::I8:
        case GgmlType::I16:
        case GgmlType::I32:
        case GgmlType::I64:
        case GgmlType::F64:     return 1;
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
        case GgmlType::Q8_1:
        case GgmlType::IQ4_NL:  return 32;
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::Q8_K:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ1_S:
        case GgmlType::IQ3_S:
        case GgmlType::IQ2_S:
        case GgmlType::IQ4_XS:
        case GgmlType::IQ1_M:   return 256;
        default:
            throw std::runtime_error("Unknown GGML type ID: " +
                                     std::to_string(static_cast<uint32_t>(type)));
    }
}

uint32_t ggml_type_bytes(GgmlType type) {
    switch (type) {
        case GgmlType::F32:     return 4;
        case GgmlType::F16:     return 2;
        case GgmlType::BF16:    return 2;
        case GgmlType::I8:      return 1;
        case GgmlType::I16:     return 2;
        case GgmlType::I32:     return 4;
        case GgmlType::I64:     return 8;
        case GgmlType::F64:     return 8;
        case GgmlType::Q4_0:    return 18;
        case GgmlType::Q4_1:    return 20;
        case GgmlType::Q5_0:    return 22;
        case GgmlType::Q5_1:    return 24;
        case GgmlType::Q8_0:    return 34;
        case GgmlType::Q8_1:    return 36;
        case GgmlType::Q2_K:    return 84;
        case GgmlType::Q3_K:    return 110;
        case GgmlType::Q4_K:    return 144;
        case GgmlType::Q5_K:    return 176;
        case GgmlType::Q6_K:    return 210;
        case GgmlType::Q8_K:    return 292;
        case GgmlType::IQ2_XXS: return 66;
        case GgmlType::IQ2_XS:  return 74;
        case GgmlType::IQ3_XXS: return 98;
        case GgmlType::IQ1_S:   return 50;
        case GgmlType::IQ4_NL:  return 18;
        case GgmlType::IQ3_S:   return 110;
        case GgmlType::IQ2_S:   return 82;
        case GgmlType::IQ4_XS:  return 136;
        case GgmlType::IQ1_M:   return 56;
        default:
            throw std::runtime_error("Unknown GGML type ID: " +
                                     std::to_string(static_cast<uint32_t>(type)));
    }
}

uint64_t ggml_row_bytes(GgmlType type, uint64_t ne0) {
    const uint32_t bs = ggml_block_size(type);
    const uint32_t tb = ggml_type_bytes(type);
    if (ne0 % bs != 0) {
        throw std::runtime_error("Tensor ne0=" + std::to_string(ne0) +
                                 " is not a multiple of block size " + std::to_string(bs) +
                                 " for type " + ggml_type_name(type));
    }
    return (ne0 / bs) * tb;
}

uint64_t ggml_tensor_bytes(GgmlType type, const uint64_t ne[4], uint32_t n_dims) {
    uint64_t rows = 1;
    for (uint32_t d = 1; d < n_dims; ++d) rows *= ne[d];
    return ggml_row_bytes(type, ne[0]) * rows;
}

bool ggml_type_supported(GgmlType type) {
    switch (type) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:
        case GgmlType::Q4_0:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ1_S:
        case GgmlType::IQ4_NL:
        case GgmlType::IQ3_S:
        case GgmlType::IQ2_S:
        case GgmlType::IQ4_XS:
        case GgmlType::IQ1_M:
            return true;
        default:
            return false;
    }
}

float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp5 = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    if (exp5 == 0x1Fu) return bits_to_float(sign | 0x7F800000u | (man << 13));
    if (exp5 == 0) {
        const float mag = static_cast<float>(man) * bits_to_float(0x33800000u); // 2^-24
        return sign ? -mag : mag;
    }
    return bits_to_float(sign | ((exp5 + 112u) << 23) | (man << 13));
}

uint16_t fp32_to_fp16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs_x = x & 0x7FFFFFFFu;
    if (abs_x >= 0x7F800000u) {
        const uint32_t man = x & 0x7FFFFFu;
        return static_cast<uint16_t>(sign | 0x7C00u | (man ? ((man >> 13) | 1u) : 0u));
    }
    if (abs_x < 0x38800000u) {
        if (abs_x < 0x33000000u) return static_cast<uint16_t>(sign);
        const int shift = 113 - static_cast<int>(abs_x >> 23);
        const uint32_t mant = 0x800000u | (abs_x & 0x7FFFFFu);
        const uint32_t round_bit = 1u << (shift + 12);
        const uint32_t rounded = mant + round_bit - 1u + ((mant >> (shift + 13)) & 1u);
        return static_cast<uint16_t>(sign | (rounded >> (shift + 13)));
    }
    const uint32_t val = (abs_x - 0x38000000u) + 0x00000FFFu + ((abs_x >> 13) & 1u);
    if (val >= 0x47800000u - 0x38000000u) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (val >> 13));
}

float bf16_to_fp32(uint16_t b) {
    return bits_to_float(static_cast<uint32_t>(b) << 16);
}

void dequantize_row(GgmlType type, const uint8_t* src, float* dst, int64_t n) {
    if (n <= 0) return;
    if (type == GgmlType::F32) {
        std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
        return;
    }
    if (type == GgmlType::F16) {
        for (int64_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(read_u16(src + 2 * i));
        return;
    }
    if (type == GgmlType::BF16) {
        for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_fp32(read_u16(src + 2 * i));
        return;
    }

    const uint32_t bs = ggml_block_size(type);
    const uint32_t tb = ggml_type_bytes(type);
    assert(n % bs == 0);
    const int64_t nb = n / bs;

    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* bp = src + b * tb;
        float* yp = dst + b * bs;
        switch (type) {
            case GgmlType::Q4_0:    dequant_block_q4_0(bp, yp); break;
            case GgmlType::Q5_0:    dequant_block_q5_0(bp, yp); break;
            case GgmlType::Q5_1:    dequant_block_q5_1(bp, yp); break;
            case GgmlType::Q8_0:    dequant_block_q8_0(bp, yp); break;
            case GgmlType::IQ4_NL:  dequant_block_iq4_nl(bp, yp); break;
            case GgmlType::Q3_K:    dequant_block_q3_K(bp, yp); break;
            case GgmlType::Q4_K:    dequant_block_q4_K(bp, yp); break;
            case GgmlType::Q5_K:    dequant_block_q5_K(bp, yp); break;
            case GgmlType::Q6_K:    dequant_block_q6_K(bp, yp); break;
            case GgmlType::IQ2_XXS: dequant_block_iq2_xxs(bp, yp); break;
            case GgmlType::IQ2_XS:  dequant_block_iq2_xs(bp, yp); break;
            case GgmlType::IQ2_S:   dequant_block_iq2_s(bp, yp); break;
            case GgmlType::IQ3_XXS: dequant_block_iq3_xxs(bp, yp); break;
            case GgmlType::IQ3_S:   dequant_block_iq3_s(bp, yp); break;
            case GgmlType::IQ1_S:   dequant_block_iq1_s(bp, yp); break;
            case GgmlType::IQ1_M:   dequant_block_iq1_m(bp, yp); break;
            case GgmlType::IQ4_XS:  dequant_block_iq4_xs(bp, yp); break;
            default:
                throw std::runtime_error(std::string("Unsupported dequant type: ") + ggml_type_name(type));
        }
    }
}

float dot_quant_row(GgmlType type, const uint8_t* row_ptr, const float* x, int64_t n) {
    double acc = 0.0;
    if (type == GgmlType::F32) {
        const float* w = reinterpret_cast<const float*>(row_ptr);
        for (int64_t i = 0; i < n; ++i) {
            acc += static_cast<double>(w[i]) * static_cast<double>(x[i]);
        }
        return static_cast<float>(acc);
    }
    if (type == GgmlType::BF16) {
        for (int64_t i = 0; i < n; ++i) {
            acc += static_cast<double>(bf16_to_fp32(read_u16(row_ptr + 2 * i))) * static_cast<double>(x[i]);
        }
        return static_cast<float>(acc);
    }
    if (type == GgmlType::F16) {
        for (int64_t i = 0; i < n; ++i) {
            acc += static_cast<double>(fp16_to_fp32(read_u16(row_ptr + 2 * i))) * static_cast<double>(x[i]);
        }
        return static_cast<float>(acc);
    }

    const uint32_t bs = ggml_block_size(type);
    const uint32_t tb = ggml_type_bytes(type);
    const int64_t nb = n / bs;
    float blk[256];

    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* bp = row_ptr + b * tb;
        switch (type) {
            case GgmlType::Q4_0:    dequant_block_q4_0(bp, blk); break;
            case GgmlType::Q5_0:    dequant_block_q5_0(bp, blk); break;
            case GgmlType::Q5_1:    dequant_block_q5_1(bp, blk); break;
            case GgmlType::Q8_0:    dequant_block_q8_0(bp, blk); break;
            case GgmlType::IQ4_NL:  dequant_block_iq4_nl(bp, blk); break;
            case GgmlType::Q3_K:    dequant_block_q3_K(bp, blk); break;
            case GgmlType::Q4_K:    dequant_block_q4_K(bp, blk); break;
            case GgmlType::Q5_K:    dequant_block_q5_K(bp, blk); break;
            case GgmlType::Q6_K:    dequant_block_q6_K(bp, blk); break;
            case GgmlType::IQ2_XXS: dequant_block_iq2_xxs(bp, blk); break;
            case GgmlType::IQ2_XS:  dequant_block_iq2_xs(bp, blk); break;
            case GgmlType::IQ2_S:   dequant_block_iq2_s(bp, blk); break;
            case GgmlType::IQ3_XXS: dequant_block_iq3_xxs(bp, blk); break;
            case GgmlType::IQ3_S:   dequant_block_iq3_s(bp, blk); break;
            case GgmlType::IQ1_S:   dequant_block_iq1_s(bp, blk); break;
            case GgmlType::IQ1_M:   dequant_block_iq1_m(bp, blk); break;
            case GgmlType::IQ4_XS:  dequant_block_iq4_xs(bp, blk); break;
            default:
                throw std::runtime_error(std::string("Unsupported dot type: ") + ggml_type_name(type));
        }
        const float* xb = x + b * bs;
        for (uint32_t j = 0; j < bs; ++j) {
            acc += static_cast<double>(blk[j]) * static_cast<double>(xb[j]);
        }
    }
    return static_cast<float>(acc);
}

void set_ggml_act_quant(bool enabled) {
    g_ggml_act_quant = enabled;
}

bool ggml_act_quant_enabled() {
    return g_ggml_act_quant;
}

void matvec(const TensorView& w, int64_t row_start, int64_t row_count, const float* x, float* y) {
    const uint64_t rb = w.row_bytes();
    const int64_t ne0 = static_cast<int64_t>(w.ne[0]);
    std::vector<float> x_q;
    const float* x_eff = x;
    if (g_ggml_act_quant && w.type != GgmlType::F32 && w.type != GgmlType::F16) {
        x_q.resize(static_cast<size_t>(ne0));
        prepare_ggml_activation(w.type, x, x_q.data(), ne0);
        x_eff = x_q.data();
    }
    for (int64_t r = 0; r < row_count; ++r) {
        y[r] = dot_quant_row(w.type, w.data + static_cast<uint64_t>(row_start + r) * rb, x_eff, ne0);
    }
}

void matvec_expert(const TensorView& w3d, int64_t expert_id, const float* x, float* y) {
    const uint64_t rb = w3d.row_bytes();
    const int64_t ne0 = static_cast<int64_t>(w3d.ne[0]);
    const int64_t ne1 = static_cast<int64_t>(w3d.ne[1]);
    std::vector<float> x_q;
    const float* x_eff = x;
    if (g_ggml_act_quant && w3d.type != GgmlType::F32 && w3d.type != GgmlType::F16) {
        x_q.resize(static_cast<size_t>(ne0));
        prepare_ggml_activation(w3d.type, x, x_q.data(), ne0);
        x_eff = x_q.data();
    }
    const uint8_t* base = w3d.data + static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(ne1) * rb;
    for (int64_t r = 0; r < ne1; ++r) {
        y[r] = dot_quant_row(w3d.type, base + static_cast<uint64_t>(r) * rb, x_eff, ne0);
    }
}

} // namespace qwen4
