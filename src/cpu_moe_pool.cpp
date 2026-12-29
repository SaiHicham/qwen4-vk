#include "qwen4/cpu_moe_pool.hpp"
#include "qwen4/quant.hpp"
#include "iq_tables.inl"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace qwen4 {
namespace {

struct SignXorTable {
    alignas(32) uint32_t mask[256][8];
    SignXorTable() {
        for (uint32_t s = 0; s < 256; ++s) {
            for (int j = 0; j < 8; ++j) {
                mask[s][j] = (s & iq_tables::kmask_iq2xs[j]) ? 0x80000000u : 0x00000000u;
            }
        }
    }
};

const SignXorTable& sign_xor_table() {
    static const SignXorTable tbl;
    return tbl;
}

inline uint16_t read_u16_le(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t read_u32_le(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline float hsum_avx2(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

inline __m256 decode_u8x8_signed_avx2(uint64_t grid_u64, uint8_t signs_byte, const SignXorTable& stbl) {
    const __m128i bytes = _mm_cvtsi64_si128(static_cast<int64_t>(grid_u64));
    const __m256i i32 = _mm256_cvtepu8_epi32(bytes);
    const __m256 f8 = _mm256_cvtepi32_ps(i32);
    const __m256 sm = _mm256_load_ps(reinterpret_cast<const float*>(stbl.mask[signs_byte]));
    return _mm256_xor_ps(f8, sm);
}

template <uint32_t K_TOKS>
void dot_iq2_xxs_avx2_n(const uint8_t* row_ptr, const float* const* xs, int64_t n, float* out) {
    const auto& stbl = sign_xor_table();
    const int64_t nb = n >> 8;
    __m256 total[K_TOKS];
    for (uint32_t k = 0; k < K_TOKS; ++k) total[k] = _mm256_setzero_ps();

    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* bp = row_ptr + b * 66;
        const float d = fp16_to_fp32(read_u16_le(bp));
        const uint8_t* qs = bp + 2;
        const int64_t xoff = b << 8;

        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t aux0 = read_u32_le(qs + 8 * ib32 + 0);
            const uint32_t aux1 = read_u32_le(qs + 8 * ib32 + 4);
            const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;

            __m256 sub[K_TOKS];
            for (uint32_t k = 0; k < K_TOKS; ++k) sub[k] = _mm256_setzero_ps();
            for (int l = 0; l < 4; ++l) {
                const uint8_t gidx = static_cast<uint8_t>((aux0 >> (8 * l)) & 0xFFu);
                const uint8_t sgn = iq_tables::ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                const __m256 w8 = decode_u8x8_signed_avx2(iq_tables::iq2xxs_grid[gidx], sgn, stbl);
                const int64_t x_idx = xoff + 32 * ib32 + 8 * l;
                for (uint32_t k = 0; k < K_TOKS; ++k) {
                    sub[k] = _mm256_fmadd_ps(w8, _mm256_loadu_ps(xs[k] + x_idx), sub[k]);
                }
            }
            const __m256 vdb = _mm256_set1_ps(db);
            for (uint32_t k = 0; k < K_TOKS; ++k) {
                total[k] = _mm256_fmadd_ps(sub[k], vdb, total[k]);
            }
        }
    }
    for (uint32_t k = 0; k < K_TOKS; ++k) out[k] = hsum_avx2(total[k]);
}

template <uint32_t K_TOKS>
void dot_iq2_xs_avx2_n(const uint8_t* row_ptr, const float* const* xs, int64_t n, float* out) {
    const auto& stbl = sign_xor_table();
    const int64_t nb = n >> 8;
    __m256 total[K_TOKS];
    for (uint32_t k = 0; k < K_TOKS; ++k) total[k] = _mm256_setzero_ps();

    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* bp = row_ptr + b * 74;
        const float d = fp16_to_fp32(read_u16_le(bp));
        const uint8_t* qs = bp + 2;
        const uint8_t* scales = bp + 66;
        const int64_t xoff = b << 8;

        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const float db0 = d * (0.5f + static_cast<float>(scales[ib32] & 0xF)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(scales[ib32] >> 4)) * 0.25f;
            const int64_t x32 = xoff + 32 * ib32;

            const uint16_t q0 = read_u16_le(qs + 2 * (4 * ib32 + 0));
            const uint16_t q1 = read_u16_le(qs + 2 * (4 * ib32 + 1));
            const __m256 w0 = decode_u8x8_signed_avx2(iq_tables::iq2xs_grid[q0 & 511u], iq_tables::ksigns_iq2xs[q0 >> 9], stbl);
            const __m256 w1 = decode_u8x8_signed_avx2(iq_tables::iq2xs_grid[q1 & 511u], iq_tables::ksigns_iq2xs[q1 >> 9], stbl);
            const __m256 vdb0 = _mm256_set1_ps(db0);
            for (uint32_t k = 0; k < K_TOKS; ++k) {
                __m256 sub0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xs[k] + x32));
                sub0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xs[k] + x32 + 8), sub0);
                total[k] = _mm256_fmadd_ps(sub0, vdb0, total[k]);
            }

            const uint16_t q2 = read_u16_le(qs + 2 * (4 * ib32 + 2));
            const uint16_t q3 = read_u16_le(qs + 2 * (4 * ib32 + 3));
            const __m256 w2 = decode_u8x8_signed_avx2(iq_tables::iq2xs_grid[q2 & 511u], iq_tables::ksigns_iq2xs[q2 >> 9], stbl);
            const __m256 w3 = decode_u8x8_signed_avx2(iq_tables::iq2xs_grid[q3 & 511u], iq_tables::ksigns_iq2xs[q3 >> 9], stbl);
            const __m256 vdb1 = _mm256_set1_ps(db1);
            for (uint32_t k = 0; k < K_TOKS; ++k) {
                __m256 sub1 = _mm256_mul_ps(w2, _mm256_loadu_ps(xs[k] + x32 + 16));
                sub1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xs[k] + x32 + 24), sub1);
                total[k] = _mm256_fmadd_ps(sub1, vdb1, total[k]);
            }
        }
    }
    for (uint32_t k = 0; k < K_TOKS; ++k) out[k] = hsum_avx2(total[k]);
}

template <uint32_t K_TOKS>
void dot_iq2_s_avx2_n(const uint8_t* row_ptr, const float* const* xs, int64_t n, float* out) {
    const auto& stbl = sign_xor_table();
    const int64_t nb = n >> 8;
    __m256 total[K_TOKS];
    for (uint32_t k = 0; k < K_TOKS; ++k) total[k] = _mm256_setzero_ps();

    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* bp = row_ptr + b * 82;
        const float d = fp16_to_fp32(read_u16_le(bp));
        const uint8_t* qs = bp + 2;
        const uint8_t* signs = bp + 34;
        const uint8_t* qh = bp + 66;
        const uint8_t* scales = bp + 74;
        const int64_t xoff = b << 8;

        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const float db0 = d * (0.5f + static_cast<float>(scales[ib32] & 0xF)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(scales[ib32] >> 4)) * 0.25f;
            const int64_t x32 = xoff + 32 * ib32;
            const uint32_t qhb = qh[ib32];

            const uint32_t i0 = qs[0] | ((qhb << 8) & 0x300u);
            const uint32_t i1 = qs[1] | ((qhb << 6) & 0x300u);
            const __m256 w0 = decode_u8x8_signed_avx2(iq_tables::iq2s_grid[i0], signs[0], stbl);
            const __m256 w1 = decode_u8x8_signed_avx2(iq_tables::iq2s_grid[i1], signs[1], stbl);
            const __m256 vdb0 = _mm256_set1_ps(db0);
            for (uint32_t k = 0; k < K_TOKS; ++k) {
                __m256 sub0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xs[k] + x32));
                sub0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xs[k] + x32 + 8), sub0);
                total[k] = _mm256_fmadd_ps(sub0, vdb0, total[k]);
            }

            const uint32_t i2 = qs[2] | ((qhb << 4) & 0x300u);
            const uint32_t i3 = qs[3] | ((qhb << 2) & 0x300u);
            const __m256 w2 = decode_u8x8_signed_avx2(iq_tables::iq2s_grid[i2], signs[2], stbl);
            const __m256 w3 = decode_u8x8_signed_avx2(iq_tables::iq2s_grid[i3], signs[3], stbl);
            const __m256 vdb1 = _mm256_set1_ps(db1);
            for (uint32_t k = 0; k < K_TOKS; ++k) {
                __m256 sub1 = _mm256_mul_ps(w2, _mm256_loadu_ps(xs[k] + x32 + 16));
                sub1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xs[k] + x32 + 24), sub1);
                total[k] = _mm256_fmadd_ps(sub1, vdb1, total[k]);
            }

            qs += 4;
            signs += 4;
        }
    }
    for (uint32_t k = 0; k < K_TOKS; ++k) out[k] = hsum_avx2(total[k]);
}

template <uint32_t K_TOKS>
void dot_iq3_xxs_avx2_n(const uint8_t* row_ptr, const float* const* xs, int64_t n, float* out) {
    const auto& stbl = sign_xor_table();
    const int64_t nb = n >> 8;
    __m256 total[K_TOKS];
    for (uint32_t k = 0; k < K_TOKS; ++k) total[k] = _mm256_setzero_ps();

    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* bp = row_ptr + b * 98;
        const float d = fp16_to_fp32(read_u16_le(bp));
        const uint8_t* qs = bp + 2;
        const uint8_t* ss = bp + 66;
        const int64_t xoff = b << 8;

        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t aux32 = read_u32_le(ss + 4 * ib32);
            const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
            const int64_t x32 = xoff + 32 * ib32;

            __m256 sub[K_TOKS];
            for (uint32_t k = 0; k < K_TOKS; ++k) sub[k] = _mm256_setzero_ps();
            for (int l = 0; l < 4; ++l) {
                const uint8_t sgn = iq_tables::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                const uint64_t g1 = iq_tables::iq3xxs_grid[qs[2 * l + 0]];
                const uint64_t g2 = iq_tables::iq3xxs_grid[qs[2 * l + 1]];
                const __m256 w8 = decode_u8x8_signed_avx2(g1 | (g2 << 32), sgn, stbl);
                const int64_t x_idx = x32 + 8 * l;
                for (uint32_t k = 0; k < K_TOKS; ++k) {
                    sub[k] = _mm256_fmadd_ps(w8, _mm256_loadu_ps(xs[k] + x_idx), sub[k]);
                }
            }
            const __m256 vdb = _mm256_set1_ps(db);
            for (uint32_t k = 0; k < K_TOKS; ++k) {
                total[k] = _mm256_fmadd_ps(sub[k], vdb, total[k]);
            }
            qs += 8;
        }
    }
    for (uint32_t k = 0; k < K_TOKS; ++k) out[k] = hsum_avx2(total[k]);
}

template <uint32_t K_TOKS>
void dot_iq3_s_avx2_n(const uint8_t* row_ptr, const float* const* xs, int64_t n, float* out) {
    const auto& stbl = sign_xor_table();
    const int64_t nb = n >> 8;
    __m256 total[K_TOKS];
    for (uint32_t k = 0; k < K_TOKS; ++k) total[k] = _mm256_setzero_ps();

    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* bp = row_ptr + b * 110;
        const float d = fp16_to_fp32(read_u16_le(bp));
        const uint8_t* qs = bp + 2;
        const uint8_t* qh = bp + 66;
        const uint8_t* signs = bp + 74;
        const uint8_t* scales = bp + 106;
        const int64_t xoff = b << 8;

        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t sc_byte = scales[ib32 >> 1];
            const uint32_t sc4 = (ib32 & 1) ? (sc_byte >> 4) : (sc_byte & 0xFu);
            const float db = d * static_cast<float>(1u + 2u * sc4);
            const uint32_t qhb = qh[ib32];
            const int64_t x32 = xoff + 32 * ib32;

            __m256 sub[K_TOKS];
            for (uint32_t k = 0; k < K_TOKS; ++k) sub[k] = _mm256_setzero_ps();
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx1 = qs[2 * l + 0] | ((qhb << (8 - 2 * l)) & 256u);
                const uint32_t idx2 = qs[2 * l + 1] | ((qhb << (7 - 2 * l)) & 256u);
                const uint64_t g1 = iq_tables::iq3s_grid[idx1];
                const uint64_t g2 = iq_tables::iq3s_grid[idx2];
                const __m256 w8 = decode_u8x8_signed_avx2(g1 | (g2 << 32), signs[l], stbl);
                const int64_t x_idx = x32 + 8 * l;
                for (uint32_t k = 0; k < K_TOKS; ++k) {
                    sub[k] = _mm256_fmadd_ps(w8, _mm256_loadu_ps(xs[k] + x_idx), sub[k]);
                }
            }
            const __m256 vdb = _mm256_set1_ps(db);
            for (uint32_t k = 0; k < K_TOKS; ++k) {
                total[k] = _mm256_fmadd_ps(sub[k], vdb, total[k]);
            }
            qs += 8;
            signs += 4;
        }
    }
    for (uint32_t k = 0; k < K_TOKS; ++k) out[k] = hsum_avx2(total[k]);
}

template <uint32_t K_TOKS>
void dot_iq1_m_avx2_n(const uint8_t* row_ptr, const float* const* xs, int64_t n, float* out) {
    const int64_t nb = n >> 8;
    __m256 total[K_TOKS];
    for (uint32_t k = 0; k < K_TOKS; ++k) total[k] = _mm256_setzero_ps();
    const __m256 v_pos_delta = _mm256_set1_ps(iq_tables::kIq1sDelta);
    const __m256 v_neg_delta = _mm256_set1_ps(-iq_tables::kIq1sDelta);

    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* bp = row_ptr + b * 56;
        const uint8_t* qs = bp;
        const uint8_t* qh = bp + 32;
        const uint8_t* sc_bytes = bp + 48;

        const uint16_t sc0 = read_u16_le(sc_bytes + 0);
        const uint16_t sc1 = read_u16_le(sc_bytes + 2);
        const uint16_t sc2 = read_u16_le(sc_bytes + 4);
        const uint16_t sc3 = read_u16_le(sc_bytes + 6);
        const uint16_t sc[4] = {sc0, sc1, sc2, sc3};
        const uint16_t d_u16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                                                     ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        const float d = fp16_to_fp32(d_u16);
        const int64_t xoff = b << 8;

        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t sc_word = sc[ib >> 1];
            const float dl1 = d * static_cast<float>(2u * ((sc_word >> (6 * (ib & 1) + 0)) & 0x7u) + 1u);
            const float dl2 = d * static_cast<float>(2u * ((sc_word >> (6 * (ib & 1) + 3)) & 0x7u) + 1u);
            const int64_t x32 = xoff + 32 * ib;

            const uint16_t idx0 = static_cast<uint16_t>(qs[0] | ((static_cast<uint32_t>(qh[0]) << 8) & 0x700u));
            const uint16_t idx1 = static_cast<uint16_t>(qs[1] | ((static_cast<uint32_t>(qh[0]) << 4) & 0x700u));
            const uint16_t idx2 = static_cast<uint16_t>(qs[2] | ((static_cast<uint32_t>(qh[1]) << 8) & 0x700u));
            const uint16_t idx3 = static_cast<uint16_t>(qs[3] | ((static_cast<uint32_t>(qh[1]) << 4) & 0x700u));

            auto load_iq1_w = [&](uint16_t idx, bool neg) -> __m256 {
                const __m128i bytes = _mm_cvtsi64_si128(static_cast<int64_t>(iq_tables::iq1s_grid[idx]));
                const __m256 f8 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
                return _mm256_add_ps(f8, neg ? v_neg_delta : v_pos_delta);
            };

            const __m256 w0 = load_iq1_w(idx0, (qh[0] & 0x08u) != 0);
            const __m256 w1 = load_iq1_w(idx1, (qh[0] & 0x80u) != 0);
            const __m256 vdl1 = _mm256_set1_ps(dl1);
            for (uint32_t k = 0; k < K_TOKS; ++k) {
                __m256 sub0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xs[k] + x32 + 0));
                sub0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xs[k] + x32 + 8), sub0);
                total[k] = _mm256_fmadd_ps(sub0, vdl1, total[k]);
            }

            const __m256 w2 = load_iq1_w(idx2, (qh[1] & 0x08u) != 0);
            const __m256 w3 = load_iq1_w(idx3, (qh[1] & 0x80u) != 0);
            const __m256 vdl2 = _mm256_set1_ps(dl2);
            for (uint32_t k = 0; k < K_TOKS; ++k) {
                __m256 sub1 = _mm256_mul_ps(w2, _mm256_loadu_ps(xs[k] + x32 + 16));
                sub1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xs[k] + x32 + 24), sub1);
                total[k] = _mm256_fmadd_ps(sub1, vdl2, total[k]);
            }

            qs += 4;
            qh += 2;
        }
    }
    for (uint32_t k = 0; k < K_TOKS; ++k) out[k] = hsum_avx2(total[k]);
}

template <uint32_t K_TOKS>
void dot_iq_row_avx2_n(GgmlType type, const uint8_t* row_ptr, const float* const* xs, int64_t n, float* out) {
    switch (type) {
        case GgmlType::IQ1_M:   dot_iq1_m_avx2_n<K_TOKS>(row_ptr, xs, n, out); return;
        case GgmlType::IQ2_XXS: dot_iq2_xxs_avx2_n<K_TOKS>(row_ptr, xs, n, out); return;
        case GgmlType::IQ2_XS:  dot_iq2_xs_avx2_n<K_TOKS>(row_ptr, xs, n, out); return;
        case GgmlType::IQ2_S:   dot_iq2_s_avx2_n<K_TOKS>(row_ptr, xs, n, out); return;
        case GgmlType::IQ3_XXS: dot_iq3_xxs_avx2_n<K_TOKS>(row_ptr, xs, n, out); return;
        case GgmlType::IQ3_S:   dot_iq3_s_avx2_n<K_TOKS>(row_ptr, xs, n, out); return;
        default:
            for (uint32_t k = 0; k < K_TOKS; ++k) out[k] = dot_quant_row(type, row_ptr, xs[k], n);
            return;
    }
}

inline void dot_iq_row_avx2_multi(
    GgmlType type, const uint8_t* row_ptr, const float* const* xs, uint32_t k_toks, int64_t n, float* out) {
    switch (k_toks) {
        case 1u: dot_iq_row_avx2_n<1u>(type, row_ptr, xs, n, out); return;
        case 2u: dot_iq_row_avx2_n<2u>(type, row_ptr, xs, n, out); return;
        case 3u: dot_iq_row_avx2_n<3u>(type, row_ptr, xs, n, out); return;
        case 4u: dot_iq_row_avx2_n<4u>(type, row_ptr, xs, n, out); return;
        default:
            for (uint32_t k = 0; k < k_toks; ++k) {
                dot_iq_row_avx2_n<1u>(type, row_ptr, &xs[k], n, &out[k]);
            }
            return;
    }
}

} // namespace

float dot_iq_row_avx2(GgmlType type, const uint8_t* row_ptr, const float* x, int64_t n) {
    float out = 0.0f;
    dot_iq_row_avx2_n<1u>(type, row_ptr, &x, n, &out);
    return out;
}

CpuMoePool::CpuMoePool(uint32_t num_threads)
    : inter_(static_cast<size_t>(kMaxActiveExperts) * kMaxFfn, 0.0f),
      batch_inter_(static_cast<size_t>(kMaxBatchPairs) * kMaxFfn, 0.0f),
      batch_active_toks_(kMaxBatchToks, 0u),
      batch_tok_counts_(kMaxBatchToks, 0u),
      batch_tok_pairs_(static_cast<size_t>(kMaxBatchToks) * kMaxActiveExperts, 0u),
      batch_tok_weights_(static_cast<size_t>(kMaxBatchToks) * kMaxActiveExperts, 0.0f) {
    (void)sign_xor_table(); // initialize 8 KiB LUT before workers spawn
    uint32_t n = num_threads;
    if (n == 0) {
        const uint32_t hw = std::thread::hardware_concurrency();
        n = std::clamp(hw > 0 ? hw : 12u, 1u, 12u);
    }
    num_threads_ = std::max(1u, n);
    workers_.reserve(num_threads_ - 1);
    for (uint32_t w = 1; w < num_threads_; ++w) {
        workers_.emplace_back(&CpuMoePool::worker_loop, this, w);
    }
}

CpuMoePool::~CpuMoePool() {
    {
        std::lock_guard<std::mutex> lk(cv_mu_);
        stop_.store(true, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
}

void CpuMoePool::execute_task_range(uint32_t task_idx, uint32_t /*total_tasks*/) {
    if (job_.phase == 1u) {
        const uint32_t m = task_idx / job_.chunks_per_expert;
        const uint32_t chunk = task_idx % job_.chunks_per_expert;
        const uint32_t row0 = chunk * kGateChunkRows;
        const uint32_t row1 = std::min(row0 + kGateChunkRows, job_.n_ff);

        const uint32_t eid = job_.expert_ids[m];
        const GgmlType gt = job_.w_gate->type;
        const GgmlType ut = job_.w_up->type;
        const uint64_t grb = job_.w_gate->row_bytes();
        const uint64_t urb = job_.w_up->row_bytes();
        const uint8_t* g_base = job_.w_gate->data + static_cast<uint64_t>(eid) * job_.n_ff * grb;
        const uint8_t* u_base = job_.w_up->data   + static_cast<uint64_t>(eid) * job_.n_ff * urb;
        float* dst = inter_.data() + static_cast<size_t>(m) * job_.n_ff;
        const int64_t K = static_cast<int64_t>(job_.w_gate->ne[0]);

        for (uint32_t r = row0; r < row1; ++r) {
            const float g = dot_iq_row_avx2(gt, g_base + static_cast<uint64_t>(r) * grb, job_.x_mixed, K);
            const float u = dot_iq_row_avx2(ut, u_base + static_cast<uint64_t>(r) * urb, job_.x_mixed, K);
            dst[r] = (g / (1.0f + std::exp(-g))) * u;
        }
    } else if (job_.phase == 2u) {
        const uint32_t row0 = task_idx * kDownChunkRows;
        const uint32_t row1 = std::min(row0 + kDownChunkRows, job_.n_embd);

        const GgmlType dt = job_.w_down->type;
        const uint64_t drb = job_.w_down->row_bytes();
        const int64_t K = static_cast<int64_t>(job_.w_down->ne[0]);

        double local_acc[kDownChunkRows] = {};
        const uint32_t count = row1 - row0;

        for (uint32_t m = 0; m < job_.n_experts; ++m) {
            const uint32_t eid = job_.expert_ids[m];
            const double w = static_cast<double>(job_.weights[m]);
            const uint8_t* d_base = job_.w_down->data + static_cast<uint64_t>(eid) * job_.n_embd * drb;
            const float* xm = inter_.data() + static_cast<size_t>(m) * K;
            for (uint32_t j = 0; j < count; ++j) {
                const float ed = dot_iq_row_avx2(dt, d_base + static_cast<uint64_t>(row0 + j) * drb, xm, K);
                local_acc[j] += w * static_cast<double>(ed);
            }
        }
        for (uint32_t j = 0; j < count; ++j) {
            job_.out_sum[row0 + j] = static_cast<float>(local_acc[j]);
        }
    } else if (job_.phase == 3u) {
        const uint32_t g = task_idx / job_.chunks_per_expert;
        const uint32_t chunk = task_idx % job_.chunks_per_expert;
        const uint32_t row0 = chunk * kGateChunkRows;
        const uint32_t row1 = std::min(row0 + kGateChunkRows, job_.n_ff);

        const BatchExpertGroup& grp = batch_groups_[g];
        const uint32_t eid = grp.expert_id;
        const uint32_t p0 = grp.pair_start;
        const uint32_t cnt = grp.pair_count;
        const GgmlType gt = job_.w_gate->type;
        const GgmlType ut = job_.w_up->type;
        const uint64_t grb = job_.w_gate->row_bytes();
        const uint64_t urb = job_.w_up->row_bytes();
        const uint8_t* g_base = job_.w_gate->data + static_cast<uint64_t>(eid) * job_.n_ff * grb;
        const uint8_t* u_base = job_.w_up->data   + static_cast<uint64_t>(eid) * job_.n_ff * urb;
        const int64_t K = static_cast<int64_t>(job_.w_gate->ne[0]);

        const float* xs[4] = {};
        float* dsts[4] = {};
        for (uint32_t k = 0; k < cnt; ++k) {
            const uint32_t tok = job_.pair_tok_ids[p0 + k];
            xs[k] = job_.x_mixed + static_cast<size_t>(tok) * K;
            dsts[k] = batch_inter_.data() + static_cast<size_t>(p0 + k) * job_.n_ff;
        }

        float g_out[4] = {};
        float u_out[4] = {};
        for (uint32_t r = row0; r < row1; ++r) {
            dot_iq_row_avx2_multi(gt, g_base + static_cast<uint64_t>(r) * grb, xs, cnt, K, g_out);
            dot_iq_row_avx2_multi(ut, u_base + static_cast<uint64_t>(r) * urb, xs, cnt, K, u_out);
            for (uint32_t k = 0; k < cnt; ++k) {
                dsts[k][r] = (g_out[k] / (1.0f + std::exp(-g_out[k]))) * u_out[k];
            }
        }
    } else {
        const uint32_t a_idx = task_idx / job_.down_chunks;
        const uint32_t chunk = task_idx % job_.down_chunks;
        const uint32_t row0 = chunk * kDownChunkRows;
        const uint32_t row1 = std::min(row0 + kDownChunkRows, job_.n_embd);
        const uint32_t count = row1 - row0;

        const uint32_t tok = batch_active_toks_[a_idx];
        const uint32_t tok_cnt = batch_tok_counts_[tok];
        const uint32_t base_idx = tok * kMaxActiveExperts;

        const GgmlType dt = job_.w_down->type;
        const uint64_t drb = job_.w_down->row_bytes();
        const int64_t K = static_cast<int64_t>(job_.w_down->ne[0]);

        double local_acc[kDownChunkRows] = {};
        for (uint32_t i = 0; i < tok_cnt; ++i) {
            const uint32_t pid = batch_tok_pairs_[base_idx + i];
            const uint32_t eid = job_.pair_expert_ids[pid];
            const double w = static_cast<double>(batch_tok_weights_[base_idx + i]);
            const uint8_t* d_base = job_.w_down->data + static_cast<uint64_t>(eid) * job_.n_embd * drb;
            const float* xm = batch_inter_.data() + static_cast<size_t>(pid) * K;
            for (uint32_t j = 0; j < count; ++j) {
                const float ed = dot_iq_row_avx2(dt, d_base + static_cast<uint64_t>(row0 + j) * drb, xm, K);
                local_acc[j] += w * static_cast<double>(ed);
            }
        }
        float* dst_tok = job_.out_sum + static_cast<size_t>(tok) * job_.n_embd;
        for (uint32_t j = 0; j < count; ++j) {
            dst_tok[row0 + j] = static_cast<float>(local_acc[j]);
        }
    }
}

void CpuMoePool::worker_loop(uint32_t /*worker_idx*/) {
    uint64_t local_epoch = 0;
    for (;;) {
        // Short spin before parking on condition variable so all layers of a token stay hot.
        uint64_t cur = epoch_.load(std::memory_order_acquire);
        if (cur == local_epoch) {
            for (int s = 0; s < 4096; ++s) {
                _mm_pause();
                cur = epoch_.load(std::memory_order_acquire);
                if (cur != local_epoch) break;
            }
        }
        if (cur == local_epoch) {
            std::unique_lock<std::mutex> lk(cv_mu_);
            cv_.wait(lk, [&] {
                return stop_.load(std::memory_order_acquire) ||
                       epoch_.load(std::memory_order_acquire) != local_epoch;
            });
            cur = epoch_.load(std::memory_order_acquire);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        local_epoch = cur;

        const uint32_t total = job_.total_tasks;
        for (;;) {
            const uint32_t t = next_task_.fetch_add(1, std::memory_order_relaxed);
            if (t >= total) break;
            execute_task_range(t, total);
        }
        done_count_.fetch_add(1, std::memory_order_release);
    }
}

void CpuMoePool::run_parallel(uint32_t total_tasks) {
    if (total_tasks == 0) return;
    if (num_threads_ <= 1) {
        for (uint32_t t = 0; t < total_tasks; ++t) {
            execute_task_range(t, total_tasks);
        }
        return;
    }

    job_.total_tasks = total_tasks;
    next_task_.store(0, std::memory_order_relaxed);
    done_count_.store(0, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lk(cv_mu_);
        epoch_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();

    for (;;) {
        const uint32_t t = next_task_.fetch_add(1, std::memory_order_relaxed);
        if (t >= total_tasks) break;
        execute_task_range(t, total_tasks);
    }

    const uint32_t expected_workers = num_threads_ - 1;
    while (done_count_.load(std::memory_order_acquire) < expected_workers) {
        _mm_pause();
    }
}

void CpuMoePool::run_experts(
    const TensorView& w_gate,
    const TensorView& w_up,
    const TensorView& w_down,
    const uint32_t* expert_ids,
    const float* weights,
    uint32_t n_experts,
    const float* x_mixed,
    float* out_sum) {
    if (n_experts == 0) return;
    if (n_experts > kMaxActiveExperts) {
        throw std::runtime_error("CpuMoePool: n_experts exceeds 8");
    }

    const uint32_t n_ff = static_cast<uint32_t>(w_gate.ne[1]);
    const uint32_t n_embd = static_cast<uint32_t>(w_down.ne[1]);
    if (n_ff > kMaxFfn || n_embd > kMaxEmbd) {
        throw std::runtime_error("CpuMoePool: dimensions exceed static scratch bounds");
    }

    job_.w_gate = &w_gate;
    job_.w_up = &w_up;
    job_.w_down = &w_down;
    job_.expert_ids = expert_ids;
    job_.weights = weights;
    job_.n_experts = n_experts;
    job_.x_mixed = x_mixed;
    job_.out_sum = out_sum;
    job_.n_ff = n_ff;
    job_.n_embd = n_embd;

    job_.phase = 1u;
    job_.chunks_per_expert = (n_ff + kGateChunkRows - 1u) / kGateChunkRows;
    run_parallel(n_experts * job_.chunks_per_expert);

    job_.phase = 2u;
    const uint32_t down_chunks = (n_embd + kDownChunkRows - 1u) / kDownChunkRows;
    run_parallel(down_chunks);
}

void CpuMoePool::run_expert_batch(
    const TensorView& w_gate,
    const TensorView& w_up,
    const TensorView& w_down,
    const uint32_t* pair_expert_ids,
    const uint32_t* pair_tok_ids,
    const float* pair_weights,
    uint32_t n_pairs,
    const float* mixed_batch,
    float* out_batch,
    uint32_t B) {
    if (B > kMaxBatchToks || n_pairs > kMaxBatchPairs) {
        throw std::runtime_error("CpuMoePool::run_expert_batch exceeds static bounds");
    }
    const uint32_t n_ff = static_cast<uint32_t>(w_gate.ne[1]);
    const uint32_t n_embd = static_cast<uint32_t>(w_down.ne[1]);
    if (n_ff > kMaxFfn || n_embd > kMaxEmbd) {
        throw std::runtime_error("CpuMoePool::run_expert_batch dimensions exceed bounds");
    }

    std::memset(out_batch, 0, static_cast<size_t>(B) * n_embd * sizeof(float));
    if (n_pairs == 0 || B == 0) return;

    std::fill_n(batch_tok_counts_.data(), B, 0u);
    uint32_t active_cnt = 0;
    for (uint32_t p = 0; p < n_pairs; ++p) {
        const uint32_t tok = pair_tok_ids[p];
        if (tok >= B) {
            throw std::runtime_error("CpuMoePool::run_expert_batch token index out of range");
        }
        uint32_t& c = batch_tok_counts_[tok];
        if (c == 0u) {
            batch_active_toks_[active_cnt++] = tok;
        }
        if (c >= kMaxActiveExperts) {
            throw std::runtime_error("CpuMoePool::run_expert_batch per-token expert count exceeds 8");
        }
        const uint32_t slot = tok * kMaxActiveExperts + c;
        batch_tok_pairs_[slot] = p;
        batch_tok_weights_[slot] = pair_weights[p];
        ++c;
    }

    batch_groups_.clear();
    uint32_t p_cur = 0;
    while (p_cur < n_pairs) {
        const uint32_t eid = pair_expert_ids[p_cur];
        uint32_t p_end = p_cur + 1u;
        while (p_end < n_pairs && pair_expert_ids[p_end] == eid && (p_end - p_cur) < 4u) {
            ++p_end;
        }
        batch_groups_.push_back({eid, p_cur, p_end - p_cur});
        p_cur = p_end;
    }

    job_.w_gate = &w_gate;
    job_.w_up = &w_up;
    job_.w_down = &w_down;
    job_.pair_expert_ids = pair_expert_ids;
    job_.pair_tok_ids = pair_tok_ids;
    job_.pair_weights = pair_weights;
    job_.n_pairs = n_pairs;
    job_.n_groups = static_cast<uint32_t>(batch_groups_.size());
    job_.x_mixed = mixed_batch;
    job_.out_sum = out_batch;
    job_.n_ff = n_ff;
    job_.n_embd = n_embd;
    job_.batch_active_tok_count = active_cnt;

    job_.phase = 3u;
    job_.chunks_per_expert = (n_ff + kGateChunkRows - 1u) / kGateChunkRows;
    run_parallel(job_.n_groups * job_.chunks_per_expert);

    job_.phase = 4u;
    job_.down_chunks = (n_embd + kDownChunkRows - 1u) / kDownChunkRows;
    run_parallel(active_cnt * job_.down_chunks);
}

} // namespace qwen4
