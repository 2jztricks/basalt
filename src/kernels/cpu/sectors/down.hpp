// MXFP4 x Q8_0. The input belongs to one ReLU-squared row. No predicted masks.
#pragma once
#include <immintrin.h>
#include "planes.hpp"
#include <algorithm>
#include <bit>
namespace basalt::kernels::cpu::sectors {
// Rearrange all nibbles even if an exponent falls outside the fast path. The
// caller can then undo the whole operation without a second copy of the model.
bool arrange(uint8_t* plane) {
    std::unique_ptr<uint8_t[]> tmp(new uint8_t[kPlane]);
    int outside = 0;
    for (int rb = 0; rb < 6; rb++)
        for (int b = 0; b < 128; b++) {
            auto* ex = tmp.get() + rb * 16384 + b * 128;
            auto* dest = tmp.get() + 98304 + rb * 262144 + b * 2048;
            for (int t = 0; t < 64; t++) {
                const int r = 64 * (t / 32) + 32 * (t & 1) + ((t / 2) & 15);
                const auto* p = plane + (rb * 128 + r) * kStride + b * 17;
                const auto* q = p + 16 * kStride;
                ex[r] = *p;
                ex[r + 16] = *q;
                outside |= (unsigned(*p - 48) > 122u) || (unsigned(*q - 48) > 122u);
                for (int j = 0; j < 16; j++) {
                    dest[t + j * 64] = uint8_t((p[j + 1] & 15) | (q[j + 1] << 4));
                    dest[t + j * 64 + 1024] = uint8_t((p[j + 1] >> 4) | (q[j + 1] & 240));
                }
            }
        }
    std::memcpy(plane, tmp.get(), kPlane);
    return !outside;
}

// Decode the nonnegative Q8 row once per expert row. Index the active coordinates by the same
// 32-product block as the file. Accumulate even and odd blocks separately for each quartet.
void prepare(const uint8_t* input, Plan& plan) {
    plan.valid = false;
    const auto zero = _mm256_setzero_si256();
    for (int b = 0; b < 128; b++) {
        const auto* src = input + 34 * b;
        uint16_t hd;
        std::memcpy(&hd, src, sizeof hd);
        if (hd > 0x4400u) return;
        if (!hd) {
            plan.mask[b] = 0;
            continue;
        }
        const auto r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2));
        if (_mm256_movemask_epi8(r)) return;
        plan.mask[b] = ~uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(r, zero)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(plan.x[b]), r);
        plan.adjust[b] = std::bit_cast<uint32_t>(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(hd)))) - (128u << 23);
    }
    plan.valid = true;
}
void apply(const uint8_t* plane, const Plan& plan, float* dst, int lo, int hi) {
    const auto lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    const auto nibble = _mm256_set1_epi8(15);
    for (int r = lo & ~63; r < hi; r += 64) {
        // One 32-byte sector holds two nibbles per byte for all 64 outputs.
        const auto* base = plane + 98304 + (r >> 7) * 262144 + 32 * ((r >> 6) & 1);
        const auto* scales = plane + (r >> 7) * 16384 + (r & 127);
        // Match the canonical CPU dot: first combine the even and odd blocks of each
        // four-byte lane, then reduce those eight sums with strides 4, 2 and 1.
        alignas(64) __m512 sum[16][4];
        for (int j = 0; j < 16; ++j) {
            const uint32_t use = 15u << (4 * (j & 7));
            auto s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
            for (int b = j >> 3; b < 128; b += 2) {
                // Hint only active coordinates in the next block of this dot lane.
                if (b + 2 < 128) {
                    const auto* next = base + (b + 2) * 2048;
                    for (unsigned bits = plan.mask[b + 2] & use; bits; bits &= bits - 1)
                        _mm_prefetch(reinterpret_cast<const char*>(next + 64 * std::countr_zero(bits)), _MM_HINT_T0);
                }
                unsigned active = plan.mask[b] & use;
                if (!active) continue;
                auto low = _mm512_setzero_si512(), high = low;
                const auto* group = base + b * 2048;
                // 4 * 127 * 12 = 6096. Neither the signed product nor the partial sum can overflow.
                do {
                    const unsigned k = std::countr_zero(active);
                    const auto w = _mm256_load_si256(reinterpret_cast<const __m256i*>(group + 64 * k));
                    const auto x = _mm512_set1_epi16(short(plan.x[b][k]));
                    const auto a = _mm256_shuffle_epi8(lut, _mm256_and_si256(w, nibble));
                    const auto d = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(w, 4), nibble));
                    low = _mm512_add_epi16(low, _mm512_mullo_epi16(x, _mm512_cvtepi8_epi16(a)));
                    high = _mm512_add_epi16(high, _mm512_mullo_epi16(x, _mm512_cvtepi8_epi16(d)));
                    active &= active - 1;
                } while (active);
                const auto adj = _mm512_set1_epi32((int)plan.adjust[b]);
                const auto* ex = reinterpret_cast<const __m128i*>(scales + b * 128);
                const auto scale = [&](int i) {
                    return _mm512_castsi512_ps(
                        _mm512_add_epi32(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128(ex + i)), 23), adj));
                };
                const auto a0 = _mm512_srai_epi32(_mm512_slli_epi32(low, 16), 16);
                const auto a1 = _mm512_srai_epi32(_mm512_slli_epi32(high, 16), 16);
                s0 = _mm512_fmadd_ps(scale(0), _mm512_cvtepi32_ps(a0), s0);
                s1 = _mm512_fmadd_ps(scale(1), _mm512_cvtepi32_ps(a1), s1);
                s2 = _mm512_fmadd_ps(scale(2), _mm512_cvtepi32_ps(_mm512_srai_epi32(low, 16)), s2);
                s3 = _mm512_fmadd_ps(scale(3), _mm512_cvtepi32_ps(_mm512_srai_epi32(high, 16)), s3);
            }
            sum[j][0] = s0;
            sum[j][1] = s1;
            sum[j][2] = s2;
            sum[j][3] = s3;
        }
        for (int d = 8; d; d >>= 1)
            for (int j = 0; j < d; j++)
                for (int q = 0; q < 4; q++) sum[j][q] = _mm512_add_ps(sum[j][q], sum[j + d][q]);
        if (r >= lo && r + 64 <= hi) {
            for (int q = 0; q < 4; q++) _mm512_storeu_ps(dst + r + 16 * q, sum[0][q]);
        } else {
            alignas(64) float row[64];
            for (int q = 0; q < 4; q++) _mm512_store_ps(row + 16 * q, sum[0][q]);
            const int a = std::max(r, lo), z = std::min(hi, r + 64);
            std::memcpy(dst + a, row + (a - r), (z - a) * sizeof(float));
        }
    }
}
} // namespace basalt::kernels::cpu::sectors
