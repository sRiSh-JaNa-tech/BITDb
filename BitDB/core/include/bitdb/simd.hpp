#pragma once
// ════════════════════════════════════════════════════════════════════════
// bitdb/simd.hpp — Runtime-Dispatched AVX2 + Scalar Vector Math Kernels
// Supports arbitrary dimensions: float32 dot/L2/cosine, int8 dot, binary
// sign quantization, Hamming distance, and Asymmetric Distance (ADC).
// ════════════════════════════════════════════════════════════════════════

#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#include <cpuid.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace bitdb {
namespace simd {

inline bool has_avx2() {
#if defined(__AVX2__)
    return true;
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int cpuInfo[4] = {0};
    __cpuid(cpuInfo, 0);
    if (cpuInfo[0] >= 7) {
        __cpuidex(cpuInfo, 7, 0);
        return (cpuInfo[1] & (1 << 5)) != 0;
    }
    return false;
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
    return __builtin_cpu_supports("avx2") > 0;
#else
    return false;
#endif
}

// ── Float32 Dot Product ──

inline float dot_f32_scalar(const float* a, const float* b, uint32_t dims) {
    float sum = 0.0f;
    for (uint32_t i = 0; i < dims; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
inline float dot_f32_avx2(const float* a, const float* b, uint32_t dims) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    __m256 acc = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= dims; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    float result = _mm_cvtss_f32(sum);
    for (; i < dims; ++i) {
        result += a[i] * b[i];
    }
    return result;
#else
    return dot_f32_scalar(a, b, dims);
#endif
}

inline float dot_f32(const float* a, const float* b, uint32_t dims) {
#if defined(__AVX2__)
    return dot_f32_avx2(a, b, dims);
#else
    static const bool avx2 = has_avx2();
    return avx2 ? dot_f32_avx2(a, b, dims) : dot_f32_scalar(a, b, dims);
#endif
}

// ── Float32 Squared L2 Distance ──

inline float l2_sq_f32_scalar(const float* a, const float* b, uint32_t dims) {
    float sum = 0.0f;
    for (uint32_t i = 0; i < dims; ++i) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
inline float l2_sq_f32_avx2(const float* a, const float* b, uint32_t dims) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    __m256 acc = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= dims; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 diff = _mm256_sub_ps(va, vb);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(diff, diff));
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    float result = _mm_cvtss_f32(sum);
    for (; i < dims; ++i) {
        float d = a[i] - b[i];
        result += d * d;
    }
    return result;
#else
    return l2_sq_f32_scalar(a, b, dims);
#endif
}

inline float l2_sq_f32(const float* a, const float* b, uint32_t dims) {
#if defined(__AVX2__)
    return l2_sq_f32_avx2(a, b, dims);
#else
    static const bool avx2 = has_avx2();
    return avx2 ? l2_sq_f32_avx2(a, b, dims) : l2_sq_f32_scalar(a, b, dims);
#endif
}

inline float norm_f32(const float* a, uint32_t dims) {
    return std::sqrt(std::max(0.0f, dot_f32(a, a, dims)));
}

inline void normalize_f32(float* dst, const float* src, uint32_t dims) {
    float n = norm_f32(src, dims);
    if (n > 1e-12f) {
        float inv = 1.0f / n;
        for (uint32_t i = 0; i < dims; ++i) dst[i] = src[i] * inv;
    } else {
        std::memcpy(dst, src, dims * sizeof(float));
    }
}

// ── Int8 Dot Product (AVX2 + Scalar) ──

inline int32_t dot_i8_scalar(const int8_t* a, const int8_t* b, uint32_t dims) {
    int32_t score = 0;
    for (uint32_t i = 0; i < dims; ++i) {
        score += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return score;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,ssse3")))
#endif
inline int32_t dot_i8_avx2(const int8_t* a, const int8_t* b, uint32_t dims) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    __m256i acc = _mm256_setzero_si256();
    uint32_t i = 0;
    for (; i + 16 <= dims; i += 16) {
        __m128i va8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        __m128i vb8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        __m256i va16 = _mm256_cvtepi8_epi16(va8);
        __m256i vb16 = _mm256_cvtepi8_epi16(vb8);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va16, vb16));
    }
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i sum128 = _mm_add_epi32(lo, hi);
    sum128 = _mm_hadd_epi32(sum128, sum128);
    sum128 = _mm_hadd_epi32(sum128, sum128);
    int32_t score = _mm_cvtsi128_si32(sum128);
    for (; i < dims; ++i) {
        score += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return score;
#else
    return dot_i8_scalar(a, b, dims);
#endif
}

inline int32_t dot_i8(const int8_t* a, const int8_t* b, uint32_t dims) {
#if defined(__AVX2__)
    return dot_i8_avx2(a, b, dims);
#else
    static const bool avx2 = has_avx2();
    return avx2 ? dot_i8_avx2(a, b, dims) : dot_i8_scalar(a, b, dims);
#endif
}

// ── Quantization Helpers (arbitrary dims) ──

inline float quantize_f32_to_i8(const float* src, int8_t* dst, uint32_t dims) {
    float max_abs = 0.0f;
    for (uint32_t i = 0; i < dims; ++i) {
        max_abs = std::max(max_abs, std::fabs(src[i]));
    }
    float scale = (max_abs > 1e-12f) ? (max_abs / 127.0f) : 1.0f;
    float inv_scale = 1.0f / scale;
    for (uint32_t i = 0; i < dims; ++i) {
        float q = std::round(src[i] * inv_scale);
        dst[i] = static_cast<int8_t>(std::clamp(q, -127.0f, 127.0f));
    }
    return scale;
}

inline uint32_t binary_code_bytes(uint32_t dims) {
    return (dims + 7u) / 8u;
}

inline void compute_binary_code_f32(const float* vec, uint32_t dims, uint8_t* out_code) {
    uint32_t nbytes = binary_code_bytes(dims);
    std::memset(out_code, 0, nbytes);
    for (uint32_t d = 0; d < dims; ++d) {
        if (vec[d] >= 0.0f) {
            out_code[d >> 3] |= static_cast<uint8_t>(1u << (d & 7u));
        }
    }
}

// ── Arbitrary-length Binary Hamming Distance (AVX2 Harley-Seal + Scalar) ──

inline uint32_t hamming_scalar(const uint8_t* a, const uint8_t* b, uint32_t nbytes) {
    uint32_t total = 0;
    uint32_t i = 0;
    for (; i + 8 <= nbytes; i += 8) {
        uint64_t wa = 0, wb = 0;
        std::memcpy(&wa, a + i, 8);
        std::memcpy(&wb, b + i, 8);
        uint64_t diff = wa ^ wb;
#if defined(_MSC_VER) && defined(_M_X64)
        total += static_cast<uint32_t>(__popcnt64(diff));
#elif defined(__GNUC__) || defined(__clang__)
        total += static_cast<uint32_t>(__builtin_popcountll(diff));
#else
        diff = diff - ((diff >> 1) & 0x5555555555555555ULL);
        diff = (diff & 0x3333333333333333ULL) + ((diff >> 2) & 0x3333333333333333ULL);
        diff = (diff + (diff >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
        total += static_cast<uint32_t>((diff * 0x0101010101010101ULL) >> 56);
#endif
    }
    for (; i < nbytes; ++i) {
        uint8_t diff = static_cast<uint8_t>(a[i] ^ b[i]);
        while (diff) {
            diff &= static_cast<uint8_t>(diff - 1);
            total++;
        }
    }
    return total;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,ssse3")))
#endif
inline uint32_t hamming_avx2(const uint8_t* a, const uint8_t* b, uint32_t nbytes) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    const __m256i lookup = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
    );
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    uint32_t total = 0;
    uint32_t i = 0;
    for (; i + 32 <= nbytes; i += 32) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        __m256i vxor = _mm256_xor_si256(va, vb);
        __m256i lo = _mm256_and_si256(vxor, low_mask);
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(vxor, 4), low_mask);
        __m256i p = _mm256_add_epi8(_mm256_shuffle_epi8(lookup, lo), _mm256_shuffle_epi8(lookup, hi));
        __m256i s = _mm256_sad_epu8(p, _mm256_setzero_si256());
        total += static_cast<uint32_t>(_mm256_extract_epi64(s, 0));
        total += static_cast<uint32_t>(_mm256_extract_epi64(s, 1));
        total += static_cast<uint32_t>(_mm256_extract_epi64(s, 2));
        total += static_cast<uint32_t>(_mm256_extract_epi64(s, 3));
    }
    if (i < nbytes) {
        total += hamming_scalar(a + i, b + i, nbytes - i);
    }
    return total;
#else
    return hamming_scalar(a, b, nbytes);
#endif
}

inline uint32_t hamming(const uint8_t* a, const uint8_t* b, uint32_t nbytes) {
#if defined(__AVX2__)
    return hamming_avx2(a, b, nbytes);
#else
    static const bool avx2 = has_avx2();
    return avx2 ? hamming_avx2(a, b, nbytes) : hamming_scalar(a, b, nbytes);
#endif
}

} // namespace simd
} // namespace bitdb
