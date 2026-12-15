#pragma once
// ════════════════════════════════════════════════════════════════════════
// bitdb/crc32.hpp — Pure C++17 CRC32C (Castagnoli) Checksum Utility
//
// Uses the CPU's CRC32C instruction when available (ARMv8 CRC extension,
// x86 SSE4.2), which is ~50x faster than a byte-wise table. Otherwise falls
// back to a slice-by-8 table implementation. All paths give identical results.
// ════════════════════════════════════════════════════════════════════════

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#define BITDB_CRC32C_ARM 1
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#include <nmmintrin.h>
#define BITDB_CRC32C_X86 1
#endif

namespace bitdb {

namespace detail {

constexpr uint32_t kCrc32cPoly = 0x82F63B78u;

constexpr std::array<std::array<uint32_t, 256>, 8> make_crc32c_tables() {
    std::array<std::array<uint32_t, 256>, 8> t{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t crc = i;
        for (int b = 0; b < 8; ++b) crc = (crc & 1u) ? ((crc >> 1) ^ kCrc32cPoly) : (crc >> 1);
        t[0][i] = crc;
    }
    for (uint32_t i = 0; i < 256; ++i) {
        for (int s = 1; s < 8; ++s) t[s][i] = (t[s - 1][i] >> 8) ^ t[0][t[s - 1][i] & 0xFFu];
    }
    return t;
}

inline const std::array<std::array<uint32_t, 256>, 8>& crc32c_tables() {
    static constexpr auto tables = make_crc32c_tables();
    return tables;
}

// Raw (non-inverted) slice-by-8 update.
inline uint32_t crc32c_sw(uint32_t crc, const uint8_t* p, size_t len) {
    const auto& t = crc32c_tables();
    while (len >= 8) {
        uint32_t lo, hi;
        std::memcpy(&lo, p, 4);
        std::memcpy(&hi, p + 4, 4);
        lo ^= crc;  // little-endian load
        crc = t[7][lo & 0xFFu] ^ t[6][(lo >> 8) & 0xFFu] ^ t[5][(lo >> 16) & 0xFFu] ^ t[4][lo >> 24] ^
              t[3][hi & 0xFFu] ^ t[2][(hi >> 8) & 0xFFu] ^ t[1][(hi >> 16) & 0xFFu] ^ t[0][hi >> 24];
        p += 8;
        len -= 8;
    }
    while (len--) crc = t[0][(crc ^ *p++) & 0xFFu] ^ (crc >> 8);
    return crc;
}

// ── CRC combination (GF(2) arithmetic, reflected) ──
// shift(c, n) = crc of c followed by n zero bytes, computed as c * x^(8n) mod P.
// Lets independent lanes be checksummed in parallel and joined afterwards.
inline uint32_t gf2_multmodp(uint32_t a, uint32_t b) {  // a must be non-zero
    uint32_t m = 1u << 31, prod = 0;
    for (;;) {
        if (a & m) {
            prod ^= b;
            if ((a & (m - 1)) == 0) break;
        }
        m >>= 1;
        b = (b & 1u) ? ((b >> 1) ^ kCrc32cPoly) : (b >> 1);
    }
    return prod;
}

inline const std::array<uint32_t, 32>& gf2_x2n_table() {
    static const std::array<uint32_t, 32> t = [] {
        std::array<uint32_t, 32> x{};
        x[0] = 1u << 30;  // x^1
        for (int i = 1; i < 32; ++i) x[i] = gf2_multmodp(x[i - 1], x[i - 1]);
        return x;
    }();
    return t;
}

// x^(n * 2^k) mod P
inline uint32_t gf2_x2nmodp(size_t n, unsigned k) {
    const auto& t = gf2_x2n_table();
    uint32_t prod = 1u << 31;  // x^0
    while (n) {
        if (n & 1) prod = gf2_multmodp(t[k & 31], prod);
        n >>= 1;
        ++k;
    }
    return prod;
}

// Shift operators for a given lane length, cached per thread (block sizes repeat).
inline void crc32c_lane_ops(size_t lane, uint32_t& op1, uint32_t& op2) {
    thread_local size_t cached = 0;
    thread_local uint32_t c1 = 0, c2 = 0;
    if (cached != lane) {
        c1 = gf2_x2nmodp(lane, 3);      // shift by lane bytes
        c2 = gf2_x2nmodp(2 * lane, 3);  // shift by 2 * lane bytes
        cached = lane;
    }
    op1 = c1;
    op2 = c2;
}

constexpr size_t kCrc32cInterleaveMin = 3 * 1024;

#if defined(BITDB_CRC32C_ARM)
inline uint32_t crc32c_hw(uint32_t crc, const uint8_t* p, size_t len) {
    while (len >= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        crc = __crc32cd(crc, v);
        p += 8;
        len -= 8;
    }
    while (len--) crc = __crc32cb(crc, *p++);
    return crc;
}
// Three independent lanes keep the CRC unit busy (1/cycle throughput vs. 3-cycle latency).
inline uint32_t crc32c_hw3(uint32_t crc, const uint8_t* p, size_t len) {
    if (len < kCrc32cInterleaveMin) return crc32c_hw(crc, p, len);
    const size_t lane = (len / 3) & ~static_cast<size_t>(7);
    const uint8_t* a = p;
    const uint8_t* b = p + lane;
    const uint8_t* c = p + 2 * lane;
    uint32_t c0 = crc, c1 = 0, c2 = 0;
    for (size_t i = 0; i < lane; i += 8) {
        uint64_t va, vb, vc;
        std::memcpy(&va, a + i, 8);
        std::memcpy(&vb, b + i, 8);
        std::memcpy(&vc, c + i, 8);
        c0 = __crc32cd(c0, va);
        c1 = __crc32cd(c1, vb);
        c2 = __crc32cd(c2, vc);
    }
    uint32_t op1, op2;
    crc32c_lane_ops(lane, op1, op2);
    uint32_t joined = gf2_multmodp(op2, c0) ^ gf2_multmodp(op1, c1) ^ c2;
    return crc32c_hw(joined, p + 3 * lane, len - 3 * lane);
}
inline bool crc32c_hw_available() { return true; }
#elif defined(BITDB_CRC32C_X86)
__attribute__((target("sse4.2")))
inline uint32_t crc32c_hw(uint32_t crc, const uint8_t* p, size_t len) {
    uint64_t c = crc;
    while (len >= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        c = _mm_crc32_u64(c, v);
        p += 8;
        len -= 8;
    }
    crc = static_cast<uint32_t>(c);
    while (len--) crc = _mm_crc32_u8(crc, *p++);
    return crc;
}
__attribute__((target("sse4.2")))
inline uint32_t crc32c_hw3(uint32_t crc, const uint8_t* p, size_t len) {
    if (len < kCrc32cInterleaveMin) return crc32c_hw(crc, p, len);
    const size_t lane = (len / 3) & ~static_cast<size_t>(7);
    const uint8_t* a = p;
    const uint8_t* b = p + lane;
    const uint8_t* c = p + 2 * lane;
    uint64_t c0 = crc, c1 = 0, c2 = 0;
    for (size_t i = 0; i < lane; i += 8) {
        uint64_t va, vb, vc;
        std::memcpy(&va, a + i, 8);
        std::memcpy(&vb, b + i, 8);
        std::memcpy(&vc, c + i, 8);
        c0 = _mm_crc32_u64(c0, va);
        c1 = _mm_crc32_u64(c1, vb);
        c2 = _mm_crc32_u64(c2, vc);
    }
    uint32_t op1, op2;
    crc32c_lane_ops(lane, op1, op2);
    uint32_t joined = gf2_multmodp(op2, static_cast<uint32_t>(c0)) ^
                      gf2_multmodp(op1, static_cast<uint32_t>(c1)) ^ static_cast<uint32_t>(c2);
    return crc32c_hw(joined, p + 3 * lane, len - 3 * lane);
}
inline bool crc32c_hw_available() {
    static const bool ok = __builtin_cpu_supports("sse4.2");
    return ok;
}
#endif

} // namespace detail

inline uint32_t crc32c_update(uint32_t crc, const void* data, size_t len) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    crc = ~crc;
#if defined(BITDB_CRC32C_ARM) || defined(BITDB_CRC32C_X86)
    if (detail::crc32c_hw_available()) return ~detail::crc32c_hw3(crc, bytes, len);
#endif
    return ~detail::crc32c_sw(crc, bytes, len);
}

inline uint32_t crc32c(const void* data, size_t len) {
    return crc32c_update(0u, data, len);
}

} // namespace bitdb
