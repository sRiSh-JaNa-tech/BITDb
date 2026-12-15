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
    if (detail::crc32c_hw_available()) return ~detail::crc32c_hw(crc, bytes, len);
#endif
    return ~detail::crc32c_sw(crc, bytes, len);
}

inline uint32_t crc32c(const void* data, size_t len) {
    return crc32c_update(0u, data, len);
}

} // namespace bitdb
