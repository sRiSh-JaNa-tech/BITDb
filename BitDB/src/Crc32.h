#pragma once
// ════════════════════════════════════════════════════════════════════════
// Crc32.h — IEEE CRC32C (Castagnoli) Checksum Utility
// ════════════════════════════════════════════════════════════════════════

#include <cstdint>
#include <cstddef>
#include <array>

namespace BitDB {

namespace detail {
constexpr std::array<uint32_t, 256> make_crc32c_table() {
    std::array<uint32_t, 256> table{};
    constexpr uint32_t poly = 0x82F63B78u; // Reversed Castagnoli polynomial
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t crc = i;
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 1u) ? ((crc >> 1) ^ poly) : (crc >> 1);
        }
        table[i] = crc;
    }
    return table;
}
} // namespace detail

inline uint32_t crc32c_update(uint32_t crc, const void* data, size_t len) {
    static constexpr auto table = detail::make_crc32c_table();
    const auto* bytes = static_cast<const uint8_t*>(data);
    crc = ~crc;
    for (size_t i = 0; i < len; ++i) {
        crc = table[(crc ^ bytes[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

inline uint32_t crc32c(const void* data, size_t len) {
    return crc32c_update(0u, data, len);
}

} // namespace BitDB
