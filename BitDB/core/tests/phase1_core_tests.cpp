#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <filesystem>

#include "bitdb/crc32.hpp"
#include "bitdb/simd.hpp"
#include "bitdb/types.hpp"
#include "bitdb/hyperplanes.hpp"

using namespace bitdb;
namespace fs = std::filesystem;

static int g_passed = 0;
static int g_failed = 0;

#define ASSERT_TRUE(cond, msg) \
    do { \
        if (!(cond)) { \
            std::cerr << "  [FAIL] " << msg << " (line " << __LINE__ << ")\n"; \
            g_failed++; \
            return false; \
        } \
    } while (0)

#define RUN_T(fn) \
    do { \
        std::cout << "[CORE TEST] " << #fn << "...\n"; \
        if (fn()) { std::cout << "  [PASS] " << #fn << "\n"; g_passed++; } \
        else { std::cerr << "  [FAILED] " << #fn << "\n"; } \
    } while (0)

static bool test_crc32c_vectors() {
    ASSERT_TRUE(crc32c("123456789", 9) == 0xE3069283u, "CRC32C check value mismatch");
    uint32_t c = crc32c("1234", 4);
    c = crc32c_update(c, "56789", 5);
    ASSERT_TRUE(c == 0xE3069283u, "Incremental CRC32C mismatch");

    // Hardware and slice-by-8 software paths must agree for every length/offset
    std::mt19937 rng(99);
    std::vector<uint8_t> buf(140000 + 7);
    for (auto& b : buf) b = static_cast<uint8_t>(rng());
    for (size_t off : {0u, 1u, 3u, 7u}) {
        for (size_t len : {0u, 1u, 7u, 8u, 9u, 63u, 64u, 1000u, 3071u, 3072u, 3079u, 4096u, 9999u, 131056u, 139993u}) {
            uint32_t ref = ~bitdb::detail::crc32c_sw(~0u, buf.data() + off, len);
            ASSERT_TRUE(crc32c(buf.data() + off, len) == ref, "CRC32C hardware/software mismatch");
        }
    }
    return true;
}

static bool test_simd_arbitrary_dims() {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);
    std::uniform_int_distribution<int> idist(-127, 127);

    // Test non-multiple-of-8 and standard embedding dims
    for (uint32_t dim : {13u, 64u, 128u, 384u, 768u, 1536u, 3072u}) {
        std::vector<float> a(dim), b(dim);
        std::vector<int8_t> ia(dim), ib(dim);
        for (uint32_t i = 0; i < dim; ++i) {
            a[i] = fdist(rng);
            b[i] = fdist(rng);
            ia[i] = static_cast<int8_t>(idist(rng));
            ib[i] = static_cast<int8_t>(idist(rng));
        }

        float df_dyn = simd::dot_f32(a.data(), b.data(), dim);
        float df_ref = simd::dot_f32_scalar(a.data(), b.data(), dim);
        ASSERT_TRUE(std::fabs(df_dyn - df_ref) <= 1e-4f * std::max(1.0f, std::fabs(df_ref)), "dot_f32 SIMD mismatch");

        float l2_dyn = simd::l2_sq_f32(a.data(), b.data(), dim);
        float l2_ref = simd::l2_sq_f32_scalar(a.data(), b.data(), dim);
        ASSERT_TRUE(std::fabs(l2_dyn - l2_ref) <= 1e-4f * std::max(1.0f, std::fabs(l2_ref)), "l2_sq_f32 SIMD mismatch");

        int32_t di_dyn = simd::dot_i8(ia.data(), ib.data(), dim);
        int32_t di_ref = simd::dot_i8_scalar(ia.data(), ib.data(), dim);
        ASSERT_TRUE(di_dyn == di_ref, "dot_i8 SIMD mismatch");

        uint32_t nbytes = simd::binary_code_bytes(dim);
        std::vector<uint8_t> ca(nbytes), cb(nbytes);
        simd::compute_binary_code_f32(a.data(), dim, ca.data());
        simd::compute_binary_code_f32(b.data(), dim, cb.data());
        uint32_t h_dyn = simd::hamming(ca.data(), cb.data(), nbytes);
        uint32_t h_ref = simd::hamming_scalar(ca.data(), cb.data(), nbytes);
        ASSERT_TRUE(h_dyn == h_ref, "hamming SIMD mismatch");
    }
    return true;
}

static bool test_runtime_hyperplanes_and_serialization() {
    constexpr uint32_t DIM = 128;
    constexpr size_t N = 400;
    std::mt19937 rng(99);
    std::normal_distribution<float> dist(0.5f, 0.25f); // intentionally biased cone

    std::vector<std::vector<float>> vecs(N, std::vector<float>(DIM));
    std::vector<const float*> ptrs;
    for (size_t i = 0; i < N; ++i) {
        for (uint32_t d = 0; d < DIM; ++d) vecs[i][d] = dist(rng);
        simd::normalize_f32(vecs[i].data(), vecs[i].data(), DIM);
        ptrs.push_back(vecs[i].data());
    }

    HyperplaneRouter router;
    router.calibrate(ptrs, DIM, 32);

    // Check balanced bit distribution on biased cone data
    uint32_t bit_ones[32] = {0};
    for (size_t i = 0; i < N; ++i) {
        float margins[32] = {};
        uint32_t sig = router.signature_and_margins(vecs[i].data(), margins);
        for (int b = 0; b < 32; ++b) {
            if ((sig >> b) & 1u) bit_ones[b]++;
            ASSERT_TRUE(!std::isnan(margins[b]) && margins[b] >= 0.0f, "Invalid margin");
        }
    }
    for (int b = 0; b < 32; ++b) {
        double ratio = bit_ones[b] / static_cast<double>(N);
        ASSERT_TRUE(ratio > 0.25 && ratio < 0.75, "Calibrated hyperplane bit severely unbalanced");
    }

    // Save & reload + CRC integrity check
    fs::path tmp = fs::temp_directory_path() / "bitdb_test_hyperplanes.bin";
    ASSERT_TRUE(router.save(tmp.string()), "Failed to save hyperplanes");

    HyperplaneRouter loaded;
    ASSERT_TRUE(loaded.load(tmp.string()), "Failed to load hyperplanes");
    ASSERT_TRUE(loaded.dims == DIM && loaded.num_bits == 32, "Loaded dimensions mismatch");
    ASSERT_TRUE(loaded.signature(vecs[0].data()) == router.signature(vecs[0].data()), "Signature mismatch after reload");

    // Corrupt a byte and verify CRC rejects it
    {
        std::fstream f(tmp, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(32, std::ios::beg);
        char bad = 0x7F;
        f.write(&bad, 1);
    }
    HyperplaneRouter corrupt;
    ASSERT_TRUE(!corrupt.load(tmp.string()), "Corrupted hyperplane file should fail CRC verification");
    fs::remove(tmp);
    return true;
}

int main() {
    std::cout << "==================================================\n";
    std::cout << "  BitDB Phase 1 Pure C++ Core Unit Tests\n";
    std::cout << "==================================================\n";

    RUN_T(test_crc32c_vectors);
    RUN_T(test_simd_arbitrary_dims);
    RUN_T(test_runtime_hyperplanes_and_serialization);

    std::cout << "\nSummary: " << g_passed << " passed, " << g_failed << " failed\n";
    return g_failed == 0 ? 0 : 1;
}
