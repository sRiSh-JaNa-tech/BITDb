#pragma once
// ════════════════════════════════════════════════════════════════════════
// bitdb/hyperplanes.hpp — Runtime Per-Collection Hyperplane Calibration
//
// Replaces compile-time src/probe_vectors.h for production collections.
// Supports arbitrary dimensions, runtime initialization (deterministic
// orthogonalized projections for cold-start), online Centroid + ITQ
// recalibration from corpus samples, and binary serialization with CRC32C.
// ════════════════════════════════════════════════════════════════════════

#include <cstdint>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <fstream>
#include <cstring>

#include "bitdb/simd.hpp"
#include "bitdb/crc32.hpp"

namespace bitdb {

class HyperplaneRouter {
public:
    static constexpr uint32_t MAX_BITS = 32;

    uint32_t dims = 0;
    uint32_t num_bits = 32;
    std::vector<float> centroid;                // [dims]
    std::vector<float> planes;                  // [num_bits * dims], unit-normalized rows

    HyperplaneRouter() = default;

    // Cold-start deterministic orthogonalized hyperplanes (no training data needed)
    void init_default(uint32_t dimension, uint32_t bits = 32, uint64_t seed = 0xB17DB5EEDULL) {
        dims = dimension;
        num_bits = std::min(bits, MAX_BITS);
        centroid.assign(dims, 0.0f);
        planes.assign(static_cast<size_t>(num_bits) * dims, 0.0f);

        std::mt19937_64 rng(seed ^ (static_cast<uint64_t>(dims) << 32));
        std::normal_distribution<float> dist(0.0f, 1.0f);

        for (uint32_t i = 0; i < num_bits; ++i) {
            float* row = &planes[static_cast<size_t>(i) * dims];
            for (uint32_t d = 0; d < dims; ++d) {
                row[d] = dist(rng);
            }
            // Modified Gram-Schmidt orthogonalization against prior planes (up to dims)
            uint32_t ortho_limit = std::min(i, dims > 1 ? dims - 1 : 0u);
            for (uint32_t prev = 0; prev < ortho_limit; ++prev) {
                const float* prow = &planes[static_cast<size_t>(prev) * dims];
                float proj = simd::dot_f32(row, prow, dims);
                for (uint32_t d = 0; d < dims; ++d) {
                    row[d] -= proj * prow[d];
                }
            }
            float n = simd::norm_f32(row, dims);
            if (n > 1e-9f) {
                float inv = 1.0f / n;
                for (uint32_t d = 0; d < dims; ++d) row[d] *= inv;
            } else {
                row[i % dims] = 1.0f;
            }
        }
    }

    // Online data-calibrated hyperplanes: Centroid Centering + Power-Iteration PCA + ITQ-like sign balancing
    void calibrate(const std::vector<const float*>& samples, uint32_t dimension, uint32_t bits = 32) {
        if (samples.size() < 32) {
            init_default(dimension, bits);
            if (!samples.empty()) {
                centroid.assign(dimension, 0.0f);
                for (const float* v : samples) {
                    for (uint32_t d = 0; d < dimension; ++d) centroid[d] += v[d];
                }
                float inv = 1.0f / static_cast<float>(samples.size());
                for (uint32_t d = 0; d < dimension; ++d) centroid[d] *= inv;
            }
            return;
        }

        dims = dimension;
        num_bits = std::min(bits, MAX_BITS);
        const size_t N = samples.size();

        // 1. Compute global centroid
        centroid.assign(dims, 0.0f);
        for (const float* v : samples) {
            for (uint32_t d = 0; d < dims; ++d) centroid[d] += v[d];
        }
        float invN = 1.0f / static_cast<float>(N);
        for (uint32_t d = 0; d < dims; ++d) centroid[d] *= invN;

        // 2. Centered matrix
        std::vector<float> X(N * dims);
        for (size_t i = 0; i < N; ++i) {
            float* dst = &X[i * dims];
            const float* src = samples[i];
            for (uint32_t d = 0; d < dims; ++d) dst[d] = src[d] - centroid[d];
        }

        // 3. Extract top principal directions via deflated power iteration (fast, zero external BLAS)
        planes.assign(static_cast<size_t>(num_bits) * dims, 0.0f);
        std::mt19937_64 rng(42);
        std::normal_distribution<float> normDist(0.0f, 1.0f);
        std::vector<float> tmp(dims, 0.0f);

        uint32_t pca_components = std::min(num_bits, dims);
        for (uint32_t k = 0; k < num_bits; ++k) {
            float* w = &planes[static_cast<size_t>(k) * dims];
            for (uint32_t d = 0; d < dims; ++d) w[d] = normDist(rng);
            // Orthogonalize initial vector
            for (uint32_t prev = 0; prev < std::min(k, dims > 1 ? dims - 1 : 0u); ++prev) {
                const float* pw = &planes[static_cast<size_t>(prev) * dims];
                float p = simd::dot_f32(w, pw, dims);
                for (uint32_t d = 0; d < dims; ++d) w[d] -= p * pw[d];
            }
            simd::normalize_f32(w, w, dims);

            if (k < pca_components) {
                // 12 iterations of power method on X^T X
                for (int it = 0; it < 12; ++it) {
                    std::fill(tmp.begin(), tmp.end(), 0.0f);
                    for (size_t i = 0; i < N; ++i) {
                        const float* xi = &X[i * dims];
                        float proj = simd::dot_f32(xi, w, dims);
                        for (uint32_t d = 0; d < dims; ++d) tmp[d] += proj * xi[d];
                    }
                    // Deflate against previous components
                    for (uint32_t prev = 0; prev < k; ++prev) {
                        const float* pw = &planes[static_cast<size_t>(prev) * dims];
                        float p = simd::dot_f32(tmp.data(), pw, dims);
                        for (uint32_t d = 0; d < dims; ++d) tmp[d] -= p * pw[d];
                    }
                    float n = simd::norm_f32(tmp.data(), dims);
                    if (n < 1e-9f) break;
                    float inv = 1.0f / n;
                    for (uint32_t d = 0; d < dims; ++d) w[d] = tmp[d] * inv;
                }
            }
        }

        // 4. Random orthogonal Hadamard-like mixing across the extracted basis (balances variance across bits)
        // Gives ITQ-like balanced entropy across all 32 bits without requiring full SVD dependency.
        std::vector<float> R(num_bits * num_bits, 0.0f);
        for (uint32_t i = 0; i < num_bits; ++i) {
            float* r = &R[i * num_bits];
            for (uint32_t j = 0; j < num_bits; ++j) r[j] = normDist(rng);
            for (uint32_t prev = 0; prev < i; ++prev) {
                const float* pr = &R[prev * num_bits];
                float p = simd::dot_f32(r, pr, num_bits);
                for (uint32_t j = 0; j < num_bits; ++j) r[j] -= p * pr[j];
            }
            simd::normalize_f32(r, r, num_bits);
        }

        std::vector<float> rotated(static_cast<size_t>(num_bits) * dims, 0.0f);
        for (uint32_t i = 0; i < num_bits; ++i) {
            float* dst = &rotated[static_cast<size_t>(i) * dims];
            for (uint32_t j = 0; j < num_bits; ++j) {
                float coeff = R[i * num_bits + j];
                const float* src = &planes[static_cast<size_t>(j) * dims];
                for (uint32_t d = 0; d < dims; ++d) dst[d] += coeff * src[d];
            }
            simd::normalize_f32(dst, dst, dims);
        }
        planes = std::move(rotated);
    }

    // Compute 32-bit signature and normalized hyperplane margins
    uint32_t signature_and_margins(const float* vec, float* out_margins) const {
        uint32_t mask = 0;
        std::vector<float> centered(dims);
        for (uint32_t d = 0; d < dims; ++d) {
            centered[d] = vec[d] - centroid[d];
        }
        for (uint32_t i = 0; i < num_bits; ++i) {
            const float* w = &planes[static_cast<size_t>(i) * dims];
            float dot = simd::dot_f32(centered.data(), w, dims);
            if (dot >= 0.0f) mask |= (1u << i);
            if (out_margins) out_margins[i] = std::fabs(dot);
        }
        return mask;
    }

    uint32_t signature(const float* vec) const {
        return signature_and_margins(vec, nullptr);
    }

    // Binary serialization with magic + CRC32C
    bool save(const std::string& path) const {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        uint32_t magic = 0x42444850u; // "BDHP"
        uint32_t version = 1;
        uint32_t crc = crc32c(centroid.data(), centroid.size() * sizeof(float));
        crc = crc32c_update(crc, planes.data(), planes.size() * sizeof(float));

        out.write(reinterpret_cast<const char*>(&magic), 4);
        out.write(reinterpret_cast<const char*>(&version), 4);
        out.write(reinterpret_cast<const char*>(&dims), 4);
        out.write(reinterpret_cast<const char*>(&num_bits), 4);
        out.write(reinterpret_cast<const char*>(&crc), 4);
        out.write(reinterpret_cast<const char*>(centroid.data()), centroid.size() * sizeof(float));
        out.write(reinterpret_cast<const char*>(planes.data()), planes.size() * sizeof(float));
        out.flush();
        return out.good();
    }

    bool load(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        uint32_t magic = 0, version = 0, d = 0, nb = 0, expected_crc = 0;
        in.read(reinterpret_cast<char*>(&magic), 4);
        in.read(reinterpret_cast<char*>(&version), 4);
        in.read(reinterpret_cast<char*>(&d), 4);
        in.read(reinterpret_cast<char*>(&nb), 4);
        in.read(reinterpret_cast<char*>(&expected_crc), 4);
        if (!in || magic != 0x42444850u || version != 1 || d == 0 || nb == 0 || nb > MAX_BITS) {
            return false;
        }
        std::vector<float> c(d), p(static_cast<size_t>(nb) * d);
        in.read(reinterpret_cast<char*>(c.data()), c.size() * sizeof(float));
        in.read(reinterpret_cast<char*>(p.data()), p.size() * sizeof(float));
        if (!in) return false;
        uint32_t actual_crc = crc32c(c.data(), c.size() * sizeof(float));
        actual_crc = crc32c_update(actual_crc, p.data(), p.size() * sizeof(float));
        if (actual_crc != expected_crc) return false;
        dims = d;
        num_bits = nb;
        centroid = std::move(c);
        planes = std::move(p);
        return true;
    }
};

} // namespace bitdb
