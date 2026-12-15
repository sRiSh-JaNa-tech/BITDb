#pragma once
// ════════════════════════════════════════════════════════════════════════
// filter_bm25.hpp — Metadata Filter Evaluator & BM25 Lexical Index
// ════════════════════════════════════════════════════════════════════════

#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <cmath>
#include <cctype>
#include <algorithm>

#include "bitdb/types.hpp"

namespace bitdb {

// ── Metadata Comparison & Filter Evaluation ──

inline bool metadata_as_number(const MetadataValue& v, double& out) {
    if (std::holds_alternative<int64_t>(v)) {
        out = static_cast<double>(std::get<int64_t>(v));
        return true;
    }
    if (std::holds_alternative<double>(v)) {
        out = std::get<double>(v);
        return true;
    }
    return false;
}

inline bool metadata_equal(const MetadataValue& a, const MetadataValue& b) {
    if (a.index() == b.index()) {
        return a == b;
    }
    double da = 0.0, db = 0.0;
    if (metadata_as_number(a, da) && metadata_as_number(b, db)) {
        return std::fabs(da - db) < 1e-9;
    }
    return false;
}

inline int metadata_compare(const MetadataValue& a, const MetadataValue& b, bool& comparable) {
    comparable = true;
    double da = 0.0, db = 0.0;
    if (metadata_as_number(a, da) && metadata_as_number(b, db)) {
        if (da < db) return -1;
        if (da > db) return 1;
        return 0;
    }
    if (std::holds_alternative<std::string>(a) && std::holds_alternative<std::string>(b)) {
        const auto& sa = std::get<std::string>(a);
        const auto& sb = std::get<std::string>(b);
        if (sa < sb) return -1;
        if (sa > sb) return 1;
        return 0;
    }
    comparable = false;
    return 0;
}

inline bool evaluate_filter(const FilterExpr& expr, const MetadataMap& meta) {
    switch (expr.op) {
        case FilterOp::AND: {
            for (const auto& c : expr.children) {
                if (!evaluate_filter(c, meta)) return false;
            }
            return true;
        }
        case FilterOp::OR: {
            if (expr.children.empty()) return true;
            for (const auto& c : expr.children) {
                if (evaluate_filter(c, meta)) return true;
            }
            return false;
        }
        case FilterOp::NOT: {
            if (expr.children.empty()) return true;
            return !evaluate_filter(expr.children[0], meta);
        }
        default:
            break;
    }

    auto it = meta.find(expr.field);
    if (it == meta.end()) {
        return expr.op == FilterOp::NE;
    }
    const MetadataValue& actual = it->second;

    switch (expr.op) {
        case FilterOp::EQ: return metadata_equal(actual, expr.value);
        case FilterOp::NE: return !metadata_equal(actual, expr.value);
        case FilterOp::IN_LIST: {
            for (const auto& v : expr.values) {
                if (metadata_equal(actual, v)) return true;
            }
            return false;
        }
        case FilterOp::GT:
        case FilterOp::GTE:
        case FilterOp::LT:
        case FilterOp::LTE: {
            bool ok = false;
            int cmp = metadata_compare(actual, expr.value, ok);
            if (!ok) return false;
            if (expr.op == FilterOp::GT)  return cmp > 0;
            if (expr.op == FilterOp::GTE) return cmp >= 0;
            if (expr.op == FilterOp::LT)  return cmp < 0;
            return cmp <= 0;
        }
        default:
            return false;
    }
}

// ── BM25 Lexical Index (for Hybrid Dense + Sparse/Lexical RRF Search) ──

inline std::vector<std::string> tokenize_text(const std::string& text) {
    std::vector<std::string> tokens;
    std::string cur;
    for (unsigned char c : text) {
        if (std::isalnum(c)) {
            cur.push_back(static_cast<char>(std::tolower(c)));
        } else if (!cur.empty()) {
            if (cur.size() >= 2) tokens.push_back(std::move(cur));
            cur.clear();
        }
    }
    if (cur.size() >= 2) tokens.push_back(std::move(cur));
    return tokens;
}

class BM25Index {
public:
    static constexpr float K1 = 1.5f;
    static constexpr float B  = 0.75f;

    // postings[term] -> map(internal_id -> tf)
    std::unordered_map<std::string, std::unordered_map<uint64_t, uint32_t>> postings;
    std::unordered_map<uint64_t, uint32_t> doc_lengths;
    uint64_t total_tokens = 0;

    void index_doc(uint64_t doc_id, const std::string& text) {
        remove_doc(doc_id);
        if (text.empty()) return;
        auto tokens = tokenize_text(text);
        if (tokens.empty()) return;
        doc_lengths[doc_id] = static_cast<uint32_t>(tokens.size());
        total_tokens += tokens.size();
        for (const auto& t : tokens) {
            postings[t][doc_id]++;
        }
    }

    void remove_doc(uint64_t doc_id) {
        auto it = doc_lengths.find(doc_id);
        if (it == doc_lengths.end()) return;
        total_tokens -= it->second;
        doc_lengths.erase(it);
        // Lazy cleanup in postings on empty or direct erase
        for (auto pit = postings.begin(); pit != postings.end(); ) {
            pit->second.erase(doc_id);
            if (pit->second.empty()) pit = postings.erase(pit);
            else ++pit;
        }
    }

    // Returns (internal_id, bm25_score) sorted descending
    std::vector<std::pair<uint64_t, float>> search(
        const std::string& query,
        const std::unordered_set<uint64_t>* allowed_ids = nullptr,
        uint32_t limit = 100
    ) const {
        if (doc_lengths.empty() || query.empty()) return {};
        auto q_tokens = tokenize_text(query);
        if (q_tokens.empty()) return {};

        const float N = static_cast<float>(doc_lengths.size());
        const float avgdl = std::max(1.0f, static_cast<float>(total_tokens) / N);

        std::unordered_map<uint64_t, float> scores;
        for (const auto& term : q_tokens) {
            auto pit = postings.find(term);
            if (pit == postings.end()) continue;
            float df = static_cast<float>(pit->second.size());
            float idf = std::log((N - df + 0.5f) / (df + 0.5f) + 1.0f);
            for (const auto& [doc_id, tf_u] : pit->second) {
                if (allowed_ids && allowed_ids->find(doc_id) == allowed_ids->end()) continue;
                auto dlit = doc_lengths.find(doc_id);
                if (dlit == doc_lengths.end()) continue;
                float tf = static_cast<float>(tf_u);
                float dl = static_cast<float>(dlit->second);
                float num = tf * (K1 + 1.0f);
                float den = tf + K1 * (1.0f - B + B * (dl / avgdl));
                scores[doc_id] += idf * (num / den);
            }
        }

        std::vector<std::pair<uint64_t, float>> res(scores.begin(), scores.end());
        std::sort(res.begin(), res.end(), [](const auto& a, const auto& b) {
            return a.second > b.second;
        });
        if (res.size() > limit) res.resize(limit);
        return res;
    }
};

} // namespace bitdb
