#pragma once
// ════════════════════════════════════════════════════════════════════════
// json_mini.hpp — Self-Contained RFC 8259 JSON Parser & Serializer
// Zero external dependencies for BitDB pure C++ core.
// ════════════════════════════════════════════════════════════════════════

#include <string>
#include <vector>
#include <map>
#include <variant>
#include <cctype>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <stdexcept>
#include <sstream>
#include <iomanip>

#include "bitdb/types.hpp"

namespace bitdb {
namespace json {

struct Value;
using Object = std::map<std::string, Value>;
using Array  = std::vector<Value>;

struct Value {
    std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object> data = nullptr;

    bool is_null() const   { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_bool() const   { return std::holds_alternative<bool>(data); }
    bool is_int() const    { return std::holds_alternative<int64_t>(data); }
    bool is_double() const { return std::holds_alternative<double>(data); }
    bool is_number() const { return is_int() || is_double(); }
    bool is_string() const { return std::holds_alternative<std::string>(data); }
    bool is_array() const  { return std::holds_alternative<Array>(data); }
    bool is_object() const { return std::holds_alternative<Object>(data); }

    double as_double() const {
        if (is_double()) return std::get<double>(data);
        if (is_int()) return static_cast<double>(std::get<int64_t>(data));
        return 0.0;
    }
    int64_t as_int() const {
        if (is_int()) return std::get<int64_t>(data);
        if (is_double()) return static_cast<int64_t>(std::get<double>(data));
        return 0;
    }
    bool as_bool() const { return is_bool() ? std::get<bool>(data) : false; }
    const std::string& as_string() const { return std::get<std::string>(data); }
    const Array& as_array() const { return std::get<Array>(data); }
    const Object& as_object() const { return std::get<Object>(data); }
};

inline std::string escape_string(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

class Parser {
    const std::string& src_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < src_.size() && std::isspace(static_cast<unsigned char>(src_[pos_]))) pos_++;
    }

    char peek() {
        skip_ws();
        return pos_ < src_.size() ? src_[pos_] : '\0';
    }

    char get() {
        skip_ws();
        if (pos_ >= src_.size()) throw std::runtime_error("Unexpected end of JSON");
        return src_[pos_++];
    }

    std::string parse_string() {
        if (get() != '"') throw std::runtime_error("Expected '\"'");
        std::string out;
        while (pos_ < src_.size()) {
            char c = src_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= src_.size()) throw std::runtime_error("Invalid escape");
                char e = src_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > src_.size()) throw std::runtime_error("Invalid \\u escape");
                        unsigned int cp = std::stoul(src_.substr(pos_, 4), nullptr, 16);
                        pos_ += 4;
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    Value parse_number() {
        skip_ws();
        size_t start = pos_;
        bool is_float = false;
        if (pos_ < src_.size() && src_[pos_] == '-') pos_++;
        while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) pos_++;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            pos_++;
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) pos_++;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            pos_++;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) pos_++;
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) pos_++;
        }
        std::string token = src_.substr(start, pos_ - start);
        Value v;
        if (is_float) v.data = std::stod(token);
        else v.data = static_cast<int64_t>(std::stoll(token));
        return v;
    }

public:
    explicit Parser(const std::string& src) : src_(src) {}

    Value parse_value() {
        char c = peek();
        if (c == '"') {
            Value v; v.data = parse_string(); return v;
        }
        if (c == '{') {
            get();
            Object obj;
            if (peek() == '}') { get(); Value v; v.data = std::move(obj); return v; }
            while (true) {
                std::string k = parse_string();
                if (get() != ':') throw std::runtime_error("Expected ':'");
                obj[std::move(k)] = parse_value();
                char next = get();
                if (next == '}') break;
                if (next != ',') throw std::runtime_error("Expected ',' or '}'");
            }
            Value v; v.data = std::move(obj); return v;
        }
        if (c == '[') {
            get();
            Array arr;
            if (peek() == ']') { get(); Value v; v.data = std::move(arr); return v; }
            while (true) {
                arr.push_back(parse_value());
                char next = get();
                if (next == ']') break;
                if (next != ',') throw std::runtime_error("Expected ',' or ']'");
            }
            Value v; v.data = std::move(arr); return v;
        }
        if (c == 't' && src_.compare(pos_, 4, "true") == 0) {
            pos_ += 4; Value v; v.data = true; return v;
        }
        if (c == 'f' && src_.compare(pos_, 5, "false") == 0) {
            pos_ += 5; Value v; v.data = false; return v;
        }
        if (c == 'n' && src_.compare(pos_, 4, "null") == 0) {
            pos_ += 4; Value v; v.data = nullptr; return v;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number();
        }
        throw std::runtime_error("Invalid JSON token");
    }
};

inline Value parse(const std::string& s) {
    Parser p(s);
    return p.parse_value();
}

// ── Metadata Conversions ──

inline MetadataValue to_metadata_value(const Value& v) {
    if (v.is_bool()) return v.as_bool();
    if (v.is_int()) return v.as_int();
    if (v.is_double()) return v.as_double();
    if (v.is_string()) return v.as_string();
    return std::monostate{};
}

inline MetadataMap parse_metadata(const std::string& json_str) {
    MetadataMap out;
    if (json_str.empty()) return out;
    Value root = parse(json_str);
    if (!root.is_object()) return out;
    for (const auto& [k, v] : root.as_object()) {
        if (!v.is_null()) out[k] = to_metadata_value(v);
    }
    return out;
}

inline std::string serialize_metadata_value(const MetadataValue& v) {
    if (std::holds_alternative<std::monostate>(v)) return "null";
    if (std::holds_alternative<bool>(v)) return std::get<bool>(v) ? "true" : "false";
    if (std::holds_alternative<int64_t>(v)) return std::to_string(std::get<int64_t>(v));
    if (std::holds_alternative<double>(v)) {
        double d = std::get<double>(v);
        if (!std::isfinite(d)) return "null";
        std::ostringstream oss;
        oss << std::setprecision(12) << d;
        return oss.str();
    }
    return "\"" + escape_string(std::get<std::string>(v)) + "\"";
}

inline std::string serialize_metadata(const MetadataMap& m) {
    std::string out = "{";
    bool first = true;
    for (const auto& [k, v] : m) {
        if (!first) out += ",";
        first = false;
        out += "\"" + escape_string(k) + "\":" + serialize_metadata_value(v);
    }
    out += "}";
    return out;
}

// ── Filter AST Parsing (Chroma / Pinecone Mongo-style JSON filters) ──
// Examples:
//   {"tenant": "acme", "year": {"$gte": 2024}}
//   {"$and": [{"category": {"$in": ["ai", "db"]}}, {"$not": {"archived": true}}]}
inline FilterExpr parse_filter_value(const Value& node) {
    if (!node.is_object()) throw std::runtime_error("Filter must be a JSON object");
    const auto& obj = node.as_object();
    std::vector<FilterExpr> clauses;

    for (const auto& [key, val] : obj) {
        if (key == "$and") {
            if (!val.is_array()) throw std::runtime_error("$and expects array");
            std::vector<FilterExpr> children;
            for (const auto& elem : val.as_array()) children.push_back(parse_filter_value(elem));
            clauses.push_back(FilterExpr::and_all(std::move(children)));
        } else if (key == "$or") {
            if (!val.is_array()) throw std::runtime_error("$or expects array");
            std::vector<FilterExpr> children;
            for (const auto& elem : val.as_array()) children.push_back(parse_filter_value(elem));
            clauses.push_back(FilterExpr::or_any(std::move(children)));
        } else if (key == "$not") {
            clauses.push_back(FilterExpr::not_expr(parse_filter_value(val)));
        } else if (val.is_object()) {
            for (const auto& [op_str, op_val] : val.as_object()) {
                if (op_str == "$eq") clauses.push_back(FilterExpr::eq(key, to_metadata_value(op_val)));
                else if (op_str == "$ne") clauses.push_back(FilterExpr::ne(key, to_metadata_value(op_val)));
                else if (op_str == "$gt") clauses.push_back(FilterExpr::gt(key, to_metadata_value(op_val)));
                else if (op_str == "$gte") clauses.push_back(FilterExpr::gte(key, to_metadata_value(op_val)));
                else if (op_str == "$lt") clauses.push_back(FilterExpr::lt(key, to_metadata_value(op_val)));
                else if (op_str == "$lte") clauses.push_back(FilterExpr::lte(key, to_metadata_value(op_val)));
                else if (op_str == "$in") {
                    if (!op_val.is_array()) throw std::runtime_error("$in expects array");
                    std::vector<MetadataValue> vs;
                    for (const auto& e : op_val.as_array()) vs.push_back(to_metadata_value(e));
                    clauses.push_back(FilterExpr::in_list(key, std::move(vs)));
                } else {
                    throw std::runtime_error("Unsupported filter operator: " + op_str);
                }
            }
        } else {
            clauses.push_back(FilterExpr::eq(key, to_metadata_value(val)));
        }
    }

    if (clauses.empty()) {
        return FilterExpr::and_all({});
    }
    if (clauses.size() == 1) return std::move(clauses[0]);
    return FilterExpr::and_all(std::move(clauses));
}

inline FilterExpr parse_filter(const std::string& filter_json) {
    return parse_filter_value(parse(filter_json));
}

} // namespace json
} // namespace bitdb
