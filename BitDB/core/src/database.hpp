#pragma once
// ════════════════════════════════════════════════════════════════════════
// database.hpp — Multi-Collection Production BitDB Database Manager
// ════════════════════════════════════════════════════════════════════════

#include <string>
#include <vector>
#include <unordered_map>
#include <memory>
#include <shared_mutex>
#include <filesystem>
#include <cctype>

#include "bitdb/types.hpp"
#include "collection.hpp"

namespace bitdb {

inline bool is_valid_collection_name(const std::string& name) {
    if (name.empty() || name.size() > 128) return false;
    for (unsigned char c : name) {
        if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.')) return false;
    }
    if (name == "." || name == ".." || name.find("..") != std::string::npos) return false;
    return true;
}

class Database {
public:
    explicit Database(std::filesystem::path root_dir)
        : root_dir_(std::move(root_dir)) {}

    Status open() {
        std::unique_lock<std::shared_mutex> lk(mu_);
        std::error_code ec;
        std::filesystem::create_directories(root_dir_ / "collections", ec);
        if (ec) return Status::Error(5, "Failed to create database directory");

        // Auto-discover existing persisted collections
        for (const auto& entry : std::filesystem::directory_iterator(root_dir_ / "collections", ec)) {
            if (!entry.is_directory(ec)) continue;
            std::string name = entry.path().filename().string();
            if (!is_valid_collection_name(name)) continue;
            if (!std::filesystem::exists(entry.path() / "manifest.bin")) continue;

            CollectionConfig cfg;
            cfg.name = name;
            auto col = std::make_shared<Collection>(entry.path(), cfg);
            Status st = col->open_or_create(false);
            if (st.ok()) {
                collections_[name] = std::move(col);
            }
        }
        return Status::OK();
    }

    Status create_collection(const CollectionConfig& cfg) {
        if (!is_valid_collection_name(cfg.name)) {
            return Status::Error(1, "Invalid collection name: " + cfg.name);
        }
        if (cfg.dimension == 0 || cfg.dimension > 65536) {
            return Status::Error(1, "Invalid vector dimension");
        }
        std::unique_lock<std::shared_mutex> lk(mu_);
        if (collections_.count(cfg.name)) {
            return Status::Error(3, "Collection already exists: " + cfg.name);
        }
        auto col_dir = root_dir_ / "collections" / cfg.name;
        auto col = std::make_shared<Collection>(col_dir, cfg);
        Status st = col->open_or_create(true);
        if (!st.ok()) return st;
        collections_[cfg.name] = std::move(col);
        return Status::OK();
    }

    Status delete_collection(const std::string& name) {
        std::unique_lock<std::shared_mutex> lk(mu_);
        auto it = collections_.find(name);
        if (it == collections_.end()) {
            return Status::Error(2, "Collection not found: " + name);
        }
        auto dir = it->second->directory();
        collections_.erase(it);
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        return Status::OK();
    }

    std::shared_ptr<Collection> get_collection(const std::string& name) const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        auto it = collections_.find(name);
        return (it != collections_.end()) ? it->second : nullptr;
    }

    std::vector<CollectionStats> list_collections() const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        std::vector<CollectionStats> out;
        out.reserve(collections_.size());
        for (const auto& [name, col] : collections_) {
            out.push_back(col->stats());
        }
        return out;
    }

    Status import_snapshot(const std::string& name, const std::filesystem::path& src_dir) {
        if (!is_valid_collection_name(name)) {
            return Status::Error(1, "Invalid collection name");
        }
        if (!std::filesystem::exists(src_dir / "manifest.bin")) {
            return Status::Error(2, "Invalid snapshot directory (missing manifest.bin)");
        }
        std::unique_lock<std::shared_mutex> lk(mu_);
        auto col_dir = root_dir_ / "collections" / name;
        collections_.erase(name);

        std::error_code ec;
        std::filesystem::remove_all(col_dir, ec);
        std::filesystem::create_directories(col_dir, ec);
        for (const auto& entry : std::filesystem::directory_iterator(src_dir, ec)) {
            if (entry.is_regular_file(ec)) {
                std::filesystem::copy_file(entry.path(), col_dir / entry.path().filename(),
                                           std::filesystem::copy_options::overwrite_existing, ec);
                if (ec) return Status::Error(5, "Failed copying snapshot file");
            }
        }

        CollectionConfig cfg;
        cfg.name = name;
        auto col = std::make_shared<Collection>(col_dir, cfg);
        Status st = col->open_or_create(false);
        if (!st.ok()) return st;
        collections_[name] = std::move(col);
        return Status::OK();
    }

private:
    std::filesystem::path root_dir_;
    mutable std::shared_mutex mu_;
    std::unordered_map<std::string, std::shared_ptr<Collection>> collections_;
};

} // namespace bitdb
