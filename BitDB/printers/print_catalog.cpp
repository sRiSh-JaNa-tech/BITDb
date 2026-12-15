#include <iostream>
#include <fstream>
#include <cstdint>
#include <cstring>
#include "../src/PathConfig.h"
#include "../src/StorageFormat.h"

using namespace std;

int main() {
    const string path = PathConfig::getDocCatalogFile().string();
    ifstream f(path, ios::binary);
    if (!f) {
        cerr << "Cannot open " << path << "\n";
        return 1;
    }

    BitDB::CatalogHeader hdr{};
    if (!f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        cerr << "Failed to read catalog header from " << path << "\n";
        return 1;
    }
    cout << "doc_catalog.bin — " << hdr.num_docs << " documents (" << hdr.active_docs << " active)\n\n";
    cout << " ID  | Pages | Chunks | Status    | Filename\n";
    cout << "-----|-------|--------|-----------|" << string(50, '-') << "\n";

    for (uint32_t i = 0; i < hdr.num_docs; ++i) {
        BitDB::DocEntry de{};
        if (!f.read(reinterpret_cast<char*>(&de), sizeof(de))) {
            cerr << "Truncated catalog at entry " << i << "\n";
            return 1;
        }
        de.filename[sizeof(de.filename) - 1] = '\0';
        printf("%4u | %5u | %6u | %-9s | %s\n",
               de.doc_id, de.page_count, de.chunk_count,
               (de.is_deleted ? "DELETED" : "ACTIVE"),
               de.filename);
    }
    return 0;
}
