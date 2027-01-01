"""Extend the frozen A/B/D benchmark with two metadata placement controls."""

import sys
from pathlib import Path

source, output = map(Path, sys.argv[1:])
sys.dont_write_bytecode = True
sys.path.insert(0, str(source))
from generate_decision import insert_once

kernels = (source / "serving_kernels.inc").read_text()
kernels = insert_once(kernels, "    const Tiles* tiles = nullptr;\n",
                      "    const Tiles* tiles = nullptr;\n    bool tile_fields_from_rows = false;\n")
kernels = insert_once(kernels,
    "                const auto* pair = metadata + 16 * slots[i];",
    """                const auto* pair = tile_fields_from_rows
                    ? record(ids[i]) + base.dimension
                    : metadata + 16 * slots[i];""")

benchmark = (source / "serving_decision.cpp").read_text()
benchmark = insert_once(benchmark, "void serving(int argc, char** argv) {", """size_t resident_kib() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmRSS:", 0) == 0) return std::stoull(line.substr(6));
    }
    throw std::runtime_error("missing VmRSS");
}

void serving(int argc, char** argv) {""")
benchmark = insert_once(benchmark, '    const bool full = method == "ime_full_tile_inline";',
    """    const bool codes_only = method == "ime_tile_codes_only";
    const bool same_stride = method == "ime_tile_same_stride";
    const bool full = method == "ime_full_tile_inline" || codes_only || same_stride;""")
benchmark = insert_once(benchmark, "    Tiles tiles(index->hnsw, base, no_nodes, false, true);",
                        "    Tiles tiles(index->hnsw, base, no_nodes, false, !codes_only);")
benchmark = insert_once(benchmark,
    '            load("full.tiles", tiles.payload, n * tiles.tile_bytes / sizeof(Tiles::Chunk));',
    """            load(codes_only ? "codes.tiles" : "full.tiles", tiles.payload,
                 n * tiles.tile_bytes / sizeof(Tiles::Chunk));
            scorer.tile_fields_from_rows = codes_only || same_stride;""")
benchmark = insert_once(benchmark, "        if (!custom) {\n            for (size_t q = first;",
    """        std::cerr << "query_rss_kib=" << resident_kib() << " ef_rss=" << ef << '\\n';
        if (!custom) {
            for (size_t q = first;""")

(output / "serving_kernels.inc").write_text(kernels, encoding="utf-8")
(output / "serving_decision.cpp").write_text(benchmark, encoding="utf-8")
