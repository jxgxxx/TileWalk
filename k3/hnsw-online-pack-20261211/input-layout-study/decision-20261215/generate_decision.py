import argparse
from pathlib import Path


def insert_once(text, marker, replacement):
    if text.count(marker) != 1:
        raise ValueError(f"Expected one match for {marker!r}, found {text.count(marker)}")
    return text.replace(marker, replacement, 1)


def kernels(source):
    result = source.split("\nint main(", 1)[0] + "\n"
    result = insert_once(result, "    const Tiles* tiles = nullptr;\n",
                         "    const Tiles* tiles = nullptr;\n    const int8_t* neighborhood_rows = nullptr;\n")
    return insert_once(result, """        if (pack || tile == nullptr) {
            const bool reordered""", """        if (neighborhood_rows != nullptr) {
            const size_t row_bytes = base.dimension + 16;
            const auto* block = neighborhood_rows + size_t(node) * kMaxNeighbors * row_bytes;
            for (size_t i = 0; i < count; ++i) {
                rows[i] = block + slots[i] * row_bytes;
            }
        } else if (pack || tile == nullptr) {
            const bool reordered""")


def benchmark(source):
    result = insert_once(source, "void prepare(char** argv) {", """void prepare_decision_assets(char** argv) {
    const size_t dim = parse_unsigned(argv[2]), start = parse_unsigned(argv[6]);
    const fs::path assets = argv[5];
    const double begin = ns();
    auto index = read_graph(argv[3], dim);
    auto* flat = dynamic_cast<faiss::IndexFlat*>(index->storage);
    require(flat != nullptr, "expected FP32 storage");
    const auto inputs = float_queries(argv[4], dim, start, kCalibration + kHeldout);
    std::vector<float> distances((kCalibration + kHeldout) * kTop);
    std::vector<faiss::idx_t> truth(distances.size());
    flat->search(kCalibration + kHeldout, inputs.data(), kTop, distances.data(), truth.data());
    require(std::all_of(truth.begin(), truth.end(), [&](auto id) { return id >= 0 && id < index->ntotal; }),
            "invalid exact nearest neighbor");
    write_array(assets / "truth.ids", truth);
    const double truth_done = ns();
    delete index->storage;
    index->storage = nullptr;

    const size_t row_bytes = dim + 16;
    const size_t block_bytes = kMaxNeighbors * row_bytes;
    const size_t n = index->ntotal;
    require(fs::file_size(assets / "full.tiles") == n * block_bytes, "unequal replica budget");
    std::vector<uint64_t> rows;
    read_array(assets / "rows", rows, n * row_bytes / sizeof(uint64_t));
    const auto* records = reinterpret_cast<const char*>(rows.data());
    const fs::path temporary = assets / "neighborhood.rows.tmp";
    std::ofstream out(temporary, std::ios::binary);
    require(bool(out), "cannot open temporary neighborhood file");
    std::vector<char> block(block_bytes);
    for (size_t node = 0; node < n; ++node) {
        std::fill(block.begin(), block.end(), 0);
        size_t begin, end;
        index->hnsw.neighbor_range(node, 0, &begin, &end);
        require(end - begin == kMaxNeighbors, "unexpected level-zero slot count");
        for (size_t slot = 0; slot < kMaxNeighbors; ++slot) {
            const auto id = index->hnsw.neighbors[begin + slot];
            if (id < 0) continue;
            require(size_t(id) < n, "invalid neighbor ID");
            std::memcpy(block.data() + slot * row_bytes, records + size_t(id) * row_bytes, row_bytes);
        }
        out.write(block.data(), block.size());
    }
    out.close();
    require(bool(out) && fs::file_size(temporary) == n * block_bytes,
            "incomplete neighborhood rows");
    fs::rename(temporary, assets / "neighborhood.rows");
    std::cerr << "query_start=" << start << " truth_count=" << kCalibration + kHeldout
              << " replica_bytes=" << n * block_bytes << " truth_ms=" << (truth_done - begin) / 1e6
              << " replica_ms=" << (ns() - truth_done) / 1e6 << '\\n';
}

void prepare(char** argv) {""")
    result = insert_once(result, '    const bool full = method == "ime_full_tile_inline";',
                         '    const bool full = method == "ime_full_tile_inline";\n'
                         '    const bool neighborhood = method == "rvv_neighborhood_inline";')
    result = insert_once(result, "pair || group || full || fixed || compact ||",
                         "pair || group || full || fixed || compact || neighborhood ||")
    result = insert_once(result, "    Tiles tiles(index->hnsw, base, no_nodes, false, true);",
                         "    Tiles tiles(index->hnsw, base, no_nodes, false, true);\n"
                         "    std::vector<Tiles::Chunk> neighborhood_rows;")
    result = insert_once(result, "        if (full) {\n", """        if (neighborhood) {
            load("neighborhood.rows", neighborhood_rows, n * tiles.tile_bytes / sizeof(Tiles::Chunk));
            scorer.neighborhood_rows = reinterpret_cast<const int8_t*>(neighborhood_rows.data());
        }
        if (full) {
""")
    result = insert_once(result, "        if (!custom) continue;\n", """        if (!custom) {
            for (size_t q = first; q < first + count; ++q) {
                faiss::hnsw_stats.reset();
                run(q, answer);
                const auto& stats = faiss::hnsw_stats;
                std::cout << "diagnostic," << ef << ",0," << q + start << ",0,0," << answer_hash(answer)
                          << ",0," << stats.nhops << ',' << stats.ndis << ",0,0,0,0,0,0\\n";
            }
            continue;
        }
""")
    return insert_once(result, '        } else {\n            require(action == "serve",',
                       '        } else if (action == "prepare-decision") {\n'
                       '            require(argc == 7, "prepare-decision DIM GRAPH QUERY ASSETS START");\n'
                       '            prepare_decision_assets(argv);\n'
                       '        } else {\n            require(action == "serve",')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kernels", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    (args.output / "serving_kernels.inc").write_text(kernels(args.kernels.read_text()), encoding="utf-8")
    (args.output / "serving_decision.cpp").write_text(benchmark(args.benchmark.read_text()), encoding="utf-8")
