"""Extend the frozen K3 measurement harness without changing its original paths."""
from pathlib import Path
import sys


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected exactly one source occurrence: {old}")
    return text.replace(old, new)


def main(source, work):
    kernels = (source / "serving_kernels.inc").read_text()
    kernels = replace(kernels, "    const BudgetTiles* fixed_tiles = nullptr;",
                      """    const BudgetTiles* fixed_tiles = nullptr;
    size_t route_min = 0;
    bool vector_replica = false;""")
    kernels = replace(kernels, """        const int8_t* tile = budget != nullptr ? budget->tile(node, stored_width) :
                             (tiles != nullptr ? tiles->for_node(node) : nullptr);""",
                      """        const int8_t* replica = budget != nullptr && (vector_replica || count >= route_min)
            ? budget->tile(node, stored_width) : nullptr;
        const int8_t* tile = budget != nullptr ? (vector_replica ? nullptr : replica)
                             : (tiles != nullptr ? tiles->for_node(node) : nullptr);""")
    kernels = replace(kernels, "        } else if (pack || tile == nullptr) {",
                      """        } else if (vector_replica && replica != nullptr) {
            for (size_t i = 0; i < count; ++i) {
                rows[i] = replica + slots[i] * (base.dimension + 16);
            }
        } else if (pack || tile == nullptr) {""")
    (work / "serving_kernels.inc").write_text(kernels)

    bench = (source / "serving_decision.cpp").read_text()
    bench = replace(bench, "graph->ntotal == 1000000", "graph->ntotal > 0")
    bench = replace(bench, '"expected frozen L2 HNSW1M"', '"expected frozen L2 HNSW with M=16"')
    bench = replace(bench, "size_t resident_kib() {",
                    '#include "supplement_assets.inc"\n\nsize_t resident_kib() {')
    bench = replace(bench, "    const std::string_view method = argv[7], mode = argv[9];",
                    """    std::string_view method = argv[7];
    const std::string_view mode = argv[9];
    size_t shortlist = 0, route_min = 0;
    if (const size_t at = method.find('@'); at != std::string_view::npos) {
        const auto width = std::string(method.substr(at + 1));
        shortlist = parse_unsigned(width.c_str());
        require(shortlist > kTop && shortlist <= 100, "invalid rerank shortlist");
        method = method.substr(0, at);
    }
    const bool vector_replica = method.starts_with("vector:");
    if (vector_replica) method.remove_prefix(7);
    if (method.starts_with("route-")) {
        const size_t colon = method.find(':');
        require(colon != std::string_view::npos, "route method requires a threshold and layout");
        const std::string threshold(method.substr(6, colon - 6));
        route_min = parse_unsigned(threshold.c_str());
        require(route_min <= kMaxNeighbors, "invalid route threshold");
        method.remove_prefix(colon + 1);
    }""")
    bench = replace(bench, '    const bool fp32 = method == "faiss_fp32", sq8 = method == "faiss_sq8";',
                    """    const bool fp32 = method == "faiss_fp32", sq8 = method == "faiss_sq8";
    const bool fp16 = method == "faiss_fp16";""")
    bench = replace(bench, "    const bool custom = !fp32 && !sq8;",
                    """    const bool custom = !fp32 && !sq8 && !fp16;
    require(!shortlist || custom, "rerank requires custom navigation");
    require(!(route_min || vector_replica) || selected, "route requires a selected layout");""")
    bench = replace(bench, '    if (sq8) {\n        const std::string path = (assets / "sq8.faiss").string();',
                    '    if (sq8 || fp16) {\n        const std::string path = (assets / (sq8 ? "sq8.faiss" : "fp16.faiss")).string();')
    bench = replace(bench, '        require(index->storage && index->storage->ntotal == index->ntotal, "wrong SQ8 storage");',
                    '        require(index->storage && index->storage->ntotal == index->ntotal, "wrong quantized storage");')
    bench = replace(bench, '            const auto tiles_path = base_name + ".tiles";',
                    """            const auto tiles_path = base_name + (vector_replica ? ".rvv" : ".tiles");
            scorer.vector_replica = vector_replica;
            scorer.route_min = route_min;""")
    bench = replace(bench, "    auto visited = custom ?", """    std::vector<_Float16> rerank_codes;
    if (shortlist) load("rerank.fp16", rerank_codes, n * dim);
    std::array<faiss::idx_t, 100> shortlist_ids{};
    std::array<float, 100> shortlist_distances{};
    double rerank_elapsed = 0;
    auto visited = custom ?""")
    bench = replace(bench, "            RH block(1, answer.distances.data(), answer.ids.data(), kTop);",
                    """            RH block(1, shortlist ? shortlist_distances.data() : answer.distances.data(),
                     shortlist ? shortlist_ids.data() : answer.ids.data(),
                     shortlist ? shortlist : kTop);""")
    bench = replace(bench, """            visited->advance();
        } else {
            index->search""",
                    """            visited->advance();
            if (shortlist) {
                const double begins = scorer.profile ? ns() : 0;
                rerank_top(query, shortlist_ids.data(), shortlist, rerank_codes, dim, answer);
                if (scorer.profile) rerank_elapsed += ns() - begins;
            }
        } else {
            index->search""")
    bench = replace(bench, "        const int ef = params.efSearch;",
                    """        const int ef = params.efSearch;
        require(!shortlist || size_t(ef) >= shortlist, "search width below shortlist");""")
    bench = replace(bench, "        scorer.profile = true;\n        scorer.trace = true;",
                    "        rerank_elapsed = 0;\n        scorer.profile = true;\n        scorer.trace = true;")
    bench = replace(bench, "        scorer.trace = scorer.profile = false;",
                    """        if (shortlist) std::cerr << "rerank_avg_us=" << rerank_elapsed / count / 1e3
                                 << " ef_rerank=" << ef << '\\n';
        scorer.trace = scorer.profile = false;""")
    bench = replace(bench, '        if (action == "prepare") {',
                    """        if (action == "prepare-supplement") {
            require(argc == 8, "prepare-supplement DIM GRAPH QUERY ASSETS START MODE");
            prepare_supplement(argv);
        } else if (action == "prepare") {""")
    (work / "serving_decision.cpp").write_text(bench)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
