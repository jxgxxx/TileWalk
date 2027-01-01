// Use the same quantizer and L2 truth routine as the recorded experiments.
#define TILEWALK_PREPARE
#include "truth.cpp"
#undef main

int main(int argc, char** argv) try {
    if (argc != 4 || std::string_view(argv[1]) != "restore") return truth_driver(argc, argv);
    const fs::path dst = argv[3];
    std::unique_ptr<faiss::Index> index(faiss::read_index(argv[2]));
    auto* graph = dynamic_cast<faiss::IndexHNSW*>(index.get());
    require(graph && !graph->storage, "expected graph without storage");
    const size_t d = graph->d, n = graph->ntotal;
    require(d <= 960 && d % 32 == 0, "unsupported dimension");
    const auto filename = (dst / "base.fvecs").string();
    require(fs::file_size(filename) == n * (d + 1) * 4, "incorrect base dimensions");
    const auto vectors = float_queries(filename.c_str(), d, 0, n);
    auto flat = std::make_unique<faiss::IndexFlatL2>(d);
    flat->add(n, vectors.data());
    graph->storage = flat.release();
    graph->own_fields = true;
    faiss::write_index(graph, (dst / "fp32.faiss").c_str());
    std::vector<_Float16> codes(vectors.size());
    std::transform(vectors.begin(), vectors.end(), codes.begin(), [](float x) { return _Float16(x); });
    write_array(dst / "rerank.fp16", codes);
    const auto base = load_vectors(filename.c_str(), d, 0, n);
    const Scorer scorer(base);
    write_array(dst / "rows", scorer.inline_data);
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "%s\n", ex.what());
    return 1;
}
