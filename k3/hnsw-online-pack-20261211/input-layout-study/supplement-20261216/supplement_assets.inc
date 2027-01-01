void prepare_supplement(char** argv) {
    const size_t dim = parse_unsigned(argv[2]), start = parse_unsigned(argv[6]);
    const fs::path assets = argv[5];
    const std::string_view mode = argv[7];
    fs::create_directories(assets);
    auto index = read_graph(argv[3], dim);
    auto* flat = dynamic_cast<faiss::IndexFlat*>(index->storage);
    require(flat != nullptr, "exact truth requires floating-point storage");
    const size_t n = index->ntotal;
    const auto inputs = float_queries(argv[4], dim, start, kCalibration + kHeldout);
    std::vector<float> distances((kCalibration + kHeldout) * kTop);
    std::vector<faiss::idx_t> truth(distances.size());
    flat->search(kCalibration + kHeldout, inputs.data(), kTop, distances.data(), truth.data());
    require(std::all_of(truth.begin(), truth.end(), [&](auto id) { return id >= 0 && size_t(id) < n; }),
            "invalid exact neighbor");
    write_array(assets / "truth.ids", truth);
    if (mode == "truth") return;
    require(mode == "large" || mode == "rerank", "unknown preparation mode");
    const float* original = flat->get_xb();
    if (mode == "rerank") {
        std::vector<_Float16> codes(n * dim);
        std::transform(original, original + codes.size(), codes.begin(),
                       [](float value) { return static_cast<_Float16>(value); });
        write_array(assets / "rerank.fp16", codes);
        faiss::IndexScalarQuantizer fp16(dim, faiss::ScalarQuantizer::QT_fp16, faiss::METRIC_L2);
        fp16.add(n, original);
        faiss::write_index(&fp16, (assets / "fp16.faiss").string().c_str());
        return;
    }

    faiss::write_index(index.get(), (assets / "graph.faiss").string().c_str(), faiss::IO_FLAG_SKIP_STORAGE);
    // Reuse the exact quantizer on the padded original float data.
    const auto base_path = fs::path(argv[3]).parent_path() / "base.fvecs";
    const auto base = load_vectors(base_path.string().c_str(), dim, 0, n);
    const Scorer scorer(base);
    write_array(assets / "rows", scorer.inline_data);
    std::vector<uint32_t> nodes(n);
    std::iota(nodes.begin(), nodes.end(), 0);
    {
        const Tiles tiles(index->hnsw, base, nodes, false, true);
        write_array(assets / "full.tiles", tiles.payload);
    }
    prepare_decision_assets(argv);
}

void rerank_top(const float* query, const faiss::idx_t* ids, size_t count,
                const std::vector<_Float16>& codes, size_t dim, Answer& answer) {
    std::array<std::pair<float, faiss::idx_t>, 100> ranked;
    const size_t vl = __riscv_vsetvl_e16m2(dim);
    require(vl == dim, "FP16 reranking requires one full vector");
    const auto x = __riscv_vle32_v_f32m4(query, vl);
    const auto zero = __riscv_vfmv_v_f_f32m1(0, 1);
    for (size_t i = 0; i < count; ++i) {
        const auto id = ids[i];
        if (id < 0) {
            ranked[i] = {std::numeric_limits<float>::infinity(), -1};
            continue;
        }
        const auto half = __riscv_vle16_v_f16m2(codes.data() + size_t(id) * dim, vl);
        const auto value = __riscv_vfwcvt_f_f_v_f32m4(half, vl);
        const auto diff = __riscv_vfsub_vv_f32m4(x, value, vl);
        const auto squared = __riscv_vfmul_vv_f32m4(diff, diff, vl);
        const auto sum = __riscv_vfredusum_vs_f32m4_f32m1(squared, zero, vl);
        ranked[i] = {__riscv_vfmv_f_s_f32m1_f32(sum), id};
    }
    std::partial_sort(ranked.begin(), ranked.begin() + kTop, ranked.begin() + count);
    for (size_t i = 0; i < kTop; ++i) {
        answer.distances[i] = ranked[i].first;
        answer.ids[i] = ranked[i].second;
    }
}
