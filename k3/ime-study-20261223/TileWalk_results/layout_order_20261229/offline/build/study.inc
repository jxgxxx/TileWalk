const std::string g=argv[11], task=argv[12];
params.efSearch=parse_unsigned(argv[10]);
track::bytes=params.efSearch*4;
track::mode=1;
const auto& graph=index->hnsw;
const std::string prefix="plan/"+g+"-";
std::cout<<std::fixed<<std::setprecision(0);
const auto trace_one=[&](size_t q){
    scorer.trace=true;
    count_rows=true;
    visits.clear(); scorer.expansions.clear(); scorer.scored.clear();
    eligible=served=kernel_rows=0;
    run(q,answer);
    scorer.trace=count_rows=false;
};

static_assert(kMaxNeighbors == 64 && sizeof(Tiles::Chunk) == 128);
require(task == "offline" && start == 0 && std::getenv("RANK") &&
        std::string_view(slab_mode) == "4" && method == "rvv_row_inline" &&
        shortlist == 20 && graph.nb_neighbors(0) == 32 && sched_getcpu() == 8,
        "unexpected offline configuration");
const auto verify = [](const fs::path& file, const auto& values) {
    const size_t len = values.size() * sizeof(values[0]);
    require(fs::file_size(file) == len, "reference length mismatch");
    const auto* src = reinterpret_cast<const char*>(values.data());
    std::ifstream stream(file, std::ios::binary);
    std::vector<char> buffer(4 * 1024 * 1024);
    for (size_t pos = 0; pos < len; pos += buffer.size()) {
        const size_t count = std::min(buffer.size(), len - pos);
        stream.read(buffer.data(), count);
        if (!stream || std::memcmp(src + pos, buffer.data(), count) != 0)
            throw std::runtime_error("reference mismatch: " + file.string());
    }
};
const double begin = ns();
std::vector<tw::Stats> stats(n);
for (size_t v = 0; v < n; ++v) {
    auto& d = stats[v].degree;
    while (d < unsigned(graph.nb_neighbors(0)) && graph.neighbors[graph.offsets[v] + d] >= 0) ++d;
    stats[v].cost = d * (dim + 16);
}
const double degree_end = ns();
double train_ns = 0;
for (size_t q = 0; q < kTrainCount; ++q) {
    const double before = ns();
    trace_one(q);
    train_ns += ns() - before;
    for (auto visit : visits) {
        auto& st = stats[visit.node];
        require(std::bit_width(visit.mask) <= st.degree, "degree");
        ++st.frequency;
        st.eligible += std::popcount(visit.mask);
    }
}
const double train_end = ns();
std::vector<unsigned> ranking(n);
std::iota(ranking.begin(), ranking.end(), 0);
std::shuffle(ranking.begin(), ranking.end(), std::mt19937(42));
std::stable_sort(ranking.begin(), ranking.end(), [&](unsigned a, unsigned b) {
    return stats[a].eligible > stats[b].eligible;
});
const double sort_end = ns();
const std::string original = std::string(argv[13]) + "/" + g + "-";
for (const std::string variant : {"C", "Cd"}) {
    const double tie_begin = ns();
    if (variant == "Cd") {
        const auto zeros = std::find_if(ranking.begin(), ranking.end(), [&](unsigned v) {
            return stats[v].eligible == 0;
        });
        std::sort(zeros, ranking.end(), [&](unsigned a, unsigned b) {
            if (stats[a].degree != stats[b].degree) return stats[a].degree > stats[b].degree;
            return a < b;
        });
    }
    const double admit_begin = ns();
    const double tie_ns = variant == "Cd" ? admit_begin - tie_begin : 0;
    size_t left = (3 * bytes - 4 * (n + 1) - 256) / (dim + 16);
    std::vector<uint8_t> widths(n);
    for (unsigned node : ranking) {
        const unsigned degree = stats[node].degree;
        if (degree && degree <= left) {
            widths[node] = degree;
            left -= degree;
        }
    }
    const double pack_begin = ns();
    Layout layout;
    layout.init(graph, reinterpret_cast<const int8_t*>(scorer.inline_data.data()), dim, widths, false);
    const double packed = ns();
    require(bytes + layout.bytes() <= 4 * bytes && sched_getcpu() == 8, "capacity or CPU mismatch");
    if (variant == "C") {
        verify(original + "vertices.bin", stats);
        verify(original + "eligible.ranking", ranking);
    }
    const std::string path = prefix + "4-" + variant;
    verify(path + ".widths", widths);
    verify(path + ".payload", layout.data);
    const double verified = ns();
    const auto members = std::count_if(widths.begin(), widths.end(), [](uint8_t w) { return w != 0; });
    const double offline_ns = (sort_end - begin) + tie_ns + (packed - admit_begin);
    std::cout << "offline," << variant << ',' << params.efSearch << ',' << kTrainCount << ','
              << sched_getcpu() << ',' << bytes << ',' << bytes + layout.bytes() << ',' << members << ','
              << layout.offsets.back() << ',' << begin - load_begin << ',' << degree_end - begin << ','
              << train_ns << ',' << train_end - degree_end - train_ns << ',' << sort_end - train_end << ','
              << tie_ns << ',' << pack_begin - admit_begin << ',' << packed - pack_begin << ','
              << offline_ns << ',' << offline_ns + (begin - load_begin) << ',' << verified - packed
              << std::endl;
}
return;
