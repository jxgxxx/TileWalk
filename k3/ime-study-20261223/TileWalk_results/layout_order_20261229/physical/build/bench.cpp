
#include <cstdlib>
#include <cstdint>
#include <new>
#include <cstdio>
namespace track {
// One search at a time, with one pair of candidate arrays per search.
alignas(16384) unsigned char arena[16384];
size_t bytes=0, allocs=0, frees=0;
int mode=0;
uintptr_t last[4];
size_t changed[2];
inline bool owned(void* p) {
    return uintptr_t(p)-uintptr_t(arena)<sizeof arena;
}
}
extern "C" void* queue_alloc(size_t n) {
    using namespace track;
    if (!bytes || n!=bytes) return ::operator new(n);
    size_t slot=allocs%4;
    int offset=slot%2 ? 4096 : (mode-1)*16;
    void* p=mode ? arena+offset : ::operator new(n);
    if (allocs>=4 && last[slot]!=uintptr_t(p)) ++changed[slot%2];
    last[slot]=uintptr_t(p);
    ++allocs;
    return p;
}
extern "C" void queue_free(void* p,size_t n) {
    if(track::owned(p)) ++track::frees;
    else ::operator delete(p,n);
}
extern "C" void queue_unsized(void* p) {
    if(track::owned(p)) ++track::frees;
    else ::operator delete(p);
}
// Use the existing K3 graph traversal, RVV dot kernel and IME pack/score paths.
#include <bit>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/mman.h>
#include <fcntl.h>
#include "query_perf.h"
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <sys/ioctl.h>
#include "trial.inc"

#include <faiss/IndexFlat.h>
#include <faiss/IndexScalarQuantizer.h>
#include <filesystem>
#include <sys/resource.h>

namespace {
namespace fs = std::filesystem;

template<class T>
void write_array(const fs::path& path, const std::vector<T>& values) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
    out.close();
    if (!out) throw std::runtime_error("could not write asset: " + path.string());
}

template<class T>
void read_array(const fs::path& path, std::vector<T>& values, size_t count) {
    if (fs::file_size(path) != count * sizeof(T))
        throw std::runtime_error("wrong asset length: " + path.string());
    std::ifstream in(path, std::ios::binary);
    values.resize(count);
    if (count) in.read(reinterpret_cast<char*>(values.data()), count * sizeof(T));
    if (!in) throw std::runtime_error("could not read asset: " + path.string());
}

#include "support.h"
std::unique_ptr<faiss::IndexHNSWFlat> read_graph(const char* path, size_t dimension) {
    std::unique_ptr<faiss::Index> loaded(faiss::read_index(path));
    auto* graph = dynamic_cast<faiss::IndexHNSWFlat*>(loaded.get());
    require(graph && graph->ntotal > 0 && graph->d == dimension &&
            graph->metric_type == faiss::METRIC_L2 &&
            graph->hnsw.search_method == faiss::HNSW::SM_DEFAULT &&
            graph->hnsw.nb_neighbors(0) <= kMaxNeighbors, "maximum degree exceeds 64");
    loaded.release();
    return std::unique_ptr<faiss::IndexHNSWFlat>(graph);
}

size_t common_bytes(const faiss::HNSW& g, size_t rows, size_t dim) {
    return g.neighbors.size() * sizeof(g.neighbors[0]) +
           g.offsets.size() * sizeof(g.offsets[0]) + g.levels.size() * sizeof(g.levels[0]) +
           rows * (dim + 16);
}

void prepare_decision_assets(char** argv) {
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
              << " replica_ms=" << (ns() - truth_done) / 1e6 << '\n';
}

void prepare(char** argv) {
    const size_t dim = parse_unsigned(argv[2]), start = parse_unsigned(argv[7]);
    const fs::path assets = argv[6];
    fs::create_directories(assets);
    const double begin = ns();
    auto index = read_graph(argv[3], dim);
    const auto inputs = float_queries(argv[5], dim, start, kCalibration + kHeldout);
    auto* flat = dynamic_cast<faiss::IndexFlat*>(index->storage);
    require(flat != nullptr, "expected FP32 storage");
    std::vector<float> distances((kCalibration + kHeldout) * kTop);
    std::vector<faiss::idx_t> truth(distances.size());
    flat->search(kCalibration + kHeldout, inputs.data(), kTop, distances.data(), truth.data());
    require(std::all_of(truth.begin(), truth.end(), [&](auto id) { return id >= 0 && id < index->ntotal; }),
            "invalid exact nearest neighbor");
    write_array(assets / "truth.ids", truth);
    const double truth_done = ns();

    faiss::IndexScalarQuantizer sq8(dim, faiss::ScalarQuantizer::QT_8bit, faiss::METRIC_L2);
    sq8.train(index->ntotal, flat->get_xb());
    sq8.add(index->ntotal, flat->get_xb());
    faiss::write_index(&sq8, (assets / "sq8.faiss").string().c_str());
    faiss::write_index(index.get(), (assets / "graph.faiss").string().c_str(), faiss::IO_FLAG_SKIP_STORAGE);
    delete index->storage;
    index->storage = nullptr;
    const double index_done = ns();

    const auto base = load_vectors(argv[4], dim, 0, index->ntotal);
    Scorer scorer(base);
    write_array(assets / "pair.codes", base.codes);
    write_array(assets / "pair.metadata", scorer.metadata);
    write_array(assets / "rows", scorer.inline_data);
    write_array(assets / "groups", scorer.group_data);
    const double rows_done = ns();

    auto visited = faiss::VisitedTable::create(index->ntotal, index->hnsw.use_visited_hashset);
    faiss::SearchParametersHNSW params;
    params.efSearch = 64;
    params.bounded_queue = params.check_relative_distance = true;
    std::vector<size_t> visits(index->ntotal);
    scorer.method = Method::row_inline;
    scorer.popularity = &visits;
    online_pack::active = &scorer;
    for (size_t i = 0; i < kCalibration; ++i)
        search(*index, scorer, *visited, params, inputs.data() + i * dim);
    online_pack::active = nullptr;
    scorer.popularity = nullptr;
    const size_t cap = common_bytes(index->hnsw, index->ntotal, dim) / 4;
    for (bool compact : {false, true}) {
        const BudgetTiles budget(index->hnsw, base, visits, cap, compact);
        const std::string prefix = compact ? "compact" : "fixed";
        write_array(assets / (prefix + ".map"), budget.mapping);
        write_array(assets / (prefix + ".tiles"), budget.payload);
        std::cerr << prefix << "_tiles=" << budget.selected << ' ' << prefix << "_bytes=" << budget.bytes() << '\n';
    }
    const double budget_done = ns();
    std::vector<uint32_t> nodes(index->ntotal);
    std::iota(nodes.begin(), nodes.end(), 0);
    const Tiles full(index->hnsw, base, nodes, false, true);
    write_array(assets / "full.tiles", full.payload);
    std::cerr << "calibration_start=" << start << " calibration_count=" << kCalibration
              << " heldout_count=" << kHeldout << " budget_bytes=" << cap << " full_bytes=" << full.bytes()
              << " truth_ms=" << (truth_done - begin) / 1e6
              << " graph_and_sq8_ms=" << (index_done - truth_done) / 1e6
              << " record_layouts_ms=" << (rows_done - index_done) / 1e6
              << " budget_layouts_ms=" << (budget_done - rows_done) / 1e6
              << " full_layout_ms=" << (ns() - budget_done) / 1e6 << '\n';
}

struct ServingDistance final : faiss::DistanceComputer {
    Scorer& scorer;
    bool pair;

    ServingDistance(Scorer& scorer, bool pair) : scorer(scorer), pair(pair) {}

    void set_query(const float* input) override { scorer.set_query(input); }

    float operator()(faiss::idx_t id) override {
        const int8_t* row = pair ? scorer.base.row(id) : scorer.record(id);
        int32_t dot;
        rvv_scores(scorer.query.row(0), &row, 1, scorer.base.dimension, &dot, true);
        double scale, norm;
        if (pair) {
            scale = scorer.metadata[2 * id];
            norm = scorer.metadata[2 * id + 1];
        } else {
            scorer.load_pair(row, id, scale, norm);
        }
        const double inner = (static_cast<double>(dot) * scorer.query.scales[0]) * scale;
        const float value = static_cast<float>((scorer.query.norms[0] + norm) - 2.0 * inner);
        if (scorer.trace) scorer.record_score(id, value);
        return value;
    }

    float symmetric_dis(faiss::idx_t, faiss::idx_t) override {
        throw std::logic_error("symmetric distance is only used during construction");
    }
};

uint64_t mix(uint64_t hash, uint64_t value) {
    return (hash ^ value) * UINT64_C(1099511628211);
}

uint64_t answer_hash(const Answer& answer) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (size_t j = 0; j < kTop; ++j) {
        hash = mix(hash, answer.ids[j]);
        hash = mix(hash, std::bit_cast<uint32_t>(answer.distances[j]));
    }
    return hash;
}

#include "supplement_assets.inc"

size_t resident_kib() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmRSS:", 0) == 0) return std::stoull(line.substr(6));
    }
    throw std::runtime_error("missing VmRSS");
}

void serving(int argc, char** argv) {
    require(argc >= 10, "serve DIM GRAPH QUERY ASSETS START METHOD SEED MODE EF...");
    const size_t dim = parse_unsigned(argv[2]), start = parse_unsigned(argv[6]);
    std::string_view method = argv[7];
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
    }
    const uint32_t seed = parse_unsigned(argv[8]);
    const fs::path assets = argv[5];
    const bool fp32 = method == "faiss_fp32", sq8 = method == "faiss_sq8";
    const bool fp16 = method == "faiss_fp16";
    const bool pair = method == "rvv_segment_meta", group = method == "rvv_group_inline";
    const bool codes_only = method == "ime_tile_codes_only";
    const bool same_stride = method == "ime_tile_same_stride";
    const bool full = method == "ime_full_tile_inline" || codes_only || same_stride;
    const bool neighborhood = method == "rvv_neighborhood_inline";
    const bool selected = method.starts_with("budget-");
    const bool fixed = method == "ime_budget_fixed" || selected, compact = method == "ime_budget_compact";
    const bool custom = !fp32 && !sq8 && !fp16;
    require(!shortlist || custom, "rerank requires custom navigation");
    require(!(route_min || vector_replica) || selected, "route requires a selected layout");
    require(!custom || pair || group || full || fixed || compact || neighborhood ||
            method == "rvv_row_inline" || method == "ime_row_inline", "unknown method");
    const bool training = mode == "train";
    require(argc >= 11 && (mode == "calibrate" || mode == "measure" || training), "invalid mode or missing ef");
    const double load_begin = ns();
    const std::string graph_file = fp32 ? argv[3] : (assets / "graph.faiss").string();
    auto index = read_graph(graph_file.c_str(), dim);
    size_t bytes = fs::file_size(graph_file);
    const size_t n = index->ntotal;
    Vectors base{dim, {}, {}, {}};
    Scorer scorer(base);
    const std::vector<size_t> no_visits;
    const std::vector<uint32_t> no_nodes;
    BudgetTiles budget(index->hnsw, base, no_visits, 0, compact);
    Tiles tiles(index->hnsw, base, no_nodes, false, !codes_only);
    std::vector<Tiles::Chunk> neighborhood_rows;
    const auto load = [&]<class T>(const char* name, std::vector<T>& buffer, size_t count) {
        const fs::path path = assets / name;
        read_array(path, buffer, count);
        bytes += count * sizeof(T);
    };
    if (sq8 || fp16) {
        const std::string path = (assets / (sq8 ? "sq8.faiss" : "fp16.faiss")).string();
        index->storage = faiss::read_index(path.c_str());
        index->own_fields = true;
        bytes += fs::file_size(path);
        require(index->storage && index->storage->ntotal == index->ntotal, "wrong quantized storage");
    }
    if (pair) {
        scorer.method = Method::rvv_segment_meta;
        load("pair.codes", base.codes, n * dim);
        load("pair.metadata", scorer.metadata, n * 2);
    } else if (group) {
        scorer.method = Method::group_inline;
        load("groups", scorer.group_data, n * (dim + 16) / 8);
    } else if (custom) {
        load("rows", scorer.inline_data, n * (dim + 16) / 8);
        scorer.method = Method::row_inline;
        if (method == "ime_row_inline") scorer.method = Method::ime_inline;
        if (fixed || compact) {
            scorer.method = compact ? Method::budget_compact : Method::budget_fixed;
            const std::string base_name = selected ? std::string(method) : (compact ? "compact" : "fixed");
            const auto mapping = base_name + ".map";
            const auto tiles_path = base_name + (vector_replica ? ".rvv" : ".tiles");
            scorer.vector_replica = vector_replica;
            scorer.route_min = route_min;
            load(mapping.c_str(), budget.mapping, n);
            load(tiles_path.c_str(), budget.payload, fs::file_size(assets / tiles_path) / sizeof(Tiles::Chunk));
            if (compact) scorer.compact_tiles = &budget;
            else scorer.fixed_tiles = &budget;
        }
        if (neighborhood) {
            load("neighborhood.rows", neighborhood_rows, n * tiles.tile_bytes / sizeof(Tiles::Chunk));
            scorer.neighborhood_rows = reinterpret_cast<const int8_t*>(neighborhood_rows.data());
        }
        if (full) {
            scorer.method = Method::full_tile_inline;
            load(codes_only ? "codes.tiles" : "full.tiles", tiles.payload,
                 n * tiles.tile_bytes / sizeof(Tiles::Chunk));
            scorer.tile_fields_from_rows = codes_only || same_stride;
            scorer.tiles = &tiles;
        }
    }
    std::vector<_Float16> rerank_codes;
    if (shortlist) load("rerank.fp16", rerank_codes, n * dim);
    const auto control = [](const char* name) {
        const char* value = std::getenv(name);
        if (!value) return false;
        const std::string_view flag(value);
        require(flag == "1" || flag == "0", "invalid row control flag");
        return flag == "1";
    };
    const bool physical_ids = control("ROW_PHYSICAL");
    const bool indirect_bfs = control("ROW_BFS");
    require(!physical_ids || (!indirect_bfs && !training && !std::getenv("MASK_FILE")),
            "physical BFS requires an unmodified single-copy evaluation");
    const bool row_bfs = indirect_bfs || physical_ids;
    scorer.prefetch_rows = control("ROW_PREFETCH");
    if (row_bfs || scorer.prefetch_rows) {
        require(method == "rvv_row_inline" && shortlist == 20 && !slab_mode &&
                !pair_mode && !native_mode && !fused_mode && (dim == 96 || dim == 128),
                "row controls require the single-copy rvv_row_inline@20 path");
    }
    const double bfs_begin = ns();
    if (row_bfs) scorer.arrange_rows(index->hnsw, n, physical_ids);
    const double bfs_ns = row_bfs ? ns() - bfs_begin : 0;
    const size_t map_bytes = (scorer.original_ids.size() + scorer.row_positions.size()) * sizeof(uint32_t);
    require(map_bytes == (row_bfs ? n * sizeof(uint32_t) : 0), "unexpected BFS map size");
    std::fprintf(stderr, "physical_control physical=%d map_bytes=%zu\n", int(physical_ids), map_bytes);
    bytes += map_bytes;
    std::fprintf(stderr, "row_control bfs=%d prefetch=%d map_bytes=%zu bfs_ns=%.0f\n",
                 int(row_bfs), int(scorer.prefetch_rows), map_bytes, bfs_ns);
    if(const char* path=std::getenv("MASK_FILE")) {
        collect_masks=std::fopen(path,"wb"); require(collect_masks,"mask file");
    }
    if(native_mode){
        require((full || selected) && !vector_replica && dim<=128,"invalid layout");
        auto& payload=full?tiles.payload:budget.payload;
        convert_native(reinterpret_cast<int8_t*>(payload.data()),payload.size()*128,dim);
    }
    if(fused_mode){
        require(full || selected || neighborhood,"invalid fused layout");
        auto& payload=full?tiles.payload:(neighborhood?neighborhood_rows:budget.payload);
        split_fields(reinterpret_cast<int8_t*>(payload.data()),payload.size()*128,dim,neighborhood||vector_replica);
    }
    std::array<faiss::idx_t, 100> shortlist_ids{};
    std::array<float, 100> shortlist_distances{};
    double rerank_elapsed = 0;
    auto visited = custom ? faiss::VisitedTable::create(n, index->hnsw.use_visited_hashset) : nullptr;
    const double load_end = ns();
    constexpr size_t kTrainCount = 2048;
    const auto inputs = float_queries(argv[4], dim, start, (training || std::getenv("RANK")) ? kTrainCount : kCalibration + kHeldout);
    std::vector<faiss::idx_t> truth;
    read_array(assets / "truth.ids", truth, (kCalibration + kHeldout) * kTop);
    ServingDistance dc(scorer, pair);
    online_pack::active = custom ? &scorer : nullptr;
    faiss::SearchParametersHNSW params;
    params.bounded_queue = params.check_relative_distance = true;
    const auto run = [&](size_t q, Answer& answer) {
        const float* query = inputs.data() + q * dim;
        if (custom) {
            using RH = faiss::HeapBlockResultHandler<faiss::HNSW::C_distance>;
            RH block(1, shortlist ? shortlist_distances.data() : answer.distances.data(),
                     shortlist ? shortlist_ids.data() : answer.ids.data(),
                     shortlist ? shortlist : kTop);
            RH::SingleResultHandler result(block);
            result.begin(0);
            dc.set_query(query);
            answer.stats = index->hnsw.search(dc, index.get(), result, *visited, &params);
            result.end();
            visited->advance();
            if (shortlist) {
                const double begins = scorer.profile ? ns() : 0;
                // The final FP16 table and tie-breaking use original IDs.
                // Translation is part of both query and reranking time.
                if (physical_ids) {
                    for (size_t i = 0; i < shortlist; ++i) {
                        auto& id = shortlist_ids[i];
                        if (id >= 0) id = scorer.original_ids[id];
                    }
                }
                rerank_top(query, shortlist_ids.data(), shortlist, rerank_codes, dim, answer);
                if (scorer.profile) rerank_elapsed += ns() - begins;
            }
        } else {
            index->search(1, query, kTop, answer.distances.data(), answer.ids.data(), &params);
        }
    };
    Answer answer{};
    if (training) {
        require(argc == 11 && start == 0 && (method == "rvv_row_inline" || method == "ime_full_tile_inline"),
                "expected row/full training from query zero with one width");
        params.efSearch = parse_unsigned(argv[10]);
        for (size_t q = 0; q < 32; ++q) run(q, answer);
        std::vector<TrainingNode> nodes(n);
        scorer.training = &nodes;
        scorer.profile = true;
        uint64_t digest = UINT64_C(14695981039346656037);
        for (size_t q = 0; q < kTrainCount; ++q) {
            run(q, answer);
            digest = mix(digest, answer_hash(answer));
        }
        std::cerr << "training_answers=" << digest << '\n';
        std::cout << "node,visits,candidates,time_ns\n" << std::fixed << std::setprecision(0);
        for (size_t id = 0; id < n; ++id) {
            const auto& value = nodes[id];
            if (value.visits > 0) {
                std::cout << id << ',' << value.visits << ',' << value.candidates << ',' << value.time_ns << '\n';
            }
        }
        online_pack::active = nullptr;
        return;
    }
    if (slab_mode) {
        #include "study.inc"
        return;
    }
    size_t first = kCalibration, count = kHeldout;
    if (mode == "calibrate") { first = 0; count = kCalibration; }
    std::cout << "kind,ef,round,query_id,total_ns,hits,answer_hash,trace_hash,nhops,ndis,"
                 "prepare_ns,score_ns,restore_ns,submit_ns,candidates,matrix_candidates\n"
              << std::fixed << std::setprecision(0);
    for (int a = 10; a < argc; ++a) {
        params.efSearch = parse_unsigned(argv[a]);
        track::mode=params.efSearch/1000;
        params.efSearch%=1000;
        const int ef=params.efSearch;
        require(ef<=800 && track::mode<=17 && ef>=20,"queue offset");
        track::bytes=ef*4;
        require(!shortlist || size_t(ef) >= shortlist, "search width below shortlist");
        if (mode == "calibrate") {
            size_t hits = 0;
            for (size_t q = first; q < first + count; ++q) {
                run(q, answer);
                hits += overlap(truth.data() + q * kTop, answer.ids.data());
            }
            std::cout << "calibrate," << ef << ",0," << start << ",0," << hits << ",0,0,0,0,0,0,0,0,0,0\n";
            continue;
        }
        const double cold_begin = ns();
        run(0, answer);
        std::cerr << "ef=" << ef << " first_query_us=" << (ns() - cold_begin) / 1e3 << '\n';
        for (size_t q = 1; q < 32; ++q) run(q, answer);
        std::vector<size_t> order(count);
        std::iota(order.begin(), order.end(), first);
        std::mt19937 rng(seed);
        for (size_t round = 0; round < kRounds; ++round) {
            std::shuffle(order.begin(), order.end(), rng);
            for (size_t q : order) {
                const double begin = ns();
                run(q, answer);
                const double elapsed = ns() - begin;
                std::cout << "latency," << ef << ',' << round << ',' << q + start << ',' << elapsed << ','
                          << overlap(truth.data() + q * kTop, answer.ids.data()) << ',' << answer_hash(answer)
                          << ",0,0,0,0,0,0,0,0,0\n";
            }
        }
        std::vector<Answer> outputs(count);
        for (size_t round = 0; round < 3; ++round) {
            std::shuffle(order.begin(), order.end(), rng);
            track::allocs=track::frees=track::changed[0]=track::changed[1]=0;
            const double begin = ns();
            for (size_t i = 0; i < count; ++i) run(order[i], outputs[i]);
            const double elapsed = ns() - begin;
            require(track::allocs==2*count && (!track::mode || track::frees==track::allocs),"allocation count");
            std::fprintf(stderr,"queue %d %d %zu %zu %zu %zu %zu %zu\n",ef,track::mode,
                track::last[0]%16384,track::last[1]%16384,track::last[2]%16384,track::last[3]%16384,
                track::changed[0],track::changed[1]);
            uint64_t digest = UINT64_C(14695981039346656037);
            for (const auto& result : outputs) digest = mix(digest, answer_hash(result));
            std::cout << "throughput," << ef << ',' << round << ",0," << elapsed
                      << ",0," << digest << ",0,0,0,0,0,0,0,0,0\n";
        }
        std::cerr << "query_rss_kib=" << resident_kib() << " ef_rss=" << ef << '\n';
        if (!custom) {
            for (size_t q = first; q < first + count; ++q) {
                faiss::hnsw_stats.reset();
                run(q, answer);
                const auto& stats = faiss::hnsw_stats;
                std::cout << "diagnostic," << ef << ",0," << q + start << ",0,0," << answer_hash(answer)
                          << ",0," << stats.nhops << ',' << stats.ndis << ",0,0,0,0,0,0\n";
            }
            continue;
        }
        rerank_elapsed = 0;
        scorer.profile = true;
        scorer.trace = true;
        for (size_t q = first; q < first + count; ++q) {
            scorer.phase = {};
            scorer.expansions.clear();
            scorer.scored.clear();
            run(q, answer);
            uint64_t trace = UINT64_C(14695981039346656037);
            for (uint64_t entry : scorer.expansions) trace = mix(trace, entry);
            for (uint64_t entry : scorer.scored) trace = mix(trace, entry);
            const auto& phase = scorer.phase;
            std::cout << "diagnostic," << ef << ",0," << q + start << ",0,0," << answer_hash(answer)
                      << ',' << trace << ',' << answer.stats.nhops << ',' << answer.stats.ndis
                      << ',' << phase.prep << ',' << phase.score << ',' << phase.restore << ',' << phase.submit
                      << ',' << phase.candidates << ',' << phase.matrix_candidates << '\n';
        }
        if (shortlist) std::cerr << "rerank_avg_us=" << rerank_elapsed / count / 1e3
                                 << " ef_rerank=" << ef << '\n';
        scorer.trace = scorer.profile = false;
    }
    online_pack::active = nullptr;
    require(sched_getcpu() == 8, "CPU affinity changed");
    rusage usage{};
    require(getrusage(RUSAGE_SELF, &usage) == 0, "cannot obtain peak RSS");
    std::cerr << "index_bytes=" << bytes << " load_ms=" << (load_end - load_begin) / 1e6
              << " peak_rss_kib=" << usage.ru_maxrss << " heldout_start=" << start + kCalibration
              << " heldout_count=" << kHeldout << " rounds=" << kRounds << '\n';
}
}

int main(int argc, char** argv) {
    try {
        require(argc >= 2 && knowhere_ime_read_vlenb() == 128 && sched_getcpu() == 8, "expected K3 CPU8");
        require(std::fegetround() == FE_TONEAREST, "expected round to nearest");
        const std::string_view action = argv[1];
        if (action == "prepare-supplement") {
            require(argc == 8, "prepare-supplement DIM GRAPH QUERY ASSETS START MODE");
            prepare_supplement(argv);
        } else if (action == "prepare") {
            require(argc == 8, "prepare DIM GRAPH BASE QUERY ASSETS START");
            prepare(argv);
        } else if (action == "prepare-decision") {
            require(argc == 7, "prepare-decision DIM GRAPH QUERY ASSETS START");
            prepare_decision_assets(argv);
        } else {
            require(action == "serve", "unknown action");
            serving(argc, argv);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
