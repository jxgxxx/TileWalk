// Reuse the exact RVV/IME input ABI, code loading and restoration from December 9.
#define RESTORE_RVV 1
#define PACK_RVV 1
#define main archived_replay_main
#include "replay_prepare.cpp"
#undef main

#include "online_hook.h"
#include <faiss/IndexHNSW.h>
#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/impl/VisitedTable.h>
#include <faiss/index_io.h>

#include <cfenv>
#include <memory>
#include <numeric>
#include <random>

namespace online_pack {
thread_local Hook* active = nullptr;

double clock_ns() {
    return ns();
}
}

namespace {
constexpr size_t kTop = 10;
constexpr size_t kCalibration = 128;
constexpr size_t kHeldout = 384;
constexpr size_t kRounds = 6;

enum class Method { rvv, rvv_bfs, ime, ime_bfs, full, hot };
constexpr std::array kMethods{Method::rvv, Method::rvv_bfs, Method::ime,
                             Method::ime_bfs, Method::full, Method::hot};
constexpr std::array<std::string_view, 6> kMethodNames{
    "rvv4", "rvv4_bfs", "ime_online", "ime_online_bfs", "ime_prepack_all", "ime_prepack_hot"};

std::vector<float> float_queries(const char* path, size_t dimension, size_t start, size_t count) {
    std::ifstream input(path, std::ios::binary);
    require(bool(input), "cannot read query vectors");
    input.seekg(start * (sizeof(uint32_t) + dimension * sizeof(float)));
    std::vector<float> values(dimension * count);
    for (size_t i = 0; i < count; ++i) {
        uint32_t prefix;
        input.read(reinterpret_cast<char*>(&prefix), sizeof(prefix));
        input.read(reinterpret_cast<char*>(values.data() + i * dimension),
                   dimension * sizeof(float));
        require(bool(input) && prefix == dimension, "invalid query vector");
    }
    return values;
}

struct BfsRows {
    std::vector<uint32_t> position;
    std::vector<int8_t> codes;

    BfsRows(const faiss::HNSW& graph, const Vectors& base)
        : position(base.scales.size(), UINT32_MAX), codes(base.codes.size()) {
        std::vector<uint32_t> order;
        order.reserve(position.size());
        auto add = [&](uint32_t id) {
            if (position[id] == UINT32_MAX) {
                position[id] = order.size();
                order.push_back(id);
            }
        };
        size_t walked = 0;
        for (size_t root = 0; root <= position.size(); ++root) {
            if (root == 0) {
                add(graph.entry_point);
            } else {
                add(root - 1);
            }
            for (; walked < order.size(); ++walked) {
                size_t begin, end;
                graph.neighbor_range(order[walked], 0, &begin, &end);
                for (size_t j = begin; j < end && graph.neighbors[j] >= 0; ++j) {
                    add(graph.neighbors[j]);
                }
            }
        }
        for (size_t i = 0; i < order.size(); ++i) {
            std::memcpy(codes.data() + i * base.dimension, base.row(order[i]), base.dimension);
        }
    }
};

struct Tiles {
    struct alignas(128) Chunk {
        std::array<int8_t, 128> data;
    };

    size_t tile_bytes;
    std::vector<int32_t> positions;
    std::vector<Chunk> payload;

    Tiles(const faiss::HNSW& graph, const Vectors& base,
          const std::vector<uint32_t>& nodes, bool mapped)
        : tile_bytes(base.dimension * kMaxNeighbors),
          positions(mapped ? base.scales.size() : 0, -1),
          payload(nodes.size() * (tile_bytes / sizeof(Chunk))) {
        for (size_t i = 0; i < nodes.size(); ++i) {
            const uint32_t node = nodes[i];
            if (mapped) {
                positions[node] = i;
            } else {
                require(node == i, "full tiles must use logical node IDs");
            }
            size_t begin, end;
            graph.neighbor_range(node, 0, &begin, &end);
            Hop neighbors{};
            for (size_t j = begin; j < end && graph.neighbors[j] >= 0; ++j) {
                ++neighbors.count;
            }
            int8_t* dst = reinterpret_cast<int8_t*>(payload.data()) + i * tile_bytes;
            build_tile_row_rvv(neighbors, base.dimension, dst, [&](size_t n) {
                return base.row(graph.neighbors[begin + n]);
            });
        }
    }

    const int8_t* for_node(uint32_t node) const {
        const int32_t slot = positions.empty() ? static_cast<int32_t>(node) : positions[node];
        return slot >= 0 ? reinterpret_cast<const int8_t*>(payload.data()) + slot * tile_bytes
                         : nullptr;
    }

    size_t bytes() const {
        return payload.size() * sizeof(Chunk) + positions.size() * sizeof(int32_t);
    }
};

struct Times {
    double prep = 0;
    double score = 0;
    double restore = 0;
    double submit = 0;
    size_t nonempty = 0;
    size_t candidates = 0;
    size_t matrix_steps = 0;
    size_t matrix_candidates = 0;
};

struct Scorer final : faiss::DistanceComputer, online_pack::Hook {
    const Vectors& base;
    const BfsRows* bfs = nullptr;
    const Tiles* tiles = nullptr;
    std::vector<size_t>* popularity = nullptr;
    Vectors query;
    Method method = Method::rvv;
    bool verify = false;
    bool trace = false;
    std::vector<uint64_t> expansions;
    std::vector<uint64_t> scored;
    Times phase;
    alignas(128) std::array<int8_t, kMaxNeighbors * kMaxDimension> scratch;
    alignas(128) std::array<int32_t, kMaxNeighbors> dot;

    explicit Scorer(const Vectors& base)
        : base(base), query{base.dimension, std::vector<int8_t>(base.dimension),
                            std::vector<double>(1), std::vector<double>(1)} {}

    void set_query(const float* x) override {
        double maximum = 0.0;
        double norm = 0.0;
        for (size_t i = 0; i < base.dimension; ++i) {
            const double v = x[i];
            maximum = std::max(maximum, std::abs(v));
            norm += v * v;
        }
        query.norms[0] = norm;
        query.scales[0] = maximum > 0.0 ? maximum / 127.0 : 1.0;
        for (size_t i = 0; i < base.dimension; ++i) {
            query.codes[i] = static_cast<int8_t>(
                std::clamp(std::round(x[i] / query.scales[0]), -127.0, 127.0));
        }
    }

    int32_t oracle_dot(uint32_t id) const {
        int64_t value = 0;
        const int8_t* b = base.row(id);
        const int8_t* q = query.row(0);
        for (size_t i = 0; i < base.dimension; ++i) {
            value += int64_t(q[i]) * b[i];
        }
        return static_cast<int32_t>(value);
    }

    void record_score(uint32_t id, float score) {
        scored.push_back((uint64_t(id) << 32) | std::bit_cast<uint32_t>(score));
    }

    float operator()(faiss::idx_t id) override {
        int32_t value;
        if (!batch) {
            value = oracle_dot(id);
        } else {
            const int8_t* b = base.row(id);
            rvv_scores(query.row(0), &b, 1, base.dimension, &value, true);
        }
        const float distance = restore_distance(value, base, query, id, 0);
        if (trace) {
            record_score(id, distance);
        }
        return distance;
    }

    void distances_batch_4(faiss::idx_t i0, faiss::idx_t i1, faiss::idx_t i2,
                           faiss::idx_t i3, float& d0, float& d1, float& d2,
                           float& d3) override {
        if (!batch) {
            faiss::DistanceComputer::distances_batch_4(i0, i1, i2, i3, d0, d1, d2, d3);
            return;
        }
        const std::array<uint32_t, 4> ids{uint32_t(i0), uint32_t(i1), uint32_t(i2), uint32_t(i3)};
        const std::array<const int8_t*, 4> rows{base.row(i0), base.row(i1), base.row(i2), base.row(i3)};
        int32_t dots[4];
        float distances[4];
        rvv_scores(query.row(0), rows.data(), 4, base.dimension, dots, true);
        restore_hop_rvv(dots, ids.data(), 4, query.scales[0], query.norms[0],
                        base.scales.data(), base.norms.data(), distances);
        d0 = distances[0]; d1 = distances[1]; d2 = distances[2]; d3 = distances[3];
        if (trace) {
            for (size_t i = 0; i < 4; ++i) {
                record_score(ids[i], distances[i]);
            }
        }
    }

    float symmetric_dis(faiss::idx_t, faiss::idx_t) override {
        throw std::logic_error("symmetric distance is only used during construction");
    }

    void expanded(int level, int id) override {
        if (trace) {
            expansions.push_back((uint64_t(level) << 32) | uint32_t(id));
        }
    }

    void submit_time(double start) override {
        phase.submit += ns() - start;
    }

    void score(int node, const uint32_t* ids, const uint8_t* slots,
               size_t count, float* distances) override {
        if (popularity != nullptr) {
            ++(*popularity)[node];
        }
        const double start = profile ? ns() : 0;
        const int8_t* tile = tiles != nullptr ? tiles->for_node(node) : nullptr;
        const bool pack = method == Method::ime || method == Method::ime_bfs;
        std::array<const int8_t*, kMaxNeighbors> rows;
        if (pack || tile == nullptr) {
            const bool reordered = method == Method::rvv_bfs || method == Method::ime_bfs;
            for (size_t i = 0; i < count; ++i) {
                rows[i] = reordered ? bfs->codes.data() + bfs->position[ids[i]] * base.dimension
                                    : base.row(ids[i]);
            }
        }
        if (pack) {
            Hop shape{};
            shape.count = count;
            build_tile_row_rvv(shape, base.dimension, scratch.data(), [&](size_t i) { return rows[i]; });
            tile = scratch.data();
        }
        const double prepared = profile ? ns() : 0;
        if (tile != nullptr) {
            knowhere_ime_int8_ip_1x32_k(query.row(0), tile, base.dimension / kTileWidth, dot.data());
            if (!pack) {
                // Active adjacency slots are strictly increasing, so this is safe in place.
                for (size_t i = 0; i < count; ++i) {
                    dot[i] = dot[slots[i]];
                }
            }
        } else {
            rvv_scores(query.row(0), rows.data(), count, base.dimension, dot.data(), true);
        }
        const double calculated = profile ? ns() : 0;
        restore_hop_rvv(dot.data(), ids, count, query.scales[0], query.norms[0],
                        base.scales.data(), base.norms.data(), distances);
        if (profile) {
            phase.prep += prepared - start;
            phase.score += calculated - prepared;
            phase.restore += ns() - calculated;
            ++phase.nonempty;
            phase.candidates += count;
            if (tile) {
                ++phase.matrix_steps;
                phase.matrix_candidates += count;
            }
        }
        if (verify || trace) {
            for (size_t i = 0; i < count; ++i) {
                if (verify) {
                    const int32_t expected = oracle_dot(ids[i]);
                    require(dot[i] == expected, "INT32 dot mismatch");
                    require(std::bit_cast<uint32_t>(distances[i]) ==
                            std::bit_cast<uint32_t>(restore_distance(expected, base, query, ids[i], 0)),
                            "FP32 distance mismatch");
                }
                if (trace) {
                    record_score(ids[i], distances[i]);
                }
            }
        }
    }
};

struct Answer {
    std::array<faiss::idx_t, kTop> ids;
    std::array<float, kTop> distances;
    faiss::HNSWStats stats;
};

Answer search(const faiss::IndexHNSWFlat& index, Scorer& scorer, faiss::VisitedTable& visited,
              const faiss::SearchParametersHNSW& params, const float* query) {
    using RH = faiss::HeapBlockResultHandler<faiss::HNSW::C_distance>;
    Answer answer;
    RH block(1, answer.distances.data(), answer.ids.data(), kTop);
    RH::SingleResultHandler result(block);
    result.begin(0);
    scorer.set_query(query);
    answer.stats = index.hnsw.search(scorer, &index, result, visited, &params);
    result.end();
    visited.advance();
    return answer;
}

size_t overlap(const faiss::idx_t* truth, const faiss::idx_t* output) {
    size_t hits = 0;
    for (size_t i = 0; i < kTop; ++i) {
        hits += std::find(truth, truth + kTop, output[i]) != truth + kTop;
    }
    return hits;
}

void configure(Scorer& score, Method method, const Tiles& full, const Tiles& hot) {
    score.method = method;
    score.tiles = method == Method::full ? &full : (method == Method::hot ? &hot : nullptr);
}

void print_row(std::string_view dataset, std::string_view mode, size_t round, size_t query_id,
               size_t method, double elapsed, const Answer& answer, const Times& t) {
    std::cout << dataset << ',' << mode << ',' << round << ',' << query_id
              << ',' << kMethodNames[method] << ',' << elapsed << ','
              << answer.stats.nhops << ',' << answer.stats.ndis << ','
              << t.prep << ',' << t.score << ',' << t.restore << ',' << t.submit << ','
              << t.nonempty << ',' << t.candidates << ',' << t.matrix_steps << ','
              << t.matrix_candidates << '\n';
}

void experiment(char** argv) {
    const std::string_view dataset = argv[1];
    const size_t dimension = parse_unsigned(argv[2]);
    const size_t start = parse_unsigned(argv[6]);
    const uint32_t random_seed = parse_unsigned(argv[7]);
    require(dimension == 96 || dimension == 128, "expected a 96/128 dimension data set");
    require(knowhere_ime_read_vlenb() == 128 && sched_getcpu() == 8, "expected IME CPU8");
    require(std::fegetround() == FE_TONEAREST, "expected round to nearest");

    std::unique_ptr<faiss::Index> loaded(faiss::read_index(argv[3]));
    auto* index = dynamic_cast<faiss::IndexHNSWFlat*>(loaded.get());
    require(index && index->ntotal == 100000 && index->d == dimension &&
            index->metric_type == faiss::METRIC_L2 &&
            index->hnsw.search_method == faiss::HNSW::SM_DEFAULT &&
            index->hnsw.nb_neighbors(0) == kMaxNeighbors,
            "expected the archived 100K HNSW Flat L2 graph with M=16");
    const auto base = load_vectors(argv[4], dimension, 0, index->ntotal);
    const auto inputs = float_queries(argv[5], dimension, start, kCalibration + kHeldout);
    const auto row = [&](size_t i) { return inputs.data() + i * dimension; };
    std::vector<float> truth_dist(kHeldout * kTop);
    std::vector<faiss::idx_t> truth(kHeldout * kTop), fp32(kHeldout * kTop);
    std::vector<float> fp32_dist(kHeldout * kTop);
    faiss::SearchParametersHNSW params;
    params.efSearch = 64;
    params.bounded_queue = true;
    params.check_relative_distance = true;
    index->storage->search(kHeldout, row(kCalibration), kTop, truth_dist.data(), truth.data());
    index->search(kHeldout, row(kCalibration), kTop, fp32_dist.data(), fp32.data(), &params);
    // The online INT8 scorer does not need the original FP32 rows.
    require(index->own_fields, "loaded index must own its FP32 storage");
    delete index->storage;
    index->storage = nullptr;

    auto visited = faiss::VisitedTable::create(index->ntotal, index->hnsw.use_visited_hashset);
    Scorer scorer(base);
    online_pack::active = &scorer;
    std::vector<size_t> popularity(index->ntotal);
    scorer.popularity = &popularity;
    for (size_t i = 0; i < kCalibration; ++i) {
        search(*index, scorer, *visited, params, row(i));
    }
    scorer.popularity = nullptr;

    std::vector<uint32_t> nodes(index->ntotal);
    std::iota(nodes.begin(), nodes.end(), 0);
    const double full_begin = ns();
    const Tiles full(index->hnsw, base, nodes, false);
    const double full_ns = ns() - full_begin;
    const double bfs_begin = ns();
    const BfsRows bfs(index->hnsw, base);
    const double bfs_ns = ns() - bfs_begin;
    scorer.bfs = &bfs;
    // The extra budget is 25% of the graph plus INT8 codes, scales and norms.
    const auto& graph = index->hnsw;
    const size_t graph_bytes = graph.neighbors.size() * sizeof(graph.neighbors[0]) +
        graph.offsets.size() * sizeof(graph.offsets[0]) + graph.levels.size() * sizeof(graph.levels[0]);
    const size_t common_bytes = graph_bytes + base.codes.size() +
        (base.scales.size() + base.norms.size()) * sizeof(double);
    const double hot_begin = ns();
    std::stable_sort(nodes.begin(), nodes.end(), [&](uint32_t a, uint32_t b) {
        return popularity[a] > popularity[b];
    });
    const size_t extra_budget = common_bytes / 4;
    const size_t tile_limit = (extra_budget - nodes.size() * sizeof(int32_t)) / full.tile_bytes;
    auto last_used = std::find_if(nodes.begin(), nodes.end(), [&](uint32_t i) {
        return popularity[i] == 0;
    });
    nodes.resize(std::min(tile_limit, static_cast<size_t>(last_used - nodes.begin())));
    const Tiles hot(index->hnsw, base, nodes, true);
    const double hot_ns = ns() - hot_begin;
    std::cerr << "dataset=" << dataset << " cpu=" << sched_getcpu() << " ef=64"
              << " graph_bytes=" << graph_bytes << " common_bytes=" << common_bytes
              << " bfs_map_bytes=" << bfs.position.size() * sizeof(uint32_t)
              << " full_bytes=" << full.bytes() << " hot_bytes=" << hot.bytes()
              << " hot_tiles=" << nodes.size() << " hot_budget=" << extra_budget
              << " full_build_ns=" << full_ns << " hot_build_ns=" << hot_ns
              << " bfs_build_ns=" << bfs_ns << '\n';

    size_t quant_hits = 0;
    size_t fp32_hits = 0;
    size_t distance_checks = 0;
    for (size_t q = 0; q < kHeldout; ++q) {
        scorer.trace = true;
        scorer.batch = false;  // Unmodified Faiss four-at-a-time path, scalar INT64 dot.
        scorer.expansions.clear();
        scorer.scored.clear();
        const auto reference = search(*index, scorer, *visited, params, row(q + kCalibration));
        const auto expansions = scorer.expansions;
        const auto scored = scorer.scored;
        quant_hits += overlap(truth.data() + q * kTop, reference.ids.data());
        fp32_hits += overlap(truth.data() + q * kTop, fp32.data() + q * kTop);
        scorer.batch = true;
        scorer.verify = true;
        for (const Method method : kMethods) {
            configure(scorer, method, full, hot);
            scorer.expansions.clear();
            scorer.scored.clear();
            const auto actual = search(*index, scorer, *visited, params, row(q + kCalibration));
            require(actual.ids == reference.ids && actual.stats.nhops == reference.stats.nhops &&
                    actual.stats.ndis == reference.stats.ndis && scorer.expansions == expansions &&
                    scorer.scored == scored, "Faiss query order or navigation mismatch");
            for (size_t i = 0; i < kTop; ++i) {
                require(std::bit_cast<uint32_t>(actual.distances[i]) ==
                        std::bit_cast<uint32_t>(reference.distances[i]), "top10 bits mismatch");
            }
            distance_checks += scored.size();
        }
        scorer.verify = false;
    }
    scorer.trace = false;
    std::cerr << "verified_queries=" << kHeldout << " variants=" << kMethods.size()
              << " scored_events_checked=" << distance_checks << " int8_truth_hits=" << quant_hits
              << " fp32_truth_hits=" << fp32_hits << " recall_denominator=" << kHeldout * kTop << '\n';

    std::cout << std::fixed << std::setprecision(1)
              << "dataset,mode,round,query_id,method,total_ns,hops,distances,prepare_ns,score_ns,"
                 "restore_ns,submit_ns,nonempty,candidates,matrix_steps,matrix_candidates\n";
    std::array<size_t, kHeldout> order;
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(random_seed);
    for (size_t r = 0; r < kRounds; ++r) {
        std::shuffle(order.begin(), order.end(), rng);
        for (size_t m = 0; m < kMethods.size(); ++m) {
            const size_t mi = (m + r + random_seed) % kMethods.size();
            configure(scorer, kMethods[mi], full, hot);
            for (size_t warm = 0; warm < 32; ++warm) {
                search(*index, scorer, *visited, params, row(warm));
            }
            for (size_t q : order) {
                const double begin = ns();
                const auto answer = search(*index, scorer, *visited, params, row(q + kCalibration));
                const double elapsed = ns() - begin;
                print_row(dataset, "formal", r, q + start + kCalibration, mi, elapsed, answer, {});
            }
        }
    }
    scorer.profile = true;
    for (size_t mi = 0; mi < kMethods.size(); ++mi) {
        configure(scorer, kMethods[mi], full, hot);
        for (size_t q : order) {
            scorer.phase = {};
            const double begin = ns();
            const auto answer = search(*index, scorer, *visited, params, row(q + kCalibration));
            const double elapsed = ns() - begin;
            print_row(dataset, "stage", 0, q + start + kCalibration, mi, elapsed, answer, scorer.phase);
        }
    }
    online_pack::active = nullptr;
}
}

int main(int argc, char** argv) {
    try {
        require(argc == 8, "usage: online DATASET DIM GRAPH BASE QUERIES START SEED");
        experiment(argv);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
