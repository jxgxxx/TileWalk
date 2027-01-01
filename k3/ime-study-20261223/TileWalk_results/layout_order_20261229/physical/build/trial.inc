// Reuse the exact RVV/IME input ABI, code loading and restoration from December 9.
#define RESTORE_RVV 1
#define PACK_RVV 1
#define main archived_replay_main
#include "replay_prepare.cpp"
#undef main

#include "online_hook.h"
#include "compact_pack.h"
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

enum class Method { rvv, rvv_bfs, ime, ime_bfs, full, hot, compact, hybrid, rvv_scalar_meta, ime_scalar_meta, rvv_pair_meta, ime_pair_meta, full_pair_meta, rvv_segment_meta, row_inline, group_inline, ime_inline, full_tile_inline, budget_fixed, budget_compact };
constexpr std::array kMethods{Method::rvv_segment_meta, Method::row_inline, Method::ime_inline,
                             Method::budget_fixed, Method::budget_compact, Method::full_tile_inline};
constexpr std::array<std::string_view, 6> kMethodNames{
    "rvv_segment_meta", "rvv_row_inline", "ime_row_inline", "ime_budget_fixed", "ime_budget_compact", "ime_full_tile_inline"};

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

std::vector<uint32_t> bfs_order(
        const faiss::HNSW& graph, std::vector<uint32_t>& position) {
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
    require(order.size() == position.size(), "incomplete BFS permutation");
    return order;
}

struct BfsRows {
    std::vector<uint32_t> position;
    std::vector<int8_t> codes;

    BfsRows(const faiss::HNSW& graph, const Vectors& base)
        : position(base.scales.size(), UINT32_MAX), codes(base.codes.size()) {
        const auto order = bfs_order(graph, position);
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
    size_t dimension;

    Tiles(const faiss::HNSW& graph, const Vectors& base,
          const std::vector<uint32_t>& nodes, bool mapped,
          bool inline_metadata = false)
        : tile_bytes((base.dimension + (inline_metadata ? 16 : 0)) * kMaxNeighbors),
          positions(mapped ? base.scales.size() : 0, -1),
          payload(nodes.size() * (tile_bytes / sizeof(Chunk))), dimension(base.dimension) {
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
            if (inline_metadata) {
                auto* pair = dst + dimension * kMaxNeighbors;
                for (size_t slot = 0; slot < neighbors.count; ++slot) {
                    const uint32_t id = graph.neighbors[begin + slot];
                    std::memcpy(pair + 16 * slot, &base.scales[id], sizeof(double));
                    std::memcpy(pair + 16 * slot + sizeof(double), &base.norms[id], sizeof(double));
                }
            }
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

struct BudgetTiles {
    std::vector<uint32_t> mapping;
    std::vector<Tiles::Chunk> payload;
    size_t selected = 0;
    size_t covered_calibration = 0;

    BudgetTiles(const faiss::HNSW& graph, const Vectors& base, const std::vector<size_t>& visits,
                size_t cap, bool compact) : mapping(visits.size(), UINT32_MAX) {
        struct Choice {
            uint32_t node;
            size_t degree;
            size_t width;
            double benefit_per_byte;
        };
        std::vector<Choice> order;
        for (size_t node = 0; node < visits.size(); ++node) {
            if (visits[node] == 0) continue;
            size_t begin, end;
            graph.neighbor_range(node, 0, &begin, &end);
            size_t degree = 0;
            while (begin + degree < end && graph.neighbors[begin + degree] >= 0) ++degree;
            const size_t width = compact ? ((degree + 7) / 8) * 8 : kMaxNeighbors;
            // The prior baseline's frequency rule becomes visit frequency per stored lane.
            order.push_back({static_cast<uint32_t>(node), degree, width,
                             static_cast<double>(visits[node]) / width});
        }
        std::stable_sort(order.begin(), order.end(), [](const Choice& a, const Choice& b) {
            return a.benefit_per_byte > b.benefit_per_byte;
        });
        const size_t map_bytes = mapping.size() * sizeof(mapping[0]);
        require(cap >= map_bytes, "budget too small for positions");
        for (const auto& item : order) {
            const size_t bytes = item.width * (base.dimension + 16);
            if (bytes > cap - this->bytes()) continue;
            const size_t offset = payload.size();
            require(offset <= (UINT32_MAX >> 2) - 1, "tile position does not fit");
            mapping[item.node] = (offset << 2) | (item.width / 8 - 1);
            payload.resize(offset + bytes / sizeof(Tiles::Chunk));
            auto* dst = reinterpret_cast<int8_t*>(payload.data() + offset);
            size_t begin, end;
            graph.neighbor_range(item.node, 0, &begin, &end);
            std::array<const int8_t*, kMaxNeighbors> rows;
            for (size_t i = 0; i < item.degree; ++i) {
                const uint32_t id = graph.neighbors[begin + i];
                rows[i] = base.row(id);
                auto* pair = dst + item.width * base.dimension + 16 * i;
                std::memcpy(pair, &base.scales[id], sizeof(double));
                std::memcpy(pair + sizeof(double), &base.norms[id], sizeof(double));
            }
            pack_by_width(item.width, item.degree, base.dimension, dst, rows.data());
            ++selected;
            covered_calibration += visits[item.node];
        }
        // Keep the retained capacity comparable to the declared logical bytes.
        payload.shrink_to_fit();
    }
    size_t bytes() const {
        return mapping.size() * sizeof(mapping[0]) + payload.size() * sizeof(payload[0]);
    }
    const int8_t* tile(uint32_t node, size_t& width) const {
        const uint32_t entry = mapping[node];
        if (entry == UINT32_MAX) return nullptr;
        width = 8 * ((entry & 3) + 1);
        return reinterpret_cast<const int8_t*>(payload.data() + (entry >> 2));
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

struct TrainingNode {
    size_t visits = 0;
    size_t candidates = 0;
    double time_ns = 0;
};

#include "options.h"
struct Expansion { uint32_t node; uint64_t mask; };
std::vector<Expansion> visits;
struct Scorer final : faiss::DistanceComputer, online_pack::Hook {
    alignas(128) int8_t padded[128]{};
    const Vectors& base;
    const BfsRows* bfs = nullptr;
    const Tiles* tiles = nullptr;
    bool tile_fields_from_rows = false;
    const int8_t* neighborhood_rows = nullptr;
    const BudgetTiles* fixed_tiles = nullptr;
    size_t route_min = 0;
    bool vector_replica = false;
    const BudgetTiles* compact_tiles = nullptr;
    std::vector<double> metadata;
    std::vector<uint64_t> inline_data;
    std::vector<uint32_t> row_positions;
    bool prefetch_rows = false;


    std::vector<uint32_t> original_ids;

    uint32_t original_id(uint32_t id) const {
        return original_ids.empty() ? id : original_ids[id];
    }

    void arrange_rows(faiss::HNSW& graph, size_t n, bool physical_ids) {
        require(graph.entry_point >= 0 && size_t(graph.entry_point) < n &&
                graph.levels.size() == n && graph.offsets.size() == n + 1 &&
                graph.offsets.front() == 0 && graph.offsets.back() == graph.neighbors.size(),
                "invalid HNSW graph for BFS");
        const size_t stride = base.dimension + 16;
        require(n < UINT32_MAX && n * stride == inline_data.size() * sizeof(uint64_t),
                "unexpected row count or stride");
        row_positions.assign(n, UINT32_MAX);
        auto order = bfs_order(graph, row_positions);
        std::vector<uint64_t> physical(inline_data.size());
        const auto* src = reinterpret_cast<const int8_t*>(inline_data.data());
        auto* dst = reinterpret_cast<int8_t*>(physical.data());
        for (size_t pos = 0; pos < n; ++pos) {
            const uint32_t id = order[pos];
            require(id < n && row_positions[id] == pos, "invalid BFS permutation");
            std::memcpy(dst + pos * stride, src + size_t(id) * stride, stride);
        }
        inline_data.swap(physical);
        if (!physical_ids) return;

        // Keep slot order, upper levels and sentinels. Physical IDs address
        // the rows directly, so the forward map can be freed after the build.
        original_ids.swap(order);
        const auto levels = graph.levels;
        const auto offsets = graph.offsets;
        const auto* edges = graph.neighbors.data();
        const std::vector<faiss::HNSW::storage_idx_t> neighbors(edges, edges + graph.neighbors.size());
        graph.entry_point = row_positions[graph.entry_point];
        for (size_t pos = 0; pos < n; ++pos) {
            const size_t id = original_ids[pos];
            graph.levels[pos] = levels[id];
            const size_t begin = offsets[id], end = offsets[id + 1];
            const size_t target = graph.offsets[pos];
            require(end >= begin && end <= neighbors.size() &&
                    end - begin == size_t(graph.cum_nb_neighbors(levels[id])),
                    "invalid HNSW level span");
            graph.offsets[pos + 1] = target + (end - begin);
            for (size_t j = begin; j < end; ++j) {
                const auto other = neighbors[j];
                require(other < 0 || size_t(other) < n, "invalid neighbor ID");
                graph.neighbors[target + (j - begin)] = other < 0 ? other :
                        static_cast<faiss::HNSW::storage_idx_t>(row_positions[other]);
            }
        }
        require(graph.offsets.back() == neighbors.size(), "changed HNSW edge capacity");
        std::vector<uint32_t>().swap(row_positions);
    }
    std::vector<uint64_t> group_data;

    const int8_t* record(uint32_t id) const {
        if (method == Method::group_inline) {
            return reinterpret_cast<const int8_t*>(group_data.data()) +
                   (id / 4) * 4 * (base.dimension + 16) + (id % 4) * base.dimension;
        }
        if (!row_positions.empty()) id = row_positions[id];
        return reinterpret_cast<const int8_t*>(inline_data.data()) + id * (base.dimension + 16);
    }

    void load_pair(const int8_t* record, uint32_t id, double& scale, double& norm) const {
        const size_t offset = method == Method::group_inline
            ? (4 - id % 4) * base.dimension + (id % 4) * 16 : base.dimension;
        std::memcpy(&scale, record + offset, sizeof(double));
        std::memcpy(&norm, record + offset + sizeof(double), sizeof(double));
    }
    std::vector<TrainingNode>* training = nullptr;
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
        : base(base), metadata(base.scales.size() * 2),
          inline_data(base.scales.size() * (base.dimension + 16) / 8),
          group_data(inline_data.size()),
          query{base.dimension, std::vector<int8_t>(base.dimension),
                std::vector<double>(1), std::vector<double>(1)} {
        for (size_t i = 0; i < base.scales.size(); ++i) {
            metadata[2 * i] = base.scales[i];
            metadata[2 * i + 1] = base.norms[i];
            auto* row = reinterpret_cast<int8_t*>(inline_data.data()) + i * (base.dimension + 16);
            auto* group = reinterpret_cast<int8_t*>(group_data.data()) + (i / 4) * 4 * (base.dimension + 16);
            std::memcpy(row, base.row(i), base.dimension);
            std::memcpy(row + base.dimension, metadata.data() + 2 * i, 16);
            std::memcpy(group + (i % 4) * base.dimension, base.row(i), base.dimension);
            std::memcpy(group + 4 * base.dimension + (i % 4) * 16, metadata.data() + 2 * i, 16);
        }
    }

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
        if (native_mode || pair_mode || slab_mode) std::memcpy(padded,query.row(0),base.dimension);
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
        scored.push_back((uint64_t(original_id(id)) << 32) | std::bit_cast<uint32_t>(score));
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
            if(level==0) visits.push_back({uint32_t(id),0});
            expansions.push_back((uint64_t(level) << 32) | original_id(id));
        }
    }

    void submit_time(double start) override {
        phase.submit += ns() - start;
    }

    void score(int node, const uint32_t* ids, const uint8_t* slots,
               size_t count, float* distances) override {
        if (collect_masks && (trace || training)) {
            uint64_t mask=0;
            for(size_t i=0;i<count;++i) mask|=1ULL<<slots[i];
            std::fwrite(&node,4,1,collect_masks);
            std::fwrite(&mask,8,1,collect_masks);
        }
        if (trace) {
            eligible+=count;
            require(!visits.empty() && visits.back().node==uint32_t(node),"missing expansion");
            for(size_t i=0;i<count;++i) visits.back().mask|=uint64_t(1)<<slots[i];
        }
        if (active_layout && active_layout->offsets[node]!=active_layout->offsets[node+1]) {
            if(trace) served+=count;
            active_layout->score(node,slots,count,padded,query.scales[0],query.norms[0],distances);
            if(trace) for(size_t i=0;i<count;++i) record_score(ids[i],distances[i]);
            return;
        }
        if (pair_mode) {
            paired.score(node,slots,count,padded,query.scales[0],query.norms[0],distances);
            if(trace) for(size_t i=0;i<count;++i) record_score(ids[i],distances[i]);
            return;
        }
        if (popularity != nullptr) {
            ++(*popularity)[node];
        }
        const double start = profile ? ns() : 0;
        size_t stored_width = kMaxNeighbors;
        const BudgetTiles* budget = method == Method::budget_fixed ? fixed_tiles :
                                    (method == Method::budget_compact ? compact_tiles : nullptr);
        const int8_t* replica = budget != nullptr && (vector_replica || count >= route_min)
            ? budget->tile(node, stored_width) : nullptr;
        const int8_t* tile = budget != nullptr ? (vector_replica ? nullptr : replica)
                             : (tiles != nullptr ? tiles->for_node(node) : nullptr);
        const bool inline_record = method == Method::row_inline || method == Method::group_inline ||
                                   method == Method::ime_inline || budget != nullptr;
        const bool compact = method == Method::compact || method == Method::ime_pair_meta ||
                             method == Method::ime_scalar_meta || method == Method::ime_inline ||
            (method == Method::hybrid && count >= 12);
        const size_t width = compact ? ((count + 7) / 8) * 8 : kMaxNeighbors;
        const bool pack = compact || method == Method::ime || method == Method::ime_bfs;
        std::array<const int8_t*, kMaxNeighbors> rows;
        const auto* fused=fused_mode?(neighborhood_rows ? neighborhood_rows+size_t(node)*32*(base.dimension+16) : (vector_replica?replica:tile)):nullptr;
        if(fused && !tile){
            auto* coords=fused+(head_mode?512:0);
            for(size_t i=0;i<count;++i) rows[i]=coords+slots[i]*base.dimension;
        } else if (neighborhood_rows != nullptr) {
            const size_t row_bytes = base.dimension + 16;
            const auto* block = neighborhood_rows + size_t(node) * kMaxNeighbors * row_bytes;
            for (size_t i = 0; i < count; ++i) {
                rows[i] = block + slots[i] * row_bytes;
            }
        } else if (vector_replica && replica != nullptr) {
            for (size_t i = 0; i < count; ++i) {
                rows[i] = replica + slots[i] * (base.dimension + 16);
            }
        } else if (pack || tile == nullptr) {
            const bool reordered = method == Method::rvv_bfs || method == Method::ime_bfs;
            for (size_t i = 0; i < count; ++i) {
                rows[i] = reordered ? bfs->codes.data() + bfs->position[ids[i]] * base.dimension
                                    : (inline_record ? record(ids[i]) : base.row(ids[i]));
            }
        }
        if (pack) {
            if (compact) {
                pack_by_width(width, count, base.dimension, scratch.data(), rows.data());
            } else {
                Hop shape{};
                shape.count = count;
                build_tile_row_rvv(shape, base.dimension, scratch.data(), [&](size_t i) { return rows[i]; });
            }
            tile = scratch.data();
        }
        const double prepared = profile ? ns() : 0;
        if (tile != nullptr) {
            if(head_mode) tile+=512;
            if(native_mode) {
                native32(padded,tile,base.dimension/32,dot.data());
            } else if (compact || budget != nullptr) {
                score_by_width(pack ? width : stored_width, query.row(0), tile,
                               base.dimension / kTileWidth, dot.data());
            } else {
                knowhere_ime_int8_ip_1x32_k(query.row(0), tile, base.dimension / kTileWidth, dot.data());
            }
            if (!pack && !fused) {
                // Active adjacency slots are strictly increasing, so this is safe in place.
                for (size_t i = 0; i < count; ++i) {
                    dot[i] = dot[slots[i]];
                }
            }
        } else {
            if (prefetch_rows) {
                // Eligible rows only. Cover code bytes and both local recovery fields.
                for (size_t i = 0; i < count; ++i) {
                    const int8_t* row = rows[i];
                    asm volatile("prefetch.r 0(%0)\n\t"
                                 "prefetch.r 64(%0)\n\t"
                                 "prefetch.r 0(%1)"
                                 :: "r"(row), "r"(row + base.dimension));
                }
            }
            rvv_scores(query.row(0), rows.data(), count, base.dimension, dot.data(), true);
        }
        const double calculated = profile ? ns() : 0;
        const double query_scale = query.scales[0];
        const double query_norm = query.norms[0];
        if(fused){
            recover_vector(fused+(head_mode?0:32*base.dimension),dot.data(),slots,count,
                           query_scale,query_norm,distances,!tile);
        } else if (method == Method::full_tile_inline || (budget != nullptr && tile != nullptr)) {
            const auto* metadata = tile + stored_width * base.dimension;
            for (size_t i = 0; i < count; ++i) {
                double scale, norm;
                const auto* pair = tile_fields_from_rows
                    ? record(ids[i]) + base.dimension
                    : metadata + 16 * slots[i];
                std::memcpy(&scale, pair, sizeof(double));
                std::memcpy(&norm, pair + sizeof(double), sizeof(double));
                const double inner = (static_cast<double>(dot[i]) * query_scale) * scale;
                distances[i] = static_cast<float>((query_norm + norm) - 2.0 * inner);
            }
        } else if (inline_record) {
            for (size_t i = 0; i < count; ++i) {
                double scale, norm;
                load_pair(rows[i], ids[i], scale, norm);
                const double inner = (static_cast<double>(dot[i]) * query_scale) * scale;
                distances[i] = static_cast<float>((query_norm + norm) - 2.0 * inner);
            }
        } else if (method == Method::rvv_scalar_meta || method == Method::ime_scalar_meta) {
            const double* scales = base.scales.data();
            const double* norms = base.norms.data();
            for (size_t i = 0; i < count; ++i) {
                const uint32_t id = ids[i];
                const double inner = (static_cast<double>(dot[i]) * query_scale) * scales[id];
                distances[i] = static_cast<float>((query_norm + norms[id]) - 2.0 * inner);
            }
        } else if (method == Method::rvv_segment_meta) {
            const size_t vl = __riscv_vsetvl_e32m1(count);
            const auto id = __riscv_vle32_v_u32m1(ids, vl);
            const auto offsets = __riscv_vsll_vx_u32m1(id, 4, vl);
            const auto components = __riscv_vluxseg2ei32_v_f64m2x2(metadata.data(), offsets, vl);
            const auto scales = __riscv_vget_v_f64m2x2_f64m2(components, 0);
            const auto norms = __riscv_vget_v_f64m2x2_f64m2(components, 1);
            const auto dots = __riscv_vle32_v_i32m1(dot.data(), vl);
            auto inner = __riscv_vfwcvt_f_x_v_f64m2(dots, vl);
            inner = __riscv_vfmul_vf_f64m2(inner, query_scale, vl);
            inner = __riscv_vfmul_vv_f64m2(inner, scales, vl);
            inner = __riscv_vfmul_vf_f64m2(inner, 2.0, vl);
            const auto sum = __riscv_vfadd_vf_f64m2(norms, query_norm, vl);
            const auto distance = __riscv_vfsub_vv_f64m2(sum, inner, vl);
            __riscv_vse32_v_f32m1(distances, __riscv_vfncvt_f_f_w_f32m1(distance, vl), vl);
        } else if (method == Method::rvv_pair_meta || method == Method::ime_pair_meta ||
                   method == Method::full_pair_meta) {
            for (size_t i = 0; i < count; ++i) {
                const double* input = metadata.data() + 2 * ids[i];
                const double inner = (static_cast<double>(dot[i]) * query_scale) * input[0];
                distances[i] = static_cast<float>((query_norm + input[1]) - 2.0 * inner);
            }
        } else {
            restore_hop_rvv(dot.data(), ids, count, query_scale, query_norm,
                            base.scales.data(), base.norms.data(), distances);
        }
        if (profile) {
            phase.prep += prepared - start;
            phase.score += calculated - prepared;
            const double restored = ns();
            phase.restore += restored - calculated;
            if (training != nullptr) {
                auto& entry = (*training)[node];
                ++entry.visits;
                entry.candidates += count;
                entry.time_ns += restored - start;
            }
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

void configure(Scorer& score, Method method, const Tiles& inline_full) {
    score.method = method;
    score.tiles = method == Method::full_tile_inline ? &inline_full : nullptr;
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
    require(index && index->ntotal == parse_unsigned(argv[9]) && index->d == dimension &&
            index->metric_type == faiss::METRIC_L2 &&
            index->hnsw.search_method == faiss::HNSW::SM_DEFAULT &&
            index->hnsw.nb_neighbors(0) == kMaxNeighbors,
            "expected HNSW Flat L2 graph with matching size and M=16");
    const auto base = load_vectors(argv[4], dimension, 0, index->ntotal);
    const auto inputs = float_queries(argv[5], dimension, start, kCalibration + kHeldout);
    const auto row = [&](size_t i) { return inputs.data() + i * dimension; };
    std::vector<float> truth_dist(kHeldout * kTop);
    std::vector<faiss::idx_t> truth(kHeldout * kTop), fp32(kHeldout * kTop);
    std::vector<float> fp32_dist(kHeldout * kTop);
    faiss::SearchParametersHNSW params;
    params.efSearch = parse_unsigned(argv[8]);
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
    std::vector<uint32_t> nodes(index->ntotal);
    std::iota(nodes.begin(), nodes.end(), 0);
    std::vector<size_t> visits(index->ntotal);
    scorer.popularity = &visits;
    for (size_t i = 0; i < kCalibration; ++i) search(*index, scorer, *visited, params, row(i));
    scorer.popularity = nullptr;
    const auto& graph = index->hnsw;
    const size_t common_bytes = graph.neighbors.size() * sizeof(graph.neighbors[0]) +
        graph.offsets.size() * sizeof(graph.offsets[0]) + graph.levels.size() * sizeof(graph.levels[0]) +
        base.codes.size() + (base.scales.size() + base.norms.size()) * sizeof(double);
    const size_t cap = common_bytes / 4;
    const BudgetTiles fixed(graph, base, visits, cap, false);
    const BudgetTiles compact(graph, base, visits, cap, true);
    scorer.fixed_tiles = &fixed;
    scorer.compact_tiles = &compact;
    const Tiles inline_full(graph, base, nodes, false, true);
    std::cerr << "dataset=" << dataset << " cpu=" << sched_getcpu() << " ef=" << params.efSearch
              << " common_bytes=" << common_bytes << " cap=" << cap
              << " fixed_bytes=" << fixed.bytes() << " fixed_tiles=" << fixed.selected
              << " fixed_calibration_hits=" << fixed.covered_calibration
              << " compact_bytes=" << compact.bytes() << " compact_tiles=" << compact.selected
              << " compact_calibration_hits=" << compact.covered_calibration
              << " inline_bytes=" << inline_full.bytes() << '\n';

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
            configure(scorer, method, inline_full);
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
            configure(scorer, kMethods[mi], inline_full);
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
        configure(scorer, kMethods[mi], inline_full);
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

