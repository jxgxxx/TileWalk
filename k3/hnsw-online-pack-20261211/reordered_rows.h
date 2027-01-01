#pragma once

#include <faiss/impl/HNSW.h>
#include <queue>

namespace {
struct ReorderedRows {
    static constexpr size_t window = 16;
    const size_t dimension;
    std::vector<uint32_t> position;
    std::vector<uint64_t> records;
    std::vector<int8_t> codes;
    std::vector<double> pairs;
    std::vector<uint32_t> sorted_neighbors;

    ReorderedRows(const faiss::HNSW& graph, const Vectors& base, bool presort)
        : dimension(base.dimension), position(base.scales.size(), UINT32_MAX),
          records(base.scales.size() * (dimension + 16) / sizeof(uint64_t)),
          codes(base.codes.size()), pairs(base.scales.size() * 2) {
        const size_t size = position.size();
        std::vector<std::vector<uint32_t>> incoming(size);
        for (size_t node = 0; node < size; ++node) {
            for_neighbors(graph, node, [&](uint32_t next) { incoming[next].push_back(node); });
        }

        // A batched form of the sliding-window objective in RVANNS §5.
        // Order by score, then by smaller original ID for repeatable ties.
        using Rank = std::pair<int32_t, uint32_t>;
        std::priority_queue<Rank> pending;
        std::vector<int32_t> score(size, 0);
        for (size_t id = 0; id < size; ++id) {
            score[id] = incoming[id].size();
            pending.emplace(score[id], UINT32_MAX - id);
        }
        std::vector<uint32_t> order;
        order.reserve(size);
        std::vector<int32_t> deltas(size, 0);
        std::vector<uint32_t> epochs(size, UINT32_MAX);
        std::vector<uint32_t> touched;

        for (uint32_t i = 0; i < size; ++i) {
            while (true) {
                const auto [value, reverse_id] = pending.top();
                const uint32_t id = UINT32_MAX - reverse_id;
                pending.pop();
                if (position[id] == UINT32_MAX && value == score[id]) {
                    position[id] = i;
                    order.push_back(id);
                    break;
                }
            }
            auto update = [&](uint32_t id, int32_t delta) {
                if (position[id] != UINT32_MAX) return;
                if (epochs[id] != i) {
                    epochs[id] = i;
                    deltas[id] = 0;
                    touched.push_back(id);
                }
                deltas[id] += delta;
            };
            auto update_neighbors = [&](uint32_t id, int32_t delta) {
                for_neighbors(graph, id, [&](uint32_t next) { update(next, delta); });
                for (uint32_t parent : incoming[id]) {
                    update(parent, delta);
                    for_neighbors(graph, parent, [&](uint32_t sibling) { update(sibling, delta); });
                }
            };
            touched.clear();
            if (i == 0) {
                std::fill(score.begin(), score.end(), 0);
                pending = {};
                for (size_t id = 0; id < size; ++id) {
                    if (position[id] == UINT32_MAX) pending.emplace(0, UINT32_MAX - id);
                }
            }
            if (i >= window) update_neighbors(order[i - window], -1);
            update_neighbors(order.back(), 1);
            for (uint32_t id : touched) {
                if (deltas[id] == 0) continue;
                score[id] += deltas[id];
                pending.emplace(score[id], UINT32_MAX - id);
            }
            // Bound stale heap entries while preserving the same maximizer.
            if (pending.size() > 3 * size) {
                pending = {};
                for (size_t id = 0; id < size; ++id) {
                    if (position[id] == UINT32_MAX) pending.emplace(score[id], UINT32_MAX - id);
                }
            }
        }
        auto* data = reinterpret_cast<int8_t*>(records.data());
        for (size_t i = 0; i < size; ++i) {
            const uint32_t id = order[i];
            const auto* code = base.row(id);
            auto* record = data + i * (dimension + 16);
            std::memcpy(record, code, dimension);
            std::memcpy(codes.data() + i * dimension, code, dimension);
            pairs[2 * i] = base.scales[id];
            pairs[2 * i + 1] = base.norms[id];
            std::memcpy(record + dimension, pairs.data() + 2 * i, 16);
        }
        if (presort) {
            require(size <= (size_t{1} << 27), "packed physical IDs exceed 27 bits");
            sorted_neighbors.assign(size * kMaxNeighbors, UINT32_MAX);
            for (uint32_t node = 0; node < size; ++node) {
                auto* first = sorted_neighbors.data() + node * kMaxNeighbors;
                auto* next = first;
                size_t slot = 0;
                for_neighbors(graph, node, [&](uint32_t id) {
                    *next++ = (position[id] << 5) | slot++;
                });
                std::sort(first, next);
            }
        }
    }

    template<class Func>
    static void for_neighbors(const faiss::HNSW& graph, uint32_t id, Func action) {
        size_t begin, end;
        graph.neighbor_range(id, 0, &begin, &end);
        for (size_t j = begin; j < end && graph.neighbors[j] >= 0; ++j) action(graph.neighbors[j]);
    }

    const int8_t* row(uint32_t slot, bool paired) const {
        return paired ? codes.data() + slot * dimension :
                        reinterpret_cast<const int8_t*>(records.data()) + slot * (dimension + 16);
    }
};
}
