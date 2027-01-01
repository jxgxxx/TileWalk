#pragma once

#include <faiss/impl/HNSW.h>
#include <numeric>

namespace {
struct GraphBlocks {
    static constexpr size_t lanes = 8;
    const size_t dimension;
    std::vector<uint32_t> position;
    std::vector<int8_t> rows;
    std::vector<int8_t> packed;
    std::vector<uint8_t> cohort_masks;

    GraphBlocks(const faiss::HNSW& graph, const Vectors& base)
        : dimension(base.dimension), position(base.scales.size(), UINT32_MAX),
          rows(base.codes.size()), packed(base.codes.size()),
          cohort_masks(base.scales.size() * kMaxNeighbors) {
        const size_t size = position.size();
        require(size % lanes == 0, "graph size must be a multiple of eight");
        std::vector<std::vector<uint32_t>> parents(size);
        std::vector<uint8_t> degrees(size);
        for (size_t node = 0; node < size; ++node) {
            size_t begin, end;
            graph.neighbor_range(node, 0, &begin, &end);
            for (size_t j = begin; j < end && graph.neighbors[j] >= 0; ++j) {
                parents[graph.neighbors[j]].push_back(node);
                ++degrees[node];
            }
        }
        std::vector<uint32_t> rank(size), weight(size), support(size);
        std::iota(rank.begin(), rank.end(), 0);
        for (size_t node = 0; node < size; ++node) {
            for (uint32_t parent : parents[node]) weight[node] += degrees[parent] - 1;
        }
        std::stable_sort(rank.begin(), rank.end(), [&](uint32_t a, uint32_t b) {
            return weight[a] > weight[b];
        });
        std::vector<uint32_t> touched;
        size_t seed = 0;
        for (size_t start = 0; start < size; start += lanes) {
            while (position[rank[seed]] != UINT32_MAX) ++seed;
            uint32_t chosen = rank[seed];
            std::array<const int8_t*, lanes> source;
            touched.clear();
            for (size_t slot = 0; slot < lanes; ++slot) {
                const size_t offset = start + slot;
                position[chosen] = offset;
                source[slot] = base.row(chosen);
                std::memcpy(rows.data() + offset * dimension, source[slot], dimension);
                if (slot + 1 == lanes) break;
                for (uint32_t parent : parents[chosen]) {
                    size_t begin, end;
                    graph.neighbor_range(parent, 0, &begin, &end);
                    for (size_t j = begin; j < end && graph.neighbors[j] >= 0; ++j) {
                        const uint32_t neighbor = graph.neighbors[j];
                        if (position[neighbor] == UINT32_MAX && support[neighbor]++ == 0) {
                            touched.push_back(neighbor);
                        }
                    }
                }
                uint32_t best = UINT32_MAX;
                for (uint32_t neighbor : touched) {
                    if (position[neighbor] == UINT32_MAX &&
                        (best == UINT32_MAX || support[neighbor] > support[best] ||
                         (support[neighbor] == support[best] && neighbor < best))) best = neighbor;
                }
                if (best == UINT32_MAX) {
                    while (position[rank[seed]] != UINT32_MAX) ++seed;
                    best = rank[seed];
                }
                chosen = best;
            }
            for (uint32_t node : touched) support[node] = 0;
            pack_compact<lanes>(lanes, dimension, packed.data() + start * dimension, source.data());
        }
        for (size_t parent = 0; parent < size; ++parent) {
            size_t begin, end;
            graph.neighbor_range(parent, 0, &begin, &end);
            std::array<uint8_t, kMaxNeighbors> cohort{};
            size_t groups = 0;
            std::array<uint32_t, kMaxNeighbors> block_ids{};
            for (size_t i = 0; i < degrees[parent]; ++i) {
                const uint32_t block = position[graph.neighbors[begin + i]] / lanes;
                const auto group = std::find(block_ids.begin(), block_ids.begin() + groups, block);
                if (group == block_ids.begin() + groups) block_ids[groups++] = block;
                cohort[i] = static_cast<uint8_t>(group - block_ids.begin());
            }
            std::copy(cohort.begin(), cohort.end(), cohort_masks.begin() + parent * kMaxNeighbors);
        }
    }

    const int8_t* row(uint32_t id, bool block_layout, int8_t* unpacked) const {
        const size_t index = position[id];
        if (!block_layout) return rows.data() + index * dimension;
        const int8_t* source = packed.data() + (index / lanes) * lanes * dimension + (index % lanes) * 32;
        for (size_t k = 0; k < dimension; k += 32) {
            std::memcpy(unpacked + k, source + k * lanes, 32);
        }
        return unpacked;
    }

    const int8_t* tile(uint32_t id) const {
        return packed.data() + (position[id] / lanes) * lanes * dimension;
    }
};

struct BlockChoice {
    uint8_t group = 0;
    size_t count = 0;
    size_t first = 0;
};

BlockChoice choose_graph_block(const uint8_t* groups, const uint8_t* slots, size_t count) {
    std::array<uint8_t, kMaxNeighbors> frequency{};
    BlockChoice best;
    for (size_t i = 0; i < count; ++i) {
        const uint8_t group = groups[slots[i]];
        if (++frequency[group] > best.count) best = {group, frequency[group], i};
    }
    return best;
}
}
