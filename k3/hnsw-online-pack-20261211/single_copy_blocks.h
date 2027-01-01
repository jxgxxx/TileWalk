#pragma once

#include "graph_blocks.h"

namespace {
struct SingleCopyBlocks {
    static constexpr size_t lanes = GraphBlocks::lanes;
    static constexpr size_t fragment = 32;
    static constexpr size_t metadata_bytes = 2 * sizeof(double);

    const size_t dimension;
    std::vector<uint32_t> positions;
    std::vector<uint64_t> payload;

    SingleCopyBlocks(const faiss::HNSW& graph, const Vectors& base)
        : dimension(base.dimension),
          payload(base.scales.size() * (dimension + metadata_bytes) / sizeof(uint64_t)) {
        // Use the same co-occurrence ordering as the earlier graph-block pilot.
        GraphBlocks layout(graph, base);
        positions = std::move(layout.position);
        auto* data = reinterpret_cast<int8_t*>(payload.data());
        for (size_t start = 0; start < positions.size(); start += lanes) {
            std::memcpy(data + start * (dimension + metadata_bytes),
                        layout.packed.data() + start * dimension, lanes * dimension);
        }
        for (size_t id = 0; id < positions.size(); ++id) {
            const size_t slot = positions[id];
            auto* metadata = data + (slot / lanes) * lanes * (dimension + metadata_bytes)
                           + lanes * dimension + (slot % lanes) * metadata_bytes;
            std::memcpy(metadata, &base.scales[id], sizeof(double));
            std::memcpy(metadata + sizeof(double), &base.norms[id], sizeof(double));
        }
    }

    const int8_t* block(uint32_t position) const {
        return reinterpret_cast<const int8_t*>(payload.data()) +
               (position / lanes) * lanes * (dimension + metadata_bytes);
    }

    const int8_t* row_fragment(uint32_t position) const {
        return block(position) + (position % lanes) * fragment;
    }

    const int8_t* metadata(uint32_t position) const {
        return block(position) + lanes * dimension + (position % lanes) * metadata_bytes;
    }
};

void restore_inline_pair(const int8_t* metadata, int32_t dot, double query_scale,
                         double query_norm, float& distance) {
    double scale, norm;
    std::memcpy(&scale, metadata, sizeof(double));
    std::memcpy(&norm, metadata + sizeof(double), sizeof(double));
    const double inner = (static_cast<double>(dot) * query_scale) * scale;
    distance = static_cast<float>((query_norm + norm) - 2.0 * inner);
}

void score_block_fragments(const int8_t* query, const int8_t* const* rows, size_t dimension,
                           size_t count, uint32_t excluded, int32_t* dots) {
    constexpr size_t k = SingleCopyBlocks::fragment;
    constexpr size_t stride = SingleCopyBlocks::lanes * k;
    const auto zero = __riscv_vmv_v_x_i32m1(0, 1);
    for (size_t i = 0; i < count; ++i) {
        if (excluded & (uint32_t{1} << i)) continue;
        const int8_t* row = rows[i];
        const auto q0 = __riscv_vle8_v_i8m1(query, k);
        const auto q1 = __riscv_vle8_v_i8m1(query + k, k);
        const auto p0 = __riscv_vwmul_vv_i16m2(q0, __riscv_vle8_v_i8m1(row, k), k);
        const auto p1 = __riscv_vwmul_vv_i16m2(q1, __riscv_vle8_v_i8m1(row + stride, k), k);
        auto sum = __riscv_vwadd_vv_i32m4(p0, p1, k);
        const auto q2 = __riscv_vle8_v_i8m1(query + 2 * k, k);
        const auto p2 = __riscv_vwmul_vv_i16m2(q2, __riscv_vle8_v_i8m1(row + 2 * stride, k), k);
        sum = __riscv_vwadd_wv_i32m4(sum, p2, k);
        if (dimension == 4 * k) {
            const auto q3 = __riscv_vle8_v_i8m1(query + 3 * k, k);
            const auto p3 = __riscv_vwmul_vv_i16m2(q3, __riscv_vle8_v_i8m1(row + 3 * stride, k), k);
            sum = __riscv_vwadd_wv_i32m4(sum, p3, k);
        }
        dots[i] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(sum, zero, k));
    }
}

struct TileSelection {
    uint32_t position = 0;
    uint32_t candidates = 0;
};

TileSelection select_block(const uint32_t* positions, size_t count) {
    // At most 32 candidates in a hop, with at most one tile chosen per hop.
    struct Entry {
        uint32_t block = UINT32_MAX;
        uint32_t candidates = 0;
        uint8_t count = 0;
    };
    constexpr size_t capacity = 64;
    std::array<Entry, capacity> table{};
    TileSelection best;
    size_t best_count = 3;
    for (size_t i = 0; i < count; ++i) {
        const uint32_t block = positions[i] / SingleCopyBlocks::lanes;
        size_t index = (block * 2654435761U) >> 26;
        while (table[index].block != UINT32_MAX && table[index].block != block) {
            index = (index + 1) % capacity;
        }
        auto& entry = table[index];
        entry.block = block;
        entry.candidates |= uint32_t{1} << i;
        if (++entry.count > best_count) {
            best_count = entry.count;
            best = {positions[i], entry.candidates};
        }
    }
    return best;
}
}
