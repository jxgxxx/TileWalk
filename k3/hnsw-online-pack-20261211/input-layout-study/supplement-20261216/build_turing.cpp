#include <faiss/IndexHNSW.h>
#include <faiss/index_io.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
constexpr size_t dimension = 100;
constexpr size_t padded = 128;
constexpr size_t block = 8192;

std::vector<float> convert(const char* source, const char* destination, size_t count,
                           uint32_t original_count, bool retain) {
    std::ifstream in(source, std::ios::binary);
    std::ofstream out(destination, std::ios::binary);
    std::array<uint32_t, 2> header{};
    in.read(reinterpret_cast<char*>(header.data()), sizeof(header));
    if (!in || !out || header[0] != original_count || header[1] != dimension ||
        std::filesystem::file_size(source) != sizeof(header) + count * dimension * sizeof(float)) {
        throw std::runtime_error("invalid MS Turing fbin prefix");
    }
    std::vector<float> raw(block * dimension);
    std::vector<uint32_t> rows(block * (padded + 1));
    std::vector<float> output(retain ? count * padded : 0);
    for (size_t begin = 0; begin < count; begin += block) {
        const size_t n = std::min(block, count - begin);
        in.read(reinterpret_cast<char*>(raw.data()), n * dimension * sizeof(float));
        if (!in) throw std::runtime_error("truncated MS Turing data");
        for (size_t i = 0; i < n; ++i) {
            auto* dst = rows.data() + i * (padded + 1);
            dst[0] = padded;
            std::memcpy(dst + 1, raw.data() + i * dimension, dimension * sizeof(float));
            if (retain) std::copy_n(raw.data() + i * dimension, dimension,
                                    output.data() + (begin + i) * padded);
        }
        out.write(reinterpret_cast<const char*>(rows.data()), n * (padded + 1) * sizeof(uint32_t));
    }
    out.close();
    if (!out) throw std::runtime_error("failed to write padded vectors");
    return output;
}
}

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: build_turing DATA_DIRECTORY");
        std::filesystem::current_path(argv[1]);
        constexpr size_t n = 2'000'000;
        const auto base = convert("base.fbin", "base.fvecs", n, 1'000'000'000, true);
        convert("query.fbin", "query.fvecs", 10'000, 100'000, false);
        faiss::IndexHNSWFlat graph(padded, 16, faiss::METRIC_L2);
        graph.hnsw.efConstruction = 200;
        graph.hnsw.rng = faiss::RandomGenerator(12345);
        graph.verbose = true;
        std::cout << "index_rows=" << n << " dim=100 padded_dim=128 M=16 efConstruction=200 seed=12345\n"
                  << std::flush;
        graph.add(n, base.data());
        faiss::write_index(&graph, "graph.faiss.tmp");
        std::filesystem::rename("graph.faiss.tmp", "graph.faiss");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
