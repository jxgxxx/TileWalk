#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>
#include <faiss/IndexFlat.h>

namespace fs = std::filesystem;

static void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

static std::vector<float> read_fvecs_range(const fs::path& path, size_t dimension,
                                           size_t start, size_t count) {
    const size_t record_bytes = sizeof(int32_t) + dimension * sizeof(float);
    const uintmax_t file_bytes = fs::file_size(path);
    require(file_bytes % record_bytes == 0, "fvecs file length is not record-aligned");
    require(start + count <= file_bytes / record_bytes, "fvecs range exceeds file");

    std::ifstream input(path, std::ios::binary);
    require(bool(input), "cannot open fvecs file: " + path.string());
    input.seekg(static_cast<std::streamoff>(start * record_bytes));
    std::vector<float> values(count * dimension);
    for (size_t row = 0; row < count; ++row) {
        int32_t stored_dimension = 0;
        input.read(reinterpret_cast<char*>(&stored_dimension), sizeof(stored_dimension));
        require(bool(input) && stored_dimension == static_cast<int32_t>(dimension),
                "fvecs dimension mismatch: " + path.string());
        input.read(reinterpret_cast<char*>(values.data() + row * dimension),
                   static_cast<std::streamsize>(dimension * sizeof(float)));
        require(bool(input), "incomplete fvecs row: " + path.string());
    }
    return values;
}

static size_t add_fvecs(fs::path path, size_t dimension, faiss::IndexFlatL2& index) {
    const size_t record_bytes = sizeof(int32_t) + dimension * sizeof(float);
    const uintmax_t file_bytes = fs::file_size(path);
    require(file_bytes % record_bytes == 0, "base fvecs file length is not record-aligned");
    const size_t count = file_bytes / record_bytes;
    std::ifstream input(path, std::ios::binary);
    require(bool(input), "cannot open base fvecs file: " + path.string());

    constexpr size_t chunk_rows = 16384;
    for (size_t first = 0; first < count; first += chunk_rows) {
        const size_t rows = std::min(chunk_rows, count - first);
        std::vector<float> chunk(rows * dimension);
        for (size_t row = 0; row < rows; ++row) {
            int32_t stored_dimension = 0;
            input.read(reinterpret_cast<char*>(&stored_dimension), sizeof(stored_dimension));
            require(bool(input) && stored_dimension == static_cast<int32_t>(dimension),
                    "base fvecs dimension mismatch: " + path.string());
            input.read(reinterpret_cast<char*>(chunk.data() + row * dimension),
                       static_cast<std::streamsize>(dimension * sizeof(float)));
            require(bool(input), "incomplete base fvecs row: " + path.string());
        }
        index.add(static_cast<faiss::idx_t>(rows), chunk.data());
    }
    return count;
}

static void write_exact_top10(faiss::IndexFlatL2& index, const fs::path& query_path,
                              size_t dimension, size_t start, size_t count,
                              const fs::path& output_path) {
    constexpr size_t top_k = 10;
    const std::vector<float> queries = read_fvecs_range(query_path, dimension, start, count);
    std::vector<float> distances(count * top_k);
    std::vector<faiss::idx_t> identifiers(count * top_k);
    index.search(static_cast<faiss::idx_t>(count), queries.data(), top_k,
                 distances.data(), identifiers.data());
    require(std::all_of(identifiers.begin(), identifiers.end(), [&](faiss::idx_t id) {
        return id >= 0 && id < index.ntotal;
    }), "exact search returned invalid identifier");

    std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
    require(bool(output), "cannot create truth file: " + output_path.string());
    output.write(reinterpret_cast<const char*>(identifiers.data()),
                 static_cast<std::streamsize>(identifiers.size() * sizeof(faiss::idx_t)));
    output.close();
    require(bool(output), "cannot finish truth file: " + output_path.string());
}

int main(int argc, char** argv) {
    try {
        require(argc == 10,
                "usage: exact_truth BASE QUERY DIM PROBE_START PROBE_COUNT PROBE_OUT TARGET_START TARGET_COUNT TARGET_OUT");
        const fs::path base_path = argv[1];
        const fs::path query_path = argv[2];
        const size_t dimension = std::stoull(argv[3]);
        const size_t probe_start = std::stoull(argv[4]);
        const size_t probe_count = std::stoull(argv[5]);
        const fs::path probe_path = argv[6];
        const size_t target_start = std::stoull(argv[7]);
        const size_t target_count = std::stoull(argv[8]);
        const fs::path target_path = argv[9];

        omp_set_dynamic(0);
        omp_set_num_threads(1);
        faiss::IndexFlatL2 index(static_cast<faiss::idx_t>(dimension));
        const size_t base_count = add_fvecs(base_path, dimension, index);
        write_exact_top10(index, query_path, dimension, probe_start, probe_count, probe_path);
        if (target_count > 0) {
            write_exact_top10(index, query_path, dimension, target_start, target_count, target_path);
        }
        std::cout << "base_vectors=" << base_count << " dimension=" << dimension
                  << " probe_queries=" << probe_count << " target_queries=" << target_count
                  << " exact_top_k=10\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}