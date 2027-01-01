#include <hnswlib/hnswlib.h>
#include <riscv_vector.h>
#include <array>
#include <bit>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sched.h>
#include <sys/resource.h>

namespace {
using Clock = std::chrono::steady_clock;
using Graph = hnswlib::HierarchicalNSW<float>;
constexpr size_t k = 10, calibration = 128, heldout = 384;
using Answer = std::array<std::pair<float, hnswlib::labeltype>, k>;

uint64_t elapsed(Clock::time_point started) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started).count();
}

std::vector<float> read_vectors(const char* path, size_t dim, size_t start, size_t count) {
    std::ifstream input(path, std::ios::binary);
    input.seekg(start * (dim + 1) * sizeof(float));
    std::vector<float> data(count * dim);
    for (size_t i = 0; i < count; ++i) {
        int32_t actual = 0;
        input.read(reinterpret_cast<char*>(&actual), sizeof(actual));
        if (actual != dim) throw std::runtime_error("wrong fvecs dimension");
        input.read(reinterpret_cast<char*>(data.data() + i * dim), dim * sizeof(float));
    }
    if (!input) throw std::runtime_error("incomplete fvecs");
    return data;
}

float rvv_l2(const void* a, const void* b, const void* size) {
    auto* left = static_cast<const float*>(a);
    auto* right = static_cast<const float*>(b);
    size_t remaining = *static_cast<const size_t*>(size);
    const size_t capacity = __riscv_vsetvlmax_e32m4();
    auto sum = __riscv_vfmv_v_f_f32m4(0.0f, capacity);
    while (remaining) {
        const size_t vl = __riscv_vsetvl_e32m4(remaining);
        const auto diff = __riscv_vfsub_vv_f32m4(
            __riscv_vle32_v_f32m4(left, vl), __riscv_vle32_v_f32m4(right, vl), vl);
        sum = __riscv_vfmacc_vv_f32m4_tu(sum, diff, diff, vl);
        left += vl;
        right += vl;
        remaining -= vl;
    }
    return __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredusum_vs_f32m4_f32m1(sum, __riscv_vfmv_v_f_f32m1(0.0f, 1), capacity));
}

struct RvvSpace : hnswlib::L2Space {
    explicit RvvSpace(size_t dim) : L2Space(dim) {}
    hnswlib::DISTFUNC<float> get_dist_func() override { return rvv_l2; }
};

uint64_t mix(uint64_t hash, uint64_t value) { return (hash ^ value) * UINT64_C(1099511628211); }
uint64_t digest(const Answer& answer) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (const auto& [distance, id] : answer) {
        hash = mix(mix(hash, id), std::bit_cast<uint32_t>(distance));
    }
    return hash;
}

size_t hits(const Answer& answer, const int64_t* truth) {
    size_t matches = 0;
    for (const auto& [distance, id] : answer)
        matches += std::find(truth, truth + k, id) != truth + k;
    return matches;
}

size_t resident_kib() {
    std::ifstream status("/proc/self/status");
    for (std::string line; std::getline(status, line);)
        if (line.starts_with("VmRSS:")) return std::stoull(line.substr(6));
    throw std::runtime_error("missing VmRSS");
}

void build(size_t dim, const char* input, const char* path) {
    constexpr size_t count = 1000000;
    const auto started = Clock::now();
    const auto data = read_vectors(input, dim, 0, count);
    RvvSpace space(dim);
    Graph graph(&space, count, 16, 200, 100);
    graph.addPoint(data.data(), 0);
    // Serial insertion is repeatable, including tie handling and level assignment.
    for (size_t id = 1; id < count; ++id) {
        graph.addPoint(data.data() + id * dim, id);
        if (id % 100000 == 0) std::cerr << "inserted=" << id << " elapsed_s=" << elapsed(started) / 1e9 << '\n';
    }
    const std::string temporary = std::string(path) + ".tmp";
    graph.saveIndex(temporary);
    if (std::filesystem::file_size(temporary) != graph.indexFileSize())
        throw std::runtime_error("failed to save HNSWlib index");
    std::filesystem::rename(temporary, path);
    std::cerr << "index_bytes=" << graph.indexFileSize() << " build_s=" << elapsed(started) / 1e9 << '\n';
}

void measure(int argc, char** argv, size_t dim) {
    if (argc < 11 || sched_getcpu() != 8) throw std::runtime_error("expected CPU8 and one or more ef values");
    const size_t start = std::stoul(argv[6]);
    const std::string_view method = argv[7], mode = argv[9];
    const uint32_t seed = std::stoul(argv[8]);
    if ((method != "hnswlib_rvv" && method != "hnswlib_stock") ||
        (mode != "measure" && mode != "calibrate")) throw std::runtime_error("bad benchmark mode");
    hnswlib::L2Space stock(dim);
    RvvSpace rvv(dim);
    const auto load_started = Clock::now();
    Graph graph(method == "hnswlib_rvv" ? &rvv : &stock, argv[3]);
    if (graph.getCurrentElementCount() != 1000000) throw std::runtime_error("wrong index population");
    const uint64_t load_ns = elapsed(load_started);
    const auto input = read_vectors(argv[4], dim, start, calibration + heldout);
    std::vector<int64_t> truth((calibration + heldout) * k);
    std::ifstream in(std::filesystem::path(argv[5]) / "truth.ids", std::ios::binary);
    in.read(reinterpret_cast<char*>(truth.data()), truth.size() * sizeof(int64_t));
    if (!in) throw std::runtime_error("incomplete truth");
    const auto run = [&](size_t q, Answer& answer) {
        auto heap = graph.searchKnn(input.data() + q * dim, k);
        if (heap.size() != k) throw std::runtime_error("incomplete search results");
        for (size_t j = k; j-- > 0;) {
            answer[j] = heap.top();
            heap.pop();
        }
    };
    std::cout << "kind,ef,round,query_id,total_ns,hits,answer_hash,trace_hash,nhops,ndis,"
                 "prepare_ns,score_ns,restore_ns,submit_ns,candidates,matrix_candidates\n";
    Answer answer{};
    for (int a = 10; a < argc; ++a) {
        const size_t ef = std::stoul(argv[a]);
        graph.setEf(ef);
        if (mode == "calibrate") {
            size_t count = 0;
            for (size_t q = 0; q < calibration; ++q) {
                run(q, answer);
                count += hits(answer, truth.data() + q * k);
            }
            std::cout << "calibrate," << ef << ",0," << start << ",0," << count << ",0,0,0,0,0,0,0,0,0,0\n";
            continue;
        }
        const auto cold = Clock::now();
        run(0, answer);
        std::cerr << "ef=" << ef << " first_query_us=" << elapsed(cold) / 1e3 << '\n';
        for (size_t q = 1; q < 32; ++q) run(q, answer);
        std::vector<size_t> order(heldout);
        std::iota(order.begin(), order.end(), calibration);
        std::mt19937 rng(seed);
        for (size_t round = 0; round < 6; ++round) {
            std::shuffle(order.begin(), order.end(), rng);
            for (size_t q : order) {
                const auto started = Clock::now();
                run(q, answer);
                const uint64_t ns = elapsed(started);
                std::cout << "latency," << ef << ',' << round << ',' << q + start << ',' << ns << ','
                          << hits(answer, truth.data() + q * k) << ',' << digest(answer) << ",0,0,0,0,0,0,0,0,0\n";
            }
        }
        std::vector<Answer> outputs(heldout);
        for (size_t round = 0; round < 3; ++round) {
            std::shuffle(order.begin(), order.end(), rng);
            const auto started = Clock::now();
            for (size_t i = 0; i < heldout; ++i) run(order[i], outputs[i]);
            const auto ns = elapsed(started);
            uint64_t hash = UINT64_C(14695981039346656037);
            for (const auto& item : outputs) hash = mix(hash, digest(item));
            std::cout << "throughput," << ef << ',' << round << ",0," << ns << ",0," << hash
                      << ",0,0,0,0,0,0,0,0,0\n";
        }
        std::cerr << "query_rss_kib=" << resident_kib() << " ef_rss=" << ef << '\n';
    }
    if (sched_getcpu() != 8) throw std::runtime_error("CPU affinity changed");
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) throw std::runtime_error("getrusage failed");
    std::cerr << "index_bytes=" << std::filesystem::file_size(argv[3]) << " load_ms=" << load_ns / 1e6
              << " peak_rss_kib=" << usage.ru_maxrss << " heldout_start=" << start + calibration
              << " heldout_count=" << heldout << " rounds=6\n";
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc < 5) throw std::runtime_error("build/serve DIM ...");
    const size_t dim = std::stoul(argv[2]);
    if (std::string_view(argv[1]) == "build") build(dim, argv[3], argv[4]);
    else if (std::string_view(argv[1]) == "serve") measure(argc, argv, dim);
    else throw std::runtime_error("unknown operation");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
