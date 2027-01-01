// Derived from replay_restore.cpp; both earlier source files remain unchanged.
// Build a 2x2 comparison with -DRESTORE_RVV=0/1 and -DPACK_RVV=0/1.
// PACK_RVV changes only ime_direct_pack preparation. ime_split stays as the
// within-process control. Dot products, candidate order, and stores are preserved.
// The scalar restore_distance below is always the independent FP32-bit oracle;
// raw FP32 navigation-trace distances are not the INT8 restoration reference.
#ifndef RESTORE_RVV
#define RESTORE_RVV 0
#endif
#if RESTORE_RVV != 0 && RESTORE_RVV != 1
#error "RESTORE_RVV must be 0 or 1"
#endif
#ifndef PACK_RVV
#define PACK_RVV 0
#endif
#if PACK_RVV != 0 && PACK_RVV != 1
#error "PACK_RVV must be 0 or 1"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sched.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <riscv_vector.h>

extern "C" void knowhere_ime_int8_ip_1x32_k(const int8_t*, const int8_t*, size_t, int32_t*);
extern "C" size_t knowhere_ime_read_vlenb();

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
static double ns() {
    timespec value{};
    require(clock_gettime(CLOCK_MONOTONIC_RAW, &value) == 0, "clock_gettime failed");
    return static_cast<double>(value.tv_sec) * 1e9 + value.tv_nsec;
}
static void pin() {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(8, &mask);
    require(sched_setaffinity(0, sizeof(mask), &mask) == 0, "cannot pin to CPU8");
    require(knowhere_ime_read_vlenb() == 128, "IME kernel requires vlenb=128");
}

extern "C" void scalar_scores(const int8_t*, const int8_t*, int32_t*,
                              size_t, size_t, size_t, size_t);

namespace {

constexpr size_t kMaxDimension = 128;
constexpr size_t kMaxNeighbors = 32;
constexpr size_t kTileWidth = 32;
constexpr std::string_view kTraceHeader =
    "ef_search\tquery_id\thop\tlayer\texpanded_id\tcandidate_count\t"
    "ordered_ids\tordered_distance_bits";

struct Vectors {
    size_t dimension;
    std::vector<int8_t> codes;
    std::vector<double> scales;
    std::vector<double> norms;

    const int8_t* row(size_t index) const {
        return codes.data() + index * dimension;
    }
};

Vectors load_vectors(const char* path, size_t dimension, size_t start, size_t count) {
    std::ifstream input(path, std::ios::binary);
    require(bool(input), "failed to open fvecs file");
    input.seekg(start * (sizeof(uint32_t) + dimension * sizeof(float)));
    Vectors result{dimension, std::vector<int8_t>(count * dimension),
                   std::vector<double>(count), std::vector<double>(count)};
#ifdef TILEWALK_PREPARE
    std::vector<float> row(dimension);
#else
    std::array<float, kMaxDimension> row{};
#endif
    for (size_t i = 0; i < count; ++i) {
        uint32_t prefix = 0;
        input.read(reinterpret_cast<char*>(&prefix), sizeof(prefix));
        input.read(reinterpret_cast<char*>(row.data()), dimension * sizeof(float));
        require(bool(input) && prefix == dimension, "invalid or truncated fvecs row");
        double maximum = 0.0;
        double norm = 0.0;
        for (size_t k = 0; k < dimension; ++k) {
            const double value = row[k];
            require(std::isfinite(value), "non-finite fvecs coordinate");
            maximum = std::max(maximum, std::abs(value));
            norm += value * value;
        }
        const double scale = maximum > 0.0 ? maximum / 127.0 : 1.0;
        result.norms[i] = norm;
        result.scales[i] = scale;
        for (size_t k = 0; k < dimension; ++k) {
            result.codes[i * dimension + k] =
                static_cast<int8_t>(std::clamp(std::round(row[k] / scale), -127.0, 127.0));
        }
    }
    return result;
}

size_t parse_unsigned(std::string_view input) {
    size_t value = 0;
    const auto parsed = std::from_chars(input.data(), input.data() + input.size(), value);
    require(parsed.ec == std::errc{} && parsed.ptr == input.data() + input.size(),
            "invalid nonnegative integer");
    return value;
}

struct Hop {
    size_t query;
    size_t count;
    std::array<uint32_t, kMaxNeighbors> ids{};
};

std::vector<Hop> load_trace(const std::string& path, size_t ef, size_t query_start,
                            size_t query_count, size_t base_rows) {
    std::ifstream input(path);
    std::string line;
    require(bool(std::getline(input, line)) && line == kTraceHeader, "unexpected trace header");
    std::vector<Hop> hops;
    size_t last_query = query_start;
    size_t next_hop = 0;
    while (std::getline(input, line)) {
        std::array<std::string_view, 8> fields;
        std::string_view rest = line;
        for (auto& field : fields) {
            const auto separator = rest.find('\t');
            field = rest.substr(0, separator);
            if (separator == std::string_view::npos) {
                require(&field == &fields.back(), "missing trace column");
            } else {
                require(&field != &fields.back(), "extra trace column");
                rest.remove_prefix(separator + 1);
            }
        }
        const size_t query = parse_unsigned(fields[1]);
        const size_t hop = parse_unsigned(fields[2]);
        const size_t layer = parse_unsigned(fields[3]);
        const size_t expanded = parse_unsigned(fields[4]);
        const size_t count = parse_unsigned(fields[5]);
        if (query != last_query) {
            require(query == last_query + 1 && next_hop > 0, "unexpected trace query order");
            last_query = query;
            next_hop = 0;
        }
        require(parse_unsigned(fields[0]) == ef && query >= query_start && query < query_start + query_count &&
                    hop == next_hop++ && expanded < base_rows && count <= kMaxNeighbors,
                "trace row contradicts replay contract");
        Hop entry{query - query_start, count};
        std::istringstream ids{std::string(fields[6])};
        std::istringstream distances{std::string(fields[7])};
        uint32_t distance_bits = 0;
        for (size_t n = 0; n < count; ++n) {
            require(bool(ids >> entry.ids[n]) && entry.ids[n] < base_rows &&
                        bool(distances >> distance_bits),
                    "invalid ordered candidate list");
        }
        std::string extra;
        require(!(ids >> extra) && !(distances >> extra), "unexpected extra ordered candidate");
        // Keep base-layer hops in the original order, including empty expansions.
        if (layer == 0) {
            hops.push_back(entry);
        }
    }
    require(input.eof() && next_hop > 0 && !hops.empty() &&
                last_query == query_start + query_count - 1,
            "incomplete trace");
    return hops;
}

void rvv_scores(const int8_t* query, const int8_t* const* rows, size_t count,
                size_t dimension, int32_t* dots, bool four_rows) {
    // Same widening/reduction as the contiguous four-row IVF baseline. Use
    // independent source pointers so the direct path does not copy rows first.
    const auto zero = __riscv_vmv_v_x_i32m1(0, 1);
    size_t row = 0;
    if (four_rows) {
        for (; row + 4 <= count; row += 4) {
            std::array<int32_t, 4> sums{};
            for (size_t k = 0; k < dimension;) {
                const size_t vl = __riscv_vsetvl_e8m1(dimension - k);
                const auto q = __riscv_vle8_v_i8m1(query + k, vl);
                for (size_t n = 0; n < sums.size(); ++n) {
                    const auto b = __riscv_vle8_v_i8m1(rows[row + n] + k, vl);
                    const auto product = __riscv_vwmul_vv_i16m2(q, b, vl);
                    sums[n] += __riscv_vmv_x_s_i32m1_i32(
                        __riscv_vwredsum_vs_i16m2_i32m1(product, zero, vl));
                }
                k += vl;
            }
            std::copy(sums.begin(), sums.end(), dots + row);
        }
    }
    for (; row < count; ++row) {
        int32_t sum = 0;
        for (size_t k = 0; k < dimension;) {
            const size_t vl = __riscv_vsetvl_e8m1(dimension - k);
            const auto q = __riscv_vle8_v_i8m1(query + k, vl);
            const auto b = __riscv_vle8_v_i8m1(rows[row] + k, vl);
            const auto product = __riscv_vwmul_vv_i16m2(q, b, vl);
            sum += __riscv_vmv_x_s_i32m1_i32(
                __riscv_vwredsum_vs_i16m2_i32m1(product, zero, vl));
            k += vl;
        }
        dots[row] = sum;
    }
}

enum class Backend { scalar_direct, rvv_row_direct, rvv_four_direct, ime_split, ime_direct_pack };

constexpr std::array kBackends{
    Backend::scalar_direct, Backend::rvv_row_direct, Backend::rvv_four_direct,
    Backend::ime_split, Backend::ime_direct_pack,
};
constexpr std::array<std::string_view, kBackends.size()> kNames{
    "scalar_direct", "rvv_row_direct", "rvv_four_direct", "ime_m1_split", "ime_m1_direct_pack",
};

struct Candidate {
    uint32_t id;
    float distance;
};

struct Scratch {
    std::array<const int8_t*, kMaxNeighbors> rows;
    alignas(128) std::array<int8_t, kMaxNeighbors * kMaxDimension> gathered;
    alignas(128) std::array<int8_t, kMaxNeighbors * kMaxDimension> packed;
    alignas(128) std::array<int32_t, kMaxNeighbors> dots;
    std::array<float, kMaxNeighbors> distances;
    std::array<Candidate, kMaxNeighbors> submitted;
};

struct Stage {
    size_t hops = 0;
    double gather = 0.0;
    double pack = 0.0;
    double score = 0.0;
    double restore = 0.0;
    double submit = 0.0;
};

float restore_distance(int32_t dot, const Vectors& base, const Vectors& query,
                       size_t base_id, size_t query_id) {
    const double inner_product = (static_cast<double>(dot) * query.scales[query_id]) *
        base.scales[base_id];
    return static_cast<float>((query.norms[query_id] + base.norms[base_id]) - 2.0 * inner_product);
}

#if RESTORE_RVV
// Keep contraction control local to the new vector function. Applying
// -ffp-contract=off to the entire translation unit would also change norm
// preparation in load_vectors, violating the one-factor comparison.
#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
__attribute__((noinline))
#endif
void restore_hop_rvv(const int32_t* dots, const uint32_t* ids, size_t count,
                     double query_scale, double query_norm,
                     const double* base_scales, const double* base_norms,
                     float* distances) {
    for (size_t i = 0; i < count;) {
        // e32m1 and e64m2 have identical lane capacity. For the existing
        // vlenb=128 contract all <=32 candidates fit; retain strip mining.
        const size_t vl = __riscv_vsetvl_e32m1(count - i);
        const auto id = __riscv_vle32_v_u32m1(ids + i, vl);
        // Indexed loads take byte offsets. IDs are <100000, so id*8 fits u32.
        const auto offsets = __riscv_vsll_vx_u32m1(id, 3, vl);
        const auto dot = __riscv_vle32_v_i32m1(dots + i, vl);
        auto inner_product = __riscv_vfwcvt_f_x_v_f64m2(dot, vl);
        inner_product = __riscv_vfmul_vf_f64m2(inner_product, query_scale, vl);
        const auto base_scale =
            __riscv_vluxei32_v_f64m2(base_scales, offsets, vl);
        inner_product = __riscv_vfmul_vv_f64m2(inner_product, base_scale, vl);
        const auto twice_inner_product =
            __riscv_vfmul_vf_f64m2(inner_product, 2.0, vl);
        const auto base_norm =
            __riscv_vluxei32_v_f64m2(base_norms, offsets, vl);
        auto distance = __riscv_vfmv_v_f_f64m2(query_norm, vl);
        distance = __riscv_vfadd_vv_f64m2(distance, base_norm, vl);
        distance = __riscv_vfsub_vv_f64m2(distance, twice_inner_product, vl);
        // Round to FP32 exactly once, after the same ordered FP64 operations
        // as restore_distance. Never precompute query_scale*base_scale.
        const auto narrowed = __riscv_vfncvt_f_f_w_f32m1(distance, vl);
        __riscv_vse32_v_f32m1(distances + i, narrowed, vl);
        i += vl;
    }
}
#if defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif

template<class Source>
void build_tile(const Hop& hop, size_t dimension, int8_t* tile, Source source) {
    for (size_t k = 0; k < dimension; k += kTileWidth) {
        auto* tile_block = tile + k * kMaxNeighbors;
        for (size_t n = 0; n < hop.count; ++n) {
            std::memcpy(tile_block + n * kTileWidth, source(n) + k, kTileWidth);
        }
        std::memset(tile_block + hop.count * kTileWidth, 0,
                    (kMaxNeighbors - hop.count) * kTileWidth);
    }
}

#if PACK_RVV
// Match build_tile exactly:
// tile[(k / 32) * 1024 + n * 32 + (k % 32)] = source(n)[k].
// The pinned vlenb=128 contract makes a 96/128-byte row fit in e8m1.
// Source rows are loaded once, then their K32 fragments are stored separately.
template<class Source>
void build_tile_row_rvv(const Hop& hop, size_t dimension, int8_t* tile, Source source) {
    const size_t padding_bytes = (kMaxNeighbors - hop.count) * kTileWidth;
    for (size_t k = 0; padding_bytes != 0 && k < dimension; k += kTileWidth) {
        int8_t* padding = tile + k * kMaxNeighbors + hop.count * kTileWidth;
        for (size_t done = 0; done < padding_bytes;) {
            const size_t vl = __riscv_vsetvl_e8m8(padding_bytes - done);
            const auto zero = __riscv_vmv_v_x_i8m8(0, vl);
            __riscv_vse8_v_i8m8(padding + done, zero, vl);
            done += vl;
        }
    }
    for (size_t n = 0; n < hop.count; ++n) {
        const auto whole_row = __riscv_vle8_v_i8m1(source(n), dimension);
        __riscv_vse8_v_i8m1(tile + n * kTileWidth, whole_row, kTileWidth);
        for (size_t k = kTileWidth; k < dimension; k += kTileWidth) {
            // The source elements up to dimension were defined by the full-row
            // load. Only the first 32 destination elements are consumed.
            const auto fragment =
                __riscv_vslidedown_vx_i8m1(whole_row, k, kTileWidth);
            __riscv_vse8_v_i8m1(tile + k * kMaxNeighbors + n * kTileWidth,
                               fragment, kTileWidth);
        }
    }
}

void validate_packed_tiles(std::string_view dataset, size_t ef, const Vectors& base,
                           const std::vector<Hop>& hops) {
    alignas(128) std::array<int8_t, kMaxNeighbors * kMaxDimension> reference;
    alignas(128) std::array<int8_t, kMaxNeighbors * kMaxDimension> proposed;
    const size_t tile_bytes = base.dimension * kMaxNeighbors;
    size_t checked_hops = 0;
    size_t empty_hops = 0;
    size_t checked_bytes = 0;
    for (const auto& hop : hops) {
        // Different sentinels catch unwritten valid entries and padding even
        // when successive hops have the same shape, including N=0.
        reference.fill(0x33);
        proposed.fill(0x5a);
        auto source = [&](size_t n) { return base.row(hop.ids[n]); };
        build_tile(hop, base.dimension, reference.data(), source);
        build_tile_row_rvv(hop, base.dimension, proposed.data(), source);
        if (std::memcmp(reference.data(), proposed.data(), tile_bytes) != 0) {
            size_t byte = 0;
            while (reference[byte] == proposed[byte]) ++byte;
            throw std::runtime_error(
                "packed tile mismatch: dataset=" + std::string(dataset) +
                "; ef=" + std::to_string(ef) +
                "; hop_index=" + std::to_string(checked_hops) +
                "; count=" + std::to_string(hop.count) +
                "; byte=" + std::to_string(byte) +
                "; expected=" + std::to_string(static_cast<int>(reference[byte])) +
                "; actual=" + std::to_string(static_cast<int>(proposed[byte])));
        }
        ++checked_hops;
        empty_hops += hop.count == 0;
        checked_bytes += tile_bytes;
    }
    std::cerr << "pack_validation: dataset=" << dataset << "; ef=" << ef
              << "; checked_hops=" << checked_hops << "; empty_hops=" << empty_hops
              << "; checked_bytes=" << checked_bytes
              << "; full_tile_memcmp=pass; outside_formal_timing=1\n";
}
#endif

template<Backend method, bool diagnostic>
void score_hop(const Vectors& base, const Vectors& query, const Hop& hop,
               Scratch& scratch, Stage& phase) {
    if constexpr (diagnostic) {
        ++phase.hops;
    }
    if (hop.count == 0) {
        return;
    }
    const size_t dimension = base.dimension;
    const int8_t* query_row = query.row(hop.query);
    constexpr bool split = method == Backend::ime_split;
    constexpr bool direct_pack = method == Backend::ime_direct_pack;
    constexpr bool ime = split || direct_pack;
    double begin = 0.0;
    if constexpr (diagnostic) begin = ns();
    for (size_t n = 0; n < hop.count; ++n) {
        scratch.rows[n] = base.row(hop.ids[n]);
        if constexpr (split) {
            std::memcpy(scratch.gathered.data() + n * dimension, scratch.rows[n], dimension);
        }
    }
    if constexpr (diagnostic) {
        const double end = ns();
        phase.gather += end - begin;
        begin = end;
    }
    if constexpr (ime) {
        // Queries are quantized once before timing; each M1 call reads one query row.
        if constexpr (split) {
            build_tile(hop, dimension, scratch.packed.data(),
                       [&](size_t n) { return scratch.gathered.data() + n * dimension; });
        } else {
#if PACK_RVV
            build_tile_row_rvv(hop, dimension, scratch.packed.data(),
                              [&](size_t n) { return scratch.rows[n]; });
#else
            build_tile(hop, dimension, scratch.packed.data(),
                       [&](size_t n) { return scratch.rows[n]; });
#endif
        }
        if constexpr (diagnostic) {
            const double end = ns();
            phase.pack += end - begin;
            begin = end;
        }
        knowhere_ime_int8_ip_1x32_k(query_row, scratch.packed.data(), dimension / kTileWidth,
                                     scratch.dots.data());
    } else if constexpr (method == Backend::scalar_direct) {
        for (size_t n = 0; n < hop.count; ++n) {
            scalar_scores(query_row, scratch.rows[n], scratch.dots.data() + n,
                          1, 1, dimension, dimension);
        }
    } else {
        rvv_scores(query_row, scratch.rows.data(), hop.count, dimension, scratch.dots.data(),
                   method == Backend::rvv_four_direct);
    }
    if constexpr (diagnostic) {
        const double end = ns();
        phase.score += end - begin;
        begin = end;
    }
#if RESTORE_RVV
    restore_hop_rvv(scratch.dots.data(), hop.ids.data(), hop.count,
                    query.scales[hop.query], query.norms[hop.query],
                    base.scales.data(), base.norms.data(), scratch.distances.data());
#else
    for (size_t n = 0; n < hop.count; ++n) {
        scratch.distances[n] = restore_distance(scratch.dots[n], base, query, hop.ids[n], hop.query);
    }
#endif
    if constexpr (diagnostic) {
        const double end = ns();
        phase.restore += end - begin;
        begin = end;
    }
    for (size_t n = 0; n < hop.count; ++n) {
        scratch.submitted[n] = {hop.ids[n], scratch.distances[n]};
    }
    // Preserve the ordered output stores even when the queue is outside this replay.
    asm volatile("" : : "r"(scratch.submitted.data()) : "memory");
    if constexpr (diagnostic) phase.submit += ns() - begin;
}

template<Backend method, bool diagnostic>
double run( std::string_view dataset, size_t ef, size_t repeat, const Vectors& base,
            const Vectors& queries, const std::vector<Hop>& hops, bool validate) {
    Scratch scratch{};
    std::array<Stage, kMaxNeighbors + 1> by_size{};
    size_t comparisons = 0;
    size_t candidate_count = 0;
    uint64_t checksum = 0;
    const double begin = ns();
    for (const auto& h : hops) {
        candidate_count += h.count;
        score_hop<method, diagnostic>(base, queries, h, scratch, by_size[h.count]);
        if (validate) {
            for (size_t n = 0; n < h.count; ++n) {
                const auto* q = queries.row(h.query);
                const auto* b = base.row(h.ids[n]);
                int64_t dot = 0;
                for (size_t k = 0; k < base.dimension; ++k) {
                    dot += static_cast<int64_t>(q[k]) * b[k];
                }
                const float distance = restore_distance(static_cast<int32_t>(dot), base,
                                                        queries, h.ids[n], h.query);
                require(scratch.dots[n] == dot && scratch.submitted[n].id == h.ids[n] &&
                            std::bit_cast<uint32_t>(scratch.submitted[n].distance) ==
                                std::bit_cast<uint32_t>(distance),
                        "candidate, INT64 dot oracle, or restored distance mismatch");
                checksum = checksum * 131 + h.ids[n];
                checksum = checksum * 131 + std::bit_cast<uint32_t>(distance);
                ++comparisons;
            }
        }
    }
    const double elapsed = ns() - begin;
    const auto name = kNames[static_cast<size_t>(method)];
    if (validate) {
        std::cout << dataset << ',' << ef << ",validate,0," << name << ",all,"
                  << hops.size() << ',' << comparisons << ',' << checksum << ",,,,,,\n";
    } else if constexpr (diagnostic) {
        for (size_t n = 0; n < by_size.size(); ++n) {
            const auto& stage = by_size[n];
            if (stage.hops == 0) continue;
            std::cout << dataset << ',' << ef << ",stage," << repeat << ',' << name << ','
                      << n << ',' << stage.hops << ',' << stage.hops * n << ",,,"
                      << stage.gather << ',' << stage.pack << ',' << stage.score << ','
                      << stage.restore << ',' << stage.submit << '\n';
        }
    } else if (repeat != 0) {
        std::cout << dataset << ',' << ef << ",formal," << repeat << ',' << name << ",all,"
                  << hops.size() << ',' << candidate_count << ",," << elapsed << ",,,,,\n";
    }
    return elapsed;
}

template<bool diagnostic>
void run_method(Backend method, std::string_view dataset, size_t ef, size_t repeat,
                const Vectors& base, const Vectors& query, const std::vector<Hop>& hops,
                bool validate = false) {
    switch (method) {
        case Backend::scalar_direct:
            run<Backend::scalar_direct, diagnostic>(dataset, ef, repeat, base, query, hops, validate);
            break;
        case Backend::rvv_row_direct:
            run<Backend::rvv_row_direct, diagnostic>(dataset, ef, repeat, base, query, hops, validate);
            break;
        case Backend::rvv_four_direct:
            run<Backend::rvv_four_direct, diagnostic>(dataset, ef, repeat, base, query, hops, validate);
            break;
        case Backend::ime_split:
            run<Backend::ime_split, diagnostic>(dataset, ef, repeat, base, query, hops, validate);
            break;
        case Backend::ime_direct_pack:
            run<Backend::ime_direct_pack, diagnostic>(dataset, ef, repeat, base, query, hops, validate);
            break;
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 8, "usage: replay_prepare dataset dim base.fvecs queries.fvecs query_start trace_dir repeats");
        std::cerr << "restore_mode="
                  << (RESTORE_RVV ? "rvv_f64_gather" : "scalar_original")
                  << "; RESTORE_RVV=" << RESTORE_RVV
                  << "; scalar_restore_oracle=unchanged"
                  << "; rvv_fp_contract=off_function_only"
                  << "; ordered_submit=unchanged\n";
        std::cerr << "pack_mode="
                  << (PACK_RVV ? "rvv_row_whole_load_slide_store" : "original_k32_major_memcpy")
                  << "; PACK_RVV=" << PACK_RVV
                  << "; changed_backend=ime_m1_direct_pack"
                  << "; ime_m1_split=unchanged_control\n";
        pin();
        const std::string dataset = argv[1];
        const size_t dimension = std::stoul(argv[2]);
        const size_t start = std::stoul(argv[5]);
        const std::string trace_dir = argv[6];
        const size_t repeats = std::stoul(argv[7]);
        require((dataset == "sift" && dimension == 128 && start == 0) ||
                    (dataset == "deep" && dimension == 96 && start == 4096),
                "dataset, query range and dimension must match archived trace");
        require(repeats >= kBackends.size() && repeats % kBackends.size() == 0,
                "repeat count must cover a full rotation of five methods");
        constexpr size_t base_count = 100000;
        constexpr size_t query_count = 256;
        const auto base = load_vectors(argv[3], dimension, 0, base_count);
        const auto queries = load_vectors(argv[4], dimension, start, query_count);
        std::cout << std::fixed << std::setprecision(0)
                  << "dataset,ef,mode,repetition,backend,n,hops,candidates,checksum,total_ns,"
                     "gather_ns,pack_ns,score_ns,restore_ns,submit_ns\n";
        for (const size_t ef : {32, 64, 128}) {
            const auto hops = load_trace(trace_dir + "/" + dataset + "-ef" +
                                             std::to_string(ef) + ".hops.tsv",
                                         ef, start, query_count, base_count);
#if PACK_RVV
            validate_packed_tiles(dataset, ef, base, hops);
#endif
            for (const auto method : kBackends) {
                run_method<false>(method, dataset, ef, 0, base, queries, hops, true);
            }
            for (size_t r = 0; r < repeats; ++r) {
                for (size_t order = 0; order < kBackends.size(); ++order) {
                    const auto method = kBackends[(r + order) % kBackends.size()];
                    run_method<false>(method, dataset, ef, 0, base, queries, hops);
                    run_method<false>(method, dataset, ef, r + 1, base, queries, hops);
                }
            }
            for (const auto method : kBackends) {
                run_method<true>(method, dataset, ef, 1, base, queries, hops);
            }
            std::cout.flush();
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

