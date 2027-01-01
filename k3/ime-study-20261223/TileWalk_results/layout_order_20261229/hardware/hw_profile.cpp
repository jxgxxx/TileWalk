
#include <algorithm>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <riscv_vector.h>
#include <sched.h>
#include <stdexcept>
#include <vector>

constexpr size_t bytes = 64ULL << 20;
constexpr size_t n = bytes / sizeof(double);
alignas(64) static double a[n], b[n], c[n];

void require(bool ok) {
    if (!ok) throw std::runtime_error("CPU, timing or validation mismatch");
}

uint64_t now_ns() {
    timespec ts{};
    require(clock_gettime(CLOCK_MONOTONIC_RAW, &ts) == 0);
    return uint64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

long frequency() {
    std::ifstream f("/sys/devices/system/cpu/cpu8/cpufreq/scaling_cur_freq");
    long khz;
    return f >> khz ? khz : -1;
}

template <class Kernel>
void sample(const char* name, int round, size_t span, size_t work, Kernel kernel) {
    require(sched_getcpu() == 8);
    const auto before = frequency();
    asm volatile("fence rw,rw" ::: "memory");
    const auto start = now_ns();
    kernel();
    asm volatile("fence rw,rw" ::: "memory");
    const auto stop = now_ns();
    const auto after = frequency();
    require(stop > start && sched_getcpu() == 8);
    std::cout << name << ',' << round << ',' << span << ',' << work << ',' << stop-start
              << ',' << before << ',' << after << ',' << __riscv_vsetvlmax_e8m1() << '\n';
}

// Every full-width vector contributes to the checksum. No tail on this machine.
__attribute__((noinline)) double stream_read(size_t vl) {
    auto sum = __riscv_vfmv_v_f_f64m4(0.0, vl);
    for (size_t i = 0; i < n; i += vl)
        sum = __riscv_vfadd_vv_f64m4(sum, __riscv_vle64_v_f64m4(b+i, vl), vl);
    alignas(64) double lanes[4096];  // At most 65536 VLEN bits x LMUL 4 / 64.
    __riscv_vse64_v_f64m4(lanes, sum, vl);
    return std::accumulate(lanes, lanes+vl, 0.0);
}

__attribute__((noinline)) void stream_write(double value, size_t vl) {
    const auto data = __riscv_vfmv_v_f_f64m4(value, vl);
    for (size_t i = 0; i < n; i += vl)
        __riscv_vse64_v_f64m4(a+i, data, vl);
}

__attribute__((noinline)) void triad(size_t vl) {
    for (size_t i = 0; i < n; i += vl) {
        const auto x = __riscv_vle64_v_f64m4(b+i, vl);
        const auto y = __riscv_vle64_v_f64m4(c+i, vl);
        __riscv_vse64_v_f64m4(a+i, __riscv_vfmacc_vf_f64m4(x, 3.0, y, vl), vl);
    }
}

void streams() {
    const auto vl = __riscv_vsetvlmax_e64m4();
    require(vl > 0 && vl <= 4096 && n % vl == 0);
    for (size_t i = 0; i < n; ++i) {
        a[i] = 0;
        b[i] = 1 + (i & 7);
        c[i] = 2 + (i & 7);
    }
    asm volatile("" ::: "memory");
    require(stream_read(vl) == 4.5*n);
    stream_write(-1.0, vl);
    asm volatile("" ::: "memory");
    triad(vl);
    asm volatile("" ::: "memory");
    for (int r = 1; r <= 5; ++r) {
        double sum;
        sample("read", r, bytes, bytes, [&]{ sum = stream_read(vl); });
        require(sum == 4.5*n);
        sample("write", r, bytes, bytes, [&]{ stream_write(-r, vl); });
        for (size_t i = 0; i < n; ++i) require(a[i] == -r);
        sample("triad", r, 3*bytes, 3*bytes, [&]{ triad(vl); });
        for (size_t i = 0; i < n; ++i) require(a[i] == 7 + 4*(i & 7));
    }
}

struct alignas(64) Node { Node* volatile next; };
static_assert(sizeof(Node) == 64);

void chase(size_t span) {
    const size_t count = span / sizeof(Node);
    const size_t steps = 1ULL << 20;
    require(steps % count == 0);
    std::unique_ptr<Node[]> nodes(new Node[count]);
    std::vector<size_t> order(count);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 rng(20261229);
    std::shuffle(order.begin(), order.end(), rng);
    for (size_t i = 0; i < count; ++i)
        nodes[order[i]].next = &nodes[order[(i+1) % count]];
    Node* const first = &nodes[order[0]];
    Node* p = first;
    for (size_t i = 0; i < count; ++i) {
        require(p == &nodes[order[i]]);
        p = p->next;
    }
    require(p == first);
    for (int r = 1; r <= 5; ++r) {
        sample("chase", r, span, steps, [&]{
            for (size_t i = 0; i < steps; ++i) p = p->next;
        });
        require(p == first);
    }
}

int main() {
    std::cout << "kernel,round,span_bytes,bytes_or_loads,elapsed_ns,before_khz,after_khz,vlen_bytes\n";
    streams();
    for (size_t span : {16u<<10, 256u<<10, 4u<<20, 64u<<20}) chase(span);
}
