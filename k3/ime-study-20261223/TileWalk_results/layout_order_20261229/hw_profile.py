"""Measure CPU8 streaming and dependent loads on K3 under the experiment lock."""
import csv
import hashlib
import io
import json
import os
import platform
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from layouts import WORK, check, freeze, get_lock, hw

OUT = WORK / 'hardware'
CPU = Path('/sys/devices/system/cpu/cpu8')
BUILD = ['g++', '-O3', '-std=c++20', '-march=rv64gcv_zvfhmin', '-mabi=lp64d',
         'hw_profile.cpp', '-o', 'hw_profile']
SOURCE = r"""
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
"""


def read(path):
    try:
        return Path(path).read_text().strip().strip('\0')
    except OSError:
        return None


def environment():
    cache_keys = ['level', 'type', 'size', 'ways_of_associativity', 'coherency_line_size', 'shared_cpu_list']
    policy_keys = ['scaling_driver', 'scaling_governor', 'related_cpus', 'scaling_min_freq',
                   'scaling_max_freq', 'cpuinfo_min_freq', 'cpuinfo_max_freq']
    cpuinfo = (read('/proc/cpuinfo') or '').split('\n\n')
    cores = [dict(line.split(':', 1) for line in block.splitlines() if ':' in line) for block in cpuinfo]
    cores = [{k.strip(): v.strip() for k, v in core.items()} for core in cores]
    return dict(start_utc=datetime.now(timezone.utc).isoformat(), model=read('/proc/device-tree/model'),
                kernel=platform.release(), machine=platform.machine(), controller_affinity=sorted(os.sched_getaffinity(0)), benchmark_cpu=8, launcher=str(hw.LAUNCHER),
                online=read(CPU.parent / 'online'), cpu8=next((c for c in cores if c.get('processor') == '8'), None),
                policy={k: read(CPU / 'cpufreq' / k) for k in policy_keys},
                caches={p.name: {k: read(p / k) for k in cache_keys} for p in sorted((CPU / 'cache').glob('index*'))},
                memory=(read('/proc/meminfo') or '').splitlines()[:3], page_bytes=os.sysconf('SC_PAGE_SIZE'),
                compiler=subprocess.check_output(['g++', '--version'], text=True).splitlines()[0], build=BUILD,
                units={'stream': 'FP64 RVV logical GB/s. Read or write 64 MiB, triad 192 MiB (a=b+3*c). '
                                 'Excludes write allocation and physical DRAM traffic. One warmup per kernel.',
                       'chase': 'ns per dependent load including loop, translation and cache effects. '
                                'One randomized 64-byte-node cycle, seed 20261229, one warmup pass, 2^20 loads.',
                       'frequency': 'CPU8 scaling_cur_freq samples in kHz outside timing, -1 if unavailable.',
                       'time': 'CLOCK_MONOTONIC_RAW wall time with a trailing RISC-V memory fence.'})


def summarize(raw):
    rows = list(csv.DictReader(io.StringIO(raw)))
    mib = 1 << 20
    groups = [('read', 64*mib), ('write', 64*mib), ('triad', 192*mib),
              ('chase', 16 << 10), ('chase', 256 << 10), ('chase', 4*mib), ('chase', 64*mib)]
    check(len(rows) == 35 and len({r['vlen_bytes'] for r in rows}) == 1, 'incomplete or inconsistent run')
    out = io.StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['kernel', 'span_bytes', 'unit', 'rounds', 'median', 'minimum', 'maximum'])
    for kernel, span in groups:
        block = [r for r in rows if r['kernel'] == kernel and int(r['span_bytes']) == span]
        check([int(r['round']) for r in block] == list(range(1, 6)), kernel, span)
        elapsed = [int(r['elapsed_ns']) for r in block]
        work = mib if kernel == 'chase' else span
        check(min(elapsed) > 0 and all(int(r['bytes_or_loads']) == work for r in block), kernel, span)
        if kernel == 'chase':
            unit, values = 'ns/load', [t / work for t in elapsed]
        else:
            unit, values = 'GB/s', [work / t for t in elapsed]
        writer.writerow([kernel, span, unit, len(values), statistics.median(values), min(values), max(values)])
    return out.getvalue()


def main():
    with get_lock():
        OUT.mkdir(exist_ok=True)
        freeze(OUT / 'hw_profile.cpp', SOURCE.encode())
        marker = OUT / 'COMPLETE'
        if marker.exists():
            for name, digest in json.loads(marker.read_text()).items():
                check(hashlib.sha256((OUT / name).read_bytes()).hexdigest() == digest, 'changed result', name)
            print((OUT / 'summary.csv').read_text(), end='')
            return
        subprocess.run(BUILD, cwd=OUT, check=True)
        info = environment()
        raw = subprocess.check_output([hw.LAUNCHER, OUT / 'hw_profile'], cwd=OUT, text=True, timeout=60)
        summary = summarize(raw)
        files = {'raw.csv': raw, 'summary.csv': summary, 'environment.json': json.dumps(info, indent=2)}
        for name, data in files.items():
            temp = OUT / (name + '.new')
            temp.write_text(data)
            temp.replace(OUT / name)
        hashes = {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest()
                  for name in [*files, 'hw_profile.cpp', 'hw_profile']}
        freeze(marker, json.dumps(hashes, indent=2).encode())
        print(summary, end='')


if __name__ == '__main__':
    main()
