#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <linux/perf_event.h>
#include <stdexcept>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace query_perf {
constexpr uint64_t l1read = PERF_COUNT_HW_CACHE_L1D | (PERF_COUNT_HW_CACHE_OP_READ << 8);
constexpr uint64_t l1miss = l1read | (PERF_COUNT_HW_CACHE_RESULT_MISS << 16);
struct Event { uint32_t type; uint64_t config; };
constexpr Event events[] = {
    {PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES},
    {PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS},
    {PERF_TYPE_HW_CACHE, l1read}, {PERF_TYPE_HW_CACHE, l1miss},
    {PERF_TYPE_HARDWARE, PERF_COUNT_HW_STALLED_CYCLES_BACKEND},
    {PERF_TYPE_HARDWARE, PERF_COUNT_HW_STALLED_CYCLES_FRONTEND},
    {PERF_TYPE_HARDWARE, PERF_COUNT_HW_BRANCH_INSTRUCTIONS},
    {PERF_TYPE_HARDWARE, PERF_COUNT_HW_BRANCH_MISSES}
};
struct Group {
    int fds[std::size(events)];
    Group() {
        for (size_t i=0; i<std::size(events); ++i) {
            perf_event_attr attr{};
            attr.size = sizeof attr;
            attr.type = events[i].type;
            attr.config = events[i].config;
            attr.exclude_kernel = attr.exclude_hv = 1;
            attr.disabled = i == 0;
            attr.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
            fds[i] = syscall(SYS_perf_event_open, &attr, 0, -1, i ? fds[0] : -1, PERF_FLAG_FD_CLOEXEC);
            if (fds[i]<0) throw std::runtime_error(std::string("perf_event_open ")+std::to_string(i)+" "+strerror(errno));
        }
    }
    ~Group() { for (auto fd : fds) close(fd); }
    void start() {
        if (ioctl(fds[0], PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP)) throw std::runtime_error("enable");
    }
    auto stop() {
        if (ioctl(fds[0], PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP)) throw std::runtime_error("disable");
        std::array<uint64_t, 3+std::size(events)> data{};
        if (read(fds[0], data.data(), sizeof data)!=sizeof data || data[0]!=std::size(events) ||
            data[1]!=data[2] || !data[2]) throw std::runtime_error("incomplete PMU window");
        return data;
    }
};

// Idealized operand-line replay. Each set holds most recently used tags first.
template<size_t Sets, size_t Ways> struct Cache {
    std::array<std::array<uint64_t, Ways>, Sets> sets{};
    bool miss(uint64_t line) {
        auto& set = sets[line % Sets];
        const auto it = std::find(set.begin(),set.end(),line);
        const bool absent = it == set.end();
        std::move_backward(set.begin(), absent ? set.end()-1 : it, absent ? set.end() : it+1);
        set.front()=line;
        return absent;
    }
};
struct Replay {
    Cache<256,4> l1;
    Cache<1024,16> l2;
    uint64_t lines=0, misses1=0, misses2=0, field_misses2=0;
    void touch(const void* ptr, size_t bytes, bool field=false) {
        const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        for (uint64_t line=p/64; line<=(p+bytes-1)/64; ++line) {
            ++lines;
            if (l1.miss(line)) {
                ++misses1;
                if (l2.miss(line)) {
                    ++misses2;
                    if (field) ++field_misses2;
                }
            }
        }
    }
};
inline Replay* replay = nullptr;
}
