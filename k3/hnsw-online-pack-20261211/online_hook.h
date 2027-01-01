#pragma once
#include <cstddef>
#include <cstdint>

namespace online_pack {
struct Hook {
    virtual void expanded(int level, int node) = 0;
    virtual void score(int node, const uint32_t* ids, const uint8_t* slots,
                       size_t count, float* distances) = 0;
    virtual void submit_time(double start) = 0;
    bool profile = false;
    bool batch = true;
};
extern thread_local Hook* active;
double clock_ns();
}
