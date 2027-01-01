// Shared by the unmodified Faiss, HNSWlib, and instrumented traversal drivers.
std::vector<size_t> order(384);
std::iota(order.begin(), order.end(), 128);
std::mt19937 rng(seed);
std::vector<Answer> outputs(order.size());
std::vector<uint64_t> durations(order.size());
Answer check{};
for (size_t q = 0; q < 32; ++q) run(q, check);
for (unsigned round = 0; round < 3; ++round) {
    std::shuffle(order.begin(), order.end(), rng);
    const auto begin = ns();
    for (auto q : order) run(q, outputs[q - 128]);
    const auto elapsed = ns() - begin;
    const auto rss = resident_kib();
    for (auto q : order) {
        const auto t = ns();
        run(q, check);
        durations[q - 128] = ns() - t;
        if (digest(check) != digest(outputs[q - 128])) throw std::runtime_error("inconsistent timed answers");
    }
    std::cout << "batch," << ef << ',' << round << ',' << elapsed << ',' << rss << '\n';
    for (size_t i = 0; i < order.size(); ++i) {
        const auto& ans = outputs[i];
        std::cout << "lat," << ef << ',' << round << ',' << start+128+i << ',' << durations[i]
                  << ',' << digest(ans) << ',' << hits_at(ans,128+i) << '\n';
    }
}
if (sched_getcpu() != 8) throw std::runtime_error("CPU migration");
