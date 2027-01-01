    const auto hits_at = [&](const Answer& a,size_t q) { return hits(a,truth.data()+q*k); };
    const auto ns = []() {
        timespec t{};
        if (clock_gettime(CLOCK_MONOTONIC_RAW, &t)) throw std::runtime_error("clock");
        return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;
    };
    rusage ru{};
    getrusage(RUSAGE_SELF,&ru);
    std::cout << "meta,0," << std::filesystem::file_size(argv[3]) << ",0,0," << ru.ru_maxrss << ',' << load_ns << std::endl;
    for (int i=10; i<argc; ++i) {
        const int ef=std::stoi(argv[i]);
        graph.setEf(ef);
        #include "timing.inc"
        std::cout << "done," << ef << std::endl;
    }
}
