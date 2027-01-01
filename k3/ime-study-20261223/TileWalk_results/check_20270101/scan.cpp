#include <faiss/IndexHNSW.h>
#include <faiss/index_io.h>
#include <algorithm>
#include <array>
#include <bit>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <sched.h>
#include <sys/resource.h>
namespace fs=std::filesystem;
struct Answer {
    std::array<faiss::idx_t,10> ids;
    std::array<float,10> distances;
};
uint64_t digest(const Answer& a){
    uint64_t h=UINT64_C(14695981039346656037);
    for (int i=0;i<10;++i){
        h=(h^a.ids[i])*UINT64_C(1099511628211);
        h=(h^std::bit_cast<uint32_t>(a.distances[i]))*UINT64_C(1099511628211);
    }
    return h;
}
uint64_t ns(){
    timespec t{};
    if(clock_gettime(CLOCK_MONOTONIC_RAW,&t)) throw std::runtime_error("clock");
    return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;
}
size_t resident_kib(){
    std::ifstream status("/proc/self/status");
    for(std::string line;std::getline(status,line);)
        if(line.starts_with("VmRSS:")) return std::stoull(line.substr(6));
    throw std::runtime_error("missing VmRSS");
}
int main(int argc,char** argv) try {
    if(argc<11 || sched_getcpu()!=8) throw std::runtime_error("CPU8 expected");
    const size_t dim=std::stoul(argv[2]),start=std::stoul(argv[6]);
    const fs::path assets=argv[5];
    const bool sq8=std::string(argv[7])=="faiss_sq8";
    const uint32_t seed=std::stoul(argv[8]);
    const auto begin_load=ns();
    const auto graph_path=sq8 ? assets/"graph.faiss" : fs::path(argv[3]);
    std::unique_ptr<faiss::Index> handle(faiss::read_index(graph_path.c_str()));
    auto* index=dynamic_cast<faiss::IndexHNSW*>(handle.get());
    if(!index || index->d!=dim || index->metric_type!=faiss::METRIC_L2 || index->hnsw.nb_neighbors(0)!=32) throw std::runtime_error("graph");
    auto bytes=fs::file_size(graph_path);
    if(sq8){
        if(index->storage) throw std::runtime_error("graph already has storage");
        index->storage=faiss::read_index((assets/"sq8.faiss").c_str());
        index->own_fields=true;
        bytes+=fs::file_size(assets/"sq8.faiss");
    }
    if(!index->storage || index->storage->ntotal!=index->ntotal) throw std::runtime_error("storage");
    const auto load_ns=ns()-begin_load;
    std::vector<float> inputs(512*dim);
    std::ifstream f(argv[4],std::ios::binary);
    f.seekg(start*(dim+1)*sizeof(float));
    for(size_t i=0;i<512;++i){
        int32_t d;
        f.read(reinterpret_cast<char*>(&d),4);
        if(!f || d!=dim) throw std::runtime_error("unexpected query dimension");
        f.read(reinterpret_cast<char*>(inputs.data()+dim*i),4*dim);
    }
    std::vector<faiss::idx_t> truth(5120);
    std::ifstream g(assets/"truth.ids",std::ios::binary);
    g.read(reinterpret_cast<char*>(truth.data()),truth.size()*sizeof(faiss::idx_t));
    if(!g || !f) throw std::runtime_error("incomplete input");
    faiss::SearchParametersHNSW params;
    params.bounded_queue=params.check_relative_distance=true;
    const auto run=[&](size_t q, Answer& a){
        index->search(1,inputs.data()+q*dim,10,a.distances.data(),a.ids.data(),&params);
    };
    const auto hits_at=[&](const Answer& a,size_t q){
        int count=0;
        auto* ids=truth.data()+10*q;
        for(auto id:a.ids) count+=std::find(ids,ids+10,id)!=ids+10;
        return count;
    };
    rusage ru{};
    getrusage(RUSAGE_SELF,&ru);
    std::cout << "meta,0," << bytes << ",0,0," << ru.ru_maxrss << ',' << load_ns << std::endl;
    for(int arg=10;arg<argc;++arg){
        const int ef=std::stoi(argv[arg]);
        params.efSearch=ef;
        int total=0;
        faiss::hnsw_stats.reset();
        for(int q=128;q<512;++q){Answer a{};run(q,a);total+=hits_at(a,q);}
        std::cout<<"point,"<<ef<<","<<total<<","<<faiss::hnsw_stats.ndis<<std::endl;
        std::cout << "done," << ef << std::endl;
    }
} catch(const std::exception& e){
    std::cerr << e.what() << std::endl;
    return 1;
}
