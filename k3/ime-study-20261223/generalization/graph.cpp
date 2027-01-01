#include <faiss/index_io.h>
#include <faiss/IndexHNSW.h>
#include <faiss/IndexFlat.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <cassert>
#include <omp.h>
namespace fs=std::filesystem;
int main(int argc,char** argv){
    const int m=std::stoi(argv[2]);
    fs::path out=std::string(argv[1])+"-"+argv[2];
    fs::create_directories(out);
    fs::path source=fs::path("/opt/tilewalk/replay/inputs")/argv[1]/"graph.faiss";
    std::unique_ptr<faiss::Index> index(faiss::read_index(source.c_str()));
    auto& original=dynamic_cast<faiss::IndexHNSWFlat&>(*index);
    auto& base=dynamic_cast<faiss::IndexFlat&>(*original.storage);
    assert(base.ntotal==1000000 && original.hnsw.efConstruction==200);
    faiss::IndexHNSWFlat result(base.d,m,faiss::METRIC_L2);
    result.hnsw.efConstruction=200;
    result.verbose=true;
    std::cerr<<out<<" threads="<<omp_get_max_threads()<<" dim="<<base.d<<std::endl;
    result.add(base.ntotal,base.get_xb());
    faiss::write_index(&result,(out/"building").c_str(),faiss::IO_FLAG_SKIP_STORAGE);
    fs::rename(out/"building",out/"graph.faiss");
}
