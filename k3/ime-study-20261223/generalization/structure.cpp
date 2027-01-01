#include <faiss/IndexHNSW.h>
#include <faiss/index_io.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <algorithm>
#include <iostream>
#include <cassert>
namespace fs=std::filesystem;
int main(int argc,char** argv){
    fs::path dir=argv[1];
    std::unique_ptr<faiss::Index> index(faiss::read_index((dir/"graph.faiss").c_str()));
    auto& g=dynamic_cast<faiss::IndexHNSWFlat&>(*index).hnsw;
    unsigned n=index->ntotal, limit=g.nb_neighbors(0);
    size_t row=index->d+16;
    size_t base=fs::file_size(dir/"graph.faiss")+fs::file_size(dir/"rows")+fs::file_size(dir/"rerank.fp16");
    std::vector<unsigned> degree(n),rank(n),order(n),hits(n),hist(limit+1);
    for(unsigned v=0;v<n;v++){
        auto& d=degree[v];
        while(d<limit && g.neighbors[g.offsets[v]+d]>=0) ++d;
        ++hist[d];
    }
    std::ofstream dist(dir/"degree.csv");
    dist<<"degree,nodes\n";
    for(unsigned d=0;d<=limit;d++) dist<<d<<','<<hist[d]<<'\n';
    std::ifstream train(dir/"train.csv");
    std::string line;
    assert(std::getline(train,line));
    unsigned v,visits,count;
    while(std::getline(train,line)){
        assert(sscanf(line.c_str(),"%u,%u,%u",&v,&visits,&count)==3 && v<n);
        rank[v]=count;
    }
    std::iota(order.begin(),order.end(),0);
    std::shuffle(order.begin(),order.end(),std::mt19937(42));
    std::stable_sort(order.begin(),order.end(),[&](unsigned a,unsigned b){return rank[a]>rank[b];});
    std::cout<<"graph,block,g,budget,base_bytes,selected,physical_rows,real_rows,padding_pct,index_bytes,served,eligible,coverage_pct\n";
    for(int arg=2;arg<argc;arg++){
        std::fill(hits.begin(),hits.end(),0);
        std::ifstream trace(dir/argv[arg],std::ios::binary);
        assert(trace.good());
        unsigned eligible=0;
        while(trace.read((char*)&v,4)){
            uint64_t mask=0;
            assert(trace.read((char*)&mask,limit==32?4:8));
            assert(v<n && mask && (degree[v]==64 || !(mask>>degree[v])));
            hits[v]+=__builtin_popcountll(mask);
            eligible+=__builtin_popcountll(mask);
        }
        assert(eligible>0);
        for(unsigned g:{1,2,4,8,16,32}) for(unsigned b:{2,4,0}){
            size_t room=b?((b-1)*base-4*(n+1)-256)/row:SIZE_MAX;
            size_t selected=0,used=0,real=0,served=0;
            for(unsigned u:order){
                unsigned d=degree[u],w=(d+g-1)/g*g;
                if(!d || w>room) continue;
                room-=w;
                ++selected;
                used+=w;
                real+=d;
                served+=hits[u];
            }
            size_t total=base+4*(n+1)+((used*row+127)/128+1)*128;
            assert(!b || total<=b*base);
            std::cout<<dir.string()<<','<<argv[arg]<<','<<g<<','<<b<<','<<base<<','<<selected<<','<<used<<','<<real<<','<<100.*(used-real)/used<<','<<total<<','<<served<<','<<eligible<<','<<100.*served/eligible<<'\n';
        }
    }
}
