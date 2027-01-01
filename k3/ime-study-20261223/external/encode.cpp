#include <faiss/IndexHNSW.h>
#include <faiss/IndexFlat.h>
#include <faiss/index_io.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

// Create a separate representation from the original FP32 database, never from the FP16 store.
int main(int argc,char** argv) try {
    if(argc!=5 && argc!=6) throw std::runtime_error("GRAPH ROWS MODE OUT");
    const std::string mode=argv[3];
    std::unique_ptr<faiss::Index> index(faiss::read_index(argv[1]));
    auto* graph=dynamic_cast<faiss::IndexHNSW*>(index.get());
    if(!graph) throw std::runtime_error("graph");
    auto* flat=dynamic_cast<faiss::IndexFlat*>(graph->storage);
    if(!flat) throw std::runtime_error("flat");
    const size_t n=flat->ntotal,d=flat->d;
    const float* x=flat->get_xb();
    std::ifstream rows(argv[2],std::ios::binary);
    std::ofstream out(argv[4],std::ios::binary);
    if(mode=="order"){
        if(argc!=6) throw std::runtime_error("training input");
        std::ifstream input(argv[5]);
        std::string line;
        std::vector<unsigned> order(n),frequency(n);
        if(!std::getline(input,line)) throw std::runtime_error("ranking file");
        while(std::getline(input,line)){
            unsigned v,visits,count;
            if(std::sscanf(line.c_str(),"%u,%u,%u",&v,&visits,&count)!=3 || v>=n) throw std::runtime_error("rank entry");
            frequency[v]=count;
        }
        std::iota(order.begin(),order.end(),0);
        std::shuffle(order.begin(),order.end(),std::mt19937(42));
        std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){return frequency[a]>frequency[b];});
        out.write(reinterpret_cast<const char*>(order.data()),4*n);
        out.close();
        if(!out)throw std::runtime_error("rank write");
        return 0;
    }
    std::vector<int8_t> row(d+16);
    std::vector<uint8_t> pack(d/2);
    double worst_error=0;
    for(size_t i=0;i<n;++i){
        rows.read(reinterpret_cast<char*>(row.data()),row.size());
        if(!rows) throw std::runtime_error("truncated rows");
        double scale=0,norm=0,original_norm=0,recorded_norm=0;
        std::memcpy(&scale,row.data()+d,8);
        std::memcpy(&recorded_norm,row.data()+d+8,8);
        if(!(scale>0)) throw std::runtime_error("scale");
        for(size_t j=0;j<d;++j){
            const double v=x[i*d+j];
            original_norm+=v*v;
            if(!std::isfinite(v) || row[j]!=std::round(v/scale)) throw std::runtime_error("original code mismatch");
            if(mode=="shift"){
                if(v<0 || v>255 || v!=std::trunc(v)) throw std::runtime_error("not byte-valued");
                row[j]=int(v)-128;
            } else if(mode=="residual"){
                const int e=std::lround(14.0*(v/scale-row[j]));
                if(e < -7 || e>7) throw std::runtime_error("residual bounds");
                if(j<d/2) pack[j]=e+7;
                else pack[j-d/2]|=(e+7)<<4;
                const double error=std::abs(v/scale-(double(row[j])+e/14.0));
                worst_error=std::max(worst_error,error);
            } else if(mode!="recon") throw std::runtime_error("mode");
            norm+=int(row[j])*int(row[j]);
        }
        if(original_norm!=recorded_norm) throw std::runtime_error("original norm mismatch");
        if(mode=="residual") {
            for(size_t j=0;j<d;++j) {
                const int e=((pack[j%(d/2)]>>(j<d/2?0:4))&15)-7;
                if(std::abs(x[i*d+j]/scale-row[j]-e/14.0)>1.0/28+1e-12) throw std::runtime_error("decode");
            }
            out.write(reinterpret_cast<char*>(pack.data()),pack.size());
        } else {
            if(mode=="shift") scale=1;
            norm*=scale*scale;
            std::memcpy(row.data()+d,&scale,8);
            std::memcpy(row.data()+d+8,&norm,8);
            out.write(reinterpret_cast<char*>(row.data()),row.size());
        }
    }
    out.close();
    if(!out) throw std::runtime_error("write");
    std::cout << mode << " validated_database_coordinates=" << n*d << " worst_normalized_error=" << worst_error << std::endl;
} catch(const std::exception& e){
    std::cerr << e.what() << std::endl;
    return 1;
}
