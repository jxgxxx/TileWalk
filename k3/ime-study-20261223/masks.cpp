#include <faiss/IndexHNSW.h>
#include <faiss/index_io.h>
#include <array>
#include <bit>
#include <numeric>
#include <iostream>
#include <fstream>
#include <cassert>
#include <memory>
#include <algorithm>
#include <vector>
using namespace std;
struct Visit{uint32_t v,active;};
vector<Visit> load(string file){
    ifstream in(file+".masks",ios::binary|ios::ate);
    assert(in.good() && in.tellg()%8==0);
    vector<Visit> list(size_t(in.tellg())/8);
    in.seekg(0); in.read((char*)list.data(),list.size()*8); assert(in.good());
    return list;
}
int main(){
    cout<<"dataset,start,visits,seen,seen2,valid,degree_blocks,original_live,learned_live,oracle_live,leading_blocks,learned_leading"<<endl;
    for(string ds:{"sift","deep","turing"}){
        unique_ptr<faiss::Index> index(faiss::read_index(("../replay/inputs/"+ds+"/graph.faiss").c_str()));
        auto& graph=dynamic_cast<faiss::IndexHNSW&>(*index).hnsw;
        vector<vector<uint32_t>> history(index->ntotal);
        for(auto [v,mask]:load(ds+"-0")) history.at(v).push_back(mask);
        vector<array<uint8_t,32>> slots(index->ntotal);
        vector<uint8_t> degrees(index->ntotal);
        for(int v=0;v<index->ntotal;++v){
            auto& degree=degrees[v];
            while(degree<32 && graph.neighbors[graph.offsets[v]+degree]>=0) ++degree;
            auto& perm=slots[v]; iota(perm.begin(),perm.end(),0);
            if(history[v].empty()) continue;
            // Greedily add the row that wakes up the fewest additional training visits.
            vector<uint32_t> counts(32);
            for(auto mask:history[v]) for(;mask;mask&=mask-1)++counts[countr_zero(mask)];
            uint32_t remaining=degree==32?~0u:(1u<<degree)-1,group=0;
            for(int i=0;i<degree;++i){
                if(i%8==0) group=0;
                int best=-1; unsigned minimum=UINT32_MAX;
                for(auto bits=remaining;bits;bits&=bits-1){
                    int j=countr_zero(bits); unsigned extra=0;
                    if(group) for(auto m:history[v]) extra+=(!(m&group) && (m&(1u<<j)));
                    if(best<0 || extra<minimum || (extra==minimum && counts[j]>counts[best])){
                        best=j; minimum=extra;
                    }
                }
                perm[best]=i; group|=1u<<best;remaining&=~(1u<<best);
            }
        }
        for(int start:{5632,6656,9216}){
            if((ds=="turing")!=(start==9216))continue;
            size_t seen=0,seen2=0,valid=0,blocks=0,original=0,learned=0,ideal=0,leading=0,reordered=0;
            auto visits=load(ds+"-"+to_string(start));
            for(auto [v,m]:visits){
                assert(m && bit_width(m)<=degrees.at(v));
                seen+=!history[v].empty();seen2+=history[v].size()>=2;
                valid+=popcount(m);blocks+=(degrees[v]+7)/8;
                uint32_t p=0;
                for(auto b=m;b;b&=b-1) p|=1u<<slots[v][countr_zero(b)];
                assert(popcount(m)==popcount(p));
                for(int i=0;i<32;i+=8){ original+=bool(m&(255u<<i)); learned+=bool(p&(255u<<i)); }
                ideal+=(popcount(m)+7)/8; leading+=(bit_width(m)+7)/8;reordered+=(bit_width(p)+7)/8;
            }
            cout<<ds<<','<<start+128<<','<<visits.size()<<','<<seen<<','<<seen2<<','<<valid<<','<<blocks<<','<<original<<','<<learned<<','<<ideal<<','<<leading<<','<<reordered<<endl;
        }
    }
}
