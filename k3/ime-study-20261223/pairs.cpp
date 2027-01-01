#include <faiss/IndexHNSW.h>
#include <faiss/index_io.h>
#include <algorithm>
#include <bit>
#include <iostream>
#include <fstream>
#include <memory>
#include <numeric>
#include <vector>
#include <array>
#include <cassert>

// Always match the first free slot with a partner shared by as many unassigned lists as possible.
void census(const char* dataset, const char* path) {
    std::unique_ptr<faiss::Index> index(faiss::read_index(path));
    auto& g = dynamic_cast<faiss::IndexHNSW&>(*index).hnsw;
    const uint32_t n=index->ntotal, dim=index->d;
    assert(g.nb_neighbors(0)==32);
    std::vector<uint32_t> offsets(n+1), free_slots(n), overlaps(n), touched;
    std::vector<std::array<uint8_t,32>> perm(n);
    std::vector<std::array<uint32_t,16>> refs(n);
    uint64_t rows=0, compact=0, pairs=0, stored=0, shared=0, singles=0;
    for(uint32_t v=0;v<n;++v){
        unsigned deg=0;
        for(int j=0;j<32;++j){
            int x=g.neighbors[g.offsets[v]+j];
            if(x<0) break;
            ++offsets[x+1]; ++deg;
            free_slots[v]|=1u<<j;
        }
        rows+=deg; compact+=((deg+7)/8)*8;
        perm[v].fill(255); refs[v].fill(UINT32_MAX);
    }
    std::partial_sum(offsets.begin(),offsets.end(),offsets.begin());
    auto cur=offsets;
    std::vector<uint32_t> owners(rows);
    for(uint32_t v=0;v<n;++v)
        for(uint32_t bits=free_slots[v];bits;bits&=bits-1){
            int j=std::countr_zero(bits);
            owners[cur[g.neighbors[g.offsets[v]+j]]++]=v*32+j;
        }
    std::vector<uint8_t> sizes(n);
    std::vector<std::array<int32_t,2>> payload;
    payload.reserve(rows/2+n);
    for(uint32_t v=0;v<n;++v){
        const auto* ids=g.neighbors.data()+g.offsets[v];
        std::array<int,32> lookup{};
        while(free_slots[v]){
            int first=std::countr_zero(free_slots[v]);
            int x=ids[first];
            std::array<unsigned,32> count{};
            for(uint32_t bits=free_slots[v]&(free_slots[v]-1);bits;bits&=bits-1)
                overlaps[ids[std::countr_zero(bits)]]=1u<<std::countr_zero(bits);
            touched.clear();
            for(uint32_t p=offsets[x];p<offsets[x+1];++p){
                uint32_t owner=owners[p], w=owner/32;
                if(w<=v || !(free_slots[w]&(1u<<(owner%32)))) continue;
                const auto* other=g.neighbors.data()+g.offsets[w];
                for(uint32_t bits=free_slots[w];bits;bits&=bits-1){
                    int slot=std::countr_zero(bits);
                    uint32_t hit=overlaps[other[slot]];
                    if(hit){++count[std::countr_zero(hit)]; touched.push_back(owner);}
                }
            }
            int second=-1;
            for(uint32_t bits=free_slots[v]&(free_slots[v]-1);bits;bits&=bits-1){
                int j=std::countr_zero(bits);
                overlaps[ids[j]]=0;
                if(second<0 || count[j]>count[second]) second=j;
            }
            int y=second<0?-1:ids[second];
            auto assign=[&](unsigned w,int a,int b){
                unsigned idx=sizes[w]++;
                assert(idx<16);
                refs[w][idx]=stored; ++pairs;
                perm[w][a]=2*idx; free_slots[w]&=~(1u<<a);
                if(b>=0){perm[w][b]=2*idx+1; free_slots[w]&=~(1u<<b);}
            };
            assign(v,first,second);
            if(y<0) ++singles;
            if(second>=0 && count[second]){
                ++shared;
                for(auto owner:touched){
                    uint32_t w=owner/32;
                    if(!(free_slots[w]&(1u<<(owner%32)))) continue;
                    for(uint32_t bits=free_slots[w];bits;bits&=bits-1){
                        int k=std::countr_zero(bits);
                        if(g.neighbors[g.offsets[w]+k]==y){assign(w,owner%32,k);++shared;break;}
                    }
                }
            }
            payload.push_back({x,y}); ++stored;
        }
    }
    for(uint32_t v=0;v<n;++v) for(int j=0;j<32;++j){
        int x=g.neighbors[g.offsets[v]+j], s=perm[v][j];
        if(x>=0) assert(s<32 && payload.at(refs[v][s/2])[s%2]==x);
        else assert(s==255);
    }
    uint64_t bytes=stored*2*(dim+16)+n*96;
    std::cout<<dataset<<','<<dim<<','<<rows<<','<<compact<<','<<pairs<<','<<stored<<','<<shared<<','<<singles<<','<<bytes<<','<<compact*(dim+16)<<','<<n*32ull*(dim+16)<<std::endl;
    std::ofstream out(std::string(dataset)+".pairs",std::ios::binary);
    out.write((char*)refs.data(),64*n);out.write((char*)perm.data(),32*n);out.write((char*)payload.data(),8*stored);
    assert(out.good());
}
int main(int argc,char** argv){
    std::cout<<"dataset,dim,rows,compact_rows,pairs,stored_pairs,shared_occurrences,singles,pair_bytes,compact_payload,full_payload"<<std::endl;
    for(int i=1;i<argc;i+=2) census(argv[i],argv[i+1]);
}
