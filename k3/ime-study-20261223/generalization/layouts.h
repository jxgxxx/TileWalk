size_t eligible=0,served=0;
struct Layout {
    std::vector<uint32_t> offsets;
    std::vector<Tiles::Chunk> data;
    size_t dim=0;
    bool vector=false;
    size_t bytes() const {return offsets.size()*4+data.size()*128;}
    void init(const faiss::HNSW& graph,const int8_t* rows,size_t d,
              const std::vector<uint8_t>& widths,bool rvv){
        dim=d;
        vector=rvv;
        offsets.resize(widths.size()+1);
        for(size_t v=0;v<widths.size();++v) offsets[v+1]=offsets[v]+widths[v];
        data.resize((size_t(offsets.back())*(d+16)+127)/128+1);
        for(size_t v=0;v<widths.size();++v){
            size_t w=widths[v];
            auto* dst=reinterpret_cast<int8_t*>(data.data())+offsets[v]*(d+16);
            for(size_t s=0;s<w;++s){
                int id=graph.neighbors[graph.offsets[v]+s];
                if(id<0) break;
                const auto* r=rows+size_t(id)*(d+16);
                if(vector) std::memcpy(dst+s*d,r,d);
                else for(size_t k=0;k<d;k+=16) std::memcpy(dst+k*w+s*16,r+k,16);
                std::memcpy(dst+w*d+s*8,r+d,8);
                std::memcpy(dst+w*d+w*8+s*8,r+d+8,8);
            }
        }
    }
    void score(int node,const uint8_t* slots,size_t count,const int8_t* q,double qs,double qn,float* out) const {
        size_t w=offsets[node+1]-offsets[node];
        auto* block=reinterpret_cast<const int8_t*>(data.data())+offsets[node]*(dim+16);
        const auto* metadata=block+w*dim;
        if(w<=32){
            alignas(128) int32_t dots[32];
            if(vector){
                const int8_t* rows[32];
                for(size_t i=0;i<count;++i) rows[i]=block+slots[i]*dim;
                rvv_scores(q,rows,count,dim,dots,true);
            }else kernels[slots[count-1]/8](q,block,dim/32,dots,w*16);
            recover_vector(metadata,dots,slots,count,qs,qn,out,vector,w,w);
            return;
        }
        // The native dot and FP64 gather each accept at most 32 lanes per call.
        // Keep the physical row stride w across both halves of a wider neighborhood.
        for(size_t first=0;first<count;){
            size_t start=slots[first]&~size_t(31);
            size_t end=first;
            uint8_t local[32];
            while(end<count && slots[end]<start+32){
                local[end-first]=slots[end]-start;
                ++end;
            }
            size_t used=end-first;
            alignas(128) int32_t dots[32];
            if(vector){
                const int8_t* rows[32];
                for(size_t i=first;i<end;++i) rows[i-first]=block+slots[i]*dim;
                rvv_scores(q,rows,used,dim,dots,true);
            }else{
                kernels[local[used-1]/8](q,block+start*16,dim/32,dots,w*16);
            }
            recover_vector(metadata+start*8,dots,local,used,qs,qn,out+first,vector,w,std::min(w-start,size_t(32)));
            first=end;
        }
    }
};
const Layout* active_layout=nullptr;
