extern "C" void native32(const int8_t*,const int8_t*,size_t,int32_t*);
extern "C" void folded(const int8_t*,const int8_t*,int32_t*,size_t);
const bool native_mode=std::getenv("NATIVE32");
const char* pair_mode=std::getenv("PAIR_FILE");
const bool pair_vector=std::getenv("PAIR_RVV");
FILE* collect_masks=nullptr;

void convert_native(int8_t* data,size_t bytes,size_t dim){
    size_t stride=32*(dim+16);
    require(bytes%stride==0,"tile payload");
    for(size_t pos=0;pos<bytes;pos+=stride){
        for(size_t k=0;k<dim;k+=32){
            auto* dst=data+pos+32*k;
            alignas(128) int8_t tmp[1024];
            for(int i=0;i<32;++i){
                std::memcpy(tmp+16*i,dst+32*i,16);
                std::memcpy(tmp+512+16*i,dst+32*i+16,16);
            }
            std::memcpy(dst,tmp,1024);
        }
    }
}
struct PairIndex {
    std::vector<std::array<uint32_t,16>> refs;
    std::vector<std::array<uint8_t,32>> perm;
    std::vector<uint64_t> codes;
    size_t dimension=0;
    size_t init(size_t n,size_t dim,const int8_t* rows){
        dimension=dim; require(dim==128||dim==96,"pair dimensions");
        std::ifstream in(pair_mode,std::ios::binary|std::ios::ate);
        require(in.good() && size_t(in.tellg())>96*n,"pair file");
        size_t total=(size_t(in.tellg())-96*n)/8;
        in.seekg(0);
        refs.resize(n); perm.resize(n);
        in.read((char*)refs.data(),64*n); in.read((char*)perm.data(),32*n);
        std::vector<int32_t> ids(total*2);
        in.read((char*)ids.data(),8*total); require(in.good(),"pairs truncated");
        codes.resize(total*(dim+16)/4);
        for(size_t i=0;i<total;++i){
            auto* block=reinterpret_cast<int8_t*>(codes.data()+(dim+16)/4*i);
            for(int j=0;j<2;++j){
                int id=ids[2*i+j]; if(id<0)continue;
                auto* r=rows+(dim+16)*id;
                if(pair_vector) std::memcpy(block+j*dim,r,dim);
                else {
                    std::memcpy(block+j*64,r,64);
                    std::memcpy(block+128+j*(dim-64),r+64,dim-64);
                }
                std::memcpy(block+2*dim+16*j,r+dim,16);
            }
        }
        return n*96+total*2*(dim+16);
    }
    void score(int node,const uint8_t* slots,size_t count,const int8_t* q,double qs,double qn,float* distances){
        int32_t results[32]; const int8_t* rows[32]; const int8_t* meta[32];
        uint32_t done=0;
        for(size_t i=0;i<count;++i){
            int s=perm[node][slots[i]], group=s/2;
            auto* p=reinterpret_cast<const int8_t*>(codes.data()+(dimension+16)/4*refs[node][group]);
            meta[i]=p+2*dimension+16*(s%2);
            if(pair_vector) rows[i]=p+(s%2)*dimension;
            else if(!(done&(1u<<group))){
                int32_t z[8]; folded(q,p,z,dimension);
                results[group*2]=z[0]+z[1]+z[2]+z[3];
                results[group*2+1]=z[4]+z[5]+z[6]+z[7];
                done|=1u<<group;
            }
        }
        if(pair_vector) rvv_scores(q,rows,count,dimension,results,true);
        for(size_t i=0;i<count;++i){
            double scale,norm;
            std::memcpy(&scale,meta[i],8);std::memcpy(&norm,meta[i]+8,8);
            int dot=results[pair_vector?i:perm[node][slots[i]]];
            distances[i]=float((qn+norm)-2.0*((double(dot)*qs)*scale));
        }
    }
} paired;
const bool fused_mode=std::getenv("FUSE");
const bool head_mode=std::getenv("HEAD");
void split_fields(int8_t* data,size_t bytes,size_t dim,bool vector_layout){
    const size_t stride=32*(dim+16);
    require(bytes%stride==0,"matrix payload");
    for(size_t pos=0;pos<bytes;pos+=stride){
        auto* tile=data+pos;
        alignas(128) double fields[64];
        for(int i=0;i<32;++i){
            auto* src=vector_layout?tile+i*(dim+16)+dim:tile+32*dim+i*16;
            std::memcpy(fields+i,src,8);std::memcpy(fields+32+i,src+8,8);
        }
        if(vector_layout) for(int i=1;i<32;++i) std::memmove(tile+i*dim,tile+i*(dim+16),dim);
        if(head_mode) std::memmove(tile+512,tile,32*dim);
        std::memcpy(tile+(head_mode?0:32*dim),fields,512);
    }
}
// Keep double-precision order identical to scalar distance recovery.
inline void recover_vector(const int8_t* bytes,const int32_t* dots,const uint8_t* slots,
                           size_t n,double qs,double qn,float* output,bool compacted,size_t width=32){
    auto* fields=reinterpret_cast<const double*>(bytes);
    const auto scale=__riscv_vle64_v_f64m2(fields,width);
    const auto norm=__riscv_vle64_v_f64m2(fields+width,width);
    const auto index=__riscv_vzext_vf4_u32m1(__riscv_vle8_v_u8mf4(slots,n),n);
    const auto chosen_scale=__riscv_vrgatherei16_vv_f64m2(scale,__riscv_vnsrl_wx_u16mf2(index,0,n),n);
    const auto chosen_norm=__riscv_vrgatherei16_vv_f64m2(norm,__riscv_vnsrl_wx_u16mf2(index,0,n),n);
    auto d=__riscv_vle32_v_i32m1(dots,compacted?n:32);
    if(!compacted) d=__riscv_vrgather_vv_i32m1(d,index,n);
    auto dp=__riscv_vfwcvt_f_x_v_f64m2(d,n);
    dp=__riscv_vfmul_vf_f64m2(dp,qs,n);
    dp=__riscv_vfmul_vv_f64m2(dp,chosen_scale,n);
    const auto sum=__riscv_vfadd_vf_f64m2(chosen_norm,qn,n);
    const auto dist=__riscv_vfsub_vv_f64m2(sum,__riscv_vfadd_vv_f64m2(dp,dp,n),n);
    __riscv_vse32_v_f32m1(output,__riscv_vfncvt_f_f_w_f32m1(dist,n),n);
}
using SlabFn=void(const int8_t*,const int8_t*,size_t,int32_t*,size_t);
extern "C" SlabFn slab1,slab2,slab3,slab4;
static SlabFn* const kernels[]={slab1,slab2,slab3,slab4};
const char* slab_mode=std::getenv("SLAB");
struct Slabs {
    std::vector<uint32_t> offsets;
    std::vector<Tiles::Chunk> data;
    bool vector=false,legacy=false;
    size_t dim=0;
    size_t init(const faiss::HNSW& g, size_t n, size_t d, const int8_t* rows,size_t base_bytes){
        dim=d;
        std::string_view mode(slab_mode);
        vector=mode.ends_with("rvv");legacy=mode.starts_with("prior");
        const size_t group=legacy||mode.starts_with("round")?8:1;
        offsets.resize(n+1);
        std::string key=std::getenv("LAYOUT_ID");
        auto storage=[&](){return data.size()*128+offsets.size()*4;};
        std::ifstream cached(key+".layout",std::ios::binary|std::ios::ate);
        if(cached){
            size_t bytes=cached.tellg();cached.seekg(0);
            require(bytes>=offsets.size()*4,"invalid layout");
            data.resize((bytes-offsets.size()*4)/128);
            cached.read((char*)offsets.data(),offsets.size()*4);
            cached.read((char*)data.data(),data.size()*128);
            require(cached.good() && storage()==bytes,"incomplete cache");
            return bytes;
        }
        std::vector<uint8_t> widths(n);
        for(size_t v=0;v<n;++v){
            unsigned degree=0;
            while(degree<32 && g.neighbors[g.offsets[v]+degree]>=0) ++degree;
            widths[v]=(degree+group-1)/group*group;
        }
        if(auto* train=std::getenv("RANK_FILE")){
            size_t budget=std::atoi(std::getenv("LIMIT"));
            require(budget>=2 && budget<=6,"invalid budget");
            size_t room=((budget-1)*base_bytes-offsets.size()*4-256)/(d+16);
            std::vector<unsigned> candidates(n),order(n);
            std::ifstream in(train);require(in.good(),"missing training data");
            std::string line;std::getline(in,line);
            while(std::getline(in,line)){
                unsigned v,visits,count;
                require(std::sscanf(line.c_str(),"%u,%u,%u",&v,&visits,&count)==3 && v<n,"training format");
                candidates[v]=count;
            }
            std::iota(order.begin(),order.end(),0);
            std::shuffle(order.begin(),order.end(),std::mt19937(42));
            std::stable_sort(order.begin(),order.end(),[&](unsigned a,unsigned b){return candidates[a]>candidates[b];});
            for(unsigned v:order){
                if(widths[v]<=room) room-=widths[v];else widths[v]=0;
            }
        }
        for(size_t v=0;v<n;++v) offsets[v+1]=offsets[v]+widths[v];
        data.resize((size_t(offsets[n])*(d+16)+127)/128+1);
        for(size_t v=0;v<n;++v){
            size_t w=offsets[v+1]-offsets[v];
            auto* dst=reinterpret_cast<int8_t*>(data.data())+offsets[v]*(d+16);
            for(size_t s=0;s<w;++s){
                int id=g.neighbors[g.offsets[v]+s]; if(id<0) break;
                const auto* r=rows+size_t(id)*(d+16);
                if(vector && legacy){std::memcpy(dst+s*(d+16),r,d+16);continue;}
                if(vector) std::memcpy(dst+s*d,r,d);
                else if(legacy) for(size_t k=0;k<d;k+=32) std::memcpy(dst+k*w+s*32,r+k,32);
                else for(size_t k=0;k<d;k+=16) std::memcpy(dst+k*w+s*16,r+k,16);
                if(legacy) std::memcpy(dst+w*d+s*16,r+d,16);
                else {
                    std::memcpy(dst+w*d+s*8,r+d,8);
                    std::memcpy(dst+w*d+w*8+s*8,r+d+8,8);
                }
            }
        }
        std::ofstream out(key+".partial",std::ios::binary);
        out.write((char*)offsets.data(),offsets.size()*4);
        out.write((char*)data.data(),data.size()*128);out.close();
        require(out.good() && std::rename((key+".partial").c_str(),(key+".layout").c_str())==0,"cache write");
        return storage();
    }
    void score(int node,const uint8_t* slots,size_t count,const int8_t* q,double qs,double qn,float* out){
        size_t w=offsets[node+1]-offsets[node];
        auto* block=reinterpret_cast<const int8_t*>(data.data())+offsets[node]*(dim+16);
        alignas(128) int32_t dots[32];
        const int8_t* rows[32];
        if(vector){
            for(size_t i=0;i<count;++i) rows[i]=block+slots[i]*(legacy?dim+16:dim);
            rvv_scores(q,rows,count,dim,dots,true);
        } else if(legacy) score_by_width(w,q,block,dim/32,dots);
        else kernels[slots[count-1]/8](q,block,dim/32,dots,w*16);
        if(!legacy){recover_vector(block+w*dim,dots,slots,count,qs,qn,out,vector,w);return;}
        for(size_t i=0;i<count;++i){
            double scale,norm;
            auto* meta=vector?rows[i]+dim:block+w*dim+16*slots[i];
            std::memcpy(&scale,meta,8); std::memcpy(&norm,meta+8,8);
            out[i]=float((qn+norm)-2.0*((double(dots[vector?i:slots[i]])*qs)*scale));
        }
    }
} slabs;
