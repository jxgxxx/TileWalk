
const unsigned limit=std::atoi(slab_mode);
const char* ratio=std::getenv("FAISS_TENTHS");
require(custom && method=="rvv_row_inline" && argc==11 && limit==1 && ratio &&
        (std::string_view(ratio)=="10" || std::string_view(ratio)=="15"),"budget trial");
scorer.prefetch_rows=true;
const std::string label=std::getenv("LABEL");

const bool legacy=label.starts_with("old");
const bool fixed_width=label.starts_with("fixed");
const bool use_vector=label.ends_with("rvv");

require((limit<=1) && index->hnsw.nb_neighbors(0)==32,"parameters");
const size_t baseline=bytes-(legacy?n*32*(dim+16):0);
Layout layout;
uint64_t membership=0;
size_t packed_count=0;
if (label=="ime" || label=="rvv") {
    const auto& graph=index->hnsw;
    std::vector<unsigned> order(n);
    if(limit)read_array(assets/"order.bin",order,n);
    else std::iota(order.begin(),order.end(),0);
    const size_t cap=fs::file_size(argv[3])*std::atoi(ratio)/10;
    require(!limit || cap>bytes+4*(n+1)+256,"insufficient budget");
    size_t left=limit?(cap-bytes-4*(n+1)-256)/(dim+16):SIZE_MAX;
    std::vector<uint8_t> widths(n);
    for(unsigned v:order){
        unsigned d=0;
        while(d<32 && graph.neighbors[graph.offsets[v]+d]>=0) ++d;
        if(!d) continue;
        unsigned cost=fixed_width?32:((label=="round" || label=="same")?8*((d+7)/8):d);
        if(cost>left) continue;
        widths[v]=label=="same"?d:cost;
        left-=cost;
        ++packed_count;
        membership=mix(membership,v);
    }
    layout.init(graph,reinterpret_cast<const int8_t*>(scorer.inline_data.data()),dim,widths,use_vector);
    bytes+=layout.bytes();
    require(!limit || bytes<=cap,"budget");
    active_layout=&layout;
}
rusage ru{};
getrusage(RUSAGE_SELF,&ru);
std::cout<<std::fixed<<std::setprecision(0);
std::cout<<"meta,"<<baseline<<','<<bytes<<','<<packed_count<<','<<membership<<','<<ru.ru_maxrss<<','<<ns()-load_begin<<std::endl;

const auto digest = [&](const Answer& a) { return answer_hash(a); };
const auto hits_at = [&](const Answer& a,size_t q) { return overlap(truth.data()+kTop*q,a.ids.data()); };
for (int i=10; i<argc; ++i) {
    const int ef=parse_unsigned(argv[i]);
    require(ef>=20 && ef<=800 && size_t(ef)>=shortlist,"invalid ef");
    params.efSearch=ef;
    track::mode=1;
    track::bytes=4*ef;
    track::allocs=track::frees=track::changed[0]=track::changed[1]=0;
    Answer check{};
    if (custom) {
        scorer.trace=true;
        for (size_t q=kCalibration; q<kCalibration+kHeldout; ++q) {
            eligible=served=matrix_rows=0;
            scorer.expansions.clear();
            scorer.scored.clear();
            run(q,check);

            uint64_t h=UINT64_C(14695981039346656037);
            for (auto v:scorer.expansions) h=mix(h,v);
            for (auto v:scorer.scored) h=mix(h,v);

            uint64_t expansions_hash=UINT64_C(14695981039346656037);
            uint64_t candidates_hash=UINT64_C(14695981039346656037);
            for (auto v:scorer.expansions) expansions_hash=mix(expansions_hash,v);
            for (auto v:scorer.scored) candidates_hash=mix(candidates_hash,v);
            std::cout << "split," << start+q << ',' << expansions_hash << ',' << candidates_hash
                      << ',' << digest(check) << ',' << h << ',' << scorer.expansions.size()
                      << ',' << scorer.scored.size() << '\n';
        }
        scorer.trace=false;
    }
    require(sched_getcpu()==8,"CPU migration");
}
active_layout=nullptr;
online_pack::active=nullptr;
