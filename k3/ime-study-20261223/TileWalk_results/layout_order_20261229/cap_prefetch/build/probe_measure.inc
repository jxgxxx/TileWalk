const unsigned limit=std::atoi(slab_mode);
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
    const size_t cap=fs::file_size(argv[3]);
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
const char* flags=std::getenv("ROW_PREFETCH");
require(argc==12 && flags && (std::string_view(flags)=="01" || std::string_view(flags)=="10") &&
        std::string_view(argv[10])==argv[11] && custom && method=="rvv_row_inline" &&
        (dim==96 || dim==128) && (label=="row" || label=="rvv" || label=="ime"), "prefetch protocol");
for (int i=10; i<argc; ++i) {
    scorer.prefetch_rows=(flags[i-10]=='1');
    std::cout << "prefetch," << int(scorer.prefetch_rows) << std::endl;
    const int ef=parse_unsigned(argv[i]);
    require(ef>=20 && ef<=800 && size_t(ef)>=shortlist,"invalid ef");
    params.efSearch=ef;
    track::mode=1;
    track::bytes=4*ef;
    track::allocs=track::frees=track::changed[0]=track::changed[1]=0;
    #include "timing.inc"
    require(track::allocs==2*(32+6*kHeldout) && track::allocs==track::frees && !track::changed[0] && !track::changed[1],"queue allocation");
    if (custom) {
        scorer.trace=true;
        for (size_t q=kCalibration; q<kCalibration+kHeldout; ++q) {
            eligible=served=matrix_rows=0;
            scorer.expansions.clear();
            scorer.scored.clear();
            run(q,check);
            require(digest(check)==digest(outputs[q-kCalibration]),"inconsistent trace answer");
            uint64_t h=UINT64_C(14695981039346656037);
            for (auto v:scorer.expansions) h=mix(h,v);
            for (auto v:scorer.scored) h=mix(h,v);
            auto* exact=truth.data()+q*kTop;
            const auto* candidates=shortlist?shortlist_ids.data():check.ids.data();
            const size_t count=shortlist?shortlist:kTop;
            unsigned seen=0, kept=0, before=0, lost=0, gained=0;
            for (size_t j=0; j<kTop; ++j) {
                const auto id=exact[j];
                const bool found=std::any_of(scorer.scored.begin(),scorer.scored.end(),[&](uint64_t v){return int64_t(v>>32)==id;});
                const bool observed=std::find(candidates,candidates+count,id)!=candidates+count;
                const bool prior=std::find(candidates,candidates+kTop,id)!=candidates+kTop;
                const bool after=std::find(check.ids.begin(),check.ids.end(),id)!=check.ids.end();
                require((!after || observed) && (!observed || found),"invalid candidate set");
                seen+=found;
                kept+=observed;
                before+=prior;
                lost+=prior && !after;
                gained+=after && !prior;
            }
            std::cout << "trace," << ef << ',' << start+q << ',' << h << ',' << eligible << ',' << served << ',' << matrix_rows
                      << ',' << seen << ',' << kept << ',' << before << ',' << lost << ',' << gained << ',' << check.stats.ndis << '\n';
        }
        scorer.trace=false;
    }
    std::cout << "done," << ef << std::endl;
}
active_layout=nullptr;
online_pack::active=nullptr;
