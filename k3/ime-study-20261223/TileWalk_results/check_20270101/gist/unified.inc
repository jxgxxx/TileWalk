const int ef=parse_unsigned(argv[10]);
const unsigned limit=std::atoi(slab_mode);
const std::string label=argv[11];
const size_t max_workers=parse_unsigned(argv[12]);
const bool legacy=label.starts_with("old");
const bool fixed_width=label.starts_with("fixed");
const bool use_vector=label.ends_with("rvv");
const bool diagnostic=false;
require(ef>=20 && ef<=800 && (limit<=6) && index->hnsw.nb_neighbors(0)==32,"parameters");
const size_t baseline=bytes-(legacy?n*32*(dim+16):0);
Layout layout;
uint64_t membership=0;
size_t selected=0;
if(!legacy && label!="one"){
    const auto& graph=index->hnsw;
    std::vector<unsigned> freq(n),order(n);
    std::ifstream ranks(assets/"train.csv");
    std::string line;
    require(bool(std::getline(ranks,line)),"ranks");
    while(std::getline(ranks,line)){
        unsigned v,visits,candidates;
        require(std::sscanf(line.c_str(),"%u,%u,%u",&v,&visits,&candidates)==3 && v<n,"rank row");
        freq[v]=candidates;
    }
    std::iota(order.begin(),order.end(),0);
    std::shuffle(order.begin(),order.end(),std::mt19937(42));
    std::stable_sort(order.begin(),order.end(),[&](unsigned a,unsigned b){return freq[a]>freq[b];});
    const size_t cap=limit==1?fs::file_size(argv[3]):limit*bytes;
    require(!limit || cap>bytes+4*(n+1)+256,"too small");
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
        ++selected;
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
std::cout<<"meta,"<<baseline<<','<<bytes<<','<<selected<<','<<membership<<','<<ru.ru_maxrss<<','<<ns()-load_begin<<std::endl;
for(unsigned workers=1;workers<=max_workers;workers*=2){
    std::vector<size_t> order(kHeldout);
    std::iota(order.begin(),order.end(),kCalibration);
    std::mt19937 rng(seed);
    std::vector<Answer> answers(kHeldout);
    std::array<double,4> begins{},ends{};
    std::vector<double> latency(kHeldout);
    std::barrier sync(int(workers),[]() noexcept {});
    std::vector<std::thread> pool;
    for(unsigned w=0;w<workers;++w) pool.emplace_back([&,w]{
        const int cpu=8+w;
        int fd=open("/proc/set_ai_thread",O_WRONLY|O_CLOEXEC);
        const auto tid=std::to_string(syscall(SYS_gettid));
        require(fd>=0 && write(fd,tid.data(),tid.size())==ssize_t(tid.size()),"K3 worker registration failed");
        close(fd);
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(cpu,&mask);
        require(sched_setaffinity(0,sizeof(mask),&mask)==0 && sched_getcpu()==cpu && knowhere_ime_read_vlenb()==128,"affinity");
        Scorer local(base);
        local.shared_rows=scorer.inline_data.data();
        local.method=scorer.method;
        local.neighborhood_rows=scorer.neighborhood_rows;
        local.tiles=scorer.tiles;
        auto marks=faiss::VisitedTable::create(n,index->hnsw.use_visited_hashset);
        ServingDistance distance(local,false);
        online_pack::active=&local;
        faiss::SearchParametersHNSW search_params;
        search_params.efSearch=ef;
        search_params.bounded_queue=search_params.check_relative_distance=true;
        track::bytes=4*ef;
        track::mode=1;
        double rerank_ns=0;
        auto search=[&](size_t q,Answer& a){
            std::array<faiss::idx_t,20> ids;
            std::array<float,20> distances;
            const float* query=inputs.data()+q*dim;
            using RH=faiss::HeapBlockResultHandler<faiss::HNSW::C_distance>;
            RH block(1,distances.data(),ids.data(),20);
            RH::SingleResultHandler result(block);
            result.begin(0);
            distance.set_query(query);
            a.stats=index->hnsw.search(distance,index.get(),result,*marks,&search_params);
            result.end();
            marks->advance();
            const double t=local.profile?ns():0;
            rerank_top(query,ids.data(),20,rerank_codes,dim,a);
            if(local.profile) rerank_ns+=ns()-t;
        };
        Answer a{};
        for(size_t q=0;q<32;++q) search(q,a);
        for(unsigned r=0;r<3;++r){
            if(!w) std::shuffle(order.begin(),order.end(),rng);
            sync.arrive_and_wait();
            begins[w]=ns();
            for(size_t j=w;j<kHeldout;j+=workers) search(order[j],answers[order[j]-kCalibration]);
            ends[w]=ns();
            sync.arrive_and_wait();
            for(size_t j=w;j<kHeldout;j+=workers){
                size_t i=order[j]-kCalibration;
                double t=ns();
                search(order[j],a);
                latency[i]=ns()-t;
                require(answer_hash(a)==answer_hash(answers[i]),"answer");
            }
            sync.arrive_and_wait();
            if(!w){
                double span=*std::max_element(ends.begin(),ends.begin()+workers)-*std::min_element(begins.begin(),begins.begin()+workers);
                std::cout<<"batch,"<<workers<<','<<r<<','<<span<<','<<resident_kib()<<'\n';
                for(size_t i=0;i<kHeldout;++i){
                    const auto& b=answers[i];
                    std::cout<<"lat,"<<workers<<','<<r<<','<<start+kCalibration+i<<','<<latency[i]<<','<<answer_hash(b)<<','<<overlap(truth.data()+(kCalibration+i)*kTop,b.ids.data())<<','<<b.stats.nhops<<','<<b.stats.ndis<<'\n';
                }
            }
            sync.arrive_and_wait();
        }
        if(diagnostic && workers==1){
            for(int r=0;r<3;++r){
                std::shuffle(order.begin(),order.end(),rng);
                query_perf::Group group;
                group.start();
                for(auto q:order) search(q,a);
                auto events=group.stop();
                std::cout<<"perf,"<<r;
                for(auto v:events) std::cout<<','<<v;
                std::cout<<'\n';
            }
            local.profile=true;
            local.phase={};
            for(auto q:order) search(q,a);
            auto& ph=local.phase;
            std::cout<<"stage,"<<ph.prep<<','<<ph.score<<','<<ph.restore<<','<<ph.submit<<','<<rerank_ns<<'\n';
            local.profile=false;
        }
        if(workers==1){
            local.trace=true;
            for(size_t q=kCalibration;q<kCalibration+kHeldout;++q){
                eligible=served=matrix_rows=0;
                local.expansions.clear();
                local.scored.clear();
                search(q,a);
                uint64_t hash=UINT64_C(14695981039346656037);
                for(auto x:local.expansions) hash=mix(hash,x);
                for(auto x:local.scored) hash=mix(hash,x);
                require(answer_hash(a)==answer_hash(answers[q-kCalibration]),"trace");
                std::cout<<"trace,"<<q+start<<','<<hash<<','<<eligible<<','<<served<<','<<matrix_rows<<'\n';
            }
        }
        require(track::allocs && track::allocs==track::frees && !track::changed[0] && !track::changed[1] && sched_getcpu()==cpu,"queue or CPU");
        online_pack::active=nullptr;
    });
    for(auto& worker:pool) worker.join();
    std::cout<<"done,"<<workers<<std::endl;
}
active_layout=nullptr;
