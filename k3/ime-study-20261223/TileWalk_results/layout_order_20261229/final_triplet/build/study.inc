const std::string g=argv[11], task=argv[12];
params.efSearch=parse_unsigned(argv[10]);
track::bytes=params.efSearch*4;
track::mode=1;
const auto& graph=index->hnsw;
const std::string prefix="plan/"+g+"-";
std::cout<<std::fixed<<std::setprecision(0);
const auto trace_one=[&](size_t q){
    scorer.trace=true;
    count_rows=true;
    visits.clear(); scorer.expansions.clear(); scorer.scored.clear();
    eligible=served=kernel_rows=0;
    run(q,answer);
    scorer.trace=count_rows=false;
};
if(task=="rank"){
    require(start==0 && std::getenv("RANK"),"training range");
    std::vector<tw::Stats> stats(n);
    for(size_t v=0;v<n;++v){
        auto& d=stats[v].degree;
        while(d<unsigned(graph.nb_neighbors(0)) && graph.neighbors[graph.offsets[v]+d]>=0) ++d;
        stats[v].cost=d*(dim+16);
    }
    std::ofstream out("trace/"+g+"-train.bin",std::ios::binary);
    uint64_t empties=0;
    for(size_t q=0;q<2048;++q){
        trace_one(q);
        tw::write_visits(out,q);
        for(auto visit:visits){
            auto& st=stats[visit.node];
            require(std::bit_width(visit.mask)<=st.degree,"degree");
            ++st.frequency;st.eligible+=std::popcount(visit.mask);
            empties+=visit.mask==0;
        }
    }
    require(out.good(),"trace file");
    write_array(prefix+"vertices.bin",stats);
    std::cout<<"training,"<<g<<','<<empties<<','<<graph.efConstruction<<','<<ns()-load_begin<<std::endl;
    return;
}
if(task=="plan"){
    std::vector<tw::Stats> stats;
    read_array(prefix+"vertices.bin",stats,n);
    std::vector<Expansion> cal;
    std::ofstream out("trace/"+g+"-cal.bin",std::ios::binary);
    for(size_t q=0;q<128;++q){
        trace_one(q);
        tw::write_visits(out,start+q);
        cal.insert(cal.end(),visits.begin(),visits.end());
        std::cout<<"cal,"<<q+start<<','<<answer_hash(answer)<<','<<tw::hash_list(scorer.expansions)<<','<<tw::hash_list(scorer.scored)<<','<<answer.stats.ndis<<','<<eligible<<'\n';
    }
    tw::plan(g,stats,cal,bytes,dim+16);
    std::cout<<"plan,"<<g<<','<<ns()-load_begin<<std::endl;
    return;
}
const std::string tag=argv[13];
const std::string key=prefix+slab_mode+std::string("-")+tag;
const bool vector=tag=="V" || tag=="V32";
const bool single=tag=="V0";
const bool calibration=task=="cal" || task=="verify";
const size_t first=calibration?0:kCalibration;
const size_t count=calibration?kCalibration:kHeldout;
const bool direct=tag=="G" || tag=="L";
Layout layout;
std::vector<uint8_t> widths(n);
size_t indexed=bytes;
if(!single && !direct){
    read_array(key+".widths",widths,n);
    if(task=="build"){
        layout.init(graph,reinterpret_cast<const int8_t*>(scorer.inline_data.data()),dim,widths,vector);
        const double done=ns();
        write_array(key+".tmp",layout.data);
        fs::rename(key+".tmp",key+".payload");
        rusage ru{};getrusage(RUSAGE_SELF,&ru);
        std::cout<<"build,"<<bytes<<','<<bytes+layout.bytes()<<','<<ru.ru_maxrss<<','<<done-load_end<<','<<ns()-done<<','<<tw::hash_list(widths)<<std::endl;
        return;
    }
    layout.dim=dim;layout.vector=vector;
    layout.offsets.resize(n+1);
    for(size_t i=0;i<n;++i)layout.offsets[i+1]=layout.offsets[i]+widths[i];
    size_t size=128*(1+(layout.offsets.back()*size_t(dim+16)+127)/128);
    require(fs::file_size(key+".payload")==size,"payload length");
    indexed+=4*(n+1)+size;
    const int fd=open((key+".payload").c_str(),O_RDONLY);
    require(fd>=0,"open payload");
    auto data=mmap(nullptr,size,PROT_READ,MAP_PRIVATE|MAP_POPULATE,fd,0);
    close(fd);require(data!=MAP_FAILED,"map");
    layout.resident=static_cast<const int8_t*>(data);
    active_layout=&layout;
}

const char* pf=std::getenv("ROW_PREFETCH");
require(pf && (std::string_view(pf)=="1" || std::string_view(pf)=="0") &&
        (tag=="Wd" || tag=="Sd" || tag=="Cd") && task=="time" && graph.nb_neighbors(0)==32 &&
        std::string_view(slab_mode)=="4" && active_layout, "layout prefetch setup");
scorer.prefetch_rows=(pf[0]=='1');
std::cout<<"prefetch,"<<int(scorer.prefetch_rows)<<std::endl;
const double ready=ns();
for(size_t q=first;q<first+32;++q) run(q,answer);
rusage ru{};getrusage(RUSAGE_SELF,&ru);
std::cout<<"meta,"<<getpid()<<','<<sched_getcpu()<<','<<bytes<<','<<indexed<<','<<resident_kib()<<','<<ru.ru_maxrss<<','<<ready-load_begin<<','<<track::last[0]<<','<<track::last[1]<<','<<tw::hash_list(widths)<<'\n';
std::mt19937 rng(seed);
std::vector<size_t> queries(count);
std::iota(queries.begin(),queries.end(),first);
if(task=="verify" || task=="trace"){
    std::ofstream outfile;
    if(single || tag=="C")outfile.open("trace/"+g+"-"+std::to_string(start)+"-"+task+"-"+tag+"-"+slab_mode+".bin",std::ios::binary);
    for(auto q:queries){
        trace_one(q);
        if(outfile.is_open())tw::write_visits(outfile,q+start);
        tw::Counts c;
        for(auto e:visits) c.add(e,widths[e.node]);
        require(c.total==eligible && c.served==served && (vector?0:c.rows)==kernel_rows,"trace vs execution");
        std::cout<<"trace,"<<q+start<<','<<answer_hash(answer)<<','<<tw::hash_list(scorer.expansions)<<','<<tw::hash_list(scorer.scored)<<','<<answer.stats.ndis<<','<<eligible<<','<<served<<','<<kernel_rows<<','<<c.local<<','<<overlap(truth.data()+q*kTop,answer.ids.data())<<'\n';
    }
}else if(task=="pmu"){
    try{
        query_perf::Group group;
        std::shuffle(queries.begin(),queries.end(),rng);
        group.start();
        for(auto q:queries)run(q,answer);
        auto pmu=group.stop();
        std::cout<<"pmu";
        for(auto value:pmu)std::cout<<','<<value;
        std::cout<<'\n';
    }catch(const std::exception& e){std::cout<<"NA,"<<e.what()<<'\n';}
}else if(task=="fields"){
    scorer.profile=true;
    for(auto q:queries){
        scorer.phase={};run(q,answer);
        std::cout<<"fields,"<<q+start<<','<<scorer.phase.restore<<','<<scorer.phase.score<<'\n';
    }
}else{
    require(task=="time" || task=="cal","unknown phase");
    std::vector<Answer> answers(count);
    for(int pass=0;pass<3;++pass){
        std::shuffle(queries.begin(),queries.end(),rng);
        track::allocs=track::frees=track::changed[0]=track::changed[1]=0;
        const double begin=ns();
        for(size_t j=0;j<count;++j)run(queries[j],answers[j]);
        const double elapsed=ns()-begin;
        require(track::allocs==count*2 && track::frees==track::allocs && !track::changed[0] && !track::changed[1],"queue");
        uint64_t h=14695981039346656037ULL;
        for(auto& a:answers)h=mix(h,answer_hash(a));
        std::cout<<"batch,"<<pass<<','<<elapsed<<','<<h<<','<<tw::hash_list(queries)<<'\n';
    }
    if(!calibration){
        for(int pass=0;pass<3;++pass){
            std::shuffle(queries.begin(),queries.end(),rng);
            for(auto q:queries){
                const double begin=ns();run(q,answer);
                const double elapsed=ns()-begin;
                std::cout<<"lat,"<<pass<<','<<q+start<<','<<elapsed<<','<<answer_hash(answer)<<','<<overlap(truth.data()+q*kTop,answer.ids.data())<<'\n';
            }
        }
    }
}

    // Keep the diagnostic pass out of the timing loop and reuse the same in-memory index.
    for(size_t q=first;q<first+count;++q){
        trace_one(q);
        tw::Counts c;
        for(auto e:visits) c.add(e,widths[e.node]);
        require(c.total==eligible && c.served==served && c.rows==kernel_rows,"trace vs execution");
        std::cout<<"trace,"<<q+start<<','<<answer_hash(answer)<<','<<tw::hash_list(scorer.expansions)
                 <<','<<tw::hash_list(scorer.scored)<<','<<answer.stats.ndis<<','<<eligible<<','<<served
                 <<','<<kernel_rows<<','<<c.local<<','<<overlap(truth.data()+q*kTop,answer.ids.data())<<'\n';
    }
require(sched_getcpu()==8,"thread migration");
std::cout<<"done,"<<task<<std::endl;
online_pack::active=nullptr;
