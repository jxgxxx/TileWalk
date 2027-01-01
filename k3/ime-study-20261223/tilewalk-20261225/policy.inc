    const int ef=parse_unsigned(argv[10]);
    const unsigned limit=std::atoi(slab_mode);
    require(ef>=20 && ef<=800 && (limit==0 || limit==2 || limit==4),"unexpected study configuration");
    params.efSearch=ef;
    track::mode=1;
    track::bytes=ef*4;
    const auto& graph=index->hnsw;
    std::vector<unsigned> freq(n),order(n);
    std::ifstream ranks(assets/"train.csv");
    std::string line;
    require(bool(std::getline(ranks,line)),"missing ranks");
    while(std::getline(ranks,line)){
        unsigned v,visits,candidates;
        require(std::sscanf(line.c_str(),"%u,%u,%u",&v,&visits,&candidates)==3 && v<n,"rank row");
        freq[v]=candidates;
    }
    std::iota(order.begin(),order.end(),0);
    std::shuffle(order.begin(),order.end(),std::mt19937(42));
    std::stable_sort(order.begin(),order.end(),[&](unsigned a,unsigned b){return freq[a]>freq[b];});
    size_t left=limit?((limit-1)*bytes-4*(n+1)-256)/(dim+16):SIZE_MAX;
    size_t exact_left=left;
    std::vector<uint8_t> padded(n),same(n),exact(n);
    for(unsigned v:order){
        unsigned d=0;
        while(d<unsigned(graph.nb_neighbors(0)) && graph.neighbors[graph.offsets[v]+d]>=0) ++d;
        unsigned w=(d+7)/8*8;
        if(w<=left){padded[v]=w;same[v]=d;left-=w;}
        if(d<=exact_left){exact[v]=d;exact_left-=d;}
    }
    // Spend a fraction of freed row slots in the same training order.
    // Keep all originally covered nodes at every treatment.
    std::vector<uint8_t> extra[4];
    unsigned shares[]={5,15,35,100};
    size_t free_rows=std::accumulate(padded.begin(),padded.end(),size_t(0))
                     -std::accumulate(same.begin(),same.end(),size_t(0));
    for(unsigned j=0;j<4;++j){
        extra[j]=same;
        size_t room=free_rows*shares[j]/100;
        for(unsigned v:order){
            if(same[v]) continue;
            unsigned d=0;
            while(d<unsigned(graph.nb_neighbors(0)) && graph.neighbors[graph.offsets[v]+d]>=0) ++d;
            if(d<=room){extra[j][v]=d;room-=d;}
        }
    }
    const char* labels[]={"round","same","p05","p15","p35","p100","base"};
    Layout variants[6];
    const std::vector<uint8_t>* widths[]={&padded,&same,&extra[0],&extra[1],&extra[2],&extra[3]};
    std::vector<unsigned> ids={0,1,2,3,4,5};
    for(unsigned id:ids){
        variants[id].init(graph,reinterpret_cast<const int8_t*>(scorer.inline_data.data()),dim,*widths[id],false);
        size_t used=bytes+variants[id].bytes();
        require(!limit || used<=limit*bytes,"budget exceeded");
        size_t nodes=std::count_if(widths[id]->begin(),widths[id]->end(),[](unsigned v){return v>0;});
        std::cerr<<"layout "<<labels[id]<<' '<<used<<' '<<nodes<<'\n';
    }
    std::cerr<<"ready"<<std::endl;
    require(std::cin.get()=='G',"measurement trigger missing");
    std::cout<<"method,repeat,kind,round,qid,time_ns,hits,answer,trace,hops,ndis,eligible,served\n"<<std::fixed<<std::setprecision(0);
    auto activate=[&](unsigned id){
        active_layout=id==6?nullptr:&variants[id];
        for(size_t q=0;q<32;++q) run(q,answer);
    };
    auto batch=[&](unsigned id,unsigned rep,std::vector<size_t>& queries,std::mt19937& rng,bool cal){
        std::vector<Answer> results(queries.size());
        for(int r=0;r<3;++r){
            std::shuffle(queries.begin(),queries.end(),rng);
            track::allocs=track::frees=track::changed[0]=track::changed[1]=0;
            double t=ns();
            for(size_t j=0;j<queries.size();++j) run(queries[j],results[j]);
            double elapsed=ns()-t;
            require(track::allocs==2*queries.size() && track::frees==track::allocs && !track::changed[0] && !track::changed[1],"queue placement");
            uint64_t hash=UINT64_C(14695981039346656037);
            for(auto& a:results) hash=mix(hash,answer_hash(a));
            std::cout<<labels[id]<<','<<rep<<','<<(cal?"cal":"batch")<<','<<r<<",0,"<<elapsed<<",0,"<<hash<<",0,0,0,0,0\n";
        }
    };
    const bool calibration = std::getenv("CALIBRATE_ONLY") != nullptr;
    if (calibration) {
        std::vector<unsigned> controls = {0,1,6};
        for(unsigned rep=0; rep<6; ++rep){
            for(unsigned id:controls){
                activate(id);
                std::mt19937 rng(300+rep);
                std::vector<size_t> cal(kCalibration);
                std::iota(cal.begin(),cal.end(),0);
                batch(id,rep,cal,rng,true);
                require(sched_getcpu()==8,"CPU changed");
            }
            std::rotate(controls.begin(),controls.begin()+1,controls.end());
        }
    } else {
    for(unsigned rep=0;rep<ids.size();++rep){
        for(unsigned id:ids){
            activate(id);
            std::mt19937 rng(seed+rep);
            std::vector<size_t> queries(kHeldout);
            std::iota(queries.begin(),queries.end(),kCalibration);
            for(int r=0;r<3;++r){
                std::shuffle(queries.begin(),queries.end(),rng);
                for(auto q:queries){
                    double t=ns();
                    run(q,answer);
                    double elapsed=ns()-t;
                    std::cout<<labels[id]<<','<<rep<<",lat,"<<r<<','<<q+start<<','<<elapsed<<','<<overlap(truth.data()+q*kTop,answer.ids.data())<<','<<answer_hash(answer)<<",0,0,0,0,0\n";
                }
            }
            batch(id,rep,queries,rng,false);
            require(sched_getcpu()==8,"CPU changed");
        }
        std::rotate(ids.begin(),ids.begin()+1,ids.end());
        std::cerr<<"finished "<<rep<<std::endl;
    }
    }
    ids.push_back(6);
    for(unsigned id:ids){
        activate(id);
        scorer.trace=true;
        for(size_t q=calibration?0:kCalibration;q<(calibration?kCalibration:kCalibration+kHeldout);++q){
            eligible=served=0;
            scorer.expansions.clear();scorer.scored.clear();
            run(q,answer);
            uint64_t hash=UINT64_C(14695981039346656037);
            for(auto x:scorer.expansions) hash=mix(hash,x);
            for(auto x:scorer.scored) hash=mix(hash,x);
            std::cout<<labels[id]<<",0,trace,0,"<<q+start<<",0,"<<overlap(truth.data()+q*kTop,answer.ids.data())<<','<<answer_hash(answer)<<','<<hash<<','<<answer.stats.nhops<<','<<answer.stats.ndis<<','<<eligible<<','<<served<<'\n';
        }
        scorer.trace=false;
    }
    online_pack::active=nullptr;
