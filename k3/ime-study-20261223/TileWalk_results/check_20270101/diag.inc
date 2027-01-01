    size_t vlenb;
    asm volatile("csrr %0, vlenb" : "=r"(vlenb));
    std::unique_ptr<faiss::DistanceComputer> dc(index->storage->get_distance_computer());
    auto *sq=dynamic_cast<faiss::IndexScalarQuantizer*>(index->storage);
    int status=0;
    char *name=abi::__cxa_demangle(typeid(*dc).name(),nullptr,nullptr,&status);
    std::cerr<<"core="<<sched_getcpu()<<" vlenb="<<vlenb<<" omp="<<omp_get_max_threads()<<" family="<<(status==0?name:typeid(*dc).name())<<" sq_type="<<(sq?int(sq->sq.qtype):-1)<<"\n";
    free(name);
    uint64_t h=14695981039346656037ULL;
    for(auto v:index->hnsw.neighbors) h=(h^uint32_t(v))*1099511628211ULL;
    for(auto v:index->hnsw.offsets) h=(h^v)*1099511628211ULL;
    for(auto v:index->hnsw.levels) h=(h^v)*1099511628211ULL;
    for(int arg=10;arg<argc;++arg){
        params.efSearch=std::stoi(argv[arg]);
        faiss::hnsw_stats.reset();
        int hits=0;
        for(int q=128;q<512;++q){Answer a{};run(q,a);hits+=hits_at(a,q);}
        std::cout<<"search,"<<params.efSearch<<","<<hits<<","<<faiss::hnsw_stats.ndis<<","<<faiss::hnsw_stats.nhops<<","<<h<<"\n";
    }
    for(int span:{64,1000000}){
        std::mt19937 gen(42);
        std::vector<int> ids(65536);
        for(auto &v:ids)v=gen()%span;
        dc->set_query(inputs.data()+128*dim);
        for(int batch:{1,4})for(int rep=0;rep<6;++rep){
            double sum=0;
            auto t=ns();
            if(batch==1){for(auto v:ids)sum+=(*dc)(v);}
            else for(size_t i=0;i<ids.size();i+=4){
                float a,b,c,d;
                dc->distances_batch_4(ids[i],ids[i+1],ids[i+2],ids[i+3],a,b,c,d);
                sum+=a+b+c+d;
            }
            auto elapsed=ns()-t;
            if(rep)std::cout<<"distance,"<<span<<","<<batch<<","<<rep<<","<<double(elapsed)/ids.size()<<","<<sum<<"\n";
        }
    }
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
