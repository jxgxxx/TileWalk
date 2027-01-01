from queue_native import *

# Relocate pop_min calls for a separate timing pass only. Full-query PMU
# passes use the original pop_min and perform no per-expansion clock reads.
symbol='_ZN5faiss12MinimaxHeapTINS_4CMaxIfiEEE7pop_minEPf'
extra=r'''
#include "query_perf.h"
#include <time.h>
extern "C" int real_pop(void*,float*) asm("REAL_SYMBOL");
static uint64_t pop_ns, pop_calls;
static bool detail;
static inline uint64_t now_ns(){
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW,&ts);
    return uint64_t(ts.tv_sec)*1000000000+ts.tv_nsec;
}
extern "C" int probe_pop(void* heap,float* value) {
    if (!detail) return real_pop(heap,value);
    const auto begin=now_ns();
    int result=real_pop(heap,value);
    pop_ns+=now_ns()-begin;
    ++pop_calls;
    return result;
}
'''.replace('REAL_SYMBOL',symbol)
window=r'''
    std::vector<Answer> answers(count);
    std::vector<size_t> order(count);
    std::cout<<"ef,offset,queries,elapsed_ns,hits,digest,enabled,running,cycles,instructions,l1_reads,l1_misses,backend,frontend,branches,branch_misses,detail_ns,pop_ns,pop_calls,id,dis\n";
    for(int a=10;a<argc;++a){
        int code=parse_unsigned(argv[a]);
        int ef=code%1000;
        track::mode=code/1000;
        require(ef>=20 && ef<=800 && track::mode>=1 && track::mode<=33,"offset");
        track::bytes=4*ef;
        params.efSearch=ef;
        std::mt19937 rng(seed);
        std::iota(order.begin(),order.end(),first);
        std::shuffle(order.begin(),order.end(),rng);
        for(size_t i=0;i<32;++i)run(i,answer);
        query_perf::Group group;
        track::allocs=track::frees=0;
        group.start();
        double begin=ns();
        for(size_t i=0;i<count;++i)run(order[i],answers[i]);
        double elapsed=ns()-begin;
        auto values=group.stop();
        require(track::allocs==2*count && track::frees==track::allocs && sched_getcpu()==8,"allocation or CPU");
        uint64_t digest=UINT64_C(14695981039346656037);
        size_t hits=0;
        for(size_t i=0;i<count;++i){
            digest=mix(digest,answer_hash(answers[i]));
            hits+=overlap(truth.data()+order[i]*kTop,answers[i].ids.data());
        }
        detail=true;
        pop_ns=pop_calls=0;
        begin=ns();
        for(size_t i=0;i<count;++i)run(order[i],answers[i]);
        double timed=ns()-begin;
        detail=false;
        uint64_t check=UINT64_C(14695981039346656037);
        for(auto& ans:answers)check=mix(check,answer_hash(ans));
        require(pop_calls && digest==check,"pop / answer");
        std::cout<<ef<<','<<(track::mode-1)*16<<','<<count<<','<<std::fixed<<std::setprecision(0)<<elapsed<<','<<hits<<','<<digest;
        for(size_t i=1;i<values.size();++i)std::cout<<','<<values[i];
        std::cout<<','<<timed<<','<<pop_ns<<','<<pop_calls<<','<<track::last[0]%16384<<','<<track::last[1]%16384<<std::endl;
    }
'''

def compile_stage():
    src=(w/'serving_decision.cpp').read_text()
    start=src.index('    std::cout << "kind,ef,round')
    end=src.index('    online_pack::active = nullptr;',start)
    (w/'queue_stage.cpp').write_text(source+extra+src[:start]+window+src[end:])
    subprocess.run(['objcopy','--redefine-sym',symbol+'=probe_pop',w/'queue_native.o',w/'queue_stage.o'],check=True)
    script=(w/'build_native_queue.sh').read_text().replace('queue_native','queue_stage')
    (w/'build_queue_stage.sh').write_text(script)
    subprocess.run(['bash',w/'build_queue_stage.sh'],check=True)

if __name__=='__main__':
    if 'build' in sys.argv:
        compile_stage()
    with (bench.STUDY/'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for seed in (1,2,3):
            for ds,high,low in [('sift',112,64),('deep',104,80)]:
                for m in METHODS if seed%2 else METHODS[::-1]:
                    dim,queries,_=bench.BASESETS[ds]
                    configs=[(high,0),(high,512-4*high),(high,0),(low,0),(low,64)]
                    if seed==1:
                        configs += [(high,x) for x in range(16,512,16)]
                        configs += [(ef,x) for ef in range(high-5,high+6) for x in (0,512-4*high)]
                    bench.log_run(out/'stage'/f'{ds}-{m}-{seed}',bench.execution(w/'queue_stage','serve',dim,bench.graph(ds),queries,w/'assets'/f'{ds}-9216',9216,m,seed,'measure',*[ef+1000*(1+x//16) for ef,x in configs]))
