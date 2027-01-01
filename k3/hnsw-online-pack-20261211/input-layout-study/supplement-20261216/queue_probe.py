"""Build and run a K3-only candidate-queue placement experiment."""
import fcntl
import hashlib
import platform
import subprocess
import sys
from pathlib import Path
import run_supplement as bench
from run_isolated import METHODS

if platform.machine() != 'riscv64' or b'K3' not in Path('/proc/device-tree/model').read_bytes():
    raise RuntimeError('requires K3')
w = bench.WORK
online = w.parent.parent
out = w/'results'/'queue-probe-20261217'
out.mkdir(parents=True, exist_ok=True)
header = r'''
#include <cstdlib>
#include <cstdint>
namespace probe {
inline volatile int phase = 0;
inline int id = -1, dist = -1;
inline volatile size_t bytes;
inline uintptr_t addr[2][2];
inline unsigned calls;
alignas(16384) inline unsigned char arena[65536];
inline bool owned(void* p) {
    return uintptr_t(p) - uintptr_t(arena) < sizeof arena;
}
}
'''
wrappers = r'''
extern "C" void* __real__Znwm(size_t);
extern "C" void __real__ZdlPvm(void*, size_t);
extern "C" void __real__ZdlPv(void*);
extern "C" void* __wrap__Znwm(size_t n) {
    using namespace probe;
    if (!phase) return __real__Znwm(n);
    if (n != bytes || phase>2 || n>4096) abort();
    int offset = phase == 1 ? id : dist;
    phase=phase+1;
    return offset < 0 ? __real__Znwm(n) : arena + offset;
}
extern "C" void __wrap__ZdlPvm(void* p, size_t n) {
    if (!probe::owned(p)) __real__ZdlPvm(p,n);
}
extern "C" void __wrap__ZdlPv(void* p) {
    if (!probe::owned(p)) __real__ZdlPv(p);
}
'''
window = r'''
    std::cout << "ef,offset_id,offset_dis,id0,dis0,id1,dis1,round,queries,ns,hits,digest,enabled,running,cycles,instructions,l1_reads,l1_misses,backend,frontend,branches,branch_misses\n";
    std::vector<size_t> order(count);
    std::vector<Answer> answers(count);
    for (int arg=10;arg<argc;++arg) {
        int ef, x, y, repeats;
        require(sscanf(argv[arg],"%d:%d:%d:%d",&ef,&x,&y,&repeats)==4,"bad argument");
        require(ef>=20 && ef<=1024 && ((x==-1 && y==-1) ||
            (x>=0 && y>=0 && x%16==0 && y%16==0 && std::max(x,y)+4*ef<=65536 && abs(x-y)>=4*ef)),"invalid offsets");
        params.efSearch=ef;
        probe::id=x;
        probe::dist=y;
        std::iota(order.begin(),order.end(),first);
        std::mt19937 rng(seed);
        for (size_t i=0;i<32;++i) run(i,answer);
        for(int round=0;round<repeats;++round) {
            std::shuffle(order.begin(),order.end(),rng);
            query_perf::Group group;
            probe::calls=0;
            group.start();
            const double begin=ns();
            for(size_t i=0;i<count;++i) run(order[i],answers[i]);
            const double elapsed=ns()-begin;
            auto values=group.stop();
            require(probe::calls==count && sched_getcpu()==8,"queue count or core");
            uint64_t digest=UINT64_C(14695981039346656037);
            size_t hits=0;
            for(size_t i=0;i<count;++i) {
                digest=mix(digest,answer_hash(answers[i]));
                hits+=overlap(truth.data()+order[i]*kTop,answers[i].ids.data());
            }
            std::cout << ef << ',' << x << ',' << y;
            for(auto& pair:probe::addr) for(auto addr:pair) std::cout << ',' << addr%65536;
            std::cout << ',' << round << ',' << count << ',' << std::fixed << std::setprecision(0) << elapsed << ',' << hits << ',' << digest;
            for(size_t i=1;i<values.size();++i) std::cout << ',' << values[i];
            std::cout << std::endl;
        }
    }
'''

def build():
    src=(online/'HNSW.online.cpp').read_text()
    key='MinimaxHeapT<HC_for<C>> candidates(ef);'
    assert src.count(key)==1
    src=src.replace(key, '''probe::bytes=4*ef;
        probe::phase=1;
        MinimaxHeapT<HC_for<C>> candidates(ef);
        if (probe::phase!=3) throw std::runtime_error("queue allocation bypassed");
        probe::phase=0;
        auto& address=probe::addr[probe::calls++%2];
        address[0]=uintptr_t(candidates.ids.data());
        address[1]=uintptr_t(candidates.dis.data());''')
    (w/'queue_hnsw.cpp').write_text(header+src)
    src=(w/'serving_decision.cpp').read_text()
    start=src.index('    std::cout << "kind,ef,round')
    end=src.index('    online_pack::active = nullptr;',start)
    (w/'queue_probe.cpp').write_text(header+wrappers+'\n#include "query_perf.h"\n'+src[:start]+window+src[end:])
    script=(w/'build_supplement.sh').read_text().replace('python3 "$work/generate_supplement.py"','true').replace('serving_decision.cpp','queue_probe.cpp').replace('HNSW.online.o','"$work/queue_hnsw.cpp"').replace('-o "$work/serving_decision"','-Wl,--wrap=_Znwm,--wrap=_ZdlPvm,--wrap=_ZdlPv -o "$work/queue_probe"')
    assert 'generate_supplement' not in script
    (w/'build_queue.sh').write_text(script)
    subprocess.run(['bash',w/'build_queue.sh'],check=True)

def run(tag,dataset,method,seed,configs):
    dim,queries,_=bench.BASESETS[dataset]
    bench.log_run(out/tag/f'{dataset}-{method}-{seed}', bench.execution(w/'queue_probe','serve',dim,bench.graph(dataset),queries,w/'assets'/f'{dataset}-9216',9216,method,seed,'measure',*['%d:%d:%d:%d'%c for c in configs]))

if __name__=='__main__':
    if 'build' in sys.argv:
        build()
    with (bench.STUDY/'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for method in METHODS[::-1]:
            configs=[(112,-1,-1,2)] + [(112,x,x+464,1) for x in range(0,4096,128)]
            configs += [(112,0,y,1) for y in range(448,1056,16)]
            configs += [(112,-1,-1,2)]
            run('sweep','sift',method,1,configs)
