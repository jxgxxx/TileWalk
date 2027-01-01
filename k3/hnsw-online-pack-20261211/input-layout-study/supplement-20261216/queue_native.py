"""Single-worker experiment on K3. Relabel only allocation calls in the original HNSW object."""
import fcntl
import hashlib
import subprocess
import sys
from queue_probe import bench, w, online, out, METHODS

binary=w/'queue_native'
source=r'''
#include <cstdlib>
#include <cstdint>
#include <new>
#include <cstdio>
namespace track {
// One search at a time, with one pair of candidate arrays per search.
alignas(16384) unsigned char arena[16384];
size_t bytes=0, allocs=0, frees=0;
int mode=0;
uintptr_t last[4];
size_t changed[2];
inline bool owned(void* p) {
    return uintptr_t(p)-uintptr_t(arena)<sizeof arena;
}
}
extern "C" void* queue_alloc(size_t n) {
    using namespace track;
    if (!bytes || n!=bytes) return ::operator new(n);
    size_t slot=allocs%4;
    int offset=slot%2 ? 4096 : (mode-1)*16;
    void* p=mode ? arena+offset : ::operator new(n);
    if (allocs>=4 && last[slot]!=uintptr_t(p)) ++changed[slot%2];
    last[slot]=uintptr_t(p);
    ++allocs;
    return p;
}
extern "C" void queue_free(void* p,size_t n) {
    if(track::owned(p)) ++track::frees;
    else ::operator delete(p,n);
}
extern "C" void queue_unsized(void* p) {
    if(track::owned(p)) ++track::frees;
    else ::operator delete(p);
}
'''

def build():
    src=(w/'serving_decision.cpp').read_text()
    key='const int ef = params.efSearch;'
    assert src.count(key)==1
    src=src.replace(key,'''track::mode=params.efSearch/1000;
        params.efSearch%=1000;
        const int ef=params.efSearch;
        require(ef<=800 && track::mode<=17 && ef>=20,"queue offset");
        track::bytes=ef*4;''')
    src=src.replace('const double begin = ns();\n            for (size_t i = 0; i < count; ++i) run(order[i], outputs[i]);','''track::allocs=track::frees=track::changed[0]=track::changed[1]=0;
            const double begin = ns();
            for (size_t i = 0; i < count; ++i) run(order[i], outputs[i]);''')
    key='const double elapsed = ns() - begin;\n            uint64_t digest'
    assert src.count(key)==1
    src=src.replace(key,'''const double elapsed = ns() - begin;
            require(track::allocs==2*count && (!track::mode || track::frees==track::allocs),"allocation count");
            std::fprintf(stderr,"queue %d %d %zu %zu %zu %zu %zu %zu\\n",ef,track::mode,
                track::last[0]%16384,track::last[1]%16384,track::last[2]%16384,track::last[3]%16384,
                track::changed[0],track::changed[1]);
            uint64_t digest''')
    (w/'queue_native.cpp').write_text(source+src)
    subprocess.run(['objcopy','--redefine-sym','_Znwm=queue_alloc','--redefine-sym','_ZdlPvm=queue_free',
        '--redefine-sym','_ZdlPv=queue_unsized',online/'HNSW.online.o',w/'queue_native.o'],check=True)
    script=(w/'build_supplement.sh').read_text().replace('python3 "$work/generate_supplement.py"','true').replace('serving_decision.cpp','queue_native.cpp').replace('HNSW.online.o','"$work/queue_native.o"').replace('-o "$work/serving_decision"','-o "$work/queue_native"')
    (w/'build_native_queue.sh').write_text(script)
    subprocess.run(['bash',w/'build_native_queue.sh'],check=True)
    files=[binary,w/'queue_native.cpp',online/'HNSW.online.o',w/'queue_native.o',w/'serving_kernels.inc']
    (out/'native.sha256').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in files))

def measure(tag,ds,m,seed,efs,start=9216):
    dim,queries,_=bench.BASESETS[ds]
    assets=w/'assets'/(f'{ds}-9216' if start==9216 else f'{ds}-isolated-{start}')
    bench.log_run(out/tag/f'{ds}-{m}-{seed}',bench.execution(binary,'serve',dim,bench.graph(ds),queries,assets,start,m,seed,'measure',*efs))

if __name__=='__main__':
    if 'build' in sys.argv:
        build()
    with (bench.STUDY/'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for m in METHODS:
            measure('native-pilot','sift',m,1,[64,112,1112,5112,9112,13112,1112,112])
