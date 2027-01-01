"""Compare Faiss's reverse minimum scan with a tie-preserving forward scan."""
from queue_stage import *

forward=r'''
#include <faiss/impl/hnsw/MinimaxHeap.h>
static bool forward_scan=false;
using Heap=faiss::MinimaxHeapT<faiss::CMax<float,int32_t>>;
__attribute__((noinline)) int forward_pop(Heap* heap,float* value){
    int best=-1;
    float minimum=0;
    for(int i=0;i<heap->k;++i){
        if(heap->ids[i]!=-1 && (best<0 || heap->dis[i]<=minimum)){
            minimum=heap->dis[i];
            best=i;
        }
    }
    if(best<0) return -1;
    if(value) *value=minimum;
    int result=heap->ids[best];
    heap->ids[best]=-1;
    --heap->nvalid;
    return result;
}
extern "C" int probe_pop(void* heap,float* value){
    if(forward_scan) return forward_pop(static_cast<Heap*>(heap),value);
    return real_pop(heap,value);
}
'''

def compile_forward():
    src=(w/'queue_native.cpp').read_text()
    src=src.replace('track::mode=params.efSearch/1000;', '''forward_scan=params.efSearch>=100000;
        params.efSearch%=100000;
        track::mode=params.efSearch/1000;''')
    src=extra[:extra.index('static uint64_t')]+forward+src
    (w/'queue_direction.cpp').write_text(src)
    script=(w/'build_queue_stage.sh').read_text().replace('queue_stage.cpp','queue_direction.cpp').replace('-o "$work/queue_stage"','-o "$work/queue_direction"')
    (w/'build_queue_direction.sh').write_text(script)
    subprocess.run(['bash',w/'build_queue_direction.sh'],check=True)

if __name__=='__main__':
    if 'build' in sys.argv:
        compile_forward()
    with (bench.STUDY/'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for ds,high in [('sift',112),('deep',104)]:
            for m in METHODS:
                dim,queries,_=bench.BASESETS[ds]
                a=1000+high
                b=a+1000*((512-4*high)//16)
                configs=[a,b,b+100000,a+100000,b]
                bench.log_run(out/'direction'/f'{ds}-{m}-1',bench.execution(w/'queue_direction','serve',dim,bench.graph(ds),queries,w/'assets'/f'{ds}-9216',9216,m,1,'measure',*configs))
