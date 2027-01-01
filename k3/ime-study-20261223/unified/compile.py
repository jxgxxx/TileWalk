from assets import root,replay,study,work,source
from pathlib import Path
import subprocess
online=study.parent
faiss=Path('/opt/faiss')
old=work.parent

def sub(text,anchor,value):
    assert text.count(anchor)==1,anchor
    return text.replace(anchor,value)

# Keep the original traversal, changing only the level-zero scratch capacity.
nav=(replay/'code/k3/hnsw-online-pack-20261211/HNSW.online.cpp').read_text()
for name in ['ids','slots','distances']:
    nav=sub(nav,', 32> '+name+';',', 64> '+name+';')
Path('traversal.cpp').write_text(nav)
prep=(online/'replay_prepare.cpp').read_text()
Path('replay_prepare.cpp').write_text(sub(prep,'kMaxNeighbors = 32;', 'kMaxNeighbors = 64;'))
header=(old/'options.h').read_text()
header=header[:header.index('struct Slabs {')]+Path('layouts.h').read_text()
header=sub(header,'size_t width=32){','size_t width=32,size_t lanes=32){')
header=sub(header,'f64m2(fields,width);','f64m2(fields,lanes);')
header=sub(header,'f64m2(fields+width,width);','f64m2(fields+width,lanes);')
Path('options.h').write_text(header)
kernel=(old/'trial.inc').read_text()
kernel=sub(kernel,'uint32_t mask=0;', 'uint64_t mask=0;')
kernel=sub(kernel,'mask|=1u<<slots[i]','mask|=1ULL<<slots[i]')
kernel=sub(kernel,'std::fwrite(&mask,4,1,collect_masks);','std::fwrite(&mask,8,1,collect_masks);')
kernel=sub(kernel,'if (slab_mode && slabs.offsets[node]!=slabs.offsets[node+1]) {','''if (trace) eligible+=count;
        if (active_layout && active_layout->offsets[node]!=active_layout->offsets[node+1]) {
            if(trace) served+=count;''')
kernel=sub(kernel,'slabs.score(', 'active_layout->score(')
Path('trial.inc').write_text(kernel)
cpp=(old/'trial.cpp').read_text()
cpp=sub(cpp,'graph->hnsw.nb_neighbors(0) == kMaxNeighbors, "expected frozen L2 HNSW with M=16"','graph->hnsw.nb_neighbors(0) <= kMaxNeighbors, "maximum degree exceeds 64"')
cpp=cpp[:cpp.index('    if(slab_mode){')]+cpp[cpp.index('    std::array<faiss::idx_t, 100> shortlist_ids{};'):]
cpp=sub(cpp,'    size_t first = kCalibration, count = kHeldout;', '''    if (slab_mode) {
        #include "timed.inc"
        return;
    }
    size_t first = kCalibration, count = kHeldout;''')
Path('trial.cpp').write_text(cpp)
flags=['-O3','-std=c++20','-DCOMPILE_SIMD_RISCV_RVV','-DFINTEGER=int','-I'+str(online),'-I'+str(faiss),'-I'+str(source),'-fopenmp']
if not Path('queue.o').exists():
    subprocess.run(['g++',*flags,'-DNDEBUG','-c','traversal.cpp','-o','traversal.o'],check=True)
    subprocess.run(['objcopy','--redefine-sym','_Znwm=queue_alloc','--redefine-sym','_ZdlPvm=queue_free','--redefine-sym','_ZdlPv=queue_unsized','traversal.o','queue.o'],check=True)
objects=[replay/'build2'/f'{name}.o' for name in ('compact_ime','replay_scalar','ime_kernel','MinimaxHeap.novec')]
subprocess.run(['g++',*flags,'-march=rv64gcv_zvfhmin','-mabi=lp64d','-ffp-contract=off','-fno-tree-vectorize','-fno-tree-slp-vectorize','trial.cpp',old/'native.o','queue.o',*objects,faiss/'build-rvv/faiss/libfaiss.a','-lopenblas','-o','bench.new'],check=True)
Path('bench.new').replace('bench')
