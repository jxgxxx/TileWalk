from prepare import *

def edit(t,a,b):
    assert t.count(a)==1,a
    return t.replace(a,b)

src=Path('scripts')
build=Path('build')
build.mkdir(exist_ok=True)
inc=(old/'trial.inc').read_text()
inc=edit(inc,'struct Scorer final', '''struct Expansion { uint32_t node; uint64_t mask; };
std::vector<Expansion> visits;
struct Scorer final''')
inc=edit(inc,'expansions.push_back((uint64_t(level)', '''if(level==0) visits.push_back({uint32_t(id),0});
            expansions.push_back((uint64_t(level)''')
inc=edit(inc,'if (trace) eligible+=count;', '''if (trace) {
            eligible+=count;
            require(!visits.empty() && visits.back().node==uint32_t(node),"missing expansion");
            for(size_t i=0;i<count;++i) visits.back().mask|=uint64_t(1)<<slots[i];
        }''')
(build/'trial.inc').write_text(inc)
opt=(old/'options.h').read_text()
opt=edit(opt,'struct Layout {','''uint64_t kernel_rows=0;
bool count_rows=false;
struct Layout {''')
opt=edit(opt,'}else kernels[slots[count-1]/8](q,block,dim/32,dots,w*16);','''}else {
                if(count_rows) kernel_rows+=8*(1+slots[count-1]/8);
                kernels[slots[count-1]/8](q,block,dim/32,dots,w*16);
            }''')
opt=edit(opt,'kernels[local[used-1]/8]', '''if(count_rows) kernel_rows+=8*(1+local[used-1]/8);
                kernels[local[used-1]/8]''')
opt=edit(opt,'std::vector<Tiles::Chunk> data;', '''std::vector<Tiles::Chunk> data;
    const int8_t* resident=nullptr;''')
opt=edit(opt,'reinterpret_cast<const int8_t*>(data.data())+offsets[node]', 'resident+offsets[node]')
(build/'options.h').write_text(opt)
t=(old/'trial.cpp').read_text()
t=edit(t,'#include "timed.inc"','#include "study.inc"')
t=edit(t,'training ? kTrainCount : kCalibration + kHeldout','(training || std::getenv("RANK")) ? kTrainCount : kCalibration + kHeldout')
t=edit(t,'#include "trial.inc"','''#include <bit>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/mman.h>
#include <fcntl.h>
#include "query_perf.h"
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <sys/ioctl.h>
#include "trial.inc"''')
t=edit(t,'std::unique_ptr<faiss::IndexHNSWFlat> read_graph', '#include "support.h"\nstd::unique_ptr<faiss::IndexHNSWFlat> read_graph')
(build/'bench.cpp').write_text(t)
flags='-O3 -std=c++20 -DCOMPILE_SIMD_RISCV_RVV -DFINTEGER=int -fopenmp -march=rv64gcv_zvfhmin -mabi=lp64d -ffp-contract=off -fno-tree-vectorize -fno-tree-slp-vectorize'.split()
objs=[replay/'build2'/f'{name}.o' for name in ('compact_ime','replay_scalar','ime_kernel','MinimaxHeap.novec')]
cmd=['g++',*flags,*['-I'+str(d) for d in (src,old,study.parent,faiss,source)],build/'bench.cpp',work.parent/'native.o',old/'queue.o',*objs,faiss/'build-rvv/faiss/libfaiss.a','-lopenblas','-o',build/'bench.new']
execute(cmd,'logs/build.log')
(build/'bench.new').replace(build/'bench')
files=[*src.glob('*.*'),*build.glob('*'),old/'traversal.cpp',old/'queue.o',old/'replay_prepare.cpp',work.parent/'native.o',*objs,faiss/'build-rvv/faiss/libfaiss.a']
save('binary.csv',[dict(source=str(p),sha256=sha(p)) for p in files if p.is_file()])
print(sha(build/'bench'))
