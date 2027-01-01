from pathlib import Path
import subprocess, shutil, sys
out=Path(__file__).resolve().parent
study=out.parent.parent
root=study.parent
old=study/'unified'
faiss=Path('/opt/faiss')
online=root/'hnsw-online-pack-20261211'
supp=online/'input-layout-study/supplement-20261216'
replay=root/'replay'
flags=['g++','-O3','-std=c++20','-DCOMPILE_SIMD_RISCV_RVV','-DFINTEGER=int','-I'+str(faiss),'-fopenmp','-mabi=lp64d','-ffp-contract=off']
libs=[faiss/'build-rvv/faiss/libfaiss.a','-lopenblas']
def compile_multi():
    for name in ('trial.cpp','replay_prepare.cpp','options.h'):
        shutil.copy(old/name,out/name)
    main=(old/'unified.inc').read_text().replace('if(!legacy){','if(!legacy && label!="one"){').replace('const bool diagnostic=limit==4 && !fixed_width;','const bool diagnostic=false;')
    assert 'label!="one"' in main
    (out/'unified.inc').write_text(main)
    src=(old/'trial.inc').read_text()
    pf=(out.parent/'layout_order_20261229/final_triplet/build/trial.inc').read_text()
    snippet=pf[pf.index('            if (prefetch_rows) {'):pf.index('            rvv_scores(query.row(0), rows.data(), count, base.dimension, dot.data(), true);')]
    assert 'prefetch.r' in snippet and snippet.count('prefetch.r')==3
    anchor='            rvv_scores(query.row(0), rows.data(), count, base.dimension, dot.data(), true);'
    assert src.count(anchor)==1
    (out/'trial.inc').write_text(src.replace(anchor,snippet.replace('if (prefetch_rows)', '')+anchor))
    objects=[replay/'build2'/f'{name}.o' for name in ('compact_ime','replay_scalar','ime_kernel','MinimaxHeap.novec')]
    subprocess.run([*flags,'-I'+str(online),'-I'+str(supp),'-march=rv64gcv_zvfhmin_zicbop','-fno-tree-vectorize','-fno-tree-slp-vectorize',out/'trial.cpp',study/'native.o',old/'queue.o',*objects,*libs,'-o',out/'multi'],check=True)

def compile_diagnostic():
    src=(study/'external/standard.cpp').read_text()
    src='#include <faiss/IndexScalarQuantizer.h>\n#include <omp.h>\n#include <cxxabi.h>\n'+src[:src.index('    rusage ru{};')]+(out/'diag.inc').read_text()
    (out/'diag.cpp').write_text(src)
    subprocess.run([*flags,'-march=rv64gcv',out/'diag.cpp',*libs,'-o',out/'diag'],check=True)
if __name__=='__main__':
    for target in sys.argv[1:]:
        {'multi':compile_multi,'diag':compile_diagnostic}[target]()
        print('built',target,flush=True)
