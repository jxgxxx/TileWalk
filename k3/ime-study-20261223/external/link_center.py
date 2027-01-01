from assets import root,replay,study,work,source
from pathlib import Path
import subprocess
online=study.parent
faiss=Path('/opt/faiss')
old=work.parent

def sub(text,anchor,value):
    assert text.count(anchor)==1,anchor
    return text.replace(anchor,value)

flags=['-O3','-std=c++20','-DCOMPILE_SIMD_RISCV_RVV','-DFINTEGER=int','-I'+str(online),'-I'+str(faiss),'-I'+str(source),'-fopenmp']
if not Path('queue.o').exists():
    subprocess.run(['g++',*flags,'-DNDEBUG','-c','traversal.cpp','-o','traversal.o'],check=True)
    subprocess.run(['objcopy','--redefine-sym','_Znwm=queue_alloc','--redefine-sym','_ZdlPvm=queue_free','--redefine-sym','_ZdlPv=queue_unsized','traversal.o','queue.o'],check=True)
objects=[replay/'build2'/f'{name}.o' for name in ('compact_ime','replay_scalar','ime_kernel','MinimaxHeap.novec')]
subprocess.run(['g++',*flags,'-march=rv64gcv_zvfhmin','-mabi=lp64d','-ffp-contract=off','-fno-tree-vectorize','-fno-tree-slp-vectorize','center.cpp',old/'native.o','queue.o',*objects,faiss/'build-rvv/faiss/libfaiss.a','-lopenblas','-o','center.new'],check=True)
Path('center.new').replace('center')
