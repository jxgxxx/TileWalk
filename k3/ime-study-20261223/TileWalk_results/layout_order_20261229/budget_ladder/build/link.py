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
objects=[replay/'build2'/f'{name}.o' for name in ('compact_ime','replay_scalar','ime_kernel','MinimaxHeap.novec')]
subprocess.run(['g++',*flags,'-iquote',str(work),'-march=rv64gcv_zvfhmin_zicbop','-mabi=lp64d','-ffp-contract=off','-fno-tree-vectorize','-fno-tree-slp-vectorize','/opt/tilewalk/ime-study-20261223/TileWalk_results/layout_order_20261229/budget_ladder/build/probe.cpp',old/'native.o','queue.o',*objects,faiss/'build-rvv/faiss/libfaiss.a','-lopenblas','-o','/opt/tilewalk/ime-study-20261223/TileWalk_results/layout_order_20261229/budget_ladder/build/probe.new'],check=True)

