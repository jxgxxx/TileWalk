from assets import work, study, source, root, replay
from pathlib import Path
import subprocess

original = work.parent / 'unified'
hlib = study/'stronger-baselines-20261216'
trial = (original/'trial.cpp').read_text()
entry = trial.index('    if (slab_mode) {')
Path('trial.cpp').write_text(trial[:entry]+'''
    #include "measure.inc"
}
}
''' + trial[trial.index('int main('):])
layout = (original/'unified.inc').read_text()
layout = layout[layout.index('const unsigned limit='):layout.index('for(unsigned workers=')]
layout = layout.replace('const std::string label=argv[11];','const std::string label=std::getenv("LABEL");')
layout = layout.replace('const size_t max_workers=parse_unsigned(argv[12]);','')
layout = layout.replace('const bool diagnostic=limit==4 && !fixed_width;','')
layout = layout.replace('ef>=20 && ef<=800 && ','')
layout = layout.replace('if(!legacy){','if (label=="ime" || label=="rvv") {')
Path('measure.inc').write_text(layout.replace('selected','packed_count')+Path('measure_tail.inc').read_text())
native = (hlib/'hnswlib_bench.cpp').read_text()
entry = native.index('    std::cout << "kind,ef,')
Path('native.cpp').write_text(native[:entry]+Path('native_tail.inc').read_text()+native[native.index('}  // namespace'):])
flags=['-O3','-std=c++20','-march=rv64gcv','-mabi=lp64d','-ffp-contract=off']
faiss = Path('/opt/faiss')
subprocess.run(['g++',*flags,'-I'+str(hlib/'hnswlib'),'native.cpp','-o','native'],check=True)
subprocess.run(['g++',*flags,'-DCOMPILE_SIMD_RISCV_RVV','-DFINTEGER=int','-I'+str(faiss),'-fopenmp','standard.cpp',faiss/'build-rvv/faiss/libfaiss.a','-lopenblas','-o','standard'],check=True)
subprocess.run(['python3','link.py'],check=True)

