from assets import work, study, replay, root, link
from pathlib import Path
import subprocess,os,fcntl,time,csv,statistics

original=work.parent/'unified'
faiss=Path('/opt/faiss')

def replace_once(text,old,new):
    if text.count(old)!=1:raise RuntimeError(old)
    return text.replace(old,new)

def build():
    code=(original/'trial.cpp').read_text()
    code=replace_once(code,'#include "trial.inc"','''#include <string>
const bool shifted=std::getenv("ENCODING") && std::string(std::getenv("ENCODING"))=="shift";
#include "center.inc"''')
    code=replace_once(code,'#include "supplement_assets.inc"','#include "supplement_assets.inc"')
    code=replace_once(code,'load("rows", scorer.inline_data,','load(shifted ? "shift.rows" : "rows", scorer.inline_data,')
    start=code.index('    if (slab_mode) {')
    end=code.index('\n}\n\nint main(',start)
    code=code[:start]+'    #include "center_measure.inc"\n'+code[end:]
    code=code.replace('\n}\n\nint main(', '\n}\n}\n\nint main(', 1)
    inc=(original/'trial.inc').read_text()
    anchor='''    void set_query(const float* x) override {
        double maximum = 0.0;'''
    patch='''    void set_query(const float* x) override {
        if (shifted) {
            int32_t norm=0;
            for(size_t i=0;i<base.dimension;++i){
                require(x[i]>=0 && x[i]<=255 && std::trunc(x[i])==x[i],"query outside byte domain");
                const int value=int(x[i])-128;
                query.codes[i]=int8_t(value);
                norm+=value*value;
            }
            query.norms[0]=norm;
            query.scales[0]=1;
            std::memcpy(padded,query.row(0),base.dimension);
            return;
        }
        double maximum = 0.0;'''
    inc=replace_once(inc,anchor,patch)
    Path('center.inc').write_text(inc)
    measure=(original/'unified.inc').read_text()
    measure=measure[measure.index('const unsigned limit='):measure.index('for(unsigned workers=')]
    measure=measure.replace('const std::string label=argv[11];','const std::string label=std::getenv("LABEL");')
    measure=measure.replace('const size_t max_workers=parse_unsigned(argv[12]);','')
    measure=measure.replace('const bool diagnostic=limit==4 && !fixed_width;','')
    measure=measure.replace('if(!legacy){','if (label=="ime" || label=="rvv") {')
    measure='const int ef=parse_unsigned(argv[10]);\n'+measure
    measure=measure.replace('selected','packed_count')
    Path('center_measure.inc').write_text(measure+Path('measure_tail.inc').read_text())
    Path('center.cpp').write_text(code)
    link_script=(work/'link.py').read_text().replace("'trial.cpp'","'center.cpp'").replace("'bench.new'","'center.new'").replace("'bench'","'center'")
    Path('link_center.py').write_text(link_script)
    subprocess.run(['g++','-O3','-std=c++20','-march=rv64gcv','-mabi=lp64d','-DCOMPILE_SIMD_RISCV_RVV','-DFINTEGER=int','-I'+str(faiss),'-fopenmp','-ffp-contract=off','encode.cpp',faiss/'build-rvv/faiss/libfaiss.a','-lopenblas','-o','encode'],check=True)
    subprocess.run(['python3','link_center.py'],check=True)

root_k3=Path('/opt/tilewalk')
conf=dict(os.environ,FAISS_SIMD_LEVEL='RISCV_RVV',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LABEL='row',ENCODING='shift',SLAB='0')

def run(ds,start,label,seed,widths):
    path=Path('centered')/f'{ds}-{start}-{label}-{seed}.csv'
    if path.exists():return
    graph=replay/'inputs'/ds/'graph.faiss'
    assets=work/f'{ds}-{start}'
    rows=work/f'{ds}-centered.rows'
    if not rows.exists():
        tmp=rows.with_suffix('.tmp')
        subprocess.run([root_k3/'build/ai_exec',work/'encode',graph,work/f'{ds}-{start}'/'rows','shift',tmp],check=True,env=conf)
        tmp.replace(rows)
    link(assets/'shift.rows',rows)
    env=dict(conf,LABEL=label)
    args=[root_k3/'build/ai_exec',work/'center','serve',128,graph,replay/'inputs'/ds/'query.fvecs',assets,start,'rvv_row_inline',seed,'measure',*widths]
    tmp=path.with_suffix('.part');begin=time.time()
    with tmp.open('w') as out,path.with_suffix('.err').open('w') as err:
        subprocess.run(list(map(str,args)),stdout=out,stderr=err,check=True,env=env)
    lines=tmp.read_text().splitlines()
    assert sum(x.startswith('trace,') for x in lines)==384*len(widths)
    for ef in widths:
        qps=384e9/statistics.median(int(x.split(',')[3]) for x in lines if x.startswith(f'batch,{ef},'))
        rec=sum(int(x.split(',')[6]) for x in lines if x.startswith(f'lat,{ef},0,'))/38.4
        print(time.ctime(),ds,start,label,seed,ef,f'{rec:.4f}%',round(qps,1),flush=True)
    tmp.replace(path)

def main():
    Path('centered').mkdir(exist_ok=True)
    with (study/'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not Path('center').exists():build()
        for seed in (17,29):
            for start in (5632,6656):
                for label in ('row','rvv','ime'):
                    run('sift',start,label,seed,[48,52,56,60,64] if seed==17 else [64,60,56,52,48])
    print('COMPLETE',flush=True)

if __name__=='__main__':main()
