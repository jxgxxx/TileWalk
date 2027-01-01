from assets import work, study, replay, root, link
from pathlib import Path
import subprocess, os, fcntl, time, json, statistics

def sub(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)

def build():
    inc=Path('trial.inc').read_text()
    inc=sub(inc,'    void set_query(const float* x) override {','''    void set_query(const float* x) override {
        if (shifted) {
            int32_t norm=0;
            for(size_t j=0;j<base.dimension;++j){
                require(x[j]>=0 && x[j]<=255 && std::trunc(x[j])==x[j],"not byte-valued query");
                int v=int(x[j])-128;
                query.codes[j]=v;
                norm+=v*v;
            }
            query.norms[0]=norm;
            query.scales[0]=1;
            std::memcpy(padded,query.row(0),base.dimension);
            return;
        }''')
    inc=sub(inc,'        if (native_mode || pair_mode || slab_mode)', '''        if (reconstructed) {
            int norm=0;
            for (auto code:query.codes) norm+=int(code)*int(code);
            query.norms[0]=norm*(query.scales[0]*query.scales[0]);
        }
        if (native_mode || pair_mode || slab_mode)''')
    Path('probe.inc').write_text(inc)
    code=Path('trial.cpp').read_text()
    code=sub(code,'#include "trial.inc"','''#include <string>
const std::string encoding=std::getenv("ENCODING");
const bool shifted=encoding=="shift";
const bool reconstructed=encoding=="recon";
const bool refine=encoding=="residual";
#include "probe.inc"''')
    code=sub(code,'#include "supplement_assets.inc"','#include "supplement_assets.inc"\n#include "residual.inc"')
    code=sub(code,'load("rows", scorer.inline_data,', 'load(shifted ? "shift.rows" : (reconstructed ? "recon.rows" : "rows"), scorer.inline_data,')
    code=sub(code,'if (shortlist) load("rerank.fp16", rerank_codes, n * dim);','''std::vector<uint8_t> residual;
    if (refine) load("residual.rows",residual,n*dim/2);
    else if (shortlist) load("rerank.fp16",rerank_codes,n*dim);''')
    code=sub(code,'rerank_top(query, shortlist_ids.data(), shortlist, rerank_codes, dim, answer);','''if (refine) residual_top(query,shortlist_ids.data(),shortlist,scorer,residual,dim,answer);
                else rerank_top(query,shortlist_ids.data(),shortlist,rerank_codes,dim,answer);''')
    code=sub(code,'#include "measure.inc"','#include "probe_measure.inc"')
    measure=Path('measure.inc').read_text()
    measure=sub(measure,'(!limit || (limit>=2 && limit<=6))','(limit<=1)')
    measure=sub(measure,'size_t left=limit?((limit-1)*bytes-4*(n+1)-256)/(dim+16):SIZE_MAX;', '''const size_t cap=fs::file_size(argv[3]);
    require(!limit || cap>bytes+4*(n+1)+256,"insufficient budget");
    size_t left=limit?(cap-bytes-4*(n+1)-256)/(dim+16):SIZE_MAX;''')
    measure=sub(measure,'bytes<=limit*baseline','bytes<=cap')
    first=measure.index('    std::vector<unsigned> freq')
    last=measure.index('    const size_t cap=')
    measure=measure[:first]+'''    std::vector<unsigned> order(n);
    if(limit)read_array(assets/"order.bin",order,n);
    else std::iota(order.begin(),order.end(),0);
'''+measure[last:]
    Path('probe_measure.inc').write_text(measure)
    Path('probe.cpp').write_text(code)
    compile_script=Path('link.py').read_text().replace("'trial.cpp'","'probe.cpp'").replace("'bench.new'","'probe.new'").replace("'bench'","'probe'")
    Path('link_probe.py').write_text(compile_script)
    faiss=Path('/opt/faiss')
    subprocess.run(['g++','-O3','-std=c++20','-march=rv64gcv','-mabi=lp64d','-DCOMPILE_SIMD_RISCV_RVV','-DFINTEGER=int','-I'+str(faiss),'-fopenmp','-ffp-contract=off','encode.cpp',faiss/'build-rvv/faiss/libfaiss.a','-lopenblas','-o','encode'],check=True)
    subprocess.run(['python3','link_probe.py'],check=True)

configured=dict(os.environ,FAISS_SIMD_LEVEL='RISCV_RVV',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')

def prepare(ds):
    inputs = replay / 'inputs' / ds
    path = work / f'{ds}-5632'
    ranking = work / f'{ds}.order'
    if not ranking.exists():
        temp = ranking.with_suffix('.order.tmp')
        subprocess.run([root/'build/ai_exec', work/'encode', inputs/'graph.faiss', path/'rows',
                        'order', temp, path/'train.csv'], check=True, env=configured)
        temp.replace(ranking)
    for start in (5632, 6656):
        link(work / f'{ds}-{start}/order.bin', ranking)
    encodings = ['shift'] if ds == 'sift' else ['residual', 'recon']
    for encoding in encodings:
        dst = work / ('sift-centered.rows' if ds == 'sift' else f'{ds}-{encoding}.rows')
        if not dst.exists():
            temp = dst.with_suffix('.rows.tmp')
            subprocess.run([root/'build/ai_exec', work/'encode', inputs/'graph.faiss',
                            path/'rows', encoding, temp], check=True, env=configured)
            temp.replace(dst)
        for start in (5632, 6656):
            link(work / f'{ds}-{start}/{encoding}.rows', dst)


def plan():
    # Reverse both implementation order and width order between independent processes.
    for seed in (17, 29):
        for start in (5632, 6656):
            for ds in ('deep', 'sift'):
                if ds == 'sift':
                    modes = [('base', 'ime', 20), ('shift', 'ime', 0), ('shift', 'rvv', 0)]
                    widths = [52, 56, 60, 64] if start == 5632 else [56, 60, 64, 72]
                else:
                    modes = [('base', 'ime', 20), ('residual', 'ime', 20),
                             ('residual', 'rvv', 20), ('residual', 'row', 20)]
                    widths = [56, 60, 64, 68, 80] if start == 5632 else [68, 72, 76, 80, 88]
                    if start == 5632:
                        modes.append(('recon', 'ime', 0))
                if seed == 29:
                    modes.reverse()
                    widths.reverse()
                for encoding, label, rerank in modes:
                    yield ds, start, encoding+label, 1, rerank, seed, widths

def run(ds,start,key,limit,rr,seed,widths):
    final=Path('budget')/f'{ds}-{start}-{key}-{limit}-{rr}-{seed}.csv'
    if final.exists():
        assert [int(r.split(',')[1]) for r in final.read_text().splitlines() if r.startswith('done,')] == widths
        return
    label=key[-3:]
    encoding=key[:-3]
    env=dict(configured,SLAB=str(limit),LABEL=label,ENCODING=encoding)
    inputs=replay/'inputs'/ds
    method='rvv_row_inline'+('@'+str(rr) if rr else '')
    args=[root/'build/ai_exec',work/'probe','serve',128 if ds=='sift' else 96,inputs/'graph.faiss',inputs/'query.fvecs',work/f'{ds}-{start}',start,method,seed,'measure',*widths]
    tmp=final.with_suffix('.part')
    t=time.time()
    with tmp.open('w') as out,final.with_suffix('.err').open('w') as err:
        subprocess.run(list(map(str,args)),stdout=out,stderr=err,check=True,env=env)
    lines=tmp.read_text().splitlines()
    assert [int(s.split(',')[1]) for s in lines if s.startswith('done,')]==widths
    assert sum(s.startswith('trace,') for s in lines)==384*len(widths)
    results=[]
    for ef in widths:
        times=[int(x.split(',')[3]) for x in lines if x.startswith(f'batch,{ef},')]
        hits=sum(int(x.split(',')[6]) for x in lines if x.startswith(f'lat,{ef},0,'))
        results.append(f'{ef} {hits/38.4:.3f}% {384e9/statistics.median(times):.1f}')
    tmp.replace(final)
    print(time.ctime(),final.name,round(time.time()-t,2),' | '.join(results),flush=True)

if __name__=='__main__':
    Path('budget').mkdir(exist_ok=True)
    jobs=list(plan())
    Path('budget.json').write_text(json.dumps(jobs,indent=2))
    print(time.ctime(),len(jobs),'waiting for CPU8',flush=True)
    with (study/'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        build()
        for ds in ('sift','deep'):prepare(ds)
        for job in jobs:run(*job)
    print('COMPLETE',flush=True)
