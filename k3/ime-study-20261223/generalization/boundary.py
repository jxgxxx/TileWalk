from run import *
import run as runner

def compile_boundary():
    text=Path('timed.inc').read_text()
    a=text.index('    const char* labels[]')
    b=text.index('    for(unsigned id:ids){',a)
    text=text[:a]+'''    // Spend a fraction of freed row slots in the same training order.
    // Keep all originally covered nodes at every treatment.
    std::vector<uint8_t> extra[4];
    unsigned shares[]={5,15,35,100};
    size_t free_rows=std::accumulate(padded.begin(),padded.end(),size_t(0))
                     -std::accumulate(same.begin(),same.end(),size_t(0));
    for(unsigned j=0;j<4;++j){
        extra[j]=same;
        size_t room=free_rows*shares[j]/100;
        for(unsigned v:order){
            if(same[v]) continue;
            unsigned d=0;
            while(d<unsigned(graph.nb_neighbors(0)) && graph.neighbors[graph.offsets[v]+d]>=0) ++d;
            if(d<=room){extra[j][v]=d;room-=d;}
        }
    }
    const char* labels[]={"round","same","p05","p15","p35","p100","base"};
    Layout variants[6];
    const std::vector<uint8_t>* widths[]={&padded,&same,&extra[0],&extra[1],&extra[2],&extra[3]};
    std::vector<unsigned> ids={0,1,2,3,4,5};
''' +text[b:]
    text=text.replace('*widths[id],id==3','*widths[id],false').replace('id==4?nullptr','id==6?nullptr')
    a=text.index('    require(variants[2]'); b=text.index('    std::cerr<<"ready"',a)
    text=text[:a]+text[b:]
    a=text.index('            for(int r=0;r<3;');b=text.index('            batch(id,rep,queries',a)
    text=text[:a]+text[b:]
    a=text.index('    ids.push_back(4);');b=text.index('    for(unsigned id:ids){\n        activate(id);',a)
    text=text[:a]+'    ids.push_back(6);\n'+text[b:]
    Path('boundary.inc').write_text(text)
    Path('boundary.cpp').write_text(Path('trial.cpp').read_text().replace('"timed.inc"','"boundary.inc"'))
    faiss=Path('/opt/faiss')
    flags='-O3 -std=c++20 -DCOMPILE_SIMD_RISCV_RVV -DFINTEGER=int -fopenmp -march=rv64gcv_zvfhmin -mabi=lp64d -ffp-contract=off -fno-tree-vectorize -fno-tree-slp-vectorize'.split()
    objs=[replay/'build2'/f'{name}.o' for name in ('compact_ime','replay_scalar','ime_kernel','MinimaxHeap.novec')]
    subprocess.run(['g++',*flags,'-I'+str(study.parent),'-I'+str(faiss),'-I'+str(source),'boundary.cpp',work.parent/'native.o','queue.o',*objs,faiss/'build-rvv/faiss/libfaiss.a','-lopenblas','-o','boundary'],check=True)

with (study/'cpu8-layout.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if not Path('boundary').exists():compile_boundary()
    for ds in ['sift','deep']:
        path,begin,ef=setup(ds,8)
        output=path/'boundary.csv'
        if not output.exists():
            runner.executable(path,begin,'measure',[ef],{'SLAB':'4'},output,binary='boundary')
            print(time.ctime(),output,'done',flush=True)
