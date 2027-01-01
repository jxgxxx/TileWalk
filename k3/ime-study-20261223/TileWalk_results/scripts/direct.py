from measure import *

def direct_build():
    output=Path('direct')
    output.mkdir(exist_ok=True)
    def change(text,a,b):
        assert text.count(a)==1,a
        return text.replace(a,b)
    prep=(old/'replay_prepare.cpp').read_text()
    (output/'replay_prepare.cpp').write_text(change(prep,'kMaxNeighbors = 64;', 'kMaxNeighbors = 32;'))
    inc=Path('build/trial.inc').read_text()
    inc=change(inc,'? record(ids[i]) + base.dimension','? reinterpret_cast<const int8_t*>(this->metadata.data()+2*ids[i])')
    (output/'trial.inc').write_text(inc)
    cpp=Path('build/bench.cpp').read_text()
    cpp=change(cpp,'scorer.tile_fields_from_rows = codes_only || same_stride;', '''scorer.tile_fields_from_rows = codes_only || same_stride;
            if(same_stride){
                scorer.metadata.resize(n*2);
                for(size_t v=0;v<n;++v) std::memcpy(scorer.metadata.data()+2*v,scorer.record(v)+dim,16);
                bytes+=16*n;
            }''')
    (output/'bench.cpp').write_text(cpp)
    cmds=[json.loads(l)[1] for l in Path('commands.jsonl').read_text().splitlines()]
    base=next(c for c in cmds if c[0]=='g++' and 'build/bench.cpp' in c)
    cmd=['g++','-Ibuild',*[x.replace('build/bench','direct/bench') for x in base[1:]]]
    execute(cmd,'logs/direct-build.log')
    (output/'bench.new').replace(output/'bench')
    save('direct-binary.csv',[dict(path=p,sha256=sha(p)) for p in output.glob('*')])

def direct_process(g,tag,phase,rep=0):
    ds=g.split('-')[0]
    dim=sets[ds][0]
    ef={'sift':144,'deep':104,'turing':768}[ds]
    assets=Path('assets')/(g+'-3072')
    src=source/'assets/turing-9216' if ds=='turing' else replay/'holdouts/assets'/f'{ds}-5632'
    if not (assets/'full.tiles').exists():(assets/'full.tiles').symlink_to((src/'full.tiles').resolve(strict=True))
    assert (assets/'full.tiles').samefile(src/'full.tiles')
    mode='ime_tile_same_stride' if tag=='G' else 'ime_full_tile_inline'
    cmd=list(map(str,[launcher,work/'direct/bench','serve',dim,assets/'graph.faiss',assets/'query.fvecs',assets,3072,mode,419+rep,'measure',ef,g,phase,tag]))
    path=Path(f'raw/{g}-32-{tag}-3072-{phase}-{rep}.csv')
    if path.exists():return path
    print(now(),path,flush=True)
    detail=dict(timestamp=now(),config_id=g+'-32',block_id=3200,pair_id=rep,position=(int(tag=='L')+rep)%2,variant=tag,phase=phase,seed=419+rep,argv=cmd,slab=32,pre=readings(),output=str(path))
    tmp=path.with_suffix('.part')
    begin=time.monotonic()
    with tmp.open('w') as f,(Path('logs')/(path.stem+'.log')).open('w') as err:
        p=subprocess.run(cmd,env=dict(env,SLAB='32'),stdout=f,stderr=err)
    detail.update(post=readings(),exit_code=p.returncode,wall_seconds=time.monotonic()-begin)
    with open('process.jsonl','a') as f:print(json.dumps(detail),file=f)
    p.check_returncode()
    assert tmp.read_text().splitlines()[-1]=='done,'+phase
    tmp.replace(path)
    return path

def direct():
    if not Path('direct/bench').exists():direct_build()
    for g in graphs[:3]:
        refs=[]
        for t in ['G','L']:
            trace=rows(direct_process(g,t,'trace'),'trace')
            assert len(trace)==384
            refs.append([r[:6]+[r[-1]] for r in trace])
        assert refs[0]==refs[1],g
        by=defaultdict(list)
        for rep in range(10):
            for pos,tag in enumerate('LG' if rep%2 else 'GL'):
                direct_process(g,tag,'time',rep)
                entry=analyze(g,32,tag,3072,rep,pos)
                fields=rows(direct_process(g,tag,'fields',rep),'fields')
                assert len(fields)==384
                entry['recovery_us']=mean(int(r[1])/1000 for r in fields)
                by[tag].append(entry)
            assert by['G'][-1]['batch_hash']==by['L'][-1]['batch_hash']
            assert int(by['G'][-1]['index_bytes'])-int(by['L'][-1]['index_bytes'])==(32000000 if g.startswith('turing') else 16000000)
            if rep==4 and not summary(g,32,3072,by):break
        summary(g,32,3072,by)
        save(f'tables/direct-{g}.csv',by['G']+by['L'])
    Path('direct.done').write_text(now())
if __name__=='__main__':
    with lock():direct()
