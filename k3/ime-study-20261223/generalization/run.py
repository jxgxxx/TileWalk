from assets import *
import csv,sys,signal,time,fcntl,contextlib

def executable(path,begin,mode,widths,env,output,binary='bench'):
    dim=96 if path.name.startswith('deep') else 128
    args=[root/'build/ai_exec',work/binary,'serve',dim,path/'graph.faiss',path/'query.fvecs',path,begin,'rvv_row_inline@20',17,mode,*widths]
    tmp=output.with_suffix('.part')
    with tmp.open('w') as out,output.with_suffix('.err').open('w') as log:
        with subprocess.Popen(list(map(str,args)),env={**os.environ,**env},stdin=subprocess.PIPE,stdout=out,stderr=subprocess.PIPE,text=True) as proc:
            with contextlib.ExitStack() as stack:
                for line in proc.stderr:
                    log.write(line);log.flush()
                    if line.strip()=='ready':
                        stack.enter_context(quiet())
                        print(time.ctime(),path,output.name,'timing',flush=True)
                        proc.stdin.write('G\n');proc.stdin.flush()
                if proc.wait()!=0: raise RuntimeError(output.with_suffix('.err').read_text()[-500:])
    tmp.replace(output)

@contextlib.contextmanager
def quiet():
    # Pause only the two graph builders from this study while measuring on CPU 8.
    paused=[]
    try:
        for program in Path('/proc').glob('[0-9]*/exe'):
            if program.resolve()==work/'graph':
                pid=int(program.parent.name)
                os.kill(pid,signal.SIGSTOP)
                paused.append((pid,program))
        time.sleep(1)
        assert all('T' in (program.parent/'status').read_text().split('State:')[1].splitlines()[0] for pid,program in paused)
        yield
    finally:
        for pid,program in paused:
            if program.resolve()==work/'graph': os.kill(pid,signal.SIGCONT)

def setup(ds,m):
    path,begin=inputs(ds,m)
    assert (path/'graph.faiss').exists()
    if m==16:return path,begin,dict(sift=64,deep=80,turing=640)[ds]
    widths=list(range(24,129,8))+[144,160,192,224,256,320]
    if not (path/'cal.csv').exists():
        executable(path,begin,'calibrate',widths,{},path/'cal.csv')
    with (path/'cal.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len(widths)
    ef=min((int(r['ef']) for r in rows if int(r['hits'])>=.965*1280),default=widths[-1])
    if not (path/'train.csv').exists():
        executable(path,0,'train',[ef],{},path/'train.csv')
    if not (path/'structure.csv').exists():
        executable(path,begin,'measure',[1000+ef],{'MASK_FILE':str(path/f'{begin}.masks')},path/'trace.csv')
        profile(path)
    return path,begin,ef

def run(ds,m,budget):
    path,begin,ef=setup(ds,m)
    output=path/f'budget{budget}.csv'
    (path/'ef.txt').write_text(str(ef)+'\n')
    if not output.exists():
        print(time.ctime(),path,budget,'ef',ef,'preparing',flush=True)
        executable(path,begin,'measure',[ef],{'SLAB':str(budget)},output)
    print(time.ctime(),output,'done',flush=True)
if __name__=='__main__':
    with (study/'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for arg in sys.argv[1:]:
            ds,m,b=arg.split(':')
            run(ds,int(m),int(b))
