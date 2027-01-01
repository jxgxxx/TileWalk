from run import *

def remaining():
    # Prioritize the original graph sweep. The two full-index controls use M=16.
    priority=[(ds,m,4) for m in [16,8,24,32] for ds in ['sift','deep']]
    priority += [(ds,m,2) for m in [16,8,24,32] for ds in ['sift','deep']]
    priority += [(ds,16,0) for ds in ['sift','deep']]
    while priority:
        for spec in priority:
            ds,m,budget=spec
            path=Path(f'{ds}-{m}')
            if (path/f'budget{budget}.csv').exists():
                priority.remove(spec)
                break
            if (path/'graph.faiss').exists():
                run(*spec)
                priority.remove(spec)
                break
        else:
            if not any(p.resolve()==work/'graph' for p in Path('/proc').glob('[0-9]*/exe')):
                raise RuntimeError(f'graph build missing: {priority}')
            time.sleep(15)
    subprocess.run(['python3','audit.py'],check=True)
if __name__=='__main__':
    with (study/'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        remaining()
