from pathlib import Path
import os,subprocess
root=Path('/opt/tilewalk')
work=Path(__file__).resolve().parent
os.chdir(work)
replay=root/'replay'
study=root/'hnsw-online-pack-20261211/input-layout-study'
source=study/'supplement-20261216'
def link(path,target):
    assert target.is_file(),target
    if not path.exists():path.symlink_to(target.resolve())
    assert path.samefile(target)
def inputs(ds,m):
    path=Path(f'{ds}-{m}')
    path.mkdir(exist_ok=True)
    begin=9216 if ds=='turing' else 5632
    assets=source/'assets/turing-9216' if ds=='turing' else replay/'holdouts/assets'/f'{ds}-{begin}'
    for name in ['rows','rerank.fp16','truth.ids']:
        link(path/name,assets/name)
    link(path/'query.fvecs',replay/'inputs'/ds/'query.fvecs')
    if m==16:
        link(path/'graph.faiss',assets/'graph.faiss')
        link(path/'train.csv',work.parent/'records'/f'{ds}-0-1-capture.csv')
        for start in ([9216] if ds=='turing' else [5632,6656]):
            link(path/f'{start}.masks',work.parent/f'{ds}-{start}.masks')
    return path,begin

def profile(path):
    with (path/'structure.tmp').open('w') as f:
        subprocess.run(['./structure',path,*sorted(p.name for p in path.glob('*.masks'))],stdout=f,check=True)
    (path/'structure.tmp').replace(path/'structure.csv')
if __name__=='__main__':
    for ds in ['sift','deep','turing']:
        path,_=inputs(ds,16)
        profile(path)
        print(path,flush=True)
