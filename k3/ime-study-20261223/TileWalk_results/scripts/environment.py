from prepare import *
commands=[['uname','-a'],['git','-C',str(faiss),'rev-parse','HEAD'],['g++','--version'],['lscpu'],['date','-Is']]
with Path('logs/environment.log').open('w') as f:
    for cmd in commands:
        print(' '.join(cmd),file=f,flush=True)
        subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
    print('Frozen graphs, no graph rebuilt. M16 widths prespecified; other M from 5632-5759. Build seed unknown. Training 0-2047; ordering seed 42, random seeds 42/43/44. No automatic vectorization. Queue buffers aligned at 16384 and +4096.',file=f)
    for p in sorted(Path('raw').glob('*-rank-0.csv')):print(p,p.read_text().strip(),file=f)
inputs=[]
for ds in sets:
    for start in starts:
        p=Path('assets')/f'{ds}-{start}'/'truth.ids'
        inputs.append(dict(dataset=ds,start=start,dim=sets[ds][0],source=str(p),sha256=sha(p)))
save('truth.csv',inputs)
