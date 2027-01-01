from pathlib import Path
import subprocess,os
os.chdir('/opt/tilewalk/ime-study-20261223/unified')
cmds=[['uname','-a'],['date'],['git','-C','/opt/faiss','rev-parse','HEAD'],['g++','--version'],['sha256sum','bench','queue.o','../native.o','truth','sift-7680/truth.ids','deep-7680/truth.ids']]
for c in cmds:subprocess.run(c,check=True)
for i in range(8,12):
    cp=Path(f'/sys/devices/system/cpu/cpu{i}/cpufreq')
    print(i,*[(cp/p).read_text().strip() for p in ['scaling_governor','scaling_cur_freq']])
for ds in ['sift','deep','turing']:
    path=Path('../generalization')/(ds+'-16')
    for f in ['train.csv','rows','rerank.fp16','graph.faiss','truth.ids','query.fvecs']:
        print(ds,f,(path/f).resolve(),(path/f).stat().st_size)
