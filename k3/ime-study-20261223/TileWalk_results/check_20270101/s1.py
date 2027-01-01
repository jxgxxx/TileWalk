from measure import c,cap,fw,out,base,record,load
from statistics import median
import fcntl,time
ladder=fw.ladder
ladder.OUT=out/'s1'
ladder.RAW=ladder.OUT/'raw'
ladder.RAW.mkdir(exist_ok=True,parents=True)
ref={r['variant']:r for r in load(base/'budget_ladder/runs.csv') if r['dataset']=='sift' and r['first']=='5760' and r['seed']=='17'}
rows=[]
with (c.study/'cpu8-layout.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    cap.SEEDS=(61,83,107,131,157)
    for i,seed in enumerate(cap.SEEDS,1):
        refs={('sift',5760,b,seed):ref[b+'10' if b!='row' else b] for b in ('rvv','ime','row')}
        for pos,tag in enumerate([('row','rvv15','ime15'),('ime15','rvv15','row'),('rvv15','ime15','row'),('row','ime15','rvv15'),('ime15','row','rvv15')][i-1]):
            r=ladder.run(c,cap.POINTS[0],tag,i,pos+1,refs)
            fw.check_fields(r,ref[tag],fw.REPEAT_FIELDS)
            rows.append(r);record('s1_runs.csv',rows)
            print(time.ctime(),seed,tag,r['ef'],round(r['qps'],2),flush=True)
    print('COMPLETE',flush=True)
