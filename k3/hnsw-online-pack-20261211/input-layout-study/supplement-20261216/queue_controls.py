from queue_native import *

with (bench.STUDY/'cpu8-layout.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    for seed in (1,2,3):
        for ds,low,high in [('sift',64,112),('deep',80,104)]:
            widths=[1000+low,1000+high]
            if seed==2: widths.reverse()
            paths=['faiss_fp32','budget-total2-candidates@20','vector:budget-total2-candidates@20']
            for m in paths if seed%2 else paths[::-1]:
                measure('budget',ds,m,seed,widths)
    for ds,high in [('sift',112),('deep',104)]:
        for m in METHODS:
            measure('holdout',ds,m,1,[1000+high,1000+high+1000*((512-4*high)//16),1000+high],5632)
