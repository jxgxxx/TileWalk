from queue_native import *

with (bench.STUDY/'cpu8-layout.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    for seed in (1,2,3):
        for ds,low,high in [('sift',64,112),('deep',80,104)]:
            for m in METHODS if seed%2 else METHODS[::-1]:
                a=high+1000
                b=high+5000
                pair=[a,b,a] if seed%2 else [b,a,b]
                seq=[low+1000,*pair] if seed%2 else [*pair,low+1000]
                measure('confirm',ds,m,seed,seq)
    for ds,low,high in [('sift',64,112),('deep',80,104)]:
        for m in (*METHODS,'faiss_fp32'):
            for direction in ('up','down'):
                widths=[low,high] if direction=='up' else [high,low]
                measure('order-'+direction,ds,m,1,widths+[1000+v for v in widths])
