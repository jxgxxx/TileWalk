from queue_probe import *
with (bench.STUDY/'cpu8-layout.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    for method in METHODS:
        configs=[(112,x,2048,1) for x in range(0,512,16)]
        configs += [(112,2048,x,1) for x in range(0,256,16)]
        configs += [(ef,0,2048,1) for ef in range(96,133)]
        run('id-offset','sift',method,1,configs)
