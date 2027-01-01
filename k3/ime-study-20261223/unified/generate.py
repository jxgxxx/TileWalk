from pathlib import Path
import os
os.chdir('/opt/tilewalk/ime-study-20261223/unified')
source=Path('../generalization')
def change(text,key,new):
    assert text.count(key)==1,key
    return text.replace(key,new)
cpp=(source/'trial.cpp').read_text()
for key in ['unsigned char arena','size_t bytes=0','int mode=0','uintptr_t last','size_t changed']:
    cpp=change(cpp,key,'thread_local '+key)
cpp='#include <thread>\n#include <barrier>\n#include <fcntl.h>\n#include "query_perf.h"\n'+cpp
cpp=change(cpp,'#include "timed.inc"','#include "unified.inc"')
Path('trial.cpp').write_text(cpp)
Path('replay_prepare.cpp').write_text(change((source/'replay_prepare.cpp').read_text(),'kMaxNeighbors = 64;', 'kMaxNeighbors = 32;'))
k=(source/'trial.inc').read_text()
k=change(k,'    const int8_t* record(uint32_t id) const {','    const uint64_t* shared_rows=nullptr;\n    const int8_t* record(uint32_t id) const {')
k=change(k,'reinterpret_cast<const int8_t*>(inline_data.data())','reinterpret_cast<const int8_t*>(shared_rows ? shared_rows : inline_data.data())')
k=change(k,'if(trace) served+=count;', '''if(trace){
                served+=count;
                if(!active_layout->vector) matrix_rows+=8*(1+slots[count-1]/8);
            }''')
k=change(k,'padded,query.scales[0],query.norms[0],distances);\n            if(trace) for(size_t i=0;i<count;++i) record_score(ids[i],distances[i]);\n            return;\n        }\n        if (pair_mode)', '''padded,query.scales[0],query.norms[0],distances,profile ? &phase : nullptr);
            if(trace) for(size_t i=0;i<count;++i) record_score(ids[i],distances[i]);
            return;
        }
        if (pair_mode)''')
Path('trial.inc').write_text(k)
h=(source/'options.h').read_text().replace('size_t eligible=0,served=0;', 'thread_local size_t eligible=0,served=0,matrix_rows=0;')
h=change(h,'double qn,float* out) const {\n        size_t w=', 'double qn,float* out,Times* phase) const {\n        const double start=phase ? ns() : 0;\n        size_t w=')
h=change(h,'            if(vector){\n                const int8_t* rows[32];\n                for(size_t i=0;i<count;', '''            const int8_t* rows[32];
            if(vector){
                for(size_t i=0;i<count;''')
h=change(h,'                rvv_scores(q,rows,count,dim,dots,true);','''            }
            const double ready=phase ? ns() : 0;
            if(vector){
                rvv_scores(q,rows,count,dim,dots,true);''')
h=change(h,'            recover_vector(metadata,dots,slots,count,qs,qn,out,vector,w,w);','''            const double done=phase ? ns() : 0;
            recover_vector(metadata,dots,slots,count,qs,qn,out,vector,w,w);
            if(phase){
                phase->prep+=ready-start;
                phase->score+=done-ready;
                phase->restore+=ns()-done;
            }''')
Path('options.h').write_text(h)
print(k[ k.index('struct Times'):k.index('struct Times')+470])
print(k[k.index('struct Tiles'):k.index('struct Tiles')+700])
