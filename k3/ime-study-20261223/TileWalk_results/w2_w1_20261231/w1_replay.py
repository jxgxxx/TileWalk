"""Figure 8 replay on K3. Input files use little-endian integers, one visit per <IIQ>."""
from array import array
from collections import Counter
from hashlib import sha256
from pathlib import Path
import csv, json, struct, platform, sys, time

root=Path(__file__).resolve().parent
inputs=root/'W1/inputs'
expected={'sift':(1.765,1.869),'deep':(1.891,2.010),'turing':(3.975,4.347)}

def save(name,rows,expected_rows):
    assert len(rows)==expected_rows
    with (root/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)

def count_requests(data,first,degree):
    qs=set();counts=Counter()
    for q,v,mask in struct.iter_unpack('<IIQ',data):
        assert mask.bit_length()<=degree[v]
        qs.add(q)
        if mask:counts[v]+=mask.bit_count()
    assert qs==set(range(first,first+384))
    return counts

def train_prefixes(data,n):
    weights=array('I',[0])*n
    previous=-1
    limits=iter([256,512,1024,2048,4096]);limit=next(limits)
    for q,v,m in struct.iter_unpack('<IIQ',data):
        assert previous<=q<=previous+1 and q<4096
        if q==limit:
            yield limit,weights
            limit=next(limits)
        weights[v]+=m.bit_count()
        previous=q
    assert previous==4095 and limit==4096
    yield limit,weights

def order_for(trained,weights,degree):
    buckets=[array('I') for _ in range(max(degree)+1)]
    for v,d in enumerate(degree):
        if d and not weights[v]: buckets[d].append(v)
    order=array('I',trained)
    for bucket in reversed(buckets): order.extend(bucket)
    assert len(order)==len(degree)-degree.count(0)
    return order

def allocate(order,prices,positive_count,limit,minimum):
    widths=bytearray(len(prices));left=limit;kept=positive=0
    for i,v in enumerate(order):
        cost=prices[v]
        if cost>left:continue
        widths[v]=cost;kept+=1;left-=cost
        if i<positive_count: positive+=1
        if left<minimum:break
    return widths,limit-left,positive,kept-positive

def evaluate(ds,thresholds,replay,summary):
    def read(name): return (inputs/f'{ds}-{name}').read_bytes()
    conf=json.loads(read('manifest.json'))
    for file,h in conf['input_sha256'].items():assert sha256((inputs/file).read_bytes()).hexdigest()==h
    B=conf['B'];stride=conf['dim']+16;degree=read('degree.u8');n=len(degree);meta=4*(n+1)
    assert max(degree)<=32 and conf['efConstruction']==200 and conf['M']==16
    prices={'Wd':bytes((d+7)//8*8 for d in degree),'Cd':degree}
    random=memoryview(read('random42.ranking')).cast('I')
    assert len(random)==n
    tested=bytearray(n)
    for v in random:tested[v]=1
    assert all(tested)
    tests={int(k):count_requests(read(f'{k}.bin'),int(k),degree) for k in conf['test']}
    assert sorted(tests)==[4736,5760,6784,9344]
    totals={q:sum(counts.values()) for q,counts in tests.items()}
    assert all(conf['test'][str(q)]==E for q,E in totals.items())
    last_c=last_w=0
    for N,weights in train_prefixes(read('train.bin'),n):
        positive=[v for v in random if weights[v]]
        positive.sort(key=weights.__getitem__,reverse=True)
        count=len(positive)
        if N==2048:
            ref=memoryview(read('eligible.ranking')).cast('I')
            assert positive==ref[:count].tolist(),(ds,'seed order')
        ranking=order_for(positive,weights,degree)
        rows={tag:sum(price[v] for v in positive) for tag,price in prices.items()}
        lc=B+meta+256+stride*rows['Cd'];lw=B+meta+256+stride*rows['Wd']
        assert lc<=lw and lc>=last_c and lw>=last_w
        last_c,last_w=lc,lw
        if N==2048:assert abs(lc/B-expected[ds][0])<0.00055 and abs(lw/B-expected[ds][1])<0.00055
        thresholds.append(dict(dataset=ds,N=N,B_bytes=B,positive_lists=count,Cd_positive_rows=rows['Cd'],Wd_positive_rows=rows['Wd'],Lc_bytes=lc,Lw_bytes=lw,Lc_over_B=lc/B,Lw_over_B=lw/B))
        for mult in (2,4,6):
            cap=B*mult;limit=(cap-B-meta-256)//stride
            regime='below_Lc' if cap<lc else ('Lc_to_below_Lw' if cap<lw else 'at_or_above_Lw')
            fields=dict(dataset=ds,N=N,budget_B=mult,cap_bytes=cap,regime=regime)
            blocks={q:dict(**fields,first=q,last=q+383,E=totals[q]) for q in tests}
            for tag,price in prices.items():
                widths,used,pos,zero=allocate(ranking,price,count,limit,8 if tag=='Wd' else 1)
                actual=B+meta+128*(1+(used*stride+127)//128)
                assert actual<=cap and (pos==count)==(cap>=(lw if tag=='Wd' else lc))
                if N==2048 and mult==4:
                    assert sha256(widths).hexdigest()==conf['widths'][tag],(ds,tag,'widths mismatch')
                    print('verified',ds,tag,'original width digest',conf['widths'][tag],flush=True)
                for q,requests in tests.items():
                    seen=unseen=0
                    for v,c in requests.items():
                        if widths[v]:
                            if weights[v]:seen+=c
                            else:unseen+=c
                    assert 0<=seen+unseen<=totals[q]
                    stats=dict(index_bytes=actual,positive_lists=pos,zero_lists=zero,served_positive=seen,served_zero=unseen,coverage_pct=100*(seen+unseen)/totals[q])
                    blocks[q].update({tag+'_'+k:v for k,v in stats.items()})
            replay.extend(blocks.values())
            def total(k):return sum(r[k] for r in blocks.values())
            E=total('E');dp=total('Cd_served_positive')-total('Wd_served_positive');dz=total('Cd_served_zero')-total('Wd_served_zero')
            net=dp+dz;share=100*dp/net if net else 'NA'
            if cap>=lw:assert dp==0
            summary.append(dict(**fields,E=E,delta_positive=dp,delta_zero=dz,net_reads=net,gain_pp=100*net/E,positive_share_pct=share,
                                Wd_coverage_pct=100*(total('Wd_served_positive')+total('Wd_served_zero'))/E,
                                Cd_coverage_pct=100*(total('Cd_served_positive')+total('Cd_served_zero'))/E))
            if mult==4:print(time.ctime(),ds,N,'Lc,Lw',round(lc/B,5),round(lw/B,5),'delta+',dp,'delta0',dz,'share',share,'gain pp',100*net/E,flush=True)

def main():
    assert platform.machine()=='riscv64' and 'SpacemiT K3' in Path('/proc/device-tree/model').read_text() and sys.byteorder=='little'
    thresholds=[];replay=[];summary=[]
    for ds in expected:evaluate(ds,thresholds,replay,summary)
    save('W1_thresholds.csv',thresholds,15);save('W1_replay.csv',replay,180);save('W1_summary.csv',summary,45)
    print('PASS 15 thresholds, 180 blocks, 45 pooled groups')
if __name__=='__main__':main()
