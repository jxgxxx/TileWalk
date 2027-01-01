"""Replay measured K3 candidate requests at different capacities. No latency inference."""
import csv
import hashlib
import itertools
import struct
from array import array
from collections import Counter
from layouts import BASE, WORK, BLOCKS, get_lock, hw, check


def thresholds_and_coverage(ds):
    graph = ds + '-16'
    prefix = BASE / 'plan' / graph
    with (WORK / 'checks' / f'{ds}-plan.csv').open() as stream:
        layouts = {r['variant']: r for r in csv.DictReader(stream)}
    base = int(layouts['W']['base_bytes'])
    stride = hw.DATASETS[ds][0] + 16
    stats = memoryview(prefix.with_name(graph+'-vertices.bin').read_bytes()).cast('I')
    order = memoryview(prefix.with_name(graph+'-eligible.ranking').read_bytes()).cast('I')
    n = len(order)
    metadata = 4*(n+1)
    degree = bytes(stats[::4].tolist())
    eligible = stats[2::4]
    trained = array('I', (v for v in order if eligible[v]))
    by_degree = [array('I') for _ in range(max(degree)+1)]
    for v in range(n):
        if degree[v] and not eligible[v]:
            by_degree[degree[v]].append(v)
    strong = array('I', itertools.chain(trained,*reversed(by_degree)))
    check(len(strong) == n-degree.count(0), 'missing nonempty list')
    cost = {'W': bytes(((d+7)//8)*8 for d in degree), 'C':degree}
    def size(rows):
        return base + metadata + 128 * (1 + (rows * stride + 127)//128)
    thresholds = []
    for shape, prices in cost.items():
        rows = sum(prices[node] for node in trained)
        thresholds.append(dict(dataset=ds, layout=shape, base_bytes=base, positive_lists=len(trained),
                               positive_rows=rows, exact_bytes=size(rows),
                               required_limit_B=(base + metadata + 256 + rows*stride)/base,
                               full_index_B=size(sum(prices))/base))
    # The records in the C trace contain every expanded vertex and its eligible-slot mask,
    # independently of whether this query reached a replica at that vertex.
    requests = {}
    checks = {}
    for start in BLOCKS:
        data = WORK / 'trace' / f'{graph}-{start}-trace-C-4.bin'
        with (WORK / 'checks' / f'{ds}-{start}-traces.csv').open() as src:
            measured = {r['tag']:r for r in csv.DictReader(src)}
        per_vertex = Counter()
        per_query = set()
        for query,node,mask in struct.iter_unpack('<IIQ',data.read_bytes()):
            per_query.add(query)
            if mask:
                per_vertex[node] += mask.bit_count()
        check(per_query == set(range(start+128,start+512)), data, 'query set mismatch')
        check(sum(per_vertex.values()) == int(measured['C']['eligible_neighbors']),data,'eligible')
        requests[start] = per_vertex
        checks[start] = measured
    metrics = []
    for mult in (2,3,4,5,6):
        available = (base*(mult-1)-metadata-256)//stride
        for suffix,ranking in [('',order),('d',strong)]:
            for shape,prices in cost.items():
                left=available
                widths = bytearray(n)
                count = known = 0
                for node in ranking:
                    price = prices[node]
                    if price and price <= left:
                        left -= price
                        widths[node] = price
                        count += 1
                        known += int(eligible[node]>0)
                    if left < (8 if shape == 'W' else 1):
                        break
                tag = shape + suffix
                actual = size(available-left)
                check(actual <= mult*base,ds,mult,tag,'byte limit')
                if mult == 4:
                    check(hashlib.sha256(widths).hexdigest() == layouts[tag]['width_sha256'],ds,tag,'widths')
                for start,traffic in requests.items():
                    seen, unseen = 0,0
                    for v,requests_at_v in traffic.items():
                        if not widths[v]:
                            continue
                        if eligible[v]:
                            seen += requests_at_v
                        else:
                            unseen += requests_at_v
                    total = sum(traffic.values())
                    if mult==4:
                        check(seen+unseen == int(checks[start][tag]['locally_served_neighbors']),ds,start,tag,'served')
                    metrics.append(dict(dataset=ds,budget=mult,first=start+128,variant=tag,index_bytes=actual,
                                        count=count,positive_kept=known,zero_kept=count-known,candidates=total,
                                        served_positive=seen,served_zero=unseen,coverage_pct=100*(seen+unseen)/total,
                                        fetches_per_query=(total-seen-unseen)/384))
    return thresholds, metrics


def main():
    with get_lock():
        check((WORK/'COMPLETE').is_file(), 'incomplete timed experiment')
        thresholds,metrics = [],[]
        for ds in hw.DATASETS:
            ts,ms = thresholds_and_coverage(ds)
            thresholds.extend(ts)
            metrics.extend(ms)
            print(hw.utc_now(),ds,[round(r['required_limit_B'],4) for r in ts],flush=True)
        hw.save_csv(WORK/'thresholds.csv',thresholds)
        hw.save_csv(WORK/'coverage_replay.csv',metrics)
        print('COMPLETE',len(metrics),flush=True)


if __name__ == '__main__':
    main()