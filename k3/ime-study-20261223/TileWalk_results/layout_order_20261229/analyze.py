"""Audit local copies of K3 raw records and compute paired statistics. No benchmarking."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from equal_cap import read_process, require, save_csv

ROOT = Path(__file__).resolve().parent
DATASETS = ('sift', 'deep', 'turing')
BLOCKS = (3584, 3200, 4736, 5760, 6784, 9344)
POINTS = (('sift', 5760), ('sift', 6784), ('deep', 5760), ('deep', 6784), ('turing', 9344))


def read(path, size):
    with path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == size, path, 'expected', size, 'got', len(rows))
    return rows


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def equal(actual, expected, *details):
    require(math.isclose(float(actual), float(expected), rel_tol=1e-12), *details, actual, expected)


def verify_full_index_timing(folder, row):
    path = folder / 'raw' / row['raw']
    first = int(row['first'])
    per_query = defaultdict(list)
    answers, traces, batch = {}, {}, []
    with path.open() as stream:
        for r in csv.DictReader(stream):
            q = int(r['query_id'])
            if r['kind'] == 'throughput':
                batch.append(int(r['total_ns']))
            elif r['kind'] == 'latency':
                answer = r['answer_hash'], int(r['hits'])
                require(answers.setdefault(q, answer) == answer, path, q)
                per_query[q].append(int(r['total_ns']))
            elif r['kind'] == 'diagnostic':
                require(q not in traces and answers[q][0] == r['answer_hash'], path, q)
                traces[q] = tuple(r[k] for k in ('trace_hash', 'nhops', 'ndis', 'candidates'))
    require(len(batch) == 3 and set(answers) == set(traces) == set(range(first, first+384)), path)
    require(all(len(v) == 6 and min(v) > 0 for v in per_query.values()), path)
    equal(row['qps'], 384e9 / median(batch), path)
    equal(row['mean_us'], median(batch) / 384000, path)
    equal(row['p95_us'], sorted(map(median, per_query.values()))[364] / 1000, path)
    equal(row['recall_pct'], sum(a[1] for a in answers.values()) / 38.4, path)
    return answers, traces


def verify_layout_timing(folder, row):
    path = folder / 'raw' / row['raw']
    first = int(row['first'])
    variant = row['variant']
    data = defaultdict(list)
    with path.open() as stream:
        for kind, *fields in csv.reader(stream):
            data[kind].append(fields)
    meta, = data['meta']
    require(data['done'] == [['time']] and meta[1] == '8' and meta[3] == row['index_bytes'], path)
    require(meta[9] == row['width_hash'] and int(meta[3]) <= 4*int(meta[2]), path)
    require(int(meta[7]) % 16384 == 0 and int(meta[8]) - int(meta[7]) == 4096, path)
    if folder == ROOT:
        ref, = (folder / 'raw').glob(f"{row['dataset']}-{first-128}-trace-*-{variant}.csv")
        with ref.open() as f:
            trace = [v for name, *v in csv.reader(f) if name == 'trace']
    else:
        require(data['prefetch'] == [[variant[-1]]], path, 'prefetch setting')
        trace = data['trace']
    require([int(x[0]) for x in trace] == list(range(first, first+384)), path, 'query ids')
    latency = {}
    for rep, q, ns, ans, hits in data['lat']:
        require((rep, q) not in latency and int(ns) > 0, path, rep, q)
        t = trace[int(q)-first]
        require((t[0], t[1], t[9]) == (q, ans, hits), path, 'timed answer', q)
        latency[rep, q] = int(ns)
    require(len(latency) == 1152 and len(data['batch']) == 3, path)
    times = [median(latency[str(j), t[0]] for j in range(3)) for t in trace]
    equal(row['qps'], 384e9 / median(int(t[1]) for t in data['batch']), path)
    equal(row['mean_us'], median(int(t[1]) for t in data['batch']) / 384000, path)
    equal(row['p95_us'], sorted(times)[364] / 1000, path)
    equal(row['recall_at_10_pct'], sum(int(t[9]) for t in trace) / 38.4, path)
    for key, column in [('eligible_neighbors', 5), ('locally_served_neighbors', 6), ('matrix_rows', 7)]:
        equal(row[key], sum(int(t[column]) for t in trace), path)
    return [t[:6] + [t[9]] for t in trace], times


def verify_external(folder, row):
    path = folder / 'raw' / row['raw']
    point = (row['dataset'], int(row['first'])-128, row['encoding'], int(row['rerank']),
             int(row['ef']), int(row['hits']))
    record = read_process(path, point, row['backend'], int(row['cap_bytes']), int(row['trial']), int(row['position']))
    for field, val in record.items():
        require(str(val) == row[field], path, field, val, row[field])
    target = 95 if row['dataset'] == 'turing' else 96
    require(float(row['recall_pct']) >= target, path, 'recall')
    if row['backend'] in ('rvv', 'ime'):
        require(0 <= int(row['cap_bytes']) - int(row['index_bytes']) < 8192, path, 'budget unused')
    if folder.name in ('budget_ladder', 'tight_order'):
        ratio = 15 if '15' in row['variant'] else 10
        require(int(row['cap_bytes']) == int(row['faiss_bytes'])*ratio//10, path)


def audit(folder, count):
    require((folder / 'COMPLETE').is_file(), folder, 'missing completion marker')
    rows = read(folder / 'runs.csv', count)
    require(len({r['raw'] for r in rows}) == count, folder, 'duplicate files')
    groups = defaultdict(dict)
    original, fixed, times, stable = {}, {}, {}, {}
    for r in rows:
        ds, first, seed = r['dataset'], int(r['first']), int(r['seed'])
        key = ds, first
        label = r.get('variant') or r['backend']
        path = folder / 'raw' / r['raw']
        if 'raw_sha256' in r:
            require(sha(path) == r['raw_sha256'], path, 'digest')
        require(label not in groups[ds, first, seed], path, 'duplicate trial')
        groups[ds, first, seed][label] = r
        if folder == ROOT or folder.name == 'expanded':
            trace, elapsed = verify_layout_timing(folder, r)
            require(original.setdefault(key, trace) == trace, path, 'search changed')
            if folder.name == 'expanded':
                require((ds, first, label) not in times, path, 'duplicate query timing block')
                times[ds, first, label] = elapsed
        elif folder.name in ('physical', 'strong32'):
            ans, trace = verify_full_index_timing(folder, r)
            require(original.setdefault(key, ans) == ans, path, 'answer mismatch')
            identity = (ds, first, label.startswith('physical'))
            require(fixed.setdefault(identity, trace) == trace, path, 'trace within numbering')
        else:
            verify_external(folder, r)
            signature = tuple(r[k] for k in ('membership', 'local_digest', 'matrix_rows', 'index_bytes'))
            require(stable.setdefault((key, label), signature) == signature, path, 'unstable membership')
            if r['backend'] in ('row', 'rvv', 'ime'):
                search = r['answer_digest'], r['trace_digest'], r['hits'], r['eligible']
                require(original.setdefault(key, search) == search, path, 'unequal traversal')
                if r['backend'] != 'row':
                    require(fixed.setdefault((key, r['cap_bytes'], label.endswith('15d')), signature[:2]+signature[3:]) ==
                            signature[:2]+signature[3:], path, 'replica difference')
    if folder.name == 'physical':
        for ds, first in POINTS[:4]:
            ref = fixed[ds, first, False]
            permuted = fixed[ds, first, True]
            changes = sum(ref[q] != permuted[q] for q in ref)
            require(all(int(r['changed_traces']) == changes and int(r['changed_answers']) == 0 for r in rows
                        if r['dataset'] == ds and int(r['first']) == first and r['variant'].startswith('physical')), ds, first)
            print('Changed traces at unchanged answers:', ds, first, changes)
    print('Audited', folder.name, count, 'records')
    return groups, times


def compare(name, ds, block, trials, left, right):
    a = [t[left] for t in trials]
    b = [t[right] for t in trials]
    qps = [100*(float(y['qps'])/float(x['qps'])-1) for x,y in zip(a,b)]
    tail = [100*(1-float(y['p95_us'])/float(x['p95_us'])) for x,y in zip(a,b)]
    row = dict(study=name, dataset=ds, first=block, baseline=left, variant=right, pairs=len(trials),
               unique_queries=384*len({r['first'] for r in a}),
               qps_gain_pct=median(qps), qps_min=min(qps), qps_max=max(qps), qps_wins=sum(v>0 for v in qps),
               p95_drop_pct=median(tail), p95_min=min(tail), p95_max=max(tail), p95_wins=sum(v>0 for v in tail))
    for side, records in [('baseline', a), ('variant', b)]:
        for field in ('qps', 'p95_us', 'index_bytes'):
            row[side+'_'+field] = median(float(r[field]) for r in records)
        row[side+'_recall_pct'] = median(float(r.get('recall_pct') or r['recall_at_10_pct']) for r in records)
    return row


def group_pairs(name, groups, points, count, contrasts):
    for ds, first in points:
        trials = [g for (d, f, _), g in groups.items() if d == ds and (first is None or first == f)]
        require(len(trials) == count, name, ds, first, count)
        for left, right in contrasts:
            yield compare(name, ds, first or 'pooled_blocks', trials, left, right)


def attribution(layout, strong, physical):
    def time_us(group, name):
        return float(group[name]['mean_us'])
    for ds in DATASETS:
        trials = [g for (d, _, _),g in layout.items() if ds == d]
        for suffix in ['', 'd']:
            fraction = []
            for g in trials:
                w, s, c = (time_us(g, name+suffix) for name in ('W','S','C'))
                fraction.append(100*(s-c)/(w-c))
            print('Coverage step share (paired median)', ds, 'C'+suffix, round(median(fraction), 3))
    for ds, first in POINTS[:4]:
        normal = [g for (d, f, _),g in strong.items() if (d,f) == (ds,first)]
        for base in ('single','prefetch'):
            a, b, c = (median(time_us(g, name) for g in normal) for name in (base,'fullrvv','fullime'))
            print('Locality share of median times', ds, first, base, round(100*(a-b)/(a-c), 3))
        reordered = [g for (d,f,_),g in physical.items() if (d,f) == (ds,first)]
        closed = []
        for g in reordered:
            a, b, c = (time_us(g, name) for name in ('single','physical_prefetch','fullrvv'))
            closed.append(100*(a-b)/(a-c))
        print('Reorder + prefetch, closed gap to RVV', ds, first, round(median(closed), 3))


def coverage_checks(groups):
    replay = read(ROOT / 'coverage_replay.csv', 180)
    index = {(d, f, tag):r for (d,f,_),g in groups.items() for tag,r in g.items()}
    for r in replay:
        if r['budget'] != '4':
            continue
        ref = index[r['dataset'], int(r['first']), r['variant']]
        require(r['index_bytes'] == ref['index_bytes'] and r['candidates'] == ref['eligible_neighbors'], '4B mismatch')
        equal(r['coverage_pct'], ref['coverage_pct'], r['dataset'], r['variant'])
    for ds in DATASETS:
        for tag in ('W','C','Wd','Cd'):
            rows = [r for r in replay if r['budget']=='4' and r['dataset']==ds and r['variant']==tag]
            require(len(rows)==3, 'replay', ds, tag)
            served = sum(int(r['served_positive'])+int(r['served_zero']) for r in rows)
            print(ds, tag, rows[0]['count'], '3-block coverage', round(100*served/sum(int(r['candidates']) for r in rows), 4))


def verify_auxiliary():
    offline = ROOT/'offline'
    require(sha(offline/'summary.csv') == (offline/'DONE').read_text(), 'offline hash')
    for row in read(offline/'summary.csv', 6):
        require(row['widths_match'] == row['payload_match'] == '1' and int(row['query_count']) == 2048, 'preparation')
        phases = ('degree_ns', 'train_ns', 'accumulate_ns', 'sort_ns', 'tie_ns', 'admit_ns', 'pack_ns')
        require(abs(sum(int(row[k]) for k in phases)-int(row['offline_ns'])) <= 5, 'preparation time')
    hardware = ROOT/'hardware'
    hashes = json.loads((hardware/'COMPLETE').read_text())
    for name in ('raw.csv','summary.csv','environment.json','hw_profile.cpp'):
        require(sha(hardware/name) == hashes[name], 'hardware', name)
    samples = read(hardware/'raw.csv',35)
    print('Hardware sample settings', {(r['before_khz'], r['after_khz'], r['vlen_bytes']) for r in samples})


def aggregate_six(groups, times, initial):
    folder = ROOT / 'expanded'
    stamp = json.loads((folder/'PREPARED').read_text())
    require(sha(folder/'queries.csv') == stamp['queries'], 'query manifest')
    splits = read(folder / 'queries.csv', 18)
    require({(r['dataset'],int(r['first'])) for r in splits} == {(d,k) for d in DATASETS for k in BLOCKS}, 'splits')
    for r in splits:
        require((r['unique'],r['overlap_previous'],r['overlap_training']) == ('384','0','0'), 'overlap')
        require(int(r['last']) - int(r['first']) == 383, 'range')
    results = []
    for ds in DATASETS:
        for tag in ('Wd0','Cd0','Wd1','Cd1'):
            original = {g[tag[:2]]['width_hash'] for (d,_,_),g in initial.items() if d == ds}
            rows = [g[tag] for (d,_,_),g in groups.items() if d == ds]
            require(len(rows) == 6 and len(original) == 1 and {r['width_hash'] for r in rows} == original, ds,tag)
            latencies = sorted(x for f in BLOCKS for x in times[ds,f,tag])
            count = len(latencies)
            require(count == 2304, 'pooled size')
            eligible = sum(int(r['eligible_neighbors']) for r in rows)
            local = sum(int(r['locally_served_neighbors']) for r in rows)
            matrix = sum(int(r['matrix_rows']) for r in rows)
            recall = sum(float(r['recall_at_10_pct']) for r in rows) / len(rows)
            results.append(dict(dataset=ds, variant=tag, queries=count, recall_pct=recall,
                                index_bytes=rows[0]['index_bytes'], coverage_pct=100*local/eligible,
                                scattered_reads_per_query=(eligible-local)/count, matrix_rows_per_query=matrix/count,
                                pooled_qps=count/sum(384/float(r['qps']) for r in rows),
                                pooled_p95_us=latencies[math.ceil(.95*count)-1]/1000))
    save_csv(ROOT / 'six_blocks.csv', results)
    # Follow the paper's within-block quartiles. Here the comparison is Whole
    # vs Compact with degree ties, not the prior Same vs Compact experiment.
    quartiles = []
    stratified = []
    for (ds, first, seed), group in groups.items():
        for flag in ('0', '1'):
            visits = {}
            for tag in ('Wd'+flag, 'Cd'+flag):
                with (folder / 'raw' / group[tag]['raw']).open() as f:
                    visits[tag] = [list(map(int, v)) for kind,*v in csv.reader(f) if kind == 'trace']
            effects = []
            for i, (w,c) in enumerate(zip(visits['Wd'+flag],visits['Cd'+flag],strict=True)):
                require(w[0] == c[0] == first+i and w[5] == c[5] > 0, ds, first, 'matched query')
                before = times[ds,first,'Wd'+flag][i]
                after = times[ds,first,'Cd'+flag][i]
                effects.append((100*(c[6]-w[6])/w[5], w[0], (before-after)/1000, 100*(1-after/before), w[5]))
            # Check whether the low/high contrast survives grouping by search work.
            by_work = sorted(effects, key=lambda x: (x[4],x[1]))
            for i in range(4):
                part = sorted(by_work[i*96:(i+1)*96])
                low, high = part[:24], part[-24:]
                stratified.append(dict(dataset=ds, first=first, prefetch=flag, work_quartile=i+1,
                                       min_candidates=min(x[4] for x in part), max_candidates=max(x[4] for x in part),
                                       low_gain_latency_drop_pct=median(x[3] for x in low),
                                       high_gain_latency_drop_pct=median(x[3] for x in high)))
            effects.sort()
            for i in range(4):
                part = effects[i*96:(i+1)*96]
                quartiles.append(dict(dataset=ds,first=first,seed=seed,prefetch=flag,quartile=i+1,queries=len(part),
                                      coverage_delta_pp=median(x[0] for x in part),
                                      latency_saved_us=median(x[2] for x in part),
                                      latency_drop_pct=median(x[3] for x in part)))
    save_csv(ROOT / 'query_quartiles.csv', quartiles)
    save_csv(ROOT / 'work_strata.csv', stratified)


def verify_budget_membership():
    folder = ROOT / 'tight_members'
    limits = {r['dataset']: r for r in read(folder / 'thresholds.csv', 3)}
    members = {(r['dataset'], float(r['factor_F']), r['variant']): r
               for r in read(folder / 'summary.csv', 12)}
    for ds in DATASETS:
        spec = limits[ds]
        threshold = (int(spec['base_bytes']) + 4 * (int(spec['n']) + 1) + 256
                     + int(spec['positive_rows']) * int(spec['stride']))
        require(threshold == int(spec['required_limit_bytes']), ds, 'membership threshold')
        equal(spec['required_limit_F'], threshold / int(spec['fp32_bytes']), ds)
        for factor in (1.0, 1.5):
            before, after = (members[ds, factor, tag] for tag in ('C', 'Cd'))
            same = before['width_sha256'] == after['width_sha256']
            for m in (before, after):
                cap = int(spec['fp32_bytes']) * int(10 * factor) // 10
                require(int(m['cap_bytes']) == cap and int(m['index_bytes']) + int(m['unused_bytes']) == cap,
                        ds, factor, 'allocated bytes')
                require(int(m['same_members']) == int(same) and m['positive'] == before['positive'], ds, factor)
                require((m['positive'] == spec['all_positive']) == (cap >= threshold), ds, 'threshold crossing')
                require(int(m['positive']) + int(m['zero']) == int(m['packed_nodes']), ds, factor, 'membership')
                require(int(m['shared_members']) + int(m['unique_members']) == int(m['packed_nodes']), ds, factor)
            print('Tight cap', ds, factor, 'unused bytes', before['unused_bytes'], after['unused_bytes'],
                  'same members', same)
    reference = {}
    for name, count in (('budget_ladder', 90), ('tight_order', 60)):
        for r in read(ROOT / name / 'runs.csv', count):
            ds = r['dataset']
            require(r['faiss_bytes'] == limits[ds]['fp32_bytes'], name, ds, 'reference index')
            key = ds, r['first'], r['seed'], r['variant'].removesuffix('d')
            if name == 'budget_ladder':
                reference[key] = r
            else:
                for field in ('trace_digest', 'answer_digest', 'eligible', 'hits', 'ef', 'base_bytes', 'cap_bytes'):
                    require(r[field] == reference[key][field], name, key, field, 'different search')
                if not r['variant'].endswith('d'):
                    for field in ('membership', 'index_bytes', 'served', 'local_digest', 'matrix_rows'):
                        require(r[field] == reference[key][field], name, key, field, 'different replica work')
            if r['backend'] == 'faiss':
                require(r['index_bytes'] == r['faiss_bytes'], name, ds)
                continue
            require(r['base_bytes'] == limits[ds]['base_bytes'], name, ds, 'single copy')
            equal(r['coverage_pct'], 100 * int(r['served']) / int(r['eligible']), name, ds)
            if r['backend'] == 'row':
                continue
            tag = r['variant']
            expected = members[ds, 1.5 if '15' in tag else 1.0, 'Cd' if tag.endswith('d') else 'C']
            for field in ('index_bytes', 'cap_bytes', 'membership', 'packed_nodes'):
                require(r[field] == expected[field], name, r['raw'], field, 'disagrees with admission plan')


def main():
    verify_auxiliary()
    required_studies = ('expanded', 'budget_ladder', 'tight_members', 'tight_order')
    ready = all((ROOT / name / 'COMPLETE').is_file() for name in required_studies)
    layout, _ = audit(ROOT, 108)
    strong, _ = audit(ROOT/'strong32', 88)
    physical, _ = audit(ROOT/'physical', 48)
    coverage_checks(layout)
    attribution(layout, strong, physical)
    pooled = [(d,None) for d in DATASETS]
    result = list(group_pairs('layout',layout,pooled,6,[('W','C'),('Wd','Cd'),('C','Cd'),('W','Wd'),('W','Cd'),
                                                       ('Wd','Sd'),('Sd','Cd'),('W','S'),('S','C')]))
    full = [('single','prefetch'),('prefetch','fullrvv'),('prefetch','fullime'),('fullrvv','fullime')]
    result.extend(group_pairs('strong32',strong,POINTS[:4],3,full+[('single','bfs')]))
    result.extend(group_pairs('physical',physical,POINTS[:4],2,full+[
        ('single','physical'),('single','physical_prefetch'),('physical','physical_prefetch'),
        ('prefetch','physical_prefetch'),('physical_prefetch','fullrvv'),('physical_prefetch','fullime')]))
    for name, count, reps in [('equal_cap',72,3),('cap_prefetch',60,2),('budget_ladder',90,3),('tight_order',60,3)]:
        folder = ROOT / name
        if name in ('budget_ladder','tight_order') and not (folder/'COMPLETE').exists():
            print('Waiting for', name)
            continue
        groups, _ = audit(folder, count)
        pairs = read(folder/'summary.csv', {'equal_cap':33,'cap_prefetch':45,'budget_ladder':55,'tight_order':32}[name])
        for entry in pairs:
            key = entry['dataset'], int(entry['first'])
            expected, = group_pairs(name,groups,[key],reps,[(entry['baseline'],entry['variant'])])
            for col in ('qps_gain_pct','p95_drop_pct','qps_wins','p95_wins'):
                equal(entry[col], expected[col], name, key, col)
            result.append(expected)
    if (ROOT/'expanded/COMPLETE').is_file():
        groups, times = audit(ROOT/'expanded',72)
        aggregate_six(groups,times,layout)
        result.extend(group_pairs('expanded',groups,pooled,6,[('Wd0','Cd0'),('Wd1','Cd1'),('Wd0','Wd1'),('Cd0','Cd1')]))
    else:
        print('Waiting for expanded')
    if ready:
        verify_budget_membership()
        require(len(result) == 264, 'unexpected contrast count')
        save_csv(ROOT/'paired_results.csv',result)
        print('Complete', len(result), 'contrasts')


if __name__ == '__main__':
    main()
