"""Paired K3 measurements with matched traces, seeds and reverse-order repeats."""
import csv
import json
from pathlib import Path
from statistics import median
from layouts import BASE, WORK, TAGS, BLOCKS, ORDERS, check, freeze, get_lock, hw


def input_plan(dataset):
    with (WORK / 'checks' / f'{dataset}-plan.csv').open() as src:
        data = {r['variant']:r for r in csv.DictReader(src)}
    check(set(data) == set(TAGS), dataset, 'missing layout')
    for tag, row in data.items():
        stem = WORK / 'plan' / f'{dataset}-16-4-{tag}'
        payload = stem.with_suffix('.payload')
        check(row['width_sha256'] == hw.sha256(stem.with_suffix('.widths')), dataset, tag, 'widths')
        check(str(payload.resolve()) == row['payload'] and int(row['payload_inode']) == payload.stat().st_ino
              and int(row['payload_mtime']) == payload.stat().st_mtime_ns, dataset, tag, 'payload')
    return data


def run_one(dataset, start, tag, task, rep, pos):
    label = f'{dataset}-{start}-{task}-{rep}-{pos}-{tag}'
    path, result = hw.benchmark(dataset, 4, tag, start, task, 419+rep, label, pos)
    check(hw.parse_rows(path, 'done') == [[task]], label, 'incomplete command')
    check(result['index_bytes'] <= 4*result['base_bytes'], label, 'over budget')
    check(result['variant'] == tag and result['position'] == pos, label, 'order mismatch')
    return path, result


def trace_group(dataset, start, plan):
    metrics = {}
    traces = {}
    for pos, tag in enumerate(TAGS):
        _, trace = run_one(dataset, start, tag, 'trace', 0, pos)
        ordered = sorted(trace['trace_rows'], key=lambda r: int(r[0]))
        check([int(row[0]) for row in ordered] == list(range(start+128, start+512)), dataset, tag, 'query ids')
        check(trace['index_bytes'] == int(plan[tag]['index_bytes']), dataset, tag, 'planned bytes')
        signature = hw.trace_signature(ordered)
        signature.update(index_bytes=trace['index_bytes'], width_hash=trace['width_hash'],
                         payload_sha256=trace['payload_sha256'], truth_sha256=trace['truth_file_sha256'])
        total = signature['eligible_neighbors']
        local = signature['locally_served_neighbors']
        signature.update(coverage_pct=100*local/total, fetch_per_query=(total-local)/384,
                         rows_per_query=signature['matrix_rows']/384)
        metrics[tag] = signature
        traces[tag] = ordered
        check(all(a[:6] == b[:6] and a[9] == b[9] for a,b in zip(ordered,traces['W'])),
              dataset, start, tag, 'path, candidates, distance count, answers or hits changed')
    for suffix in ['', 'd']:
        check(traces['W'+suffix] == traces['S'+suffix], dataset, suffix, 'spacing changed work')
    check(len({m['truth_sha256'] for m in metrics.values()}) == 1, dataset, 'truth')
    hw.save_csv(WORK / 'checks' / f'{dataset}-{start}-traces.csv',
                [dict(dataset=dataset, first=start+128, tag=t, **metrics[t]) for t in TAGS])
    answers = {r[0]:(r[1],r[9]) for r in traces['W']}
    return metrics, answers


def timed(dataset, start, tag, rep, pos, trace, answers):
    path, row = run_one(dataset, start, tag, 'time', rep, pos)
    check(row['cpu'] == 8 and row['queue_address_begin'] % 16384 == 0
          and row['queue_address_end'] - row['queue_address_begin'] == 4096, path, 'cpu or queue')
    check(all(row[k] == trace[k] for k in ['width_hash', 'payload_sha256','index_bytes','recall_at_10_pct']),
          path, 'trace mismatch')
    check(row['truth_file_sha256'] == trace['truth_sha256'], path, 'truth')
    seen = set()
    for sample, query, ns, answer, hits in hw.parse_rows(path,'lat'):
        check((answer,hits) == answers[query] and int(ns) > 0 and sample in ['0','1','2'], path, query)
        seen.add((sample,query))
    check(len(seen) == 1152, path, 'duplicate samples')
    selected = ['seed','pid','cpu','rss_kib','width_hash','queue_address_begin','queue_address_end',
                'batch_hashes','query_order_hashes','qps','p95_us','median_batch_ns','wall_seconds']
    report = dict(dataset=dataset, first=start+128, round=rep, position=pos, variant=tag,
                  mean_us=row['median_batch_ns']/384000, raw=path.name, **trace)
    report.update({key:row[key] for key in selected})
    return report


def contrast(group, left, right):
    a,b = group[left],group[right]
    return dict(dataset=a['dataset'],first=a['first'],round=a['round'],baseline=left,variant=right,
                gain=100*(b['qps']/a['qps']-1),drop=100*(1-b['p95_us']/a['p95_us']),
                saved_us=a['mean_us']-b['mean_us'],coverage_pp=b['coverage_pct']-a['coverage_pct'],
                avoided_fetches=a['fetch_per_query']-b['fetch_per_query'],extra_rows=b['rows_per_query']-a['rows_per_query'])


def summarize(pairs):
    summary = []
    for key in dict.fromkeys((r['dataset'], r['baseline'], r['variant']) for r in pairs):
        rows = [r for r in pairs if (r['dataset'],r['baseline'],r['variant']) == key]
        gains = [r['gain'] for r in rows]
        drops = [r['drop'] for r in rows]
        summary.append(dict(dataset=key[0],baseline=key[1],variant=key[2],rounds=len(rows),
                            query_count=384*len({r['first'] for r in rows}),median_gain=median(gains),
                            min_gain=min(gains),max_gain=max(gains),wins=sum(g>0 for g in gains),
                            median_p95_drop=median(drops),p95_wins=sum(d>0 for d in drops),
                            median_saved_us=median(r['saved_us'] for r in rows),
                            median_coverage_pp=median(r['coverage_pp'] for r in rows)))
    hw.save_csv(WORK / 'summary.csv', summary)


def main():
    with get_lock():
        check((WORK / 'PREPARED').is_file(), 'preparation did not finish')
        config = json.loads((WORK / 'design.json').read_text())
        check(all(hw.sha256(Path(path))==sha for path,sha in config['files'].items()), 'source changed')
        freeze(WORK / 'timing.sha256', hw.sha256(Path(__file__)).encode())
        tests = [('W','C'),('Wd','Cd'),('W','Wd'),('C','Cd'),('W','S'),('S','C'),('Wd','Sd'),('Sd','Cd')]
        runs, pairs = [], []
        for dataset in hw.DATASETS:
            plan = input_plan(dataset)
            for block,(start,order) in enumerate(zip(BLOCKS,ORDERS)):
                print(hw.utc_now(), 'checking', dataset, start+128, flush=True)
                metrics, answers = trace_group(dataset,start,plan)
                for side, tags in enumerate([order, order[::-1]]):
                    rep = 2*block+side
                    group = {t:timed(dataset,start,t,rep,pos,metrics[t],answers) for pos,t in enumerate(tags)}
                    for field in ['batch_hashes','query_order_hashes','recall_at_10_pct']:
                        check(len({r[field] for r in group.values()}) == 1,dataset,rep,field)
                    check(len({r['pid'] for r in group.values()}) == 6, 'independent processes')
                    runs.extend(group.values())
                    changes = [contrast(group,a,b) for a,b in tests]
                    pairs.extend(changes)
                    hw.save_csv(WORK / 'runs.csv',runs)
                    hw.save_csv(WORK / 'pairs.csv',pairs)
                    summarize(pairs)
                    print(hw.utc_now(),dataset, start+128, 'round',rep,'of 0-5',
                          'C/W, Cd/Wd, Wd/W, Cd/C (%):', [round(x['gain'],3) for x in changes[:4]],flush=True)
        check(len(runs)==108, len(runs))
        (WORK / 'COMPLETE').write_text(hw.utc_now())
        print('COMPLETE',hw.utc_now(),flush=True)


if __name__ == '__main__':
    main()