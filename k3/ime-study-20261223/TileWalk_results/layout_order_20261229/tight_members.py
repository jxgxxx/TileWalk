"""Prepare and audit Table 4 compact membership on K3 with python3 -B tight_members.py.

The original C inputs remain in external/. Cd has a full order.bin in each
WORK/tight_members/{dataset}-{start} directory. All other serving inputs are
read-only references to the external assets. No index builds or query runs.
"""
from array import array
import csv
import hashlib
import io
import sys

sys.dont_write_bytecode = True
import equal_cap as cap
from layouts import BASE, WORK, check, freeze, get_lock, hw

OUT = WORK / 'tight_members'


def store(path, data):
    check(not path.is_symlink() and not path.with_suffix(path.suffix + '.new').is_symlink(),
          'will not write through a symlink', path)
    freeze(path, data)


def write_table(path, rows):
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    store(path, buffer.getvalue().encode())


def audit_order(ds, points, n):
    prefix = BASE / 'plan' / f'{ds}-16-eligible.ranking'
    original = memoryview(prefix.read_bytes()).cast('I')
    stats = memoryview((BASE / 'plan' / f'{ds}-16-vertices.bin').read_bytes()).cast('I')
    check(len(original) == n and len(stats) == 4 * n, ds, 'vertex count')
    for _, start, *_ in points:
        path = cap.EXTERNAL / f'{ds}-{start}' / 'order.bin'
        check(path.read_bytes() == original.cast('B'), ds, start, 'external order differs from eligible ranking')

    degree = bytes(stats[::4].tolist())
    weight = stats[2::4]
    seen = bytearray(n)
    previous = 1 << 32
    positive_count = positive_rows = 0
    for node in original:
        if node >= n or seen[node] or degree[node] > 32 or weight[node] > previous:
            raise ValueError((ds, 'invalid permutation or non-descending score order', node))
        seen[node] = 1
        previous = weight[node]
        if previous:
            check(degree[node] > 0, ds, node, 'positive score with no neighbors')
            positive_count += 1
            positive_rows += degree[node]

    # Ascending vertex IDs within each descending degree bucket. Include degree
    # zero to keep the external probe's exact n-entry uint32 input contract.
    zero_buckets = [array('I') for _ in range(33)]
    for node in range(n):
        if not weight[node]:
            zero_buckets[degree[node]].append(node)
    revised = array('I')
    revised.frombytes(original[:positive_count].cast('B'))
    for bucket in reversed(zero_buckets):
        revised.extend(bucket)
    check(len(revised) == n and memoryview(revised)[:positive_count] == original[:positive_count],
          ds, 'changed positive prefix')
    return degree, weight, {'C': original, 'Cd': revised}, positive_count, positive_rows


def admit(degree, weight, order, base, stride, limit):
    directory = 4 * (len(degree) + 1)
    capacity = (limit - base - directory - 256) // stride
    check(capacity > 0, 'insufficient cap', limit)
    left = capacity
    selected = bytearray(len(degree))
    count = positive = membership = 0
    for v in order:
        d = degree[v]
        if not d or d > left:
            continue
        selected[v] = d
        left -= d
        count += 1
        positive += int(weight[v] > 0)
        # external/probe_measure.inc hashes accepted IDs in admission order.
        membership = ((membership ^ v) * 1099511628211) & 0xffffffffffffffff
        if not left:
            break
    stored = capacity - left
    size = base + directory + 128 * (1 + (stored * stride + 127) // 128)
    check(size <= limit, limit, size, 'index over cap')
    metrics = dict(capacity_rows=capacity, stored_rows=stored, index_bytes=size,
                   unused_bytes=limit - size, packed_nodes=count, positive=positive,
                   zero=count - positive, membership=membership,
                   width_sha256=hashlib.sha256(selected).hexdigest())
    return selected, metrics


def validate_original(ds, degree, weight, orders, stride):
    with (WORK / 'checks' / f'{ds}-plan.csv').open() as stream:
        checks = {r['variant']: r for r in csv.DictReader(stream)}
    for label, order in orders.items():
        archived = checks[label]
        base = int(archived['base_bytes'])
        widths, match = admit(degree, weight, order, base, stride, 4 * base)
        check((WORK / 'plan' / f'{ds}-16-4-{label}.widths').read_bytes() == widths,
              ds, label, 'original 4B widths changed')
        for field in ('index_bytes', 'capacity_rows', 'stored_rows', 'positive', 'zero', 'width_sha256'):
            check(str(match[field]) == archived[field], ds, label, 'original 4B mismatch', field)


def recorded(ds, points, runs, backend, field):
    rows = [r for r in runs if r['dataset'] == ds and r['backend'] == backend]
    expected = {(start + 128, seed) for _, start, *_ in points for seed in cap.SEEDS}
    check(len(rows) == len(expected) and {(int(r['first']), int(r['seed'])) for r in rows} == expected,
          ds, backend, 'incomplete equal_cap runs')
    values = {int(r[field]) for r in rows}
    check(len(values) == 1, ds, backend, field, values)
    return values.pop()


def stage_inputs(ds, points, revised):
    content = revised.tobytes()
    for _, start, encoding, *_ in points:
        assets = cap.EXTERNAL / f'{ds}-{start}'
        dest = OUT / assets.name
        check(not dest.is_symlink(), 'unexpected directory symlink', dest)
        dest.mkdir(exist_ok=True)
        for name in ('graph.faiss', 'truth.ids', 'rows', f'{encoding}.rows', 'rerank.fp16', 'sq8.faiss'):
            src, target = assets / name, dest / name
            if name in ('rerank.fp16', 'sq8.faiss') and not src.exists():
                continue
            check(src.is_file(), 'missing serving input', src)
            if target.is_symlink():
                check(target.resolve(strict=True) == src.resolve(strict=True), 'different existing link', target)
            else:
                check(not target.exists(), 'unexpected regular file', target)
                hw.link_file(src, target)
        store(dest / 'order.bin', content)


def audit(ds, points, runs):
    n = 2_000_000 if ds == 'turing' else 1_000_000
    stride = hw.DATASETS[ds][0] + 16
    fp32 = recorded(ds, points, runs, 'faiss', 'index_bytes')
    base = recorded(ds, points, runs, 'row', 'index_bytes')
    check(base == recorded(ds, points, runs, 'row', 'base_bytes'), ds, 'encoded row size')
    degree, weight, orders, positives, positive_rows = audit_order(ds, points, n)
    validate_original(ds, degree, weight, orders, stride)
    # The existing allocator reserves 256 bytes. The actual stored payload
    # includes one 128-byte guard chunk and round-up to the next chunk.
    fixed = base + 4 * (n + 1)
    threshold = fixed + 256 + positive_rows * stride
    exact = fixed + 128 * (1 + (positive_rows * stride + 127) // 128)
    cut = dict(dataset=ds, encoding=points[0][2], n=n, stride=stride, base_bytes=base,
               fp32_bytes=fp32, all_positive=positives, positive_rows=positive_rows,
               exact_bytes=exact, required_limit_bytes=threshold, required_limit_F=threshold / fp32,
               external_order_equal=1, positive_prefix_equal=1, original_4B_equal=1,
               order_sha256=hashlib.sha256(orders['C']).hexdigest(),
               degree_order_sha256=hashlib.sha256(orders['Cd']).hexdigest())
    records = []
    for factor, limit in ((1, fp32), (1.5, 3 * fp32 // 2)):
        widths, rows = {}, {}
        for label, order in orders.items():
            widths[label], row = admit(degree, weight, order, base, stride, limit)
            check((row['positive'] == positives) == (limit >= threshold), ds, label, 'positive threshold')
            rows[label] = row
        before, after = widths['C'], widths['Cd']
        check(all(before[v] == after[v] for v in orders['C'][:positives]), ds, 'positive members changed')
        shared = sum(bool(a and b) for a, b in zip(before, after))
        same = int(before == after)
        if factor == 1:
            for backend in ('rvv', 'ime'):
                check(recorded(ds, points, runs, backend, 'cap_bytes') == fp32, ds, backend, 'cap')
                check(recorded(ds, points, runs, backend, 'base_bytes') == base, ds, backend, 'base')
                for key in ('packed_nodes', 'membership', 'index_bytes'):
                    check(recorded(ds, points, runs, backend, key) == rows['C'][key], ds, backend, key)
        for label, metrics in rows.items():
            records.append(dict(dataset=ds, factor_F=factor, variant=label, cap_bytes=limit,
                                base_bytes=base, **metrics, all_positive=positives,
                                shared_members=shared, same_members=same, unique_members=metrics['packed_nodes']-shared,
                                observed_1F_verified=1 if factor == 1 and label == 'C' else ''))
        print(ds, factor, 'F', [(k, r['packed_nodes'], r['positive'], r['zero'], r['index_bytes'])
                               for k, r in rows.items()], 'same', same, 'positive_threshold_F', threshold / fp32, flush=True)
    stage_inputs(ds, points, orders['Cd'])
    return records, cut


def main():
    check(sys.byteorder == 'little' and array('I').itemsize == 4, 'expected little-endian uint32')
    check(cap.OUT == WORK / 'equal_cap' and (cap.OUT / 'COMPLETE').is_file(), 'missing Table 4 replay')
    check(not OUT.is_symlink(), 'unexpected output alias', OUT)
    OUT.mkdir(exist_ok=True)
    with (cap.OUT / 'runs.csv').open() as stream:
        runs = list(csv.DictReader(stream))
    summary, thresholds = [], []
    for ds in dict.fromkeys(point[0] for point in cap.POINTS):
        points = [p for p in cap.POINTS if p[0] == ds]
        rows, cut = audit(ds, points, runs)
        summary.extend(rows)
        thresholds.append(cut)
    write_table(OUT / 'summary.csv', summary)
    write_table(OUT / 'thresholds.csv', thresholds)
    store(OUT / 'COMPLETE', b'Validated all 1F observations and prepared Cd asset directories.\n')


if __name__ == '__main__':
    with get_lock():
        main()
