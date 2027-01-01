from collections import defaultdict
from inputs import DATASET_NAMES, PREFETCH, read_rows
import style as paper

BUDGETS = range(2, 7)
OFFSETS = (3200, 3584, 4736)
HEIGHT = 101
PALE = ('#C6DFF2', '#F7E3D2')
ACCENTS = (paper.blue, '#D17A47')
EDGES = (paper.blue, paper.orange)
FIELDS = ('served_positive', 'served_zero')


def compute_gains():
    # Match each replay against its own traversal and pair the two policies.
    raw = read_rows(PREFETCH / 'coverage_replay.csv')
    paired = {}
    for row in raw:
        if row['variant'] in ('Wd', 'Cd'):
            key = (row['dataset'], int(row['budget']), int(row['first']), row['variant'])
            assert key not in paired
            paired[key] = row
    actual = defaultdict(list)
    for row in read_rows(PREFETCH / 'runs.csv'):
        actual[row['dataset'], int(row['first']), row['variant']].append(row)
    result = {}
    for ds in DATASET_NAMES:
        for budget in BUDGETS:
            total = 0
            gains = [0, 0]
            for first in OFFSETS:
                whole, compact = [paired[ds,budget,first,v] for v in ('Wd', 'Cd')]
                assert whole['candidates'] == compact['candidates']
                total += int(whole['candidates'])
                for i, column in enumerate(FIELDS):
                    gains[i] += int(compact[column]) - int(whole[column])
                if budget == 4:
                    for policy in [whole, compact]:
                        runs = actual[ds, first, policy['variant']]
                        assert len({r['round'] for r in runs}) == len(runs) == 2
                        for run in runs:
                            assert run['eligible_neighbors'] == policy['candidates']
                            assert int(run['locally_served_neighbors']) == sum(int(policy[f]) for f in FIELDS)
            assert all(g >= 0 for g in gains)
            result[ds, budget] = [100*g/total for g in gains]
            if budget == 4:
                print(ds, '4B:', gains, total, result[ds,budget], 'pp')
    assert [round(sum(result[ds,4]),2) for ds in DATASET_NAMES] == [4.92,4.29,3.63]
    return result


