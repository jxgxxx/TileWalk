"""Refine the Faiss FP32 operating points on the existing frozen K3 query blocks."""
import fcntl
import json
from pathlib import Path

import run as external
from assets import study, work

# Close gaps at the existing recall floors and the 4B IME operating points.
# Retain earlier widths as bridges between the two measurement sessions.
WIDTHS = {
    ('sift', 5632): (55, 56, 62, 63, 64),
    ('sift', 6656): (63, 64, 65, 66, 67, 68, 69, 70, 71, 72),
    ('deep', 5632): (58, 59, 60, 76, 77, 78, 79, 80),
    ('deep', 6656): (73, 74, 75, 76, 77, 78, 79, 80),
    ('turing', 9216): (504, 512, 576, 608, 624, 632, 640),
}


def plan():
    for seed in (17, 29):
        blocks = WIDTHS if seed == 17 else reversed(WIDTHS)
        for dataset, start in blocks:
            widths = WIDTHS[dataset, start]
            _, ime_width = external.settings[dataset]
            jobs = [
                (dataset, start, 'faiss', 0, 0, seed, list(widths if seed == 17 else widths[::-1])),
                (dataset, start, 'ime', 4, 20, seed, [ime_width]),
            ]
            yield from jobs if seed == 17 else reversed(jobs)


def main():
    external.out = work / 'refined'
    external.out.mkdir(exist_ok=True)
    jobs = list(plan())
    manifest = work / 'refined.json'
    if manifest.exists():
        assert json.loads(manifest.read_text()) == json.loads(json.dumps(jobs))
    else:
        manifest.write_text(json.dumps(jobs, indent=2) + '\n')
    with (study / 'cpu8-layout.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for job in jobs:
            external.run(*job)
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()
