"""Repeat the compact restoration table ablation on the independent 2M graph."""
import fcntl
import hashlib
import mmap
import platform
import random

import run_supplement as harness

WORK = harness.WORK
DIR = WORK / "compact-pair"
OUT = WORK / "results/large-pair"


def metadata(assets):
    rows = assets / "rows"
    table = assets / "pair.metadata"
    dim = harness.BASESETS["turing"][0]
    stride = dim + 16
    assert rows.stat().st_size % stride == 0
    expected = rows.stat().st_size // stride * 16
    if table.exists() and table.stat().st_size == expected:
        return
    tmp = table.with_suffix(".tmp")
    with rows.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as raw, tmp.open("wb") as out:
        out.writelines(raw[i : i + 16] for i in range(dim, len(raw), stride))
    assert tmp.stat().st_size == expected
    tmp.replace(table)


def main():
    if platform.machine() != "riscv64":
        raise RuntimeError("Run on K3")
    with (harness.STUDY / "cpu8-layout.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assets = harness.prepare("turing", harness.TEST_START, "large")
        metadata(assets)
        harness.BINARY = DIR / "serving_decision"
        with (WORK / "results/provenance.txt").open("a") as log:
            print("large-pair", platform.uname(), file=log)
            for path in (harness.BINARY, DIR / "serving_decision.cpp",
                         DIR / "serving_kernels.inc", WORK / "run_large_pair.py"):
                print(hashlib.sha256(path.read_bytes()).hexdigest(), path, file=log)
        for seed in harness.SEEDS:
            methods = ["ime_tile_same_stride", "ime_full_tile_inline"]
            random.Random(600 + seed).shuffle(methods)
            for method in methods:
                harness.measure(OUT, "turing", assets, harness.TEST_START, method, seed, (72, 160))


if __name__ == "__main__":
    main()
