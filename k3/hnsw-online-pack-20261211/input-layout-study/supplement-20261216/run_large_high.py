"""Add a high-recall operating point for the harder independent graph."""
import csv
import fcntl
import hashlib
import platform
import random

import run_supplement as harness
from run_large_pair import metadata

WORK = harness.WORK
OUT = WORK / "results/large-high"
WIDTHS = (160, 224, 288, 384, 512, 640, 768)


def calibrate(method, assets):
    dim, queries, _ = harness.BASESETS["turing"]
    prefix = WORK / "results/large-high-calibration" / method
    harness.log_run(prefix, harness.execution(harness.BINARY, "serve", dim,
                    harness.graph("turing"), queries, assets, harness.TEST_START,
                    method, 7, "calibrate", *WIDTHS))
    with prefix.with_suffix(".csv").open(newline="") as stream:
        values = [(int(r["ef"]), 100 * int(r["hits"]) / (128 * 10))
                  for r in csv.DictReader(stream)]
    return min(values, key=lambda v: (abs(v[1] - 95), v[0]))


def main():
    if platform.machine() != "riscv64":
        raise RuntimeError("Run on K3")
    methods = ["rvv_row_inline", "rvv_neighborhood_inline", "faiss_fp32",
               "ime_tile_same_stride", "ime_full_tile_inline"]
    with (harness.STUDY / "cpu8-layout.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assets = harness.prepare("turing", harness.TEST_START, "large")
        metadata(assets)
        harness.BINARY = WORK / "compact-pair/serving_decision"
        native = calibrate("faiss_fp32", assets)
        internal = calibrate("rvv_row_inline", assets)
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / "selected.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("method", "ef_search", "calibration_recall_pct"))
            writer.writerows((m, *(native if m == "faiss_fp32" else internal)) for m in methods)
        with (WORK / "results/provenance.txt").open("a") as log:
            print("large-high", platform.uname(), file=log)
            for path in (WORK / "run_large_high.py", harness.BINARY):
                print(hashlib.sha256(path.read_bytes()).hexdigest(), path, file=log)
        for seed in harness.SEEDS:
            order = methods.copy()
            random.Random(700 + seed).shuffle(order)
            for method in order:
                width = native[0] if method == "faiss_fp32" else internal[0]
                harness.measure(OUT, "turing", assets, harness.TEST_START, method, seed, (width,))


if __name__ == "__main__":
    main()
