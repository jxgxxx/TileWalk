"""Measure the preselected HNSW operating points on K3 CPU8."""
import csv
import datetime as dt
import fcntl
import hashlib
from pathlib import Path
import platform
import random
import shlex
import subprocess

WORK = Path(__file__).resolve().parent
STUDY = WORK.parent
ROOT = STUDY.parents[1]
VECTORS = ROOT.parent / "data/vector-ime/experiments"
DATASETS = {
    "sift": (128, VECTORS / "paper1-p3-sift1m-20260911/data/sift_query.fvecs", 3584),
    "deep": (96, VECTORS / "paper1-deep1m-external-v1-20260915/data/canonical/deep1M_query.fvecs", 3072),
}
METHODS = ("faiss_fp32", "rvv_row_inline", "rvv_neighborhood_inline", "ime_full_tile_inline")
SEEDS = (1, 2, 3)


def snapshot(path):
    cpu = Path("/sys/devices/system/cpu/cpu8/cpufreq")
    temps = {
        zone.name: (zone / "temp").read_text().strip()
        for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*"))
    }
    path.write_text(
        f"{dt.datetime.now().astimezone().isoformat()}\n"
        f"CPU8_kHz={(cpu / 'scaling_cur_freq').read_text().strip()}\n"
        f"thermal_millicelsius={temps}\n"
    )


def measure(out, dataset, method, seed, efs):
    dim, queries, start = DATASETS[dataset]
    assets = WORK / "assets" / dataset
    graph = STUDY / "graphs" / f"{dataset}-1000000-m16-efc200-t4.faiss"
    cmd = [
        "sh", str(ROOT / "run.sh"), str(ROOT / "build/ai_exec"),
        str(WORK / "serving_decision"), "serve", str(dim), str(graph), str(queries),
        str(assets), str(start), method, str(seed), "measure", *map(str, efs),
    ]
    prefix = out / f"{dataset}-{method}-{seed}"
    after = prefix.with_suffix(".after.txt")
    if after.exists():
        if not prefix.with_suffix(".csv").is_file():
            raise RuntimeError(f"Missing output for {prefix}")
        return
    snapshot(prefix.with_suffix(".before.txt"))
    prefix.with_suffix(".command.txt").write_text(shlex.join(cmd) + "\n")
    temporary = prefix.with_suffix(".csv.tmp")
    with temporary.open("w") as data, prefix.with_suffix(".stderr").open("w") as log:
        subprocess.run(cmd, check=True, stdout=data, stderr=log)
    temporary.replace(prefix.with_suffix(".csv"))
    snapshot(after)
    print(f"{dataset} {method} seed={seed} ef={efs} completed", flush=True)


def main():
    if platform.machine() != "riscv64":
        raise RuntimeError("Run on K3")
    with (WORK / "frozen.csv").open(newline="") as stream:
        frozen = list(csv.DictReader(stream))
    out = WORK / "results" / "holdout"
    out.mkdir(exist_ok=True)
    with (STUDY / "cpu8-layout.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assets = [WORK / "assets" / name / "truth.ids" for name in DATASETS]
        inputs = [WORK / name for name in ("serving_decision", "frozen.csv", "serving_decision.cpp",
                                           "serving_kernels.inc", "run_decision_k3.py")]
        (out / "provenance.txt").write_text(
            f"{platform.uname()}\n" +
            "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()} {p}\n" for p in inputs + assets)
        )
        for seed in SEEDS:
            order = [(dataset, method) for dataset in DATASETS for method in METHODS]
            random.Random(seed).shuffle(order)
            for dataset, method in order:
                column = "fp32_ef" if method == "faiss_fp32" else "ime_and_rvv_ef"
                efs = sorted({int(row[column]) for row in frozen if row["dataset"] == dataset})
                measure(out, dataset, method, seed, efs)


if __name__ == "__main__":
    main()
