"""K3-only protocols with separate training, calibration and held-out measurement."""
from array import array
import csv
import fcntl
import hashlib
import mmap
from pathlib import Path
import platform
import random
import re
import shlex
from statistics import median
import subprocess
import sys

WORK = Path(__file__).resolve().parent
STUDY = WORK.parent
ROOT = STUDY.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY / "decision-20261215"))
import run_decision_k3 as previous

BINARY = WORK / "serving_decision"
BUDGETS = (125, 200, 400)
THRESHOLDS = (0, 2, 4, 8, 12, 16)
DENSE = ("rvv_row_inline", "faiss_sq8", "faiss_fp32", "ime_full_tile_inline")
SEEDS = (1, 2, 3)
TUNE_START, TEST_START = 8192, 9216
BASESETS = {
    "sift": (128, previous.DATASETS["sift"][1], (56, 112, 144, 176)),
    "deep": (96, previous.DATASETS["deep"][1], (44, 72, 104, 132)),
    "turing": (128, WORK / "data/query.fvecs", (40, 72, 104, 160)),
}

def graph(dataset):
    return (WORK / "data/graph.faiss") if dataset == "turing" else (
        STUDY / "graphs" / f"{dataset}-1000000-m16-efc200-t4.faiss"
    )


def execution(program, *args):
    return ["sh", str(ROOT / "run.sh"), str(ROOT / "build/ai_exec"), str(program),
            *map(str, args)]


def log_run(prefix, command):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_file = prefix.with_suffix(".csv")
    if csv_file.is_file() and prefix.with_suffix(".after.txt").is_file():
        return
    previous.snapshot(prefix.with_suffix(".before.txt"))
    prefix.with_suffix(".command.txt").write_text(shlex.join(command) + "\n")
    temporary = prefix.with_suffix(".csv.tmp")
    with temporary.open("w") as output, prefix.with_suffix(".stderr").open("w") as errors:
        subprocess.run(command, stdout=output, stderr=errors, check=True)
    temporary.replace(csv_file)
    previous.snapshot(prefix.with_suffix(".after.txt"))
    print(prefix.relative_to(WORK), flush=True)


def measure(out, dataset, assets, start, method, seed, efs):
    dim, queries, _ = BASESETS[dataset]
    slug = method.replace(":", "--")
    log_run(out / f"{dataset}-{slug}-{seed}", execution(
        BINARY, "serve", dim, graph(dataset), queries, assets, start, method, seed, "measure", *efs))


def link(folder, source, name=None):
    target = folder / (name or source.name)
    require = source.resolve(strict=True)
    if not target.is_symlink():
        target.symlink_to(source)
    if target.resolve(strict=True) != require:
        raise ValueError(f"Conflicting asset: {target}")


def equal_replica(assets, selected, dim):
    result = assets / f"{selected}.rvv"
    map_path = assets / f"{selected}.map"
    tile_path = assets / f"{selected}.tiles"
    expected = tile_path.stat().st_size
    if result.is_file() and result.stat().st_size == expected:
        return
    mapping = array("I")
    with map_path.open("rb") as stream:
        mapping.fromfile(stream, map_path.stat().st_size // mapping.itemsize)
    stride = 32 * (dim + 16)
    payload = result.with_suffix(".tmp")
    with (assets / "neighborhood.rows").open("rb") as source, mmap.mmap(
            source.fileno(), 0, access=mmap.ACCESS_READ) as replicas, payload.open("wb") as target:
        target.truncate(expected)
        for node, entry in enumerate(mapping):
            if entry != 0xffffffff:
                if entry & 3 != 3:
                    raise ValueError("Expected fixed 32-lane budget layout")
                target.seek((entry >> 2) * 128)
                target.write(replicas[node * stride : (node + 1) * stride])
    payload.replace(result)


def prepare(dataset, start, mode):
    assets = WORK / "assets" / f"{dataset}-{start}"
    assets.mkdir(parents=True, exist_ok=True)
    dim, queries, _ = BASESETS[dataset]
    if dataset != "turing":
        source = STUDY / "decision-20261215/assets" / dataset
        for name in ("graph.faiss", "rows", "full.tiles", "neighborhood.rows", "sq8.faiss"):
            link(assets, source / name)
        source = STUDY / "budget-frontier-20261215/assets" / dataset
        for cap in BUDGETS:
            for rank in ("time", "visits", "candidates"):
                prefix = f"budget-{cap}-{rank}"
                for suffix in ("map", "tiles"):
                    link(assets, source / f"{prefix}.{suffix}")
            equal_replica(assets, f"budget-{cap}-candidates", dim)
    if not (assets / f"prepared-{mode}").exists():
        log_run(WORK / "preparation" / f"{dataset}-{start}-{mode}", execution(
            BINARY, "prepare-supplement", dim, graph(dataset), queries, assets, start, mode))
        (assets / f"prepared-{mode}").touch()
    return assets


def names(cap):
    layout = f"budget-{cap}-candidates"
    return [layout if threshold == 0 else f"route-{threshold}:{layout}" for threshold in THRESHOLDS]


def summary_cal(path):
    with path.open(newline="") as src:
        rows = [r for r in csv.DictReader(src) if r["kind"] == "throughput"]
    efs = sorted({int(r["ef"]) for r in rows})
    return [median(float(r["total_ns"]) for r in rows if int(r["ef"]) == ef) for ef in efs]


def tune(dataset, tuning_assets):
    out = WORK / "results/calibration"
    efs = BASESETS[dataset][2]
    calibration = (efs[0], efs[2])
    by_cap = {}
    for cap in BUDGETS:
        candidates = names(cap)
        order = candidates.copy()
        random.Random(20261216 + cap).shuffle(order)
        for method in order:
            measure(out, dataset, tuning_assets, TUNE_START, method, 5, calibration)
        medians = {m: summary_cal(out / f"{dataset}-{m.replace(':', '--')}-5.csv")
                   for m in candidates}
        fractions = {m: sum(x / y for x, y in zip(values, medians[candidates[0]], strict=True))
                     for m, values in medians.items()}
        # Freeze the best genuinely dynamic policy, even when fixed wins on calibration.
        winner = min(candidates[1:], key=fractions.__getitem__)
        by_cap[cap] = winner
        print(f"{dataset} cap={cap} frozen={winner} tune_ratio={fractions[winner]/2:.6f}", flush=True)
    return by_cap


def budget():
    out = WORK / "results/budget"
    for dataset in ("sift", "deep"):
        tuning_assets = prepare(dataset, TUNE_START, "truth")
        testing_assets = prepare(dataset, TEST_START, "truth")
        winners = tune(dataset, tuning_assets)
        efs = BASESETS[dataset][2]
        out.mkdir(parents=True, exist_ok=True)
        with (out / f"{dataset}-selected.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("cap_multiple_percent", "frozen_route"))
            writer.writerows(winners.items())
        matrix = list(DENSE)
        for cap, winner in winners.items():
            candidate = f"budget-{cap}-candidates"
            matrix += [f"budget-{cap}-visits", f"budget-{cap}-time",
                       candidate, "vector:" + candidate, winner]
        for seed in SEEDS:
            methods = matrix.copy()
            random.Random(100 + seed).shuffle(methods)
            for method in methods:
                measure(out, dataset, testing_assets, TEST_START, method, seed, efs)


def rerank():
    out = WORK / "results/rerank"
    calibration = WORK / "results/rerank-calibration"
    targets = (94.0, 95.0, 96.0, 96.2, 97.0)
    for dataset in ("sift", "deep"):
        assets = prepare(dataset, TEST_START, "rerank")
        efs = ((32, 40, 48, 56, 64, 80, 96, 112, 144, 176, 224) if dataset == "sift" else
               (32, 40, 44, 48, 56, 64, 72, 88, 104, 132, 176))
        matrix = ["faiss_fp32", "faiss_fp16", "faiss_sq8", "rvv_row_inline", "ime_full_tile_inline",
                  "rvv_row_inline@20", "ime_full_tile_inline@20",
                  "budget-400-candidates", "budget-400-candidates@20"]
        tune_assets = prepare(dataset, TUNE_START, "truth")
        for name in ("fp16.faiss", "rerank.fp16"):
            link(tune_assets, assets / name)
        dim, queries, _ = BASESETS[dataset]
        frozen = {}
        for method in matrix:
            spec = calibration / f"{dataset}-{method}"
            log_run(spec, execution(BINARY, "serve", dim, graph(dataset), queries, tune_assets,
                                    TUNE_START, method, 7, "calibrate", *efs))
            with spec.with_suffix(".csv").open(newline="") as stream:
                hits = {int(r["ef"]): 100 * int(r["hits"]) / (128 * 10)
                        for r in csv.DictReader(stream)}
            # Freeze widths by quality alone. Held-out latency never selects configurations.
            frozen[method] = sorted({min(efs, key=lambda ef: (abs(hits[ef] - target), ef))
                                     for target in targets})
        out.mkdir(parents=True, exist_ok=True)
        with (out / f"{dataset}-selected.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("method", "ef_search"))
            writer.writerows((method, ef) for method in matrix for ef in frozen[method])
        for seed in SEEDS:
            methods = matrix.copy()
            random.Random(200 + seed).shuffle(methods)
            for method in methods:
                measure(out, dataset, assets, TEST_START, method, seed, frozen[method])


def large():
    if not (WORK / "data/built.sha256").exists():
        raise RuntimeError("Independent Turing graph is still being prepared")
    out = WORK / "results/large"
    dataset = "turing"
    assets = prepare(dataset, TEST_START, "large")
    # Same-sized blocks distinguish metadata reads from file size and matrix layout.
    matrix = ["faiss_fp32", "rvv_row_inline", "rvv_neighborhood_inline",
              "ime_tile_same_stride", "ime_full_tile_inline"]
    for seed in SEEDS:
        methods = matrix.copy()
        random.Random(300 + seed).shuffle(methods)
        for method in methods:
            measure(out, dataset, assets, TEST_START, method, seed, BASESETS[dataset][2])


def main(task):
    if platform.machine() != "riscv64" or sys.byteorder != "little":
        raise RuntimeError("Run on K3")
    provenance = WORK / "results/provenance.txt"
    provenance.parent.mkdir(parents=True, exist_ok=True)
    with (STUDY / "cpu8-layout.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with provenance.open("a") as log:
            print(task, platform.uname(), Path("/proc/device-tree/model").read_bytes().rstrip(b"\0"),
                  file=log)
            for path in (BINARY, WORK / "serving_decision.cpp", WORK / "serving_kernels.inc",
                         WORK / Path(__file__).name, WORK / "supplement_assets.inc"):
                print(hashlib.sha256(path.read_bytes()).hexdigest(), path, file=log)
        {"budget": budget, "rerank": rerank, "large": large}[task]()


if __name__ == "__main__":
    main(sys.argv[1])
