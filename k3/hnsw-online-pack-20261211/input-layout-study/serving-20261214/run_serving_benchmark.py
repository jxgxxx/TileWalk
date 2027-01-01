"""Run and summarize the frozen-graph K3 HNSW deployment comparison."""
import argparse
import csv
from collections import defaultdict
import datetime as dt
import fcntl
import hashlib
from pathlib import Path
import platform
import random
import re
import shlex
import statistics
import subprocess

ROOT = Path("/opt/tilewalk")
STUDY = ROOT / "hnsw-online-pack-20261211" / "input-layout-study"
WORK = STUDY / "serving-20261214"
WARM = 128
HOLDOUT = 384
START = 8960
EFS = (24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 96, 112, 128, 160, 192, 256)
TARGETS = (90, 95)
SEEDS = (1, 2, 3)
DATASETS = {
    "sift": (128, ROOT / "data/sift/sift_query.fvecs"),
    "deep": (96, ROOT / "data/deep/deep1M_query.fvecs"),
}
METHODS = (
    "faiss_fp32", "faiss_sq8", "rvv_segment_meta", "rvv_group_inline", "rvv_row_inline",
    "ime_row_inline", "ime_budget_fixed", "ime_budget_compact", "ime_full_tile_inline",
)
CALIBRATE_METHODS = ("faiss_fp32", "faiss_sq8", "rvv_row_inline")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def snapshot(path):
    now = dt.datetime.now().astimezone().isoformat()
    freq = Path("/sys/devices/system/cpu/cpu8/cpufreq/scaling_cur_freq").read_text().strip()
    temperatures = {
        zone.name: (zone / "temp").read_text().strip()
        for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*"))
    }
    path.write_text(f"{now}\nCPU8_kHz={freq}\n{temperatures}\n")


def run(out, dataset, method, seed, mode, efs):
    dim, queries = DATASETS[dataset]
    stem = f"{mode}-{dataset}-{method}-{seed}"
    csv_path = out / (stem + ".csv")
    after = out / (stem + ".after.txt")
    if after.is_file():
        if not csv_path.is_file():
            raise RuntimeError(f"missing timing evidence for {stem}")
        return read_csv(csv_path)
    args = [
        "sh", ROOT / "run.sh", ROOT / "build/ai_exec", WORK / "serving_benchmark",
        "serve", dim, STUDY / f"graphs/{dataset}-1000000-m16-efc200-t4.faiss",
        queries, WORK / f"assets/{dataset}", START, method, seed, mode, *efs,
    ]
    cmd = list(map(str, args))
    (out / (stem + ".command.txt")).write_text(shlex.join(cmd) + "\n")
    print(f"{dt.datetime.now().isoformat(timespec='seconds')} {stem} ef={efs}", flush=True)
    snapshot(out / (stem + ".before.txt"))
    with csv_path.open("w") as stdout, (out / (stem + ".stderr")).open("w") as stderr:
        subprocess.run(cmd, stdout=stdout, stderr=stderr, check=True, timeout=300)
    snapshot(after)
    return read_csv(csv_path)


def choose_configurations(out):
    configs = []
    for dataset in DATASETS:
        for method in CALIBRATE_METHODS:
            rows = run(out, dataset, method, 0, "calibrate", EFS)
            if [int(row["ef"]) for row in rows] != list(EFS):
                raise RuntimeError(f"missing calibration rows for {dataset} {method}")
            for goal in TARGETS:
                reserve = goal + 0.5  # Half a recall point to reduce accidental holdout misses.
                match = next(
                    (i for i, row in enumerate(rows) if 100 * int(row["hits"]) / (WARM * 10) >= reserve),
                    None,
                )
                if match is None:
                    raise RuntimeError(f"calibration missed {goal}% on {dataset} using {method}")
                for position, index in enumerate(range(match, min(match + 2, len(rows)))):
                    row = rows[index]
                    configs.append(
                        dict(dataset=dataset, calibration_method=method, target=goal, choice=position,
                             ef=int(row["ef"]), calibration_recall_pct=100 * int(row["hits"]) / (WARM * 10))
                    )
    write_csv(out / "frozen.csv", configs)
    return configs


def measure(out, configs):
    for seed in SEEDS:
        order = [(dataset, method) for dataset in DATASETS for method in METHODS]
        random.Random(seed).shuffle(order)
        for dataset, method in order:
            calibration_method = method if method in CALIBRATE_METHODS else "rvv_row_inline"
            selected = sorted({
                int(row["ef"]) for row in configs
                if row["dataset"] == dataset and row["calibration_method"] == calibration_method
            })
            run(out, dataset, method, seed, "measure", selected)


def percentile(values, p):
    values = sorted(values)
    location = (len(values) - 1) * p
    lower = int(location)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (location - lower)


def summarize(out):
    process = []
    reference = {}
    for dataset in DATASETS:
        for method in METHODS:
            custom = method not in {"faiss_fp32", "faiss_sq8"}
            for seed in SEEDS:
                prefix = out / f"measure-{dataset}-{method}-{seed}"
                log = prefix.with_suffix(".stderr").read_text()
                fields = dict(re.findall(r"([a-z_]+)=([0-9.]+)", log))
                data = defaultdict(list)
                for row in read_csv(prefix.with_suffix(".csv")):
                    data[int(row["ef"])].append(row)
                first_ef = next(iter(data))
                first_query_us = float(re.search(r"first_query_us=([0-9.]+)", log).group(1))
                for ef, rows in data.items():
                    by_query = defaultdict(list)
                    windows = []
                    diag = []
                    for row in rows:
                        kind = row["kind"]
                        if kind == "latency":
                            by_query[int(row["query_id"])].append(row)
                        elif kind == "throughput":
                            windows.append(float(row["total_ns"]))
                        elif kind == "diagnostic":
                            diag.append(row)
                        else:
                            raise RuntimeError(f"unexpected record {kind}")
                    expected_queries = set(range(START + WARM, START + WARM + HOLDOUT))
                    if set(by_query) != expected_queries or len(windows) != 3:
                        raise RuntimeError(f"wrong sample coverage {prefix} ef {ef}")
                    hits = 0
                    medians = []
                    per_query = {}
                    for query, samples in by_query.items():
                        answers = {(row["hits"], row["answer_hash"]) for row in samples}
                        if len(answers) != 1 or {int(row["round"]) for row in samples} != set(range(6)):
                            raise RuntimeError(f"query mismatch {prefix} ef {ef} query {query}")
                        found, digest = answers.pop()
                        hits += int(found)
                        medians.append(statistics.median(float(row["total_ns"]) / 1000 for row in samples))
                        per_query[query] = digest
                    if custom:
                        if {int(row["query_id"]) for row in diag} != expected_queries or len(diag) != HOLDOUT:
                            raise RuntimeError(f"wrong diagnostic coverage {prefix} ef {ef}")
                        traced = {
                            int(row["query_id"]): tuple(row[k] for k in ("answer_hash", "trace_hash", "nhops", "ndis"))
                            for row in diag
                        }
                        if any(traced[q][0] != per_query[q] for q in traced):
                            raise RuntimeError(f"diagnostic path altered answers {prefix} ef {ef}")
                        prior = reference.setdefault((dataset, ef), traced)
                        if prior != traced:
                            raise RuntimeError(f"path or ordered distance bits differ {prefix} ef {ef}")
                    output = dict(
                        dataset=dataset, method=method, seed=seed, ef=ef, recall_pct=100 * hits / (10 * HOLDOUT),
                        p50_us=percentile(medians, .5), p95_us=percentile(medians, .95),
                        p99_us=percentile(medians, .99), qps=HOLDOUT * 1e9 / statistics.median(windows),
                        index_bytes=int(fields["index_bytes"]), peak_rss_kib=int(fields["peak_rss_kib"]),
                        load_ms=float(fields["load_ms"]), first_query_us=first_query_us if ef == first_ef else "",
                    )
                    for column in ("prepare_ns", "score_ns", "restore_ns", "submit_ns", "nhops", "ndis", "candidates", "matrix_candidates"):
                        output[f"mean_{column}"] = statistics.mean(int(row[column]) for row in diag) if diag else ""
                    process.append(output)
    write_csv(out / "process-summary.csv", process)
    grouped = defaultdict(list)
    for row in process:
        grouped[row["dataset"], row["method"], row["ef"]].append(row)
    summary = []
    for (dataset, method, ef), rows in grouped.items():
        if len({(row["recall_pct"], row["index_bytes"]) for row in rows}) != 1:
            raise RuntimeError(f"unexpected recall/index variation for {dataset} {method} {ef}")
        median = {
            key: statistics.median(row[key] for row in rows)
            for key in ("p50_us", "p95_us", "p99_us", "qps", "load_ms")
        }
        peak_mib = max(row["peak_rss_kib"] for row in rows) / 1024
        result = dict(
            dataset=dataset, method=method, ef=ef, recall_pct=rows[0]["recall_pct"], **median,
            p95_min_us=min(row["p95_us"] for row in rows), p95_max_us=max(row["p95_us"] for row in rows),
            index_mib=rows[0]["index_bytes"] / 2**20, peak_rss_mib=peak_mib,
            within_384_mib=peak_mib <= 384, within_768_mib=peak_mib <= 768,
        )
        for column in ("prepare_ns", "score_ns", "restore_ns", "submit_ns", "nhops", "ndis", "candidates", "matrix_candidates"):
            key = f"mean_{column}"
            result[key] = statistics.median(row[key] for row in rows) if rows[0][key] != "" else ""
        summary.append(result)
    write_csv(out / "summary.csv", summary)
    matched = []
    configs = read_csv(out / "frozen.csv")
    for dataset in DATASETS:
        for method in METHODS:
            calibration_method = method if method in CALIBRATE_METHODS else "rvv_row_inline"
            for target in TARGETS:
                selected = [
                    int(row["ef"]) for row in configs if row["dataset"] == dataset
                    and row["calibration_method"] == calibration_method and int(row["target"]) == target
                ]
                candidates = [
                    row for row in summary if row["dataset"] == dataset and row["method"] == method
                    and row["ef"] in selected and row["recall_pct"] >= target
                ]
                if candidates:
                    match = min(candidates, key=lambda row: selected.index(row["ef"]))
                    matched.append(dict(target=target, selection="primary" if match["ef"] == selected[0] else "reserve", **match))
                else:
                    match = next(row for row in summary if row["dataset"] == dataset and row["method"] == method
                                 and row["ef"] == selected[-1])
                    matched.append(dict(target=target, selection="missed", **match))
    write_csv(out / "matched.csv", matched)
    print(f"Verified {len(reference)} dataset/ef trace grids. Wrote {len(process)} process and {len(matched)} matched rows.", flush=True)


def archive_inputs(out):
    files = [
        WORK / "serving_benchmark.cpp", WORK / "serving_kernels.inc",
        WORK / "serving_benchmark", WORK / "run_serving_benchmark.py",
        STUDY / "budget_tile_online.cpp", STUDY / "compact_ime.o",
        STUDY.parent / "HNSW.online.o", STUDY.parent / "replay_scalar.o",
        ROOT / "build/ime_kernel.o", Path("/opt/faiss/build-rvv/faiss/libfaiss.a"),
    ]
    for dataset, (_, queries) in DATASETS.items():
        files.extend((queries, STUDY / f"graphs/{dataset}-1000000-m16-efc200-t4.faiss"))
        files.extend(sorted((WORK / "assets" / dataset).iterdir()))
    (out / "inputs.sha256").write_text("".join(
        f"{sha256(path)}  {path}\n" for path in files
    ))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("run", "summarize", "hash"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.phase == "summarize":
        summarize(out)
    elif args.phase == "hash":
        archive_inputs(out)
    else:
        if platform.machine() != "riscv64":
            raise RuntimeError("run on the K3 RISC-V board")
        with (STUDY / "cpu8-layout.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            (out / "environment.txt").write_text(
                dt.datetime.now().astimezone().isoformat() + "\n"
                + subprocess.check_output(["uname", "-a"], text=True)
                + subprocess.check_output(["git", "-C", "/opt/faiss", "rev-parse", "HEAD"], text=True)
                + f"calibration={START}:{START + WARM} heldout={START + WARM}:{START + WARM + HOLDOUT}\n"
            )
            configs = choose_configurations(out)
            measure(out, configs)
        summarize(out)


if __name__ == "__main__":
    main()
