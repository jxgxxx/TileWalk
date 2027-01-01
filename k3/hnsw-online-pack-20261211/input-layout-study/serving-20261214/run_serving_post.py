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


def run(out, dataset, method, seed, mode, efs, address_limit_mib=None):
    dim, queries = DATASETS[dataset]
    stem = f"{mode}-{dataset}-{method}-{seed}"
    csv_path = out / (stem + ".csv")
    after = out / (stem + ".after.txt")
    if after.is_file():
        if not csv_path.is_file():
            raise RuntimeError(f"missing timing evidence for {stem}")
        return read_csv(csv_path)
    args = ["sh", ROOT / "run.sh", ROOT / "build/ai_exec"]
    if address_limit_mib is not None:
        args.extend(("/usr/bin/prlimit", f"--as={address_limit_mib * 2**20}", "--"))
    args.extend((
        WORK / "serving_benchmark",
        "serve", dim, STUDY / f"graphs/{dataset}-1000000-m16-efc200-t4.faiss",
        queries, WORK / f"assets/{dataset}", START, method, seed, mode, *efs,
    ))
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


def measure_prefixes(out, dataset, method, seed):
    stem = f"measure-{dataset}-{method}-{seed}"
    return [out / stem, *sorted(p / stem for p in out.glob("extension-*")
                               if (p / (stem + ".after.txt")).is_file())]


def measure_rows(out, dataset, method, seed):
    return [row for prefix in measure_prefixes(out, dataset, method, seed)
            for row in read_csv(prefix.with_suffix(".csv"))]


def extend_missing(out):
    matched = read_csv(out / "matched.csv")
    frozen = read_csv(out / "frozen.csv")
    groups = defaultdict(list)
    for row in matched:
        if row["selection"] == "missed":
            method = row["method"]
            calibration_method = method if method in CALIBRATE_METHODS else "rvv_row_inline"
            groups[row["dataset"], calibration_method, int(row["target"])].append(method)
    if not groups:
        print("All planned recall thresholds reached.", flush=True)
        return
    path = out / "extension-1"
    path.mkdir(exist_ok=True)
    extra = []
    work = defaultdict(set)
    for (dataset, method, goal), methods in groups.items():
        prior = [int(row["ef"]) for row in frozen if row["dataset"] == dataset
                 and row["calibration_method"] == method and int(row["target"]) == goal]
        future = [ef for ef in EFS if ef > max(prior)][:2]
        if not future:
            raise RuntimeError(f"no configured search depth after {max(prior)}")
        calibration = {int(row["ef"]): 100 * int(row["hits"]) / (WARM * 10)
                       for row in read_csv(out / f"calibrate-{dataset}-{method}-0.csv")}
        for position, ef in enumerate(future, len(prior)):
            extra.append(dict(dataset=dataset, calibration_method=method, target=goal, choice=position,
                              ef=ef, calibration_recall_pct=calibration[ef]))
        for variant in methods:
            old_efs = {int(row["ef"]) for row in measure_rows(out, dataset, variant, 1)}
            work[dataset, variant].update(set(future) - old_efs)
    write_csv(out / "frozen-extensions.csv", extra)
    for seed in SEEDS:
        queue = sorted(work)
        random.Random(seed).shuffle(queue)
        for dataset, method in queue:
            if work[dataset, method]:
                run(path, dataset, method, seed, "measure", sorted(work[dataset, method]))
    summarize(out)


def refine_fp32_quality(out):
    path = out / "fp32-quality-grid"
    path.mkdir(exist_ok=True)
    matched = read_csv(out / "matched.csv")
    summary = read_csv(out / "summary.csv")
    settings = {}
    for dataset in DATASETS:
        target = next(float(row["recall_pct"]) for row in matched
                      if row["dataset"] == dataset and row["target"] == "95"
                      and row["method"] == "rvv_row_inline")
        rows = [r for r in summary if r["dataset"] == dataset and r["method"] == "faiss_fp32"]
        tested = {int(row["ef"]) for row in rows}
        efs_below = [int(row["ef"]) for row in rows if float(row["recall_pct"]) < target]
        efs_above = [int(row["ef"]) for row in rows if float(row["recall_pct"]) >= target]
        lower = max(efs_below, default=0)
        upper = min(efs_above, default=EFS[-1])
        settings[dataset] = [ef for ef in EFS if lower < ef < upper and ef not in tested][:4]
    process = []
    for seed in SEEDS:
        for dataset, efs in settings.items():
            if not efs:
                continue
            run(path, dataset, "faiss_fp32", seed, "measure", efs)
            process.extend(summarize_process(path / f"measure-{dataset}-faiss_fp32-{seed}",
                                             dataset, "faiss_fp32", seed, False, {}))
    if process:
        write_csv(out / "fp32-quality-process.csv", process)


def run_address_limits(out):
    matched = read_csv(out / "matched.csv")
    controls = {
        384: ("rvv_row_inline", "faiss_sq8", "ime_budget_fixed", "ime_budget_compact"),
        768: ("rvv_row_inline", "faiss_fp32"),
    }
    limits = []
    for cap, methods in controls.items():
        path = out / f"address-limit-{cap}mib"
        path.mkdir(exist_ok=True)
        for row in matched:
            if int(row["target"]) != 95 or row["method"] not in methods:
                continue
            dataset, method, ef = row["dataset"], row["method"], int(row["ef"])
            result = dict(dataset=dataset, method=method, ef=ef, address_limit_mib=cap)
            try:
                data = run(path, dataset, method, 1, "measure", (ef,), cap)
            except subprocess.CalledProcessError as error:
                limits.append(dict(**result, exit_status=error.returncode, recall_pct="", p95_us="", qps="", peak_rss_mib=""))
                continue
            original = measure_rows(out, dataset, method, 1)
            expected = {
                int(sample["query_id"]): sample["answer_hash"] for sample in original
                if sample["kind"] == "latency" and int(sample["ef"]) == ef
            }
            per_query = defaultdict(list)
            windows = []
            hits = 0
            for sample in data:
                if sample["kind"] == "latency":
                    q = int(sample["query_id"])
                    if sample["answer_hash"] != expected[q]:
                        raise RuntimeError(f"answer changed with address-space limit: {result}, query {q}")
                    per_query[q].append(float(sample["total_ns"]) / 1000)
                    if sample["round"] == "0":
                        hits += int(sample["hits"])
                elif sample["kind"] == "throughput":
                    windows.append(float(sample["total_ns"]))
            log = (path / f"measure-{dataset}-{method}-1.stderr").read_text()
            peak_kib = int(re.search(r"peak_rss_kib=(\d+)", log).group(1))
            if len(per_query) != HOLDOUT or any(len(v) != 6 for v in per_query.values()) or len(windows) != 3:
                raise RuntimeError(f"wrong sample coverage at address-space limit: {result}")
            limits.append(dict(
                **result, exit_status=0, recall_pct=100 * hits / (HOLDOUT * 10),
                p95_us=percentile([statistics.median(v) for v in per_query.values()], .95),
                qps=HOLDOUT * 1e9 / statistics.median(windows), peak_rss_mib=peak_kib / 1024,
            ))
    write_csv(out / "address-limits.csv", limits)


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
                for prefix in measure_prefixes(out, dataset, method, seed):
                    process.extend(summarize_process(prefix, dataset, method, seed, custom, reference))
    write_csv(out / "process-summary.csv", process)
    grouped = defaultdict(list)
    for row in process:
        grouped[row["dataset"], row["method"], row["ef"]].append(row)
    summary = []
    for (dataset, method, ef), rows in grouped.items():
        if len(rows) != len(SEEDS) or len({(row["recall_pct"], row["index_bytes"]) for row in rows}) != 1:
            raise RuntimeError(f"unexpected sample count, recall or index variation for {dataset} {method} {ef}")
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
    if (out / "frozen-extensions.csv").is_file():
        configs += read_csv(out / "frozen-extensions.csv")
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
                    label = ("primary", "reserve", "extension", "extension")[selected.index(match["ef"])]
                    matched.append(dict(target=target, selection=label, **match))
                else:
                    match = next(row for row in summary if row["dataset"] == dataset and row["method"] == method
                                 and row["ef"] == selected[-1])
                    matched.append(dict(target=target, selection="missed", **match))
    write_csv(out / "matched.csv", matched)
    print(f"Verified {len(reference)} dataset/ef trace grids. Wrote {len(process)} process and {len(matched)} matched rows.", flush=True)


def summarize_process(prefix, dataset, method, seed, custom, reference):
    log = prefix.with_suffix(".stderr").read_text()
    fields = dict(re.findall(r"([a-z_]+)=([0-9.]+)", log))
    data = defaultdict(list)
    for row in read_csv(prefix.with_suffix(".csv")):
        data[int(row["ef"])].append(row)
    first_ef = next(iter(data))
    first_query_us = float(re.search(r"first_query_us=([0-9.]+)", log).group(1))
    process = []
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
    return process


def archive_inputs(out):
    files = [
        WORK / "serving_benchmark.cpp", WORK / "serving_kernels.inc",
        WORK / "serving_benchmark", WORK / "run_serving_benchmark.py",
        WORK / "run_serving_post.py", WORK / "build_serving_benchmark_k3.sh",
        STUDY / "budget_tile_online.cpp", STUDY / "compact_ime.o",
        STUDY.parent / "HNSW.online.o", STUDY.parent / "replay_scalar.o",
        ROOT / "build/ime_kernel.o", Path("/opt/faiss/build-rvv/faiss/libfaiss.a"),
    ]
    for dataset, (_, queries) in DATASETS.items():
        base = queries.with_name("sift_base.fvecs" if dataset == "sift" else "deep1M_base.fvecs")
        files.extend((queries, base, STUDY / f"graphs/{dataset}-1000000-m16-efc200-t4.faiss"))
        files.extend(sorted((WORK / "assets" / dataset).iterdir()))
    (out / "inputs.sha256").write_text("".join(
        f"{sha256(path)}  {path}\n" for path in files
    ))


def paired_tail(out):
    matched = read_csv(out / "matched.csv")
    selected = {(row["dataset"], int(row["target"]), row["method"]): row for row in matched}
    comparisons = [
        ("rvv_row_inline", "faiss_fp32"),
        ("rvv_row_inline", "faiss_sq8"),
        ("rvv_segment_meta", "rvv_row_inline"),
        ("rvv_group_inline", "rvv_row_inline"),
        ("rvv_row_inline", "ime_row_inline"),
        ("rvv_row_inline", "ime_budget_fixed"),
        ("rvv_row_inline", "ime_budget_compact"),
        ("rvv_row_inline", "ime_full_tile_inline"),
    ]
    cache = {}

    def times(dataset, method, ef):
        key = dataset, method, ef
        if key not in cache:
            samples = []
            for seed in SEEDS:
                values = defaultdict(list)
                for row in measure_rows(out, dataset, method, seed):
                    if row["kind"] == "latency" and row["ef"] == ef:
                        values[int(row["query_id"])].append(float(row["total_ns"]))
                samples.append([statistics.median(values[q]) for q in sorted(values)])
            cache[key] = samples
        return cache[key]

    draws = 1000
    rng = random.Random(20261214)
    grid = [rng.choices(range(HOLDOUT), k=HOLDOUT) for _ in range(draws)]
    bootstrapped = {}

    def boot_tails(dataset, method, ef):
        key = dataset, method, ef
        if key not in bootstrapped:
            bootstrapped[key] = [
                [percentile([sample[i] for i in pick], .95) for pick in grid]
                for sample in times(dataset, method, ef)
            ]
        return bootstrapped[key]

    rows = []
    for dataset in DATASETS:
        for goal in TARGETS:
            for base, new in comparisons:
                a, b = selected[dataset, goal, base], selected[dataset, goal, new]
                if "missed" in (a["selection"], b["selection"]):
                    continue
                a_ef, b_ef = a["ef"], b["ef"]
                original = times(dataset, base, a_ef)
                alternative = times(dataset, new, b_ef)
                by_seed = [
                    100 * (1 - percentile(changed, .95) / percentile(first, .95))
                    for first, changed in zip(original, alternative)
                ]
                old_boot = boot_tails(dataset, base, a_ef)
                new_boot = boot_tails(dataset, new, b_ef)
                paired = [
                    statistics.median(100 * (1 - new_boot[s][i] / old_boot[s][i]) for s in range(len(SEEDS)))
                    for i in range(draws)
                ]
                rows.append(dict(
                    dataset=dataset, target=goal, baseline=base, alternative=new, baseline_ef=a_ef,
                    alternative_ef=b_ef, median_paired_p95_reduction_pct=statistics.median(by_seed),
                    min_process_reduction_pct=min(by_seed), max_process_reduction_pct=max(by_seed),
                    query_bootstrap_lo_pct=percentile(paired, .025), query_bootstrap_hi_pct=percentile(paired, .975),
                    processes=len(SEEDS), bootstrap_draws=draws,
                ))
    write_csv(out / "paired-p95.csv", rows)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("run", "summarize", "paired", "hash", "limits", "extend", "quality"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.phase == "summarize":
        summarize(out)
    elif args.phase == "paired":
        paired_tail(out)
    elif args.phase == "hash":
        archive_inputs(out)
    else:
        if platform.machine() != "riscv64":
            raise RuntimeError("run on the K3 RISC-V board")
        with (STUDY / "cpu8-layout.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if args.phase == "extend":
                extend_missing(out)
                return
            if args.phase == "quality":
                refine_fp32_quality(out)
                return
            if args.phase == "limits":
                run_address_limits(out)
                return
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
