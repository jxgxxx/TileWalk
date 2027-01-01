"""Validate K3 process logs and compute recall/byte-matched operating points."""
from collections import defaultdict
import csv
from pathlib import Path
import re
from statistics import median
import sys

from run_comparison import CUSTOM, METHODS, WORK, write_csv

sys.path.insert(0, str(WORK.parent / "supplement-20261216"))
from summarize_supplement import metadata, p95, read_process


def native_process(path):
    dataset, method, seed = re.fullmatch(r"([a-z]+)-(.+)-([123])", path.stem).groups()
    fields, rss, _ = metadata(path)
    by_ef = defaultdict(list)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            by_ef[int(row["ef"])].append(row)
    results, checks = [], {}
    for ef, rows in sorted(by_ef.items()):
        queries = defaultdict(list)
        throughput = []
        for row in rows:
            if row["kind"] == "latency":
                queries[int(row["query_id"])].append(row)
            elif row["kind"] == "throughput":
                throughput.append(row)
            else:
                raise ValueError(row)
        assert sorted(queries) == list(range(8704, 9088))
        assert sorted(int(row["round"]) for row in throughput) == [0, 1, 2]
        verify = {}
        times = []
        hits = 0
        for q, repeated in queries.items():
            assert sorted(int(row["round"]) for row in repeated) == list(range(6))
            digests = {(row["answer_hash"], row["hits"]) for row in repeated}
            assert len(digests) == 1
            digest, count = next(iter(digests))
            verify[str(q)] = (digest, "", "")
            hits += int(count)
            times.append(median(int(row["total_ns"]) for row in repeated) / 1000)
        results.append(dict(task="stronger-baselines", dataset=dataset, method=method,
            seed=int(seed), ef=ef, recall_pct=100 * hits / (384 * 10),
            qps=384 * 1e9 / median(int(r["total_ns"]) for r in throughput),
            p95_us=p95(times), median_us=median(times), index_bytes=int(fields["index_bytes"]),
            query_rss_mib=rss[ef] / 1024, peak_rss_mib=int(fields["peak_rss_kib"]) / 1024,
            ndis_mean="", matrix_pct="", prep_us="", score_us="", restore_us="", merge_us="", rerank_us=""))
        checks[(dataset, method, int(seed), ef)] = verify
    return results, checks


def process(out, require_native):
    rows, digests = [], {}
    root = WORK / "results/test"
    screened = set()
    for path in (WORK / "provenance").glob("*-selection.csv"):
        with path.open(newline="") as stream:
            for r in csv.DictReader(stream):
                if r["timed"] == "0":
                    screened.add((r["dataset"], r["method"]))
    for dataset in CUSTOM:
        for method in METHODS:
            if (dataset, method) in screened or (method.startswith("hnswlib-") and not require_native):
                continue
            for seed in (1, 2, 3):
                path = root / f"{dataset}-{method}-{seed}.csv"
                for suffix in (".before.txt", ".after.txt"):
                    assert path.with_suffix(suffix).is_file()
                reader = native_process if method.startswith("hnswlib-") else (
                    lambda path: read_process("stronger-baselines", path))
                new_rows, new_digests = reader(path)
                rows.extend(new_rows)
                digests.update(new_digests)
    phases = ("coverage", "coverage-native") if require_native else ("coverage",)
    for phase in phases:
        actual = WORK / "results" / phase
        if (actual / "complete").is_file():
            for path in sorted(actual.glob("*.csv")):
                for suffix in (".before.txt", ".after.txt"):
                    assert path.with_suffix(suffix).is_file()
                if phase == "coverage-native":
                    new_rows, new_digests = native_process(path)
                else:
                    new_rows, new_digests = read_process("recall-coverage", path)
                assert not digests.keys() & new_digests.keys(), "duplicate measured operating point"
                rows.extend(new_rows)
                digests.update(new_digests)
    write_csv(out / "process.csv", rows)
    snapshots = [path.with_suffix(suffix) for group in ("test", "validation", *phases)
                 for path in (WORK / "results" / group).glob("*.csv")
                 for suffix in (".before.txt", ".after.txt")]
    clocks = sorted({int(re.search(r"CPU8_kHz=(\d+)", path.read_text())[1]) for path in snapshots})
    (out / "measurement-metadata.txt").write_text(f"{len(snapshots)} snapshots, CPU8 kHz: {clocks}\n")
    return rows, digests


def summarize(rows, digests, out):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["method"], row["ef"])].append(row)
    summary = []
    for (dataset, method, ef), group in grouped.items():
        assert len(group) == 3
        assert len({row["index_bytes"] for row in group}) == len({row["recall_pct"] for row in group}) == 1
        checks = [digests[(dataset, method, seed, ef)] for seed in (1, 2, 3)]
        assert all(check == checks[0] for check in checks), (dataset, method, ef)
        assert sorted(map(int, checks[0])) == list(range(8704, 9088))
        record = dict(dataset=dataset, method=method, ef=ef, index_bytes=group[0]["index_bytes"])
        for key in ("recall_pct", "qps", "p95_us", "median_us", "query_rss_mib", "peak_rss_mib",
                    "ndis_mean", "matrix_pct", "prep_us", "score_us", "restore_us"):
            record[key] = median(row[key] for row in group)
        summary.append(record)
    write_csv(out / "summary.csv", summary)
    bypoint = {(r["dataset"], r["method"], r["ef"]): r for r in summary}
    verification = []
    for dataset, ef in CUSTOM.items():
        original = digests[(dataset, "row", 1, ef)]
        for method in ("physical-row", "full", "fixed125", "compact125", "fixed200", "compact200",
                       "physical-compact200", "vector200"):
            candidate = digests[(dataset, method, 1, ef)]
            mismatches = [sum(original[q][i] != candidate[q][i] for q in original) for i in range(3)]
            verification.append(dict(dataset=dataset, method=method, ef=ef,
                answer_hash_mismatches=mismatches[0], trace_hash_mismatches=mismatches[1],
                scored_count_mismatches=mismatches[2], query_count=len(original)))
            if not method.startswith("physical-"):
                assert mismatches == [0, 0, 0], (dataset, method, mismatches)
    write_csv(out / "verification.csv", verification)
    return grouped, bypoint, verification


def retained(grouped, record, verification, out):
    rows = []
    def seeds(dataset, method, ef):
        return {row["seed"]: row for row in grouped[(dataset, method, ef)]}
    for dataset, ef in CUSTOM.items():
        budget_base = record[(dataset, "row", ef)]["index_bytes"]
        target = record[(dataset, "row", ef)]["recall_pct"]
        full = seeds(dataset, "full", ef)
        for base_method in ("row", "physical-row"):
            check = next((row for row in verification if row["dataset"] == dataset and row["method"] == base_method), None)
            if check and (check["answer_hash_mismatches"] or check["trace_hash_mismatches"]):
                continue
            base = seeds(dataset, base_method, ef)
            for method in ("fixed125", "compact125", "fixed200", "compact200", "physical-compact200", "vector200"):
                check = next(row for row in verification if row["dataset"] == dataset and row["method"] == method)
                if check["answer_hash_mismatches"] or check["trace_hash_mismatches"]:
                    continue
                current = seeds(dataset, method, ef)
                p95_retain, qps_retain, p95_gain, qps_gain = [], [], [], []
                for seed, entry in base.items():
                    b, f, c = entry["p95_us"], full[seed]["p95_us"], current[seed]["p95_us"]
                    if b > f:
                        p95_retain.append(100 * (b - c) / (b - f))
                    p95_gain.append(100 * (b - c) / b)
                    b, f, c = entry["qps"], full[seed]["qps"], current[seed]["qps"]
                    if f > b:
                        qps_retain.append(100 * (c - b) / (f - b))
                    qps_gain.append(100 * (c - b) / b)
                rows.append(dict(dataset=dataset, ef=ef, baseline=base_method, method=method,
                    recall_pct=target, actual_budget_multiple=current[1]["index_bytes"] / budget_base,
                    p95_gain_pct=median(p95_gain), p95_gain_min_pct=min(p95_gain), p95_gain_max_pct=max(p95_gain),
                    qps_gain_pct=median(qps_gain), qps_gain_min_pct=min(qps_gain), qps_gain_max_pct=max(qps_gain),
                    both_win_seeds=sum(a > 0 and b > 0 for a, b in zip(p95_gain, qps_gain)),
                    p95_retained_pct=median(p95_retain) if len(p95_retain) == 3 else "",
                    qps_retained_pct=median(qps_retain) if len(qps_retain) == 3 else "",
                    p95_positive_denominators=len(p95_retain), qps_positive_denominators=len(qps_retain)))
    write_csv(out / "retained.csv", rows)


def frontiers(record, out):
    rows = []
    for dataset, ef in CUSTOM.items():
        baseline = record[(dataset, "row", ef)]
        target, base = baseline["recall_pct"], baseline["index_bytes"]
        valid = [row for row in record.values() if row["dataset"] == dataset and row["recall_pct"] >= target]
        for label, max_bytes in (("1.25x", base * 5 // 4), ("2x", base * 2), ("uncapped", float("inf"))):
            pool = [row for row in valid if row["index_bytes"] <= max_bytes]
            for group, subset in (
                ("all", pool),
                ("without-matrix", [row for row in pool if row["method"] in (
                    "row", "physical-row", "physical-sorted", "vector200", "faiss-sq8",
                    "faiss-fp16", "faiss-fp32", "faiss-rabitq4", "faiss-rabitq8",
                    "hnswlib-stock", "hnswlib-rvv")])):
                for metric, pick in (("p95_us", min), ("qps", max)):
                    best = pick(subset, key=lambda row: row[metric])
                    rows.append(dict(**best, cap=label, group=group, selected_by=metric,
                                     recall_floor_pct=target, budget_multiple=best["index_bytes"] / base))
    write_csv(out / "heldout-frontier.csv", rows)


def paired_layouts(grouped, digests, out):
    comparisons = (
        ("fixed125", "compact125"),
        ("fixed200", "compact200"),
        ("vector200", "fixed200"),
        ("vector200", "compact200"),
        ("physical-row", "physical-compact200"),
    )
    rows = []
    for dataset, ef in CUSTOM.items():
        for baseline, method in comparisons:
            changes = []
            for seed in (1, 2, 3):
                a, b = ((dataset, name, seed, ef) for name in (baseline, method))
                assert digests[a] == digests[b], (a, b)
                old, new = (next(row for row in grouped[(dataset, name, ef)] if row["seed"] == seed)
                            for name in (baseline, method))
                assert old["recall_pct"] == new["recall_pct"]
                qps = 100 * (new["qps"] / old["qps"] - 1)
                p95 = 100 * (1 - new["p95_us"] / old["p95_us"])
                changes.append((qps, p95))
            qps, p95 = zip(*changes)
            rows.append(dict(dataset=dataset, baseline=baseline, method=method, ef=ef,
                baseline_bytes=old["index_bytes"], method_bytes=new["index_bytes"], recall_pct=new["recall_pct"],
                qps_gain_pct=median(qps), qps_gain_min_pct=min(qps), qps_gain_max_pct=max(qps),
                p95_gain_pct=median(p95), p95_gain_min_pct=min(p95), p95_gain_max_pct=max(p95),
                both_win_seeds=sum(x > 0 and y > 0 for x, y in changes)))
    write_csv(out / "layout-pairs.csv", rows)


if __name__ == "__main__":
    require_native = "--main-only" not in sys.argv
    output = WORK / ("summary" if require_native else "summary-main")
    raw, digests = process(output, require_native)
    grouped, records, checks = summarize(raw, digests, output)
    retained(grouped, records, checks, output)
    frontiers(records, output)
    paired_layouts(grouped, digests, output)
