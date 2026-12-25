"""Recompute TileWalk comparisons from the released K3 measurements."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_table(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_table(name, rows):
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def grouped(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in fields)].append(row)
    return groups


def agree(rows, *fields):
    for field in fields:
        require(len({r[field] for r in rows}) == 1, f"Mismatch in {field}: {rows[0]}")


def timings(name, expected_count):
    rows = read_table(name)
    require(len(rows) == expected_count, f"Unexpected record count in {name}")
    for i, row in enumerate(rows, 2):
        location = f"{name}, line {i}"
        elapsed = [int(row[f"batch{j}_ns"]) for j in range(3)]
        require(min(elapsed) > 0 and float(row["p95_us"]) > 0, location)
        qps = 384e9 / median(elapsed)
        recall = 100 * int(row["hits"]) / (384 * 10)
        require(math.isclose(qps, float(row["qps"]), rel_tol=1e-12), location)
        require(0 <= recall <= 100 and math.isclose(recall, float(row["recall_pct"])), location)
        if "mean_us" in row:
            require(math.isclose(1e6 / qps, float(row["mean_us"])), location)
        for field in ("qps", "recall_pct", "p95_us"):
            row[field] = float(row[field])
    return rows


def throughput_gain(base, other):
    return 100 * (other["qps"] / base["qps"] - 1)


def tail_drop(base, other):
    return 100 * (1 - other["p95_us"] / base["p95_us"])


def aggregate(rows):
    agree(rows, "index_bytes", "ef", "membership", "answers_sha256", "hits")
    require(len({row["seed"] for row in rows}) == len(rows), "Duplicate seed")
    result = rows[0].copy()
    for key in ("qps", "p95_us"):
        result[key] = median(r[key] for r in rows)
    return result


def allocation():
    layouts, full = [], []
    runs = timings("allocation.csv", 29)
    for (ds, first, budget), block in sorted(grouped(runs, "ds", "first", "budget").items()):
        agree(block, "answers_sha256", "trace_digest", "hits", "ef", "base_bytes")
        methods = grouped(block, "method")
        seeds = {tuple(sorted(r["seed"] for r in rows)) for rows in methods.values()}
        require(len(seeds) == 1, "Unmatched allocation seeds")
        points = {method: aggregate(rows) for (method,), rows in methods.items()}
        if budget == "0":
            vector, matrix = points["rvv"], points["exact"]
            agree(block, "membership", "index_bytes")
            full.append(dict(ds=ds, first=first, index_bytes=matrix["index_bytes"],
                             vector_qps=vector["qps"], matrix_qps=matrix["qps"],
                             gain_pct=throughput_gain(vector, matrix)))
            continue
        require(budget == "4" and all(int(r["index_bytes"]) <= 4 * int(r["base_bytes"])
                                      for r in block), "Allocation exceeds limit")
        whole, same, compact = (points[m] for m in ("round", "same", "exact"))
        agree([whole, same], "membership", "members", "covered_pct")
        t0, t1, t2 = [1e6 / r["qps"] for r in (whole, same, compact)]
        share = 100 * (t1 - t2) / (t0 - t2) if t0 > t2 else "NA"
        layouts.append(dict(ds=ds, first=first, recall_pct=whole["recall_pct"],
                            whole_us=t0, same_us=t1, compact_us=t2,
                            whole_coverage_pct=whole["covered_pct"],
                            compact_coverage_pct=compact["covered_pct"],
                            coverage_share_pct=share, qps_gain_pct=throughput_gain(whole, compact),
                            p95_drop_pct=tail_drop(whole, compact)))
    require(len(layouts) == 5 and len(full) == 2, "Incomplete allocation study")
    return layouts, full


def equal_cap():
    output = []
    runs = timings("equal_cap.csv", 156)
    for (ds, first), block in sorted(grouped(runs, "ds", "first").items()):
        agree(block, "cap_bytes")
        target = 95 if ds == "turing" else 96
        encoding = "shift" if ds == "sift" else "residual"
        points = defaultdict(dict)
        for (method, ef), rows in grouped(block, "method", "ef").items():
            require({r["seed"] for r in rows} == {"17", "29"}, "Incomplete seed pair")
            point = aggregate(rows)
            require(int(point["index_bytes"]) <= int(point["cap_bytes"]), "Index over cap")
            points[method][ef] = point

        def best(method):
            eligible = [p for p in points[method].values() if p["recall_pct"] >= target]
            return max(eligible, key=lambda p: p["qps"])

        faiss = best("faiss")
        matrix = best(encoding + "ime")
        vector = points[encoding + "rvv"][matrix["ef"]]
        agree([vector, matrix], "membership", "index_bytes", "answers_sha256", "hits", "rerank")
        require(faiss["cap_bytes"] == faiss["index_bytes"], "Inconsistent Faiss cap")
        output.append(dict(ds=ds, first=first, target_pct=target, cap_bytes=faiss["cap_bytes"],
                           compact_bytes=matrix["index_bytes"], faiss_ef=faiss["ef"], compact_ef=matrix["ef"],
                           faiss_recall_pct=faiss["recall_pct"], compact_recall_pct=matrix["recall_pct"],
                           faiss_qps=faiss["qps"], compact_qps=matrix["qps"],
                           qps_gain_pct=throughput_gain(faiss, matrix), faiss_p95_us=faiss["p95_us"],
                           compact_p95_us=matrix["p95_us"], p95_drop_pct=tail_drop(faiss, matrix),
                           matched_vector_qps=vector["qps"], matrix_vs_vector_pct=throughput_gain(vector, matrix)))
    require(len(output) == 5, "Incomplete equal-cap study")
    return output


def supplement():
    runs = timings("supplement/runs.csv", 1020)
    pairs = grouped(runs, "config_id", "block_id", "pair_id")
    require(len(pairs) == 260, "Unexpected number of paired rounds")
    rounds = defaultdict(list)
    for (config, block, rep), rows in pairs.items():
        agree(rows, "batch_hash", "order_hash", "seed", "hits", "answers_sha256", "ef")
        by_method = {r["variant"]: r for r in rows}
        require(len(by_method) == len(rows) and all(r["exit_code"] == "0" for r in rows),
                f"Duplicate or failed timing at {config}/{block}/{rep}")
        rounds[config, block].append(by_method)

    contrasts = [("W", "S"), ("S", "Cplus"), ("W", "Cplus"), ("W", "C"),
                 ("S", "C"), ("Cplus", "C"), ("V", "C"), ("V0", "V32"),
                 ("V32", "M32"), ("V0", "M32"), ("G", "L")]
    for base in ("frequency", "C"):
        for other in ("random42", "random43", "random44", "degree", "frequency", "density", "C"):
            if base != other:
                contrasts.append((base, other))
    result = []
    for (config, block), reps in sorted(rounds.items()):
        require(len(reps) in (5, 10) and all(r.keys() == reps[0].keys() for r in reps), config)
        for a, b in contrasts:
            if a not in reps[0] or b not in reps[0]:
                continue
            gains = [throughput_gain(r[a], r[b]) for r in reps]
            drops = [tail_drop(r[a], r[b]) for r in reps]
            savings = [float(r[a]["mean_us"]) - float(r[b]["mean_us"]) for r in reps]
            result.append(dict(config_id=config, block_id=block, baseline=a, variant=b,
                               rounds=len(reps), qps_gain_pct=median(gains), min_gain=min(gains),
                               max_gain=max(gains), wins=sum(x > 0 for x in gains),
                               p95_drop_pct=median(drops), min_drop=min(drops), max_drop=max(drops),
                               tail_wins=sum(x > 0 for x in drops), saved_us=median(savings)))
    require(len(result) == 128, "Incomplete supplemental comparisons")
    checks = read_table("supplement/checks.csv")
    require(len(checks) == 274 and all(r["check"] == "PASS" for r in checks), "Trace status")
    for row in checks:
        require(math.isclose(int(row["served"]) / int(row["eligible"]), float(row["coverage"])),
                "Inconsistent candidate coverage")
    return result


def main():
    layouts, full = allocation()
    external = equal_cap()
    paired = supplement()
    for name, rows in [("allocation", layouts), ("full", full), ("equal_cap", external), ("paired", paired)]:
        write_table(name + ".csv", rows)
        print(f"results/{name}.csv: {len(rows)} comparisons")
    for row in external:
        print(f"{row['ds']} / {row['first']}: QPS vs Faiss {row['qps_gain_pct']:+.1f}%, "
              f"matrix vs matched vector {row['matrix_vs_vector_pct']:+.2f}%")


if __name__ == "__main__":
    main()
