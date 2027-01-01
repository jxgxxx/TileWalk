"""Prepare paired K3 controls under the same logical byte caps, then benchmark."""
from array import array
import csv
import fcntl
import hashlib
import mmap
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys

WORK = Path(__file__).resolve().parent
STUDY = WORK.parent
SUPPLEMENT = STUDY / "supplement-20261216"
FRONT = STUDY / "budget-frontier-20261215"
ROUTE = STUDY / "route-validation-20261216"
sys.dont_write_bytecode = True
sys.path.insert(0, str(SUPPLEMENT))
import run_supplement as harness

harness.WORK = WORK
STARTS = {"validation": 8192, "test": 8576}
CUSTOM = {"sift": 144, "deep": 104}
WIDTHS = (28, 36, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 88, 96, 104, 112,
          128, 144, 160, 176, 200, 240, 320, 400)
METHODS = {
    "row": "rvv_row_inline",
    "physical-row": "physical:rvv_row_inline",
    "physical-sorted": "physical:rvv_row_inline",
    "full": "ime_full_tile_inline",
    "fixed125": "budget-125-candidates",
    "compact125": "budget-125-density",
    "fixed200": "budget-200-candidates",
    "compact200": "budget-200-density",
    "physical-compact200": "physical:budget-200-density",
    "vector200": "vector:budget-200-candidates",
    "faiss-sq8": "faiss_sq8",
    "faiss-fp16": "faiss_fp16",
    "faiss-fp32": "faiss_fp32",
    "faiss-rabitq4": "faiss_rabitq4",
    "faiss-rabitq8": "faiss_rabitq8",
    "hnswlib-stock": "hnswlib_stock",
    "hnswlib-rvv": "hnswlib_rvv",
}
CALIBRATED = ("faiss-sq8", "faiss-fp16", "faiss-fp32", "faiss-rabitq4", "faiss-rabitq8",
              "physical-sorted", "hnswlib-stock", "hnswlib-rvv")
MISSING = 0xffffffff


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def training(dataset, method):
    with (FRONT / "training" / f"{dataset}-{method}.csv").open(newline="") as stream:
        return {int(row["node"]): tuple(int(row[k]) for k in ("visits", "candidates", "time_ns"))
                for row in csv.DictReader(stream)}


def compact(dataset, folder, physical, cap, reference, source, ranked, dim):
    tag = f"budget-{cap}-density"
    row_bytes = dim + 16
    stride = 32 * row_bytes
    map_bytes = 4_000_000
    id_bytes = (folder / "original.ids").stat().st_size if physical else 0
    base = sum((folder / name).stat().st_size for name in ("graph.faiss", "rows"))
    max_bytes = reference * cap // 100
    room = max_bytes - base - id_bytes - map_bytes
    selected = {}
    for node, width, _ in ranked:
        cost = width * row_bytes
        if room < 8 * row_bytes:
            break
        if cost <= room:
            selected[node] = width
            room -= cost
    if not selected:
        raise ValueError("budget could not buy any blocks")
    mapping = array("I", [MISSING]) * 1_000_000
    layout = folder / f"{tag}.tiles"
    temp = layout.with_suffix(".tmp")
    offset = 0
    with temp.open("wb") as stream:
        for node, width in sorted(selected.items()):
            begin = node * stride
            if offset % 128:
                raise ValueError("matrix offset is not aligned")
            mapping[node] = ((offset // 128) << 2) | (width // 8 - 1)
            for chunk in range(begin, begin + 32 * dim, 1024):
                stream.write(source[chunk:chunk + 32 * width])
            fields = begin + 32 * dim
            stream.write(source[fields:fields + 16 * width])
            offset += width * row_bytes
    if temp.stat().st_size != offset:
        raise ValueError("incomplete matrix payload")
    temp.replace(layout)
    if physical:
        ids = array("I")
        with (folder / "original.ids").open("rb") as stream:
            ids.fromfile(stream, len(mapping))
        mapping = array("I", (mapping[i] for i in ids))
    path = folder / f"{tag}.map"
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        mapping.tofile(stream)
    temp.replace(path)
    return dict(dataset=dataset, method=("physical-" if physical else "") + f"compact{cap}",
                retained_blocks=len(selected), mean_lanes=sum(selected.values()) / len(selected),
                cap_index_bytes=max_bytes, actual_index_bytes=base + id_bytes + map_bytes + offset)


def prepare(dataset):
    dim, _, _ = harness.BASESETS[dataset]
    base = WORK / "assets" / dataset
    validate, test, physical = (base / name for name in ("validation", "test", "physical"))
    for folder in (validate, test, physical):
        folder.mkdir(parents=True, exist_ok=True)
    from_supplement = SUPPLEMENT / "assets" / f"{dataset}-9216"
    for folder in (validate, test):
        for name in ("rows", "graph.faiss", "sq8.faiss", "fp16.faiss", "full.tiles"):
            harness.link(folder, from_supplement / name)
    harness.link(validate, SUPPLEMENT / "assets" / f"{dataset}-8192" / "truth.ids")
    harness.link(test, ROUTE / "assets" / f"{dataset}-8576" / "truth.ids")
    for cap in (125, 200):
        for suffix in ("map", "tiles", "rvv"):
            name = f"budget-{cap}-candidates.{suffix}"
            harness.link(test, from_supplement / name)
    if not (physical / "original.ids").exists():
        with (base / "physical.log").open("w") as logs:
            command = [str(WORK / "serving_decision"), "prepare-physical", str(dim), str(test), str(physical)]
            subprocess.run(["taskset", "-c", "5", *command], stdout=logs, stderr=logs, check=True)
    harness.link(physical, test / "truth.ids")
    sorted_graph = base / "sorted.faiss"
    if not sorted_graph.exists():
        temporary = sorted_graph.with_suffix(".tmp")
        subprocess.run([str(WORK / "serving_decision"), "sort-physical-graph", str(dim),
                        str(physical / "graph.faiss"), str(temporary)], check=True)
        temporary.replace(sorted_graph)
    for split in STARTS:
        folder = base / f"sorted-{split}"
        folder.mkdir(exist_ok=True)
        harness.link(folder, sorted_graph, "graph.faiss")
        for name in ("rows", "original.ids"):
            harness.link(folder, physical / name)
        harness.link(folder, base / split / "truth.ids")
    for bits in (4, 8):
        file = base / f"faiss_rabitq{bits}.faiss"
        if not file.exists():
            temporary = file.with_suffix(".tmp")
            with file.with_suffix(".log").open("w") as log:
                subprocess.run([str(WORK / "serving_decision"), "prepare-rabitq", str(dim),
                                str(harness.graph(dataset)), str(temporary), str(bits)],
                               stdout=log, stderr=log, check=True,
                               env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
            temporary.replace(file)
        for folder in (validate, test):
            harness.link(folder, file)
    a, b = training(dataset, "rvv_row_inline"), training(dataset, "ime_full_tile_inline")
    if a.keys() != b.keys() or any(a[node][:2] != b[node][:2] for node in a):
        raise ValueError("training traces differ")
    stride = 32 * (dim + 16)
    reference = sum((test / name).stat().st_size for name in ("graph.faiss", "rows"))
    with (test / "full.tiles").open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as source:
        ranked = []
        for node in a:
            savings = a[node][2] - b[node][2]
            if savings <= 0:
                continue
            fields = node * stride + 32 * dim
            # Scale is strictly positive on occupied contiguous Faiss neighbor slots.
            width = next(w for w in (32, 24, 16, 8)
                         if struct.unpack_from("<Q", source, fields + 16 * (w - 8))[0])
            ranked.append((node, width, savings))
        ranked.sort(key=lambda entry: (-entry[2] / entry[1], entry[0]))
        rows = [compact(dataset, test, False, cap, reference, source, ranked, dim) for cap in (125, 200)]
        rows.append(compact(dataset, physical, True, 200, reference, source, ranked, dim))
    for cap in (125, 200):
        slug = f"budget-{cap}-candidates"
        size = (test / f"{slug}.tiles").stat().st_size
        rows.append(dict(dataset=dataset, method=f"fixed{cap}", retained_blocks=size // stride, mean_lanes=32,
                         cap_index_bytes=reference * cap // 100,
                         actual_index_bytes=reference + size + (test / f"{slug}.map").stat().st_size))
    write_csv(WORK / "provenance" / f"{dataset}-layouts.csv", rows)
    print(f"{dataset} assets prepared", flush=True)


def measure(dataset, name, seed, efs, split, output=None):
    dim, queries, _ = harness.BASESETS[dataset]
    method = METHODS[name]
    directory = f"sorted-{split}" if name == "physical-sorted" else (
        "physical" if method.startswith("physical:") else split)
    assets = WORK / "assets" / dataset / directory
    native = name.startswith("hnswlib")
    program = WORK / ("hnswlib_bench" if native else "serving_decision")
    graph = WORK / "native" / f"{dataset}.hnsw" if native else harness.graph(dataset)
    mode = "calibrate" if split == "validation" else "measure"
    path = WORK / "results" / (output or split) / f"{dataset}-{name}-{seed}"
    harness.log_run(path, harness.execution(program, "serve", dim, graph, queries, assets,
                                            STARTS[split], method, seed, mode, *efs))
    return path.with_suffix(".csv")


def calibrated_widths(dataset, externals):
    ef = CUSTOM[dataset]
    internal = measure(dataset, "row", 1, (ef,), "validation")
    with internal.open(newline="") as stream:
        target = int(next(csv.DictReader(stream))["hits"])
    frozen = {}
    rows = []
    for name in externals:
        data = measure(dataset, name, 1, WIDTHS, "validation")
        with data.open(newline="") as stream:
            candidates = [(int(row["ef"]), int(row["hits"])) for row in csv.DictReader(stream)]
        match = min(candidates, key=lambda pair: (pair[1] < target, abs(pair[1] - target), pair[0]))
        position = candidates.index(match)
        ceiling = max(hits for _, hits in candidates)
        # Large recall deficits make expensive timing at high ef irrelevant to the comparison.
        timed = ceiling >= target - 12  # At most about one percentage point short of the target.
        # Lock the selected point and its neighbors before inspecting the test queries.
        chosen = candidates[max(0, position - 1):position + 2]
        if timed:
            frozen[name] = tuple(width for width, _ in chosen)
        rows.extend(dict(dataset=dataset, method=name, ef=width, validation_hits=hits,
                         target_hits=target, selected=int(width == match[0]),
                         validation_max_hits=ceiling, timed=int(timed)) for width, hits in chosen)
    write_csv(WORK / "provenance" / f"{dataset}-{externals[0]}-selection.csv", rows)
    return frozen


def main(phase):
    if platform.machine() != "riscv64" or sys.byteorder != "little":
        raise RuntimeError("K3 and little endian required")
    if phase == "prepare":
        for dataset in CUSTOM:
            prepare(dataset)
        return
    if phase in ("coverage", "coverage-native"):
        # Extend quality coverage where the initial validation bracket missed the test floor.
        if phase == "coverage":
            points = {"sift": {"faiss-fp32": (44, 48, 52), "physical-row": (148, 152)},
                      "deep": {"faiss-fp32": (72, 76), "physical-sorted": (104, 112)}}
        else:
            points = {dataset: {name: (width,) for name in CALIBRATED[-2:]}
                      for dataset, width in (("sift", 64), ("deep", 80))}
        with (STUDY / "cpu8-layout.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for dataset, methods in points.items():
                for seed in (1, 2, 3):
                    for method, widths in methods.items():
                        measure(dataset, method, seed, widths, "test", phase)
            (WORK / "results" / phase / "complete").touch()
        return
    native = phase == "native"
    if phase not in ("main", "native"):
        raise ValueError(phase)
    externals = CALIBRATED[-2:] if native else CALIBRATED[:-2]
    names = list(externals) if native else [name for name in METHODS if name not in CALIBRATED] + list(externals)
    values = WORK / "provenance"
    with (STUDY / "cpu8-layout.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with (values / f"{phase}-environment.txt").open("w") as stream:
            print(platform.uname(), Path("/proc/device-tree/model").read_bytes().rstrip(b"\0"), file=stream)
            files = list(WORK.glob("*.py")) + list(WORK.glob("*.cpp")) + list(WORK.glob("*.inc"))
            files.append(WORK / ("hnswlib_bench" if native else "serving_decision"))
            for dataset in CUSTOM:
                base = WORK / "assets" / dataset
                files.extend((base / "validation/truth.ids", base / "test/truth.ids", harness.graph(dataset)))
                if native:
                    files.append(WORK / "native" / f"{dataset}.hnsw")
            subprocess.run(["sha256sum", *map(str, files)], stdout=stream, check=True)
        for dataset, ef in CUSTOM.items():
            frozen = calibrated_widths(dataset, externals)
            active = [name for name in names if name not in externals or name in frozen]
            for seed in (1, 2, 3):
                offset = (seed - 1) * (len(active) // 3 or 1)
                for name in active[offset:] + active[:offset]:
                    measure(dataset, name, seed, frozen.get(name, (ef,)), "test")


if __name__ == "__main__":
    main(sys.argv[1])
