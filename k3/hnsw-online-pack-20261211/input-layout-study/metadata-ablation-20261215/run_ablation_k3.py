"""Prepare compact code tiles and run the full-query HNSW ablation on K3."""

import fcntl
import hashlib
import os
import platform
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parent
SOURCE = WORK.parent / "decision-20261215"
sys.dont_write_bytecode = True
sys.path.insert(0, str(SOURCE))
import run_decision_k3 as protocol

POINTS = {"sift": (40, 144), "deep": (44, 104)}
METHODS = ("rvv_row_inline", "rvv_neighborhood_inline", "ime_tile_codes_only",
           "ime_full_tile_inline", "ime_tile_same_stride")
COUNT = 1_000_000


def prepare_tiles(dataset):
    dim = protocol.DATASETS[dataset][0]
    source = SOURCE / "assets" / dataset
    target = WORK / "assets" / dataset
    target.mkdir(parents=True, exist_ok=True)
    for name in ("graph.faiss", "rows", "neighborhood.rows", "full.tiles", "truth.ids"):
        link = target / name
        if not link.is_symlink():
            link.symlink_to(source / name)
        if link.resolve(strict=True) != (source / name).resolve(strict=True):
            raise RuntimeError(f"Unexpected input symlink: {link}")
    full, codes = target / "full.tiles", target / "codes.tiles"
    code_bytes = 32 * dim
    stride = code_bytes + 32 * 16
    if full.stat().st_size != COUNT * stride:
        raise RuntimeError(f"Unexpected tile size: {full}")
    if codes.exists():
        if codes.stat().st_size != COUNT * code_bytes:
            raise RuntimeError(f"Invalid prepared asset: {codes}")
        return
    temporary = codes.with_suffix(".tmp")
    begin = time.monotonic()
    digest = hashlib.sha256()
    with full.open("rb") as src, temporary.open("wb") as dst:
        for first in range(0, COUNT, 1024):
            block_count = min(1024, COUNT - first)
            block = src.read(block_count * stride)
            if len(block) != block_count * stride:
                raise RuntimeError(f"Short read: {full}")
            block_view = memoryview(block)
            packed = bytearray(block_count * code_bytes)
            for i in range(block_count):
                packed[i * code_bytes:(i + 1) * code_bytes] = block_view[i * stride:i * stride + code_bytes]
            dst.write(packed)
            digest.update(packed)
        dst.flush()
        os.fsync(dst.fileno())
    if temporary.stat().st_size != COUNT * code_bytes:
        raise RuntimeError(f"Incomplete generated asset: {temporary}")
    temporary.replace(codes)
    print(f"prepared {dataset} {codes.stat().st_size} bytes in {time.monotonic()-begin:.2f}s "
          f"sha256={digest.hexdigest()}", flush=True)


def main():
    if platform.machine() != "riscv64":
        raise RuntimeError("Run on K3")
    protocol.WORK = WORK
    out = WORK / "results"
    out.mkdir(exist_ok=True)
    with (protocol.STUDY / "cpu8-layout.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for dataset in POINTS:
            prepare_tiles(dataset)
        with (out / "provenance.txt").open("w") as log:
            print(platform.uname(), file=log)
            for name in ("serving_decision", "serving_decision.cpp", "serving_kernels.inc", Path(__file__).name):
                path = WORK / name
                print(hashlib.sha256(path.read_bytes()).hexdigest(), path, file=log)
            for dataset, (_, query, start) in protocol.DATASETS.items():
                print(f"{dataset}: queries={query} source_start={start}", file=log)
                for path in sorted((WORK / "assets" / dataset).iterdir()):
                    print(f"{path.name}: {path.stat().st_size} bytes {path.resolve()}", file=log)
                    if path.name == "truth.ids":
                        print(f"truth_sha256={hashlib.sha256(path.read_bytes()).hexdigest()}", file=log)
        # Alternating the datasets and rotating the five paths limits order effects.
        for seed in (1, 2, 3):
            for offset, dataset in enumerate(POINTS if seed != 2 else reversed(POINTS)):
                rotate = (seed - 1 + offset * 3) % len(METHODS)
                for method in METHODS[rotate:] + METHODS[:rotate]:
                    protocol.measure(out, dataset, method, seed, POINTS[dataset])


if __name__ == "__main__":
    main()
