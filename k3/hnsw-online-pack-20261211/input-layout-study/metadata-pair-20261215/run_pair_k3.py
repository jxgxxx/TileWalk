"""Rerun C/D with vector-ID indexed metadata in a compact contiguous table."""

import fcntl
import hashlib
from pathlib import Path
import platform
import sys

WORK = Path(__file__).resolve().parent
AB = WORK.parent / "metadata-ablation-20261215"
sys.dont_write_bytecode = True
sys.path.insert(0, str(AB))
import run_ablation_k3 as ablation

METHODS = ("ime_tile_codes_only", "ime_full_tile_inline", "ime_tile_same_stride")


def main():
    if platform.machine() != "riscv64":
        raise RuntimeError("Run on K3")
    protocol = ablation.protocol
    protocol.WORK = WORK
    out = WORK / "results"
    out.mkdir(exist_ok=True)
    with (protocol.STUDY / "cpu8-layout.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with (out / "provenance.txt").open("w") as log:
            print(platform.uname(), file=log)
            for name in ("serving_decision", "serving_decision.cpp", "serving_kernels.inc", Path(__file__).name):
                path = WORK / name
                print(hashlib.sha256(path.read_bytes()).hexdigest(), path, file=log)
            for dataset in ablation.POINTS:
                assets = WORK / "assets" / dataset
                assets.mkdir(parents=True, exist_ok=True)
                for name in ("graph.faiss", "rows", "truth.ids", "codes.tiles", "full.tiles", "pair.metadata"):
                    parent = AB if name != "pair.metadata" else WORK.parent / "serving-20261214"
                    original = parent / "assets" / dataset / name
                    path = assets / name
                    if not path.is_symlink():
                        path.symlink_to(original)
                    if path.resolve(strict=True) != original.resolve(strict=True):
                        raise ValueError(f"Unexpected input symlink: {path}")
                    print(f"{dataset} {name} {path.stat().st_size} {path.resolve()}", file=log)
        for seed in (1, 2, 3):
            for offset, (dataset, ef) in enumerate(ablation.POINTS.items()):
                rotate = (seed + offset - 1) % len(METHODS)
                for method in METHODS[rotate:] + METHODS[:rotate]:
                    protocol.measure(out, dataset, method, seed, ef)


if __name__ == "__main__":
    main()
