"""Tighten the FP32 recall brackets on the same measured holdout."""
import fcntl
from run_decision_k3 import METHODS, SEEDS, STUDY, WORK, measure

GRIDS = {"sift": (49, 50, 51), "deep": (63, 66, 68)}
out = WORK / "results" / "quality-refine"
out.mkdir(exist_ok=True)
with (STUDY / "cpu8-layout.lock").open("w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    for seed in SEEDS:
        datasets = ("deep", "sift") if seed == 2 else ("sift", "deep")
        for dataset in datasets:
            measure(out, dataset, METHODS[0], seed, GRIDS[dataset])
