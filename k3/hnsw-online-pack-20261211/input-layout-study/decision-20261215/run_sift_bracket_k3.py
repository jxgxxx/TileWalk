"""Add an exploratory FP32 recall bracket after the frozen SIFT holdout missed."""
import fcntl
from run_decision_k3 import METHODS, SEEDS, STUDY, WORK, measure

out = WORK / "results" / "sift-bracket"
out.mkdir(exist_ok=True)
fp32 = (36, 40, 44, 48, 52, 56, 60, 64)
ime = (120, 144, 156)
with (STUDY / "cpu8-layout.lock").open("w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    for seed in SEEDS:
        pairs = [(METHODS[0], fp32), (METHODS[-1], ime)]
        if seed == 2:
            pairs.reverse()
        for method, efs in pairs:
            measure(out, "sift", method, seed, efs)
