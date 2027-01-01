"""Measure queue-placement PMU counters for auto-vectorized and scalar pop_min builds on K3."""
import fcntl
import platform
from pathlib import Path
import subprocess
import run_supplement as bench
import queue_stage as stage

if platform.machine() != "riscv64" or b"K3" not in Path("/proc/device-tree/model").read_bytes():
    raise RuntimeError("K3 only")
w = bench.WORK
out = w / "results" / "queue-stage-autovec-ab-20261218"


def build_scalar_stage():
    script = (w / "build_queue_stage.sh").read_text()
    old = '    "$work/queue_stage.o" replay_scalar.o "$root/build/ime_kernel.o" \\\n'
    new = '    "$work/queue_stage.o" replay_scalar.o "$root/build/ime_kernel.o" "$work/MinimaxHeap.novec.o" \\\n'
    if old not in script:
        raise RuntimeError("could not locate queue-stage object list")
    script = script.replace('-o "$work/queue_stage"', '-o "$work/queue_stage_novec"')
    script = script.replace(old, new, 1)
    target = w / "build_queue_stage_novec.sh"
    target.write_text(script)
    subprocess.run(["bash", target], check=True)


if "build" in __import__("sys").argv:
    stage.compile_stage()
    build_scalar_stage()

plans = [("sift", (1112, 5112, 1111, 5111, 1113, 5113)),
         ("deep", (1104, 7104, 1103, 7103, 1105, 7105))]
binaries = {"autovec": w / "queue_stage", "scalar": w / "queue_stage_novec"}
with (bench.STUDY / "cpu8-layout.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    for seed in (1, 2, 3):
        for ds, codes in plans:
            for build, binary in binaries.items():
                dim, queries, _ = bench.BASESETS[ds]
                for method in ("ime_full_tile_inline@20", "rvv_neighborhood_inline@20"):
                    prefix = out / build / f"{ds}-{method}-{seed}"
                    bench.log_run(prefix, bench.execution(binary, "serve", dim, bench.graph(ds), queries,
                        w / "assets" / f"{ds}-9216", 9216, method, seed, "measure", *codes))
print("queue-stage autovec/scalar PMU A/B complete", flush=True)
