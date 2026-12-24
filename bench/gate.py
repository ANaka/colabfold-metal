"""The Metal GEMM speed gate: cf-bench's plain and extended-epilogue GEMMs as shipped, held to this chip's own times.

    python3 bench/gate.py [--write] [--bench=<another build's cf-bench>]

An alternate --bench should print just one result per requested arm on stdout. Send diagnostics to stderr.

The answer gates (metal/<port>/gate.py) cannot see a kernel getting slower - the answers never move. 5646656b made
every lf_gemm 15x slower on the M2 and 0de9becb's extended instance 1.7x, and both passed every gate on the M5, whose
dynamic registers never felt them (docs/M2-TO-M5.md). This gate is the bench those were bisected with, at the shapes
that showed them, recorded per chip: it fails at 1.3x its baseline, and only on a chip that regressed - so an lf_gemm
change wants a run on an M1/M2 (static registers) as well as on the chip that wrote it.

The arms are what a port runs: `plain` is lf_gemm on the M1-M4 and the matrix units' GEMM on an M5; `ext` (an
extended epilogue) is lf_gemm's extended instance on the M3/M4, the matrix units' on an M5, and not taken on the M1/M2,
whose extended epilogues are off. (Until the knob cleanup the bench forced lf_gemm on an M5 through
LOCALFOLD_GEMM_TENSOR=0 and the extended instance on every chip through an EP bit; it measures what ships now, so the
M5's baseline was re-recorded and the M2's keeps only its plain shapes.) Each shape three times, the best of the three medians kept (a drifting clock moves the slow runs, not the fast one).
Baselines: bench/bench-baseline.<chip>-<GPU cores>c.json - speed differs between an M5 and an M5 Pro, so unlike
the answer gates a chip without its own file is not held to anyone's: it prints NEW, and --write records it.
"""
import json
import math
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)   # (this repository: the binaries sit at its top)
sys.path.insert(0, os.path.dirname(HERE))
from gate_baseline import chip  # noqa: E402

BENCH = os.path.join(REPO, "cf-bench")
LIMIT = 1.3
# (out, rows, in, arms): the M2's regression shape (whole 64-row tiles), the same with partial tiles, and a small one
SHAPES = [(1024, 66816, 256, "plain,ext"), (1024, 66850, 256, "plain"), (1024, 1024, 256, "plain,ext")]
# cf-bench prints the rate after each timing. Also accept a bare millisecond result from --bench.
RESULT = re.compile(r"(\w+)\s+(?:(\d+(?:\.\d+)?) ms(?:\s+\d+(?:\.\d+)? TFLOP/s)?|not taken here)", re.ASCII)


def gpu_cores():
    out = subprocess.run(["ioreg", "-rc", "AGXAccelerator"], capture_output=True, text=True).stdout
    m = re.search(r'"gpu-core-count" = (\d+)', out)
    return m.group(1) if m else "unknown"


def times(bench, shape, base):
    out, rows, k, arms = shape
    label = f"{out}x{rows}x{k}"
    requested = set(arms.split(","))
    best = {}
    for run in range(1, 4):
        p = subprocess.run([bench, str(out), str(rows), str(k), arms, "hhh", "7"], capture_output=True, text=True)
        if p.returncode:
            sys.exit(f"cf-bench {out} {rows} {k} {arms} failed:\n{p.stderr}")
        # Check every nonempty line. Extracting just the valid times can hide a second, malformed reply.
        results = [RESULT.fullmatch(line.strip()) for line in p.stdout.splitlines() if line.strip()]
        if len(results) != len(requested) or not all(results) or {r[1] for r in results} != requested:
            sys.exit(f"cf-bench {label} run {run} expected one result per arm ({arms})\n{p.stdout}")
        sample = {}
        for result in results:
            arm, value = result.groups()
            key = f"{label} {arm}"
            if arm == "ext" and not value and key not in base:  # M1/M2 explicitly skip ext
                continue
            ms = float(value or 0)
            if not math.isfinite(ms) or ms <= 0:
                sys.exit(f"cf-bench {key} run {run} has no valid timing\n{p.stdout}")
            sample[key] = ms
        if run > 1 and sample.keys() != best.keys():
            sys.exit(f"cf-bench {label} changed which arms ran on run {run}")
        for key, ms in sample.items():
            best[key] = min(best.get(key, ms), ms)
    return best


def main():
    write = "--write" in sys.argv
    # (--bench= times another build against this checkout's baseline: a commit's bench, to see the gate catch it)
    bench = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--bench=")), BENCH)
    if not os.path.exists(bench):
        sys.exit(f"no {bench}: bash build.sh bench")
    path = os.path.join(HERE, f"bench-baseline.{chip()}-{gpu_cores()}c.json")
    base = json.load(open(path)) if os.path.exists(path) else {}
    measured, failures = {}, 0
    for shape in SHAPES:
        measured.update(times(bench, shape, base))
    # Both ext shapes use the same aligned output width. gemmMulH must take both or skip both.
    requested_ext = sum("ext" in arms.split(",") for _, _, _, arms in SHAPES)
    if sum(key.endswith(" ext") for key in measured) not in (0, requested_ext):
        sys.exit("cf-bench took ext on only some of the requested shapes")
    for key, ms in measured.items():
        if key not in base:
            verdict = "NEW (no baseline)"
        elif ms > LIMIT * base[key]:
            verdict = f"FAIL: {ms / base[key]:.2f}x its baseline {base[key]:.3f} ms"
            failures += 1
        else:
            verdict = f"ok ({ms / base[key]:.2f}x)"
        print(f"{key:28s} {ms:9.3f} ms  {verdict}", flush=True)
    if write:
        json.dump(dict(sorted(measured.items())), open(path, "w"), indent=1)
        print(f"wrote {path}")
    elif failures:
        sys.exit(f"{failures} GEMM arm(s) slower than {LIMIT}x this chip's baseline ({os.path.basename(path)})")


if __name__ == "__main__":
    main()
