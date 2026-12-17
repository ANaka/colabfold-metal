"""Check cf-af3's --schedule-split, --update=multistep and --multistep-below after build.sh featurise af3.

What each must do, from cuda/af3's sampler.cuh (the reference - its arithmetic is ported line for line), checked by
identities that hold on any backend:

- --schedule-split=<A>:<K> at the level the plain geometric schedule itself reaches at step K reproduces the plain
  schedule (to the last bit of a log and an exp), so the fold matches; at any other A it moves.
- --update=multistep --multistep-below=0 never extrapolates (w 0): the plain exponential step, through the multistep
  kernel rather than the denoiser's fused one - the same fold. Without the limit, multistep moves the fold, and at 12
  steps (where it extrapolates above 4 A too) --multistep-below=4 moves it back.
- --update=exponential after --update=multistep is the default again, byte for byte.
- boltz2 (its sampler realigns the noisy copy every step) folds with multistep, and refuses --schedule-split (its
  schedule ends its own way); chai-1 refuses both; malformed values are refused by name.
- A --batch whose lines set them matches the cold folds.

    python3 af3/check_sampler.py [--keep=<dir>]
"""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BIN = str(ROOT / "cf-af3")
SEQ = "GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE"
BASE = [f"--sequence={SEQ}", "--seed=7", "--recycles=1", f"--weights-dir={ROOT}"]
STEPS = 25
# the plain geometric schedule's level at step K (sampler.cuh: 16 exp(log sigmaMax + k/N (log sigmaMin - log sigmaMax)))
K = 10
A_SAME = 16 * math.exp(math.log(160) + K / STEPS * (math.log(0.0004) - math.log(160)))


def fold(work, name, *flags, model="af3", error=None):
    out = work / f"{name}.pdb"
    r = subprocess.run([BIN, f"--model={model}", *BASE, *flags, f"--out={out}"], cwd=work, capture_output=True, text=True)
    if error:
        assert r.returncode and error in r.stderr, (name, flags, r.returncode, r.stderr[-400:])
        print(f"{name:28s} refused: {error}")
        return None
    if r.returncode:
        raise RuntimeError(f"{name}: {r.stdout[-600:]}\n{r.stderr[-600:]}")
    return out


def atoms(pdb):
    return [[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in open(pdb) if l.startswith(("ATOM", "HETATM"))]


def rms(a, b):
    x, y = atoms(a), atoms(b)
    assert len(x) == len(y), (a, b)
    return math.sqrt(sum((p - q) ** 2 for u, v in zip(x, y) for p, q in zip(u, v)) / len(x))


def report(name, a, b, same):
    d = rms(a, b)
    print(f"{name:28s} rms {d:.4f} A against its control  ({'expected ~0' if same else 'expected to move'})")
    assert (d < 0.01) if same else (d > 0.05), (name, d)
    return d


def main(work):
    plain = fold(work, "plain", f"--steps={STEPS}")
    split_same = fold(work, "split-same", f"--steps={STEPS}", f"--schedule-split={A_SAME!r}:{K}")
    report("split at the plain level", split_same, plain, same=True)
    split = fold(work, "split", f"--steps={STEPS}", f"--schedule-split=4:{K}")
    report("split at 4 A", split, plain, same=False)
    below0 = fold(work, "multistep-below0", f"--steps={STEPS}", "--update=multistep", "--multistep-below=0")
    report("multistep, never extrapolated", below0, plain, same=True)
    multi = fold(work, "multistep", f"--steps={STEPS}", "--update=multistep")
    report("multistep", multi, plain, same=False)
    below4 = fold(work, "multistep-below4", f"--steps={STEPS}", "--update=multistep", "--multistep-below=4")
    report("multistep below 4 A", below4, plain, same=False)
    # at 25 steps churn holds w at 0 down to ~1 A (the levels fall by less than 1.8x a step), so a 4 A limit changes
    # nothing; at 12 they fall by 2.9x and multistep extrapolates every churned step (w 0.77), which a limit takes back
    plain12 = fold(work, "plain12", "--steps=12")
    multi12 = fold(work, "multistep12", "--steps=12", "--update=multistep")
    report("multistep, 12 steps", multi12, plain12, same=False)
    below12 = fold(work, "multistep12-below4", "--steps=12", "--update=multistep", "--multistep-below=4")
    report("multistep below 4 A, 12 steps", below12, multi12, same=False)
    back = fold(work, "multistep-then-exponential", f"--steps={STEPS}", "--update=multistep", "--update=exponential")
    assert back.read_bytes() == plain.read_bytes(), "--update=exponential after multistep is not the default"
    print(f"{'multistep then exponential':28s} byte-identical to the default")
    # boltz2: the realigning sampler takes multistep; its own schedule end refuses a split
    b_plain = fold(work, "boltz2-plain", f"--steps={STEPS}", model="boltz2")
    b_multi = fold(work, "boltz2-multistep", f"--steps={STEPS}", "--update=multistep", model="boltz2")
    report("boltz2 multistep", b_multi, b_plain, same=False)
    b_below0 = fold(work, "boltz2-multistep-below0", f"--steps={STEPS}", "--update=multistep", "--multistep-below=0",
                    model="boltz2")
    report("boltz2 multistep, w 0", b_below0, b_plain, same=True)
    fold(work, "boltz2-split", f"--steps={STEPS}", "--schedule-split=4:10", model="boltz2", error="ends its own way")
    fold(work, "chai1-split", "--schedule-split=4:10", model="chai1", error="chai-1's sampler takes")
    fold(work, "chai1-multistep", "--update=multistep", model="chai1", error="chai-1's sampler takes")
    for bad in ("0:5", "4", "4:0", "x:3"):
        fold(work, "bad-" + bad, f"--schedule-split={bad}", error="--schedule-split=<A>:<steps above>")
    fold(work, "split-too-many", f"--steps={STEPS}", f"--schedule-split=4:{STEPS}", error="steps above, of")
    # a --batch whose lines set them, against the cold folds above
    (work / "jobs").write_text(f"b-split.pdb --sequence={SEQ} --schedule-split=4:{K}\n"
                               f"b-multi.pdb --sequence={SEQ} --update=multistep --multistep-below=4\n")
    r = subprocess.run([BIN, "--model=af3", f"--batch={work / 'jobs'}", "--seed=7", "--recycles=1", f"--steps={STEPS}",
                        f"--weights-dir={ROOT}"], cwd=work, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    for line, cold in (("b-split", split), ("b-multi", below4)):
        d = rms(work / f"{line}.pdb", cold)
        print(f"{'batch ' + line:28s} rms {d:.4f} A against its cold fold")
        assert d < 0.01, (line, d)
    print("AF3 sampler checks passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--keep", help="fold into this directory and keep it")
    a = p.parse_args()
    if a.keep:
        Path(a.keep).mkdir(parents=True, exist_ok=True)
        main(Path(a.keep).resolve())
    else:
        with tempfile.TemporaryDirectory() as t:
            main(Path(t))
