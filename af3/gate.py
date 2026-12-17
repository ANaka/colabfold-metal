"""The native Metal AF3 gate: cuda/af3/gate.py's cases - every AF3-lineage model on 6MRR from its sequence, a
ligand and an atomised modified residue, DNA and modified bases, AF3's kitchen sink, a glycan, 5CAJ and
barnase-barstar with their crystals as templates - folded by ./cf-af3 and scored the same way. The `batch` arm folds
the cases again as one --batch a model, an unreadable line among them, each held to its cold fold (served.py).

    python3 af3/gate.py                         # against af3/gate-baseline.<chip>.json (this chip's: gate_baseline.py)
    python3 af3/gate.py --write                 # re-record it
    python3 af3/gate.py --only=boltz2,af3-6mrr
    python3 af3/gate.py --tmp=<dir>             # where the folds write their files (default: metal-af3-gate in the temp dir)

Each case is held to this Mac's own baseline (0.05 A, 0.5 pLDDT, as the CUDA gate holds its) and REPORTED beside the
A100's (cuda/af3/gate-baseline.json): a fold does not reproduce to the digit on another GPU, so the A100's numbers
are the reference a change is read against, not the bar.

Every model folds the way a user's command does, its weights fetched into the checkout (af3am-<model>/) - AlphaFold 3
too, from af3-any-model's int8 blob, as the CUDA gate folds it. That blob needs DeepMind's terms accepted once
(`cf-af3 --accept-model-terms=alphafold3 ...`, or af3am-af3/ linked into the checkout); without it the af3-* cases fail
naming the terms. (They folded LocalFold's int5 bundle, model-af3-int5/, until
colabfold-metal stopped reading LocalFold's bundles: re-record this chip's af3-* baselines with --write.)
"""
import json
import os
import re
import subprocess
import sys
import tempfile

if "-h" in sys.argv or "--help" in sys.argv:   # (the usage above, before anything runs)
    sys.exit(__doc__)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)   # (this repository; the CUDA gate it reads is its copy in cuda/)
sys.path.insert(0, os.path.join(REPO, "cuda", "af3"))
import gate as cuda_gate   # noqa: E402  (its cases and its scoring)
cuda_gate.REPO, cuda_gate.FIX = REPO, os.path.join(REPO, "fixtures")   # (this repository's fixtures)

BIN = os.path.join(REPO, "cf-af3")
sys.path.insert(0, os.path.dirname(HERE))
import gate_baseline  # noqa: E402
BASELINE = gate_baseline.baseline(HERE, write="--write" in sys.argv)   # (this chip's: gate_baseline.py)
A100 = cuda_gate.BASELINE
TMP = cuda_gate.tmp_dir(os.path.join(tempfile.gettempdir(), "metal-af3-gate"))   # (--tmp=<dir>: af2/gate.py's helper)


# chai-1, which the CUDA gate does not fold (its ESM2 3B tower is 2.7 GB more to fetch): a plain protein, and a ligand
# beside an atomised modified residue - its reference-space attention masks are what that reaches. Recorded 2026-10-09
# against the CUDA-translated port this replaced: 0.976 / 1.020 A, pLDDT 82.72 / 83.26; with GOL and SEP@3 1.744 /
# 1.733 A, ligand bonds 0.075 / 0.077 A
EXTRA = [("chai1-6mrr", "chai1", [f"--sequence={cuda_gate.SEQ_6MRR}"], [], [os.path.join(REPO, "fixtures", "6mrr-crystal.pdb")]),
         ("chai1-6mrr-gol-sep3", "chai1", [f"--sequence={cuda_gate.SEQ_6MRR}", "--ligands=GOL", "--modify=SEP@3"], [],
          [os.path.join(REPO, "fixtures", "6mrr-crystal.pdb"), "A"], "GOL,SEP")]


def fold_command(name, model, inputs, fold, pdb):
    return [BIN, f"--out={pdb}", f"--model={model}", f"--weights-dir={REPO}", *inputs, *fold], ""


def run(name, model, inputs, fold, ref, codes=None):
    os.makedirs(TMP, exist_ok=True)
    pdb = os.path.join(TMP, name + ".pdb")
    if os.path.exists(pdb):
        os.remove(pdb)
    cmd, err = fold_command(name, model, inputs, fold, pdb)
    if cmd is None:
        return {"error": err.strip().splitlines()[-1] if err.strip() else "featurisation failed"}
    p = subprocess.run(cmd, capture_output=True, text=True)
    text = p.stdout + p.stderr
    m = re.search(r"mean pLDDT ([\d.]+)\s+pTM ([\d.nan]+)", text)
    if p.returncode or not m or not os.path.exists(pdb):
        return {"error": text.strip().splitlines()[-1] if text.strip() else f"exit {p.returncode}"}
    r = None
    if ref:
        s = subprocess.run([sys.executable, os.path.join(REPO, "af3", "score.py"), pdb, *ref],
                           capture_output=True, text=True)
        r = re.search(r"CA RMSD ([\d.]+) A", s.stdout)
    timing = re.search(r"total ([\d.]+) ms", text)
    got = {"rmsd": float(r.group(1)) if r else None, "plddt": float(m.group(1)), "ptm": m.group(2),
           "ms": float(timing.group(1)) if timing else None}
    if codes is not None:
        b = subprocess.run([sys.executable, os.path.join(REPO, "af3", "bonds.py"), pdb, codes],
                           capture_output=True, text=True).stdout
        for cls in ("ligand", "nucleic"):
            v = re.search(cls + r" ([\d.]+)", b)
            if v:
                got[cls] = float(v.group(1))
    return got


def batch_arm(only):
    """The cases this run folded, again as one --batch a model (served.py batched), each held to its own cold fold."""
    from served import batch_arm as arm
    cases = [(c[0], [f"--model={c[1]}", *c[2], *c[3]], os.path.join(TMP, c[0] + ".pdb"))
             for c in cuda_gate.cases() + EXTRA if not only or c[1] in only or c[0] in only]
    return arm("af3", cases, TMP, [f"--weights-dir={REPO}"]) if cases else 0


def run_defaults_rows():
    """--defaults (cpp/featurise/run_defaults.h) has a row for every model cf-af3 fetches (fetch.h's list, through
    tables.inc's aliases): a model without one is refused by --defaults, which a user reads as a broken flag (as in
    colabfold-cuda's af3/gate.py)."""
    feat = os.path.join(REPO, "cpp", "featurise")
    fetch = open(os.path.join(feat, "fetch.h")).read()
    models = re.findall(r'"([^"]+)"', re.search(r'static const std::vector<std::string> m = \{([^}]*)\}', fetch).group(1))
    aliases = dict(re.findall(r'\{"([^"]+)", "([^"]+)"\}', re.search(r"familyAliases\(\).*", open(os.path.join(feat, "tables.inc")).read()).group(0)))
    rows = set(re.findall(r'\{"([^"]+)", \{\d+, \d+, \d+(?:, \w+)?\}\}', open(os.path.join(feat, "run_defaults.h")).read()))
    missing = [m for m in models if aliases.get(m, m) not in rows]
    return None if not missing else "no --defaults row for " + ", ".join(missing)


def main():
    write = "--write" in sys.argv
    only = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--only=")), None)
    base = json.load(open(BASELINE)) if os.path.exists(BASELINE) else {}
    a100 = json.load(open(A100)) if os.path.exists(A100) else {}
    failed = 0
    for case in cuda_gate.cases() + EXTRA:
        name, model, inputs, fold, ref = case[:5]
        codes = case[5] if len(case) > 5 else None
        if only and model not in only and name not in only:
            continue
        got = run(name, model, inputs, fold, ref, codes)
        want = base.get(name)
        verdict = "recorded" if write else "NEW (no baseline)"
        if "error" in got:
            verdict, failed = "FAILED: " + got["error"], failed + 1
        elif want and not write:
            ok = abs(got["plddt"] - want["plddt"]) <= cuda_gate.TOL_PLDDT
            if want.get("rmsd") is not None:
                ok = ok and got["rmsd"] is not None and abs(got["rmsd"] - want["rmsd"]) <= cuda_gate.TOL_RMSD
            for cls in ("ligand", "nucleic"):
                if cls in want:
                    ok = ok and cls in got and abs(got[cls] - want[cls]) <= 0.01
            verdict = "ok" if ok else f"MOVED (baseline {json.dumps(want)})"
            failed += not ok
        if write and "error" not in got:
            base[name] = {k: got[k] for k in ("rmsd", "plddt", "ptm", "ligand", "nucleic") if k in got}
        ref100 = a100.get(name, {})
        theirs = (f"  [A100 RMSD {ref100['rmsd']:.3f} pLDDT {ref100['plddt']:.2f}]" if ref100.get("rmsd") is not None
                  else (f"  [A100 pLDDT {ref100['plddt']:.2f}]" if ref100 else ""))
        extra = "".join(f"{cls} {got[cls]:.3f}  " for cls in ("ligand", "nucleic") if cls in got)
        rmsd = f"RMSD {got['rmsd']:.3f} A  " if got.get("rmsd") is not None else "RMSD   -      "
        line = (f"{name:22s} " + (f"{rmsd}pLDDT {got['plddt']:6.2f}  pTM {got['ptm']:>6s}  {extra}"
                                   f"{got['ms']:7.1f} ms  " if "error" not in got else "") + verdict + theirs)
        print(line, flush=True)
    if not only or "batch" in only:
        failed += batch_arm([o for o in only if o != "batch"] if only else None)
    if not only or "defaults" in only:
        problem = run_defaults_rows()
        print(f"{'--defaults rows':22s} " + ("ok" if problem is None else "FAILED: " + problem), flush=True)
        failed += problem is not None
    if write:
        json.dump(base, open(BASELINE, "w"), indent=1, sort_keys=True)
        print(f"wrote {BASELINE}")
    if failed:
        print(f"{failed} case(s) failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
