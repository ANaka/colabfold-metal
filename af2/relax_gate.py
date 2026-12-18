"""AlphaFold 2's amber relax on this GPU (cf-af2 --relax; relax.mm, relax_backend.h, relax.metal over cpp/relax), three arms:

  forces  - cf-af2 --relax-check on AlphaFold's own relaxed structures, jittered: the device's energy and forces
            against the host's in double (cpp/relax energyHost). Force relRMS 2e-4 (colabfold-cuda's float kernels:
            2.4e-6 on 6MRR, 7.4e-5 on 5CAJ; Linux emulation of these kernels: 3.7e-6 on 6MRR).
  relax   - cf-af2 --relax-pdb on four AlphaFold 2 predictions (fixtures/relax/<t>-prediction.pdb), seeds 0-2, against
            DeepMind's alphafold.relax run on the same prediction (fixtures/relax/<t>-af2-relaxed.pdb, and its three
            runs' final energies below): one pass, no residue with a violation, heavy-atom RMSD to AlphaFold's
            relaxed structure 0.15 A, final energy no higher than AlphaFold's highest + 5%. 5CAJ's prediction starts at
            ~5e15 kJ/mol (two atoms nearly on top of each other) - the case a float relax must survive.
  fold    - cf-af2 --relax on a fold (6MRR from its sequence): <stem>_relaxed.pdb written, with hydrogens, and the
            summary line saying no residue has a violation.

    python3 af2/relax_gate.py             # every arm
    python3 af2/relax_gate.py --only=relax

colabfold-cuda's relax (the same cpp/relax procedure, float on the device) on these fixtures, heavy-atom RMSD to
AlphaFold's run 1 / final energy, seeds 0, 1, 2:
  6mrr  .047 .086 .036  /  -2107.4 -2090.7 -2101.6        bpti  .096 .030 .018  /  -602.7 -630.9 -635.2
  1brs  .029 .039 .024  /  -5256.8 -5250.1 -5252.0        5caj  .050 .052 .061  /  -6083.3 -6104.3 -6103.8
AlphaFold against its own run 1 (runs 2, 3): 6mrr .059 .099, bpti .020 .042, 1brs .020 .031, 5caj .036 .315.
"""
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FIX = os.path.join(REPO, "fixtures", "relax")
BIN = os.path.join(REPO, "cf-af2")
TMP = "/tmp/metal-relax-gate"
TARGETS = ["6mrr", "bpti", "1brs", "5caj"]
# alphafold.relax.AmberRelaxation (run_alphafold.py's settings) three times on each prediction: final energies
AF_ENERGY = {"6mrr": [-2101.9, -2095.6, -2083.1], "bpti": [-635.0, -634.3, -627.0],
             "1brs": [-5255.2, -5255.2, -5253.4], "5caj": [-6054.1, -6069.1, -6334.5]}
MAX_FORCE, MAX_RMSD, ENERGY_SLACK = 2e-4, 0.15, 0.05
SEQ_6MRR = "GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE"


def heavy(path):
    d = {}
    for line in open(path):
        if line.startswith(("ATOM", "HETATM")):
            el = line[76:78].strip() or line[12:16].strip()[0]
            if el != "H":
                d[(line[21], line[22:27], line[12:16].strip())] = tuple(float(line[c:c + 8]) for c in (30, 38, 46))
    return d


def hydrogens(path):
    return sum(1 for line in open(path) if line.startswith("ATOM") and (line[76:78].strip() or line[12:16].strip()[0]) == "H")


def heavy_rmsd(a, b):   # (no superposition: the relax restrains heavy atoms to the prediction's frame, AlphaFold's too)
    a, b = heavy(a), heavy(b)
    keys = a.keys() & b.keys()
    if len(keys) != len(a) or len(keys) != len(b):
        raise SystemExit(f"heavy atoms differ: {len(a)} against {len(b)}, {len(keys)} shared")
    return math.sqrt(sum(sum((a[k][i] - b[k][i]) ** 2 for i in range(3)) for k in keys) / len(keys))


def run_json(args):
    p = subprocess.run([BIN, *args], capture_output=True, text=True)
    lines = [l for l in p.stdout.splitlines() if l.startswith("{")]
    if p.returncode or not lines:
        return None, (p.stdout + p.stderr).strip().splitlines()[-1:] or [f"exit {p.returncode}"]
    return json.loads(lines[-1]), None


def main():
    only = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")), None)
    os.makedirs(TMP, exist_ok=True)
    failed = []
    if only in (None, "forces"):
        print("forces (device against host, double)")
        for t in TARGETS:
            r, err = run_json([f"--relax-check={FIX}/{t}-af2-relaxed.pdb"])
            ok = r is not None and r["force_rel_rms"] <= MAX_FORCE
            print(f"  {t:5s} " + (f"{r['atoms']} atoms  force relRMS {r['force_rel_rms']:.2e}  energy {r['energy_device']:.3f} "
                                  f"(host {r['energy_host']:.3f})  {r['ms_per_evaluation']:.2f} ms an evaluation" if r else err[0])
                  + ("" if ok else "  FAIL"))
            if not ok:
                failed.append(f"forces {t}")
    if only in (None, "relax"):
        print("relax (cf-af2 --relax-pdb, against alphafold.relax)")
        for t in TARGETS:
            ceiling = max(AF_ENERGY[t]) + ENERGY_SLACK * abs(sorted(AF_ENERGY[t])[1])
            for seed in (0, 1, 2):
                out = f"{TMP}/{t}-{seed}.pdb"
                r, err = run_json([f"--relax-pdb={FIX}/{t}-prediction.pdb", f"--out={out}", f"--seed={seed}"])
                if r is None:
                    print(f"  {t:5s} seed {seed}  {err[0]}  FAIL"); failed.append(f"relax {t} {seed}"); continue
                rmsd = heavy_rmsd(out, f"{FIX}/{t}-af2-relaxed.pdb")
                why = [w for w, bad in (("passes", r["passes"] != 1), ("violations", r["residues_with_violations"] != 0),
                                        ("rmsd", rmsd > MAX_RMSD), ("energy", r["final_energy"] > ceiling)) if bad]
                print(f"  {t:5s} seed {seed}  heavy RMSD to AF {rmsd:.3f} A  energy {r['initial_energy']:.4g} -> "
                      f"{r['final_energy']:.1f} (AF {' '.join(f'{e:.1f}' for e in AF_ENERGY[t])})  passes {r['passes']}  "
                      f"violations {r['residues_with_violations']}  {r['evaluations']} evaluations  {r['seconds']:.2f} s"
                      + (f"  FAIL {','.join(why)}" if why else ""))
                if why:
                    failed.append(f"relax {t} {seed}")
    if only in (None, "fold"):
        print("fold (cf-af2 --relax)")
        out = f"{TMP}/6mrr-fold.pdb"
        for f in (out, out[:-4] + "_relaxed.pdb"):
            if os.path.exists(f):
                os.remove(f)
        p = subprocess.run([BIN, f"--sequence={SEQ_6MRR}", f"--out={out}", "--relax"], capture_output=True, text=True)
        line = next((l for l in p.stdout.splitlines() if l.startswith("relaxed:")), None)
        relaxed = out[:-4] + "_relaxed.pdb"
        ok = p.returncode == 0 and line and "0 residues with violations" in line and os.path.exists(relaxed) and hydrogens(relaxed) > 0
        print(f"  6mrr  {line or (p.stdout + p.stderr).strip().splitlines()[-1:]}" + ("" if ok else "  FAIL"))
        if ok:
            # (the relax adds the chain's C-terminal OXT, as PDBFixer does in AlphaFold's: the fold has none, so the shift
            # is over the atoms both have, and the one extra must be that OXT)
            a, r = heavy(out), heavy(relaxed)
            extra = sorted(r.keys() - a.keys())
            if a.keys() - r.keys() or any(k[2] != "OXT" for k in extra):
                print(f"        heavy atoms differ beyond the C-terminal OXT: {sorted(a.keys() ^ r.keys())}  FAIL")
                failed.append("fold 6mrr atoms")
            else:
                shift = (sum(sum((x - y) ** 2 for x, y in zip(a[k], r[k])) for k in a) / len(a)) ** 0.5
                print(f"        {hydrogens(relaxed)} hydrogens, {len(extra)} OXT added, heavy-atom shift from the fold {shift:.3f} A")
        else:
            failed.append("fold 6mrr")
    print("ok" if not failed else "FAILED: " + ", ".join(failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
