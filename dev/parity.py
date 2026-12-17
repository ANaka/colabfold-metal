"""Fold dev/PARITY.md's cases with this checkout's ./cf-<port>, and compare two machines' folds.

The Mac cannot run CUDA and the A100 cannot run Metal, so each folds the same cases from the same checked-in inputs
and one of them compares the two directories:

    python3 dev/parity.py ef2 --out=metal-ef2                  # on the Mac, in colabfold-metal
    python3 dev/parity.py ef2 --out=cuda-ef2                   # on the A100, in colabfold-cuda (the same script, copied)
    python3 dev/parity.py ef2 --out=cuda-ef2 --against=metal-ef2   # compare (folds nothing that is already there)

Both repositories keep fixtures/ and the binaries at the root, and the binaries take the same flags. A structure is
compared by its CA RMSD after superposition and its mean pLDDT, the summary JSON by pTM and ipTM, and every .npy by
shape, then relative RMS. Nothing here is a pass/fail band: dev/PARITY.md says what the numbers mean.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "fixtures"
SEQ_6MRR = "GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE"
SEQ_5CAJ = next(l.strip() for l in open(FIX / "5caj-a.a3m") if not l.startswith(">"))
A3M = f"--a3m={FIX / '5caj-a.a3m'}"
ARRAYS = ["--distogram-logits", "--confidence-arrays"]

# (name, flags). Each case's control is the case without its flag, so a flag that changed nothing on both machines
# still shows; the 6B cases need --model=ef2's weights on both.
CASES = {
    "ef2": [
        ("6mrr2-arrays", [f"--sequence={SEQ_6MRR[:40]}:{SEQ_6MRR[40:]}", "--seed=7", *ARRAYS]),
        ("6mrr2-lm-mask", [f"--sequence={SEQ_6MRR[:40]}:{SEQ_6MRR[40:]}", "--seed=7", "--lm-mask-rate=0.3", *ARRAYS]),
        ("6mrr-fast6b-lm-dropout", ["--model=ef2-fast", f"--sequence={SEQ_6MRR}", "--seed=7", "--lm-dropout=0.1", *ARRAYS]),
        ("5caj-6b-msa", ["--model=ef2", f"--sequence={SEQ_5CAJ}", A3M, "--seed=7", *ARRAYS]),
        ("5caj-6b-msa-options", ["--model=ef2", f"--sequence={SEQ_5CAJ}", A3M, "--seed=7", "--msa-max-depth=64",
                                 "--msa-column-mask-rate=0.2", "--lm-dropout=0.1", *ARRAYS]),
        # --save-embeddings: s_inputs and the trunk's z, compared array by array
        ("6mrr-embeddings", [f"--sequence={SEQ_6MRR}", "--seed=7", "--save-embeddings"]),
    ],
    # AlphaFold 2's --save-embeddings: the last pass's single and pair, as its structure module reads them
    "af2": [
        ("6mrr-embeddings", ["--model=model_1_ptm", f"--sequence={SEQ_6MRR}", "--save-embeddings"]),
        ("5caj-msa-embeddings", ["--model=model_1_ptm", f"--sequence={SEQ_5CAJ}", A3M, "--save-embeddings"]),
    ],
    # AF3's sampler variants on 6MRR from its sequence: the trunk is the same input on both, so the difference is the
    # sampler's arithmetic and the usual Metal-against-CUDA drift; each case's control is "6mrr" (or "6mrr-12")
    "af3": [
        ("6mrr", [f"--sequence={SEQ_6MRR}", "--seed=7"]),
        ("6mrr-split", [f"--sequence={SEQ_6MRR}", "--seed=7", "--schedule-split=4:10"]),
        ("6mrr-multistep", [f"--sequence={SEQ_6MRR}", "--seed=7", "--update=multistep"]),
        ("6mrr-12", [f"--sequence={SEQ_6MRR}", "--seed=7", "--steps=12"]),
        ("6mrr-12-multistep", [f"--sequence={SEQ_6MRR}", "--seed=7", "--steps=12", "--update=multistep"]),
        ("6mrr-12-multistep-below4", [f"--sequence={SEQ_6MRR}", "--seed=7", "--steps=12", "--update=multistep",
                                      "--multistep-below=4"]),
        ("boltz2-6mrr-multistep", ["--model=boltz2", f"--sequence={SEQ_6MRR}", "--seed=7", "--update=multistep"]),
        # --motif: the crystal's N, CA, C over residues 20-34 (af3/check_motif.py writes the same lines)
        ("6mrr-motif", [f"--sequence={SEQ_6MRR}", "--seed=7", f"--motif={FIX / '6mrr-motif-20-34.txt'}"]),
        ("6mrr-embeddings", [f"--sequence={SEQ_6MRR}", "--seed=7", "--save-embeddings"]),
        ("chai1-6mrr-motif", ["--model=chai1", f"--sequence={SEQ_6MRR}", "--seed=7", f"--motif={FIX / '6mrr-motif-20-34.txt'}"]),
    ],
}


def fold(port, out, cases):
    out.mkdir(parents=True, exist_ok=True)
    for name, flags in cases:
        pdb = out / f"{name}.pdb"
        if pdb.exists():
            continue
        r = subprocess.run([str(ROOT / f"cf-{port}"), *flags, f"--out={pdb}"], cwd=ROOT, capture_output=True, text=True)
        (out / f"{name}.log").write_text(r.stdout + r.stderr)
        print(f"{name}: {'ok' if r.returncode == 0 else 'FAILED (see its .log)'}", flush=True)


def atoms(pdb):
    ca, plddt = {}, []
    for line in open(pdb):
        if line.startswith(("ATOM", "HETATM")):
            plddt.append(float(line[60:66]))
            if line[12:16].strip() == "CA":
                ca[(line[21], int(line[22:26]))] = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
    return ca, plddt


def rmsd(a, b):
    """CA RMSD after the best rotation (Kabsch, numpy)."""
    import numpy as np
    x, y = np.array(a, float), np.array(b, float)
    x -= x.mean(0); y -= y.mean(0)
    u, _, vt = np.linalg.svd(x.T @ y)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    return float(np.sqrt(((x @ r - y) ** 2).sum(1).mean()))


def compare(mine, theirs, cases):
    import numpy as np
    for name, _ in cases:
        a, b = mine / f"{name}.pdb", theirs / f"{name}.pdb"
        if not a.exists() or not b.exists():
            print(f"{name}: missing ({a if not a.exists() else b})")
            continue
        (ca1, p1), (ca2, p2) = atoms(a), atoms(b)
        keys = sorted(set(ca1) & set(ca2))
        line = [f"{name}: CA {rmsd([ca1[k] for k in keys], [ca2[k] for k in keys]):.3f} A over {len(keys)}",
                f"pLDDT {sum(p1) / len(p1):.2f} / {sum(p2) / len(p2):.2f}"]
        s1, s2 = (json.loads((d / f"{name}_summary_confidences.json").read_text()) for d in (mine, theirs))
        for key in ("ptm", "iptm"):
            if key in s1 and key in s2 and s1[key] is not None and s2[key] is not None:
                line.append(f"{key} {s1[key]:.4f} / {s2[key]:.4f}")
        print("  ".join(line))
        for f in sorted(mine.glob(f"{name}_*.npy")):
            g = theirs / f.name
            if not g.exists():
                print(f"    {f.name[len(name):]}: only in {mine}")
                continue
            x, y = np.load(f).astype(np.float64), np.load(g).astype(np.float64)
            if x.shape != y.shape:
                print(f"    {f.name[len(name):]}: SHAPE {x.shape} against {y.shape}")
                continue
            if x.size == 1:
                print(f"    {f.name[len(name):]:28s} {float(x.ravel()[0]):.6f} / {float(y.ravel()[0]):.6f}")
                continue
            rel = math.sqrt(((x - y) ** 2).mean() / max(((y - y.mean()) ** 2).mean(), 1e-30))
            print(f"    {f.name[len(name):]:28s} {str(x.shape):18s} relRMS {rel:.2e}  max |d| {abs(x - y).max():.3g}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("port", choices=sorted(CASES))
    p.add_argument("--out", required=True, help="this machine's folds")
    p.add_argument("--against", help="the other machine's folds, to compare")
    p.add_argument("--only", help="comma-separated case names")
    a = p.parse_args()
    cases = [c for c in CASES[a.port] if not a.only or c[0] in a.only.split(",")]
    fold(a.port, Path(a.out).resolve(), cases)
    if a.against:
        compare(Path(a.out).resolve(), Path(a.against).resolve(), cases)
