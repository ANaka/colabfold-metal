"""Check cf-af3's --motif and --motif-until after build.sh featurise af3.

What it must do, from cuda/af3's sampler.cuh and af3.cu (the reference - ported line for line): each diffusion step's
denoised estimate has the listed atoms replaced by their target coordinates, the target first fitted rigidly onto the
estimate's own atoms. Checked by what holds on any backend, on 6MRR from its sequence, the motif its crystal's
backbone over residues 20-34:

- the motif is placed: its atoms sit on the target's shape (Kabsch RMSD) far closer than the plain fold's do;
- the fit is rigid: the target rotated and moved folds the same structure (to the file's 0.001 A, carried on);
- --motif-until above every noise level is byte-identical to the plain fold, and --motif-until=<A> leaves the last
  steps the model's own, so the motif is held less tightly;
- on Chai-1's own sampler, on boltz2's realigning one, with --update=multistep, and a chain's atoms by name
  (a negative token: a ligand's) - all placed;
- refusals: a token past the end, a name the token lacks, fewer than three atoms, an unreadable file, OpenDDE;
- a --batch line with --motif matches its cold fold.

    python3 af3/check_motif.py [--keep=<dir>]
"""
import argparse
import math
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BIN = str(ROOT / "cf-af3")
SEQ = "GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE"
CRYSTAL = ROOT / "fixtures" / "6mrr-crystal.pdb"
BASE = [f"--sequence={SEQ}", "--seed=7", "--recycles=1", "--steps=25", f"--weights-dir={ROOT}"]
MOTIF = range(20, 35)            # residue numbers (1-based) in the crystal, which numbers 6MRR from 1
NAMES = ("N", "CA", "C")


def crystal_motif():
    rows = []
    for l in open(CRYSTAL):
        if l.startswith("ATOM") and l[21] == "A" and int(l[22:26]) in MOTIF and l[12:16].strip() in NAMES:
            rows.append((int(l[22:26]) - 1, l[12:16].strip(), float(l[30:38]), float(l[38:46]), float(l[46:54])))
    assert len(rows) == len(MOTIF) * len(NAMES), len(rows)
    return rows


def write_motif(path, rows):
    path.write_text("".join(f"{t} {n} {x:.3f} {y:.3f} {z:.3f}\n" for t, n, x, y, z in rows))
    return path


def rigid(rows):     # a rotation of ~1 rad about (1, 2, 3) and a move of (40, -25, 10)
    ax = [1 / math.sqrt(14), 2 / math.sqrt(14), 3 / math.sqrt(14)]
    c, s = math.cos(1.0), math.sin(1.0)
    R = [[c * (i == j) + ax[i] * ax[j] * (1 - c) - s * sum(e * ax[k] for k, e in enumerate(eps(i, j))) for j in range(3)] for i in range(3)]
    out = []
    for t, n, *p in rows:
        q = [sum(R[i][j] * p[j] for j in range(3)) + d for i, d in enumerate((40, -25, 10))]
        out.append((t, n, *q))
    return out


def eps(i, j):        # the Levi-Civita row for the cross-product term of Rodrigues' formula
    return [1 if (i, j, k) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)) else -1 if (i, j, k) in ((0, 2, 1), (2, 1, 0), (1, 0, 2)) else 0
            for k in range(3)]


def fold(work, name, *flags, model="af3", base=BASE, error=None):
    out = work / f"{name}.pdb"
    r = subprocess.run([BIN, f"--model={model}", *base, *flags, f"--out={out}"], cwd=work, capture_output=True, text=True)
    if error:
        assert r.returncode and error in r.stderr, (name, flags, r.returncode, r.stderr[-400:])
        print(f"{name:26s} refused: {error}")
        return None
    if r.returncode:
        raise RuntimeError(f"{name}: {r.stdout[-600:]}\n{r.stderr[-600:]}")
    return out


def atoms(pdb):
    return [(l[12:16].strip(), int(l[22:26]), l[21], [float(l[30:38]), float(l[38:46]), float(l[46:54])])
            for l in open(pdb) if l.startswith(("ATOM", "HETATM"))]


def rms(a, b):
    x, y = atoms(a), atoms(b)
    assert len(x) == len(y), (a, b)
    return math.sqrt(sum((p - q) ** 2 for u, v in zip(x, y) for p, q in zip(u[3], v[3])) / len(x))


def kabsch_rms(P, Q):
    """RMSD of P onto Q after the optimal rigid superposition (quaternion method, no numpy)."""
    n = len(P)
    cp = [sum(p[i] for p in P) / n for i in range(3)]
    cq = [sum(q[i] for q in Q) / n for i in range(3)]
    P = [[p[i] - cp[i] for i in range(3)] for p in P]
    Q = [[q[i] - cq[i] for i in range(3)] for q in Q]
    S = [[sum(p[i] * q[j] for p, q in zip(P, Q)) for j in range(3)] for i in range(3)]
    (xx, xy, xz), (yx, yy, yz), (zx, zy, zz) = S
    K = [[xx + yy + zz, yz - zy, zx - xz, xy - yx], [yz - zy, xx - yy - zz, xy + yx, zx + xz],
         [zx - xz, xy + yx, -xx + yy - zz, yz + zy], [xy - yx, zx + xz, yz + zy, -xx - yy + zz]]
    v = [1.0, 0.0, 0.0, 0.0]
    shift = sum(abs(e) for r in K for e in r)
    for _ in range(2000):        # power iteration on K + shift I: its largest eigenvalue
        w = [sum((K[i][j] + (shift if i == j else 0)) * v[j] for j in range(4)) for i in range(4)]
        norm = math.sqrt(sum(e * e for e in w))
        v = [e / norm for e in w]
    lam = sum(v[i] * sum(K[i][j] * v[j] for j in range(4)) for i in range(4))
    e0 = sum(sum(c * c for c in p) for p in P) + sum(sum(c * c for c in q) for q in Q)
    return math.sqrt(max(0.0, (e0 - 2 * lam) / n))


def motif_rms(pdb, rows, chain="A"):
    at = {(n, r, c): xyz for n, r, c, xyz in atoms(pdb)}
    P = [at[(n, t + 1, chain)] for t, n, *_ in rows]
    return kabsch_rms(P, [r[2:] for r in rows])


def main(work):
    rows = crystal_motif()
    target = write_motif(work / "motif.txt", rows)
    moved = write_motif(work / "motif-moved.txt", rigid(rows))
    assert abs(motif_rms_rows(rigid(rows), rows)) < 1e-3     # (the moved target is the same shape)
    plain = fold(work, "plain")
    m_plain = motif_rms(plain, rows)
    held = fold(work, "motif", f"--motif={target}")
    m_held = motif_rms(held, rows)
    print(f"{'af3 plain':26s} motif atoms {m_plain:.3f} A from the target's shape")
    print(f"{'af3 --motif':26s} motif atoms {m_held:.3f} A from the target's shape")
    assert m_held < 0.1 and m_held < m_plain / 3, (m_held, m_plain)
    d = rms(fold(work, "motif-moved", f"--motif={moved}"), held)
    print(f"{'target moved rigidly':26s} rms {d:.4f} A against the unmoved target's fold")
    assert d < 0.05, d       # (not 0: the moved target is written to 0.001 A, and 25 steps carry the difference on)
    never = fold(work, "motif-until-high", f"--motif={target}", "--motif-until=1e9")
    assert never.read_bytes() == plain.read_bytes(), "--motif-until above every level is not the plain fold"
    print(f"{'--motif-until=1e9':26s} byte-identical to the plain fold")
    until = motif_rms(fold(work, "motif-until-4", f"--motif={target}", "--motif-until=4"), rows)
    print(f"{'--motif-until=4':26s} motif atoms {until:.3f} A from the target's shape")
    assert m_held < until, (m_held, until)
    for name, model, flags in (("chai1", "chai1", []), ("boltz2", "boltz2", []), ("af3 multistep", "af3", ["--update=multistep"])):
        p0 = motif_rms(fold(work, name.replace(" ", "-") + "-plain", *flags, model=model), rows)
        p1 = motif_rms(fold(work, name.replace(" ", "-") + "-motif", *flags, f"--motif={target}", model=model), rows)
        print(f"{name:26s} motif atoms {p0:.3f} -> {p1:.3f} A")
        assert p1 < 0.1 and p1 < p0, (name, p0, p1)
    # a chain's atoms by name: the glycerol of 6MRR + GOL, its plain fold's own shape enlarged 1.15x as the target
    lig = BASE + ["--ligands=GOL"]
    gp = fold(work, "gol-plain", base=lig)
    gol = {n: xyz for n, r, c, xyz in atoms(gp) if c == "B"}
    names = ("C1", "C2", "C3", "O1", "O2", "O3")
    cen = [sum(gol[n][i] for n in names) / len(names) for i in range(3)]
    grows = [(-2, n, *[cen[i] + 1.15 * (gol[n][i] - cen[i]) + (3, 0, -1)[i] for i in range(3)]) for n in names]
    gm = fold(work, "gol-motif", f"--motif={write_motif(work / 'gol.txt', grows)}", base=lig)
    g = {n: xyz for n, r, c, xyz in atoms(gm) if c == "B"}
    g0 = kabsch_rms([gol[n] for n in names], [r[2:] for r in grows])
    gr = kabsch_rms([g[n] for n in names], [r[2:] for r in grows])
    print(f"{'a chain by name (GOL)':26s} its atoms {g0:.3f} -> {gr:.3f} A from the target's shape (its own, 1.15x)")
    assert gr < 0.02 and gr < g0 / 5, (g0, gr)
    # refusals
    bad = work / "bad.txt"
    write_motif(bad, rows[:2])
    fold(work, "two-atoms", f"--motif={bad}", error="a fit needs 3")
    write_motif(bad, rows[:2] + [(68, "CA", 0, 0, 0)])
    fold(work, "past-the-end", f"--motif={bad}", error="--motif: token 68 of 68")
    write_motif(bad, rows[:2] + [(20, "OXT", 0, 0, 0)])
    fold(work, "no-such-atom", f"--motif={bad}", error="--motif: token 20 has 0 atoms named OXT")
    fold(work, "unreadable", f"--motif={work / 'absent.txt'}", error="cannot read it")
    fold(work, "opendde", f"--motif={target}", model="opendde", error="--motif: not on a model with structural tokens")
    # a --batch line, against its cold fold
    (work / "jobs").write_text(f"b-motif.pdb --sequence={SEQ} --motif={target}\nb-plain.pdb --sequence={SEQ}\n")
    r = subprocess.run([BIN, "--model=af3", f"--batch={work / 'jobs'}", *BASE[1:]], cwd=work, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    for line, cold in (("b-motif", held), ("b-plain", plain)):
        d = rms(work / f"{line}.pdb", cold)
        print(f"{'batch ' + line:26s} rms {d:.4f} A against its cold fold")
        assert d < 0.01, (line, d)
    print("AF3 motif checks passed")


def motif_rms_rows(a, b):
    return kabsch_rms([r[2:] for r in a], [r[2:] for r in b])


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
