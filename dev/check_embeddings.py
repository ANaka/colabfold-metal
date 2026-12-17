"""Check --save-embeddings and --embeddings-only on cf-af3, cf-af2 and cf-ef2 after build.sh featurise af3 af2 ef2.

What each must do, from colabfold-cuda (af3.cu, af2.cu, ef2.cu - the files and refusals ported as written there):

- --save-embeddings writes the trunk's arrays beside the fold, and the fold itself is byte-identical to one without
  the flag: AF3 <stem>_single_embeddings.npy (tokens x 384) and _pair_embeddings.npy (tokens x tokens x 128); AF2 the
  same names (L x 384, L x L x 128, the last pass's, as the structure module reads them); ESMFold2 _single_inputs.npy
  (T x the inputs' width: its trunk updates only z) and _pair_embeddings.npy (T x T x C);
- --embeddings-only writes the same arrays, byte for byte, and no structure;
- AF3 with several seeds whose trunks differ (an alignment drawn afresh each pass): the arrays are the best seed's -
  the same bytes as that seed folded alone - and no .part file is left behind;
- AF3 takes --save-embeddings on a --batch line (each line's arrays its cold fold's), and refuses --embeddings-only
  there; the refusals each port's CUDA twin gives.

    python3 dev/check_embeddings.py [--keep=<dir>] [--only=af3,af2,ef2]
"""
import argparse
from pathlib import Path
import re
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "fixtures"
SEQ = "GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE"
SEQ_5CAJ = next(l.strip() for l in open(FIX / "5caj-a.a3m") if not l.startswith(">"))
WD = f"--weights-dir={ROOT}"


def run(work, port, name, *flags, error=None, out=True):
    cmd = [str(ROOT / f"cf-{port}"), *flags, WD] + ([f"--out={work / name}.pdb"] if out else [])
    r = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
    if error:
        assert r.returncode and error in r.stderr, (name, flags, r.returncode, r.stderr[-500:])
        print(f"{port} {name:28s} refused: {error}")
        return r
    if r.returncode:
        raise RuntimeError(f"{port} {name}: {r.stdout[-600:]}\n{r.stderr[-600:]}")
    return r


def npy_shape(path):
    b = path.read_bytes()
    n = struct.unpack("<H", b[8:10])[0]
    head = b[10:10 + n].decode()
    assert "'descr': '<f4'" in head, head
    return tuple(int(x) for x in re.search(r"'shape': \(([^)]*)\)", head).group(1).split(",") if x.strip())


def same(a, b):
    return a.read_bytes() == b.read_bytes()


def port_check(work, port, base, names, shapes):
    run(work, port, "plain", *base)
    run(work, port, "saved", *base, "--save-embeddings")
    assert same(work / "plain.pdb", work / "saved.pdb"), f"{port}: --save-embeddings changed the fold"
    for n, s in zip(names, shapes):
        got = npy_shape(work / f"saved_{n}.npy")
        assert got == s, (port, n, got, s)
    print(f"{port} {'--save-embeddings':28s} " + ", ".join(f"{n} {s}" for n, s in zip(names, shapes)) + "; the fold byte-identical")
    run(work, port, "only", *base, "--embeddings-only")
    assert not (work / "only.pdb").exists(), f"{port}: --embeddings-only wrote a structure"
    for n in names:
        assert same(work / f"only_{n}.npy", work / f"saved_{n}.npy"), (port, n)
    print(f"{port} {'--embeddings-only':28s} the same bytes, no structure")


def af3(work):
    base = ["--model=af3", f"--sequence={SEQ}", "--seed=7", "--recycles=1", "--steps=25"]
    port_check(work, "af3", base, ["single_embeddings", "pair_embeddings"], [(68, 384), (68, 68, 128)])
    # several seeds, each its own trunk (the alignment drawn afresh each pass): the best seed's arrays
    msa = ["--model=af3", f"--sequence={SEQ_5CAJ}", f"--a3m={FIX / '5caj-a.a3m'}", "--msa-draw=pass", "--recycles=1",
           "--steps=25"]
    r = run(work, "af3", "seeds", *msa, "--seeds=1,2", "--save-embeddings", "--save-distogram")
    best = int(re.search(r"best: seed (\d+)", r.stdout).group(1))
    assert "a trunk for each of 2 seeds" in r.stdout, r.stdout[:800]
    # (--seeds=, not --seed=: the exporter takes --seed as its conformer seed too, so it featurises another input)
    run(work, "af3", "best", *msa, f"--seeds={best}", "--save-embeddings", "--save-distogram")
    for n in ("single_embeddings", "pair_embeddings", "distogram"):
        assert same(work / f"seeds_{n}.npy", work / f"best_{n}.npy"), n
    assert not list(work.glob("seeds_*.part")), list(work.glob("seeds_*.part"))
    print(f"af3 {'--seeds=1,2':28s} the arrays are seed {best}'s (the best), byte for byte; no .part left")
    # the best seed first: the later seed's .part files deleted, the first's kept
    other = 1 if best == 2 else 2
    run(work, "af3", "seeds-rev", *msa, f"--seeds={best},{other}", "--save-embeddings", "--save-distogram")
    for n in ("single_embeddings", "pair_embeddings", "distogram"):
        assert same(work / f"seeds-rev_{n}.npy", work / f"best_{n}.npy"), n
    assert not list(work.glob("*.part")), list(work.glob("*.part"))
    print(f"af3 {f'--seeds={best},{other}':28s} the first seed's arrays kept, the second's .part deleted")
    # a --batch line with it, against its cold fold; --embeddings-only is not a line's
    (work / "jobs").write_text(f"b1.pdb --sequence={SEQ} --save-embeddings\n")
    r = subprocess.run([str(ROOT / "cf-af3"), "--model=af3", f"--batch={work / 'jobs'}", "--seed=7", "--recycles=1",
                        "--steps=25", WD], cwd=work, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    for n in ("single_embeddings", "pair_embeddings"):
        assert same(work / f"b1_{n}.npy", work / f"saved_{n}.npy"), n
    assert same(work / "b1.pdb", work / "plain.pdb")
    print(f"af3 {'--batch line':28s} its arrays and fold its cold fold's")
    (work / "jobs2").write_text(f"b2.pdb --sequence={SEQ} --embeddings-only\n")
    r = subprocess.run([str(ROOT / "cf-af3"), "--model=af3", f"--batch={work / 'jobs2'}", WD], cwd=work,
                       capture_output=True, text=True)
    assert "embeddings-only" in r.stderr and not (work / "b2_single_embeddings.npy").exists(), (r.returncode, r.stderr[-400:])
    print(f"af3 {'--embeddings-only on a line':28s} refused")
    run(work, "af3", "r1", *base, "--embeddings-only", "--samples=2", error="--embeddings-only requires one sample")
    run(work, "af3", "r2", *base, "--embeddings-only", "--seeds=1,2", error="--embeddings-only requires exactly one seed")
    run(work, "af3", "r3", *base, "--embeddings-only", "--save-distogram",
        error="--embeddings-only requires no frames, no server and no distogram")


def af2(work):
    base = ["--model=model_1_ptm", f"--sequence={SEQ}", "--recycles=1"]
    port_check(work, "af2", base, ["single_embeddings", "pair_embeddings"], [(68, 384), (68, 68, 128)])
    run(work, "af2", "r1", *base, "--save-embeddings", "--tolerance=0.5",
        error="embedding export requires one local job with fixed passes and an output prefix")


def ef2_check(work):
    base = [f"--sequence={SEQ}", "--seed=7"]
    run(work, "ef2", "plain", *base)
    run(work, "ef2", "saved", *base, "--save-embeddings")
    assert same(work / "plain.pdb", work / "saved.pdb"), "ef2: --save-embeddings changed the fold"
    si, pz = npy_shape(work / "saved_single_inputs.npy"), npy_shape(work / "saved_pair_embeddings.npy")
    assert si[0] == 68 and len(si) == 2 and pz[:2] == (68, 68) and len(pz) == 3, (si, pz)
    print(f"ef2 {'--save-embeddings':28s} single_inputs {si}, pair_embeddings {pz}; the fold byte-identical")
    run(work, "ef2", "only", *base, "--embeddings-only")
    assert not (work / "only.pdb").exists(), "ef2: --embeddings-only wrote a structure"
    for n in ("single_inputs", "pair_embeddings"):
        assert same(work / f"only_{n}.npy", work / f"saved_{n}.npy"), n
    print(f"ef2 {'--embeddings-only':28s} the same bytes, no structure")
    run(work, "ef2", "r1", *base, "--embeddings-only", "--confidence-arrays",
        error="--embeddings-only stops before the distogram and the confidence head")
    run(work, "ef2", "r2", *base, "--save-embeddings", f"--frames={work}",
        error="embedding export requires one local job with fixed passes and an output prefix")


def main(work, only):
    for port, fn in (("af3", af3), ("af2", af2), ("ef2", ef2_check)):
        if port in only:
            d = work / port
            d.mkdir(parents=True, exist_ok=True)
            fn(d)
    print("embeddings checks passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--keep", help="fold into this directory and keep it")
    p.add_argument("--only", default="af3,af2,ef2")
    a = p.parse_args()
    only = a.only.split(",")
    if a.keep:
        main(Path(a.keep).resolve(), only)
    else:
        with tempfile.TemporaryDirectory() as t:
            main(Path(t), only)
