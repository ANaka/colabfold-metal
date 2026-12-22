# colabfold-metal

Protein structure prediction on a Mac's own GPU: AlphaFold 2, AlphaFold 3 and the models built on it, ESMFold2,
BioEmu2 and RFD4-Proteina, written natively for Metal on Apple silicon. Each model is one command at the top of
the checkout (`./cf-af3`, `./cf-af2`, `./cf-ef2`, ...). You give it a sequence or an AlphaFold 3 job file and it
writes a structure with its confidence scores. It downloads the weights the first time and featurises the input in
the same process. Nothing else needs installing: no Python, no Node, no PyTorch or JAX.

These are the Apple backends of [LocalFold](https://github.com/sokrypton/localfold): its local server runs LocalFold's
page on your Mac and folds through them. This repository also stands alone. It is the Apple twin of
[colabfold-cuda](https://github.com/sokrypton/colabfold-cuda): the same models, inputs, weights and outputs, with
the arithmetic chosen for Apple's GPUs rather than translated from CUDA.

## What is here

| Command | What it runs | Source |
|---|---|---|
| `./cf-af3` | AlphaFold 3 and eight models built on it: Boltz-2, Chai-1 (with its ESM2 3B), Protenix-2, IntelliFold-2, RoseTTAFold3, OpenDDE, OpenBind-0, Mol-1 | `af3/` |
| `./cf-af2` | AlphaFold 2: the five monomer models and the five multimer models | `af2/` |
| `./cf-ef2` | ESMFold2: a fold from the sequence alone, no alignment | `ef2/` |
| `./cf-bioemu2` | BioEmu2: an ensemble of structures rather than one | `bioemu2/` |
| `./cf-rfd4p` | RFD4-Proteina, a design model | `rfd4p/` |

The commands are built into the top of the checkout. Each folder holds a model's source.

## What you need

- A Mac with Apple silicon (M1 or newer) and macOS 13 or later.
- The Xcode Command Line Tools (`xcode-select --install`), which provide `clang` and Python 3. Python is used while
  building and to run the gates.
- `curl`, which macOS has.

## Install

```
git clone --recursive https://github.com/sokrypton/colabfold-metal
cd colabfold-metal
bash build.sh featurise af3 af2 ef2     # the featurisers, ./cf-af3, ./cf-af2 and ./cf-ef2
bash build.sh bioemu2 rfd4p             # any others, by name: ./cf-bioemu2, ./cf-rfd4p
```

The kernels are Metal source compiled when a binary first runs. The ones a run used are listed in
`~/.cache/localfold/metal/` and compiled up front, in parallel, the next time.

## Your first fold

```
./cf-af3 --job=fixtures/af3-jobs/kras_g12c_sotorasib.json --out=kras.pdb
./cf-af3 --sequence=GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE \
         --model=boltz2 --out=6mrr.pdb
./cf-ef2 --sequence=GWSTELEKHREEL... --out=6mrr-ef2.pdb
```

ESMFold2 folds from the sequence alone, on the website's ESM-C 600M model by default. `./cf-ef2 --help` lists the
others: its 300M sibling (`--model=ef2-fast-300m`), and biohub's released ESMFold2-Fast and ESMFold2 on ESM-C 6B
(`--model=ef2-fast`, `--model=ef2`), which are much larger downloads and also read an alignment (`--a3m=`), and their
2.1 releases with a retrained confidence head (`--model=ef2.1-fast`, `--model=ef2.1`).

The binaries take the same flags as colabfold-cuda's (`--help` lists them) and write the same files: the structure,
and AlphaFold 3's confidence files (pLDDT, PAE, PDE, pTM and ipTM, and the ranking score). `--save-distogram` on
`cf-af3`, `cf-af2` and `cf-ef2` also writes `<stem>_distogram.npy`, the distogram head's probabilities (tokens x
tokens x bins, float32), as AlphaFold 3's `--save_distogram` does.

Many folds, the same three ways for `cf-af3`, `cf-af2`, `cf-ef2` and `cf-bioemu2` (colabfold-cuda's README, "Many
folds"):
- `--batch=<file>` folds every line (`<out> <input flags> [its own settings]`) in one process. A line may set its own
  `--seed`, `--steps`, `--samples`, `--recycles` and the like (each port's `--help` lists them), and they win over the
  command's. A line that fails is reported by its line number and skipped, and the batch exits 1.
- `--serve=<dir>` keeps a model loaded for each `./cf-<port> --server=<dir> --job=... --out=...` to fold warm.
- A setting a port does not have is refused on a line, as it is on a single fold. AF3 takes
  `--save-embeddings` on a line; AF2 and ESMFold2 take it on a single fold only, as colabfold-cuda's do.

`cf-af3` takes colabfold-cuda's experimental sampler variants (its `af3/README.md`; not defaults): `--update=multistep`
(the exponential step on DPM-Solver++ 2M's extrapolation from the previous prediction), `--multistep-below=<A>` (only
at noise levels under A), and `--schedule-split=<A>:<K>` (the geometric schedule in two segments, K steps down to A).
Chai-1 refuses all three, and a model whose schedule ends its own way (boltz2, Protenix, OpenDDE, IntelliFold-2, Mol-1)
refuses the split. `python3 af3/check_sampler.py` checks them.

`cf-af3 --motif=<file>` is colabfold-cuda's motif inpainting: each diffusion step's denoised estimate has the listed
atoms put at their target coordinates, the target first fitted rigidly onto the estimate's own atoms (so the motif keeps
its shape and the fold chooses where it sits). Lines `<token> <atom> <x> <y> <z>`, a token 0-based or `-<asym id>` for
a whole chain (a ligand's atoms by name), three at least; `--motif-until=<A>` stops it below that noise level. Every
model but OpenDDE, Chai-1's sampler too. `python3 af3/check_motif.py` checks it.

`--save-embeddings` writes the trunk's representations beside the fold as `.npy` (float32), as colabfold-cuda's ports
do: AF3 and AF2 `<stem>_single_embeddings.npy` and `<stem>_pair_embeddings.npy` (AF2's from the last pass, as its
structure module reads them), ESMFold2 `<stem>_single_inputs.npy` (its trunk updates only the pair) and
`<stem>_pair_embeddings.npy`. With several AF3 seeds whose trunks differ, the arrays are the best seed's.
`--embeddings-only` writes them and stops after the trunk: one seed and one sample for AF3, no frames, no server.
`python3 dev/check_embeddings.py` checks all three.

`cf-ef2` takes colabfold-cuda's ESMFold2 inference options (its `ef2/README.md`, "Inference options"; `--help` lists
them): `--lm-mask-rate=P` masks ESM-C's input residues once from the seed, `--lm-dropout=P` sets the dropout of the language model's
pair (0.3 on the released 6B models, each pass, as biohub's `fold()`; 0 on the experimental ones, as Synthyra's FastPLMs
folds them - a value there is one mask a fold), and on `--model=ef2`/`ef2.1` `--msa-max-depth=N` and
`--msa-column-mask-rate=P` override the alignment draw's depth and column mask. The draws are CUDA's from the same seed -
the alignment's row order too, which `std::shuffle` gave differently on a Mac until this port took libstdc++'s
(`ef2/shuffle.h`, held to g++'s by `ef2/check_shuffle.sh`). `--distogram-logits` writes `<stem>_distogram_logits.npy`
(tokens x tokens x bins, before the softmax) and `--confidence-arrays` `<stem>_plddt.npy`, `_pae.npy`, `_ptm.npy`,
`_iptm.npy` and the directional `_pair_chains_iptm.npy`. `python3 ef2/check_inference.py [--full]` checks them.

`./cf-af2 --use-dropout --seed=N` samples an AlphaFold 2 monomer with ColabFold's inference-time dropout (`eval_dropout`:
the extra MSA, Evoformer and template stacks, fresh masks each pass), off by default. Its masks are colabfold-cuda's,
bit for bit, so a seed draws the same ones on both; with ColabFold's own masks the fold is ColabFold's to 0.015 A.

`./cf-af2 --relax` runs AlphaFold 2's amber relax on the fold (`alphafold.relax` with `run_alphafold.py`'s settings:
PDBFixer's cleaning, hydrogens, restrained L-BFGS over amber99sb, the violation check) on this GPU and writes
`<stem>_relaxed.pdb` beside it. The procedure is colabfold-cpp's `relax/`, shared with colabfold-cuda; this port's half
is the device's (`af2/relax.metal`, `af2/relax_backend.h`), in float - Apple GPUs have no double. `./cf-af2
--relax-pdb=<in.pdb> --out=<out.pdb> [--seed=N]` relaxes any predicted protein PDB alone, and `python3
af2/relax_gate.py` holds it to AlphaFold's own relax.

`--search` sends the protein chains to the ColabFold MMseqs2 server (api.colabfold.com) for their alignments;
`--msa-server=<url>` names another. No environment variable is read: every setting is a flag.

## Weights and their terms

A model's weights download the first time it is used, into `~/.cache/localfold`, or into `--weights-dir=<dir>`.
Every model's come from [af3-any-model](https://huggingface.co/sokrypton/af3-any-model), each checkpoint as its
authors published it, re-stored (int8 by default).

**The weights are not this repository's, and each carries its authors' licence.** Check it before any use beyond
research:

- **AlphaFold 3** is Google DeepMind's, for academic non-commercial use only. The first download asks you to accept
  the [terms](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md);
  `--accept-model-terms=alphafold3` accepts them without the prompt.
- **AlphaFold 2** is under DeepMind's
  [CC BY 4.0 parameters licence](https://github.com/google-deepmind/alphafold/blob/main/WEIGHTS_LICENSE).
- **RFD4-Proteina**'s weights are [BSD 3-Clause](https://huggingface.co/nvidia/RFD4-Proteina/blob/main/LICENSE) (the Institute for Protein Design, University of
  Washington; released by NVIDIA).

## Is it right?

Each model has a gate that folds colabfold-cuda's own cases and scores them against crystal structures;
[`dev/README.md`](dev/README.md) says how to run them.

## How it fits with LocalFold and colabfold-cuda

- **LocalFold** carries this repository as its `metal/` submodule. On a Mac, its local server (`localfold serve`)
  runs the website's page on 127.0.0.1 and folds through these binaries.
- **colabfold-cuda** is the same set of ports for NVIDIA: the same flags, inputs and outputs, and the same
  featurisers.

## Credits and licence

The code is [Beerware](LICENSE). It grew inside LocalFold, so its history and its authors are LocalFold's.

The models are their authors'. For the method, cite the original publications, starting with AlphaFold:

> Jumper J, et al. Highly accurate protein structure prediction with AlphaFold. *Nature* 596, 583–589 (2021).

## Developing

[`dev/README.md`](dev/README.md) is for changing the ports: the layout, the gates, and the record of what was
measured.
