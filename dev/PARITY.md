# Handoff: the fold settings colabfold-cuda has and Metal does not (2026-12-17)

Written on the A100 box, which has no Mac. Nothing here is built. Port what follows, gate it, and merge to `main` only
if the gates pass. Do not push to `main` without the user.

## Why this list exists

Since colabfold-cpp#26 (cpp 15b9ee3), a Mac build of the shared front end refuses these flags on a `--batch` line by
name, because no Metal port has them. A single Metal fold refuses them too, as an unknown flag. The list is `notHere`
in `cpp/featurise/standalone.cpp`. **Each setting ported here deletes its name from that set**, in a colabfold-cpp PR
merged together with the Metal one. Once the set is empty, Metal and CUDA take the same flags.

The reference for each setting is colabfold-cuda `main` (dc97fd18 or later). Hold every port to CUDA's output on the
same input, at the usual Metal-against-CUDA band: no new tolerance.

## The list, smallest first

| Port | Flag(s) | CUDA source | What it is |
|---|---|---|---|
| ESMFold2 | `--confidence-arrays`, `--distogram-logits` | `ef2/src/inference.cuh`, `ef2/src/ef2.cu` | Extra outputs of arrays the fold already computes |
| ESMFold2 | `--lm-dropout`, `--lm-mask-rate`, `--msa-column-mask-rate`, `--msa-max-depth` | `ef2/src/inference.cuh` (61 lines in all), `ef2/check_inference.py` | biohub's inference-time options: masks and a depth cap on inputs Metal already reads. `check_inference.py` is CUDA's check against biohub's own package |
| AF3 | `--schedule-split=<A>:<K>`, `--multistep-below=<A>` | `af3/src/sampler.cuh` (the comment at line ~311) | Two variants of the sampler's noise schedule and step. Host-side schedule arithmetic, not kernels |
| AF3 | `--motif=<file>`, `--motif-until=<A>` | `af3/src/sampler.cuh` (line ~328), `af3/src/af3.cu` | Motif inpainting: each step's denoised estimate has the listed atoms replaced by their targets, after a rigid fit of the targets onto the estimate's own atoms. One small fit and a scatter a step |
| AF3, AF2, ESMFold2 | `--save-embeddings` (and AF3's `--embeddings-only`) | `af3/src/af3.cu`, `af2/src/af2.cu`, `ef2/src/ef2.cu`; `af3/test_embeddings.py` | Write the trunk's last single and pair representations as `.npy`. `--embeddings-only` also skips diffusion and confidence |
| AF2 | `--relax` | `af2/src/af2.cu` (line ~432), `omm/relax/` | AlphaFold 2's amber relax, run natively on the GPU (an L-BFGS minimiser over amber99sb with AF2's violation terms). By far the largest: it is a port of `omm/relax` to Metal |

For each: add the flag to the port's cold fold and to its server's per-job flags (reset to the server's own value at
each job, as `--msa-draw` and `--inputs-window` are in `af3/main.mm` and `ef2/main.mm`), then remove its name from
`notHere`.

## How to check

- The port's own gate passes, and every case in it stays at this Mac's baseline (none of these flags is on by
  default, so no baseline moves).
- For each new flag, a case that sets it, folded on the Mac and on CUDA from the same input:
  - outputs within the usual band;
  - `.npy` outputs (embeddings, distograms) compared as arrays: shape, then relative RMS.
- The batch arm: a `--batch` line that sets the flag matches the cold fold with it.
- `./cf-<port> --help` lists the flag under MANY FOLDS.

## Log

(For the Mac: what was ported, what each check gave, what was left.)

### 1-2. ESMFold2's inference options (M2, 2026-12-17)

All six: `--confidence-arrays`, `--distogram-logits`, `--lm-mask-rate`, `--lm-dropout`, `--msa-max-depth`,
`--msa-column-mask-rate`, in `cf-ef2`'s cold fold and its server's per-job flags (each job from the server's own), and
out of `notHere` (colabfold-cpp branch `metal-ef2-options`). `ef2/inference.h` is CUDA's `ef2/src/inference.cuh`
verbatim, so the parser, its refusals and the `--help` block are one text on both backends; the refusals that need the
model (an MSA option without an MSA encoder, `--lm-dropout` without the parcae recycle) are `ef2.cu`'s sentences.
The LM mask is CUDA's `maskLmK` as a Metal kernel over the same counter draw (`uniform01(seed, 0x4c4d, i)`), the
dropout CUDA's existing per-pass draw with its rate a parameter, the MSA options `msaDraw`'s `depthLimit`/`maskRate`,
and `pair_chains_iptm` CUDA's reduction (each anchor's global TM terms summed by chain) on the host.

- **`ef2/check_inference.py`** (CUDA's, less its multi-GPU arms) passes, and `--full` passes: bad values refused with
  CUDA's sentences; every array matching the JSON; the structure and JSON byte-identical with and without the arrays;
  the logits symmetric and giving `contact_probs` and the frames' contact map; `pair_chains_iptm` directional, its
  off-diagonal max the ipTM; default and the explicit defaults byte-identical on the 6B model while each override
  moves it; `--lm-dropout=1` making the LM mask irrelevant; 721 tokens in three chains; served = cold (rms 0.0000) and
  `--batch`. 🔴 **It is NOT a check against biohub's package**, as this file's table says: it arrived with the options
  (colabfold-cuda 83aef063) and checks the port against itself.
- **The gate**: 27 of 27 at this Mac's baselines, the batch arm ok. No default moved.
- **`--help`** lists all six under MANY FOLDS, and the inference block after it.
- **Against CUDA: not yet.** `dev/parity.py ef2` folds five cases from `fixtures/` (the 600M two-chain with the arrays,
  the same with `--lm-mask-rate=0.3`, 2.0-Fast with `--lm-dropout=0.1`, and the 6B model over 5CAJ's 7907-row alignment
  plain and with `--msa-max-depth=64 --msa-column-mask-rate=0.2 --lm-dropout=0.1`). On the A100, copy the script into
  colabfold-cuda and run `python3 dev/parity.py ef2 --out=cuda-ef2 --against=<the Mac's folds>`. The draws are the
  same arithmetic on both, so the trunk's outputs (the distogram logits) should agree at the usual Metal-against-CUDA
  band; the structures differ by the sampler as every gate case does. Metal's, for the record:

  | case | pTM | ipTM | trunk |
  |---|---:|---:|---:|
  | 6mrr2-arrays | 0.8092 | 0.8076 | 0.75 s |
  | 6mrr2-lm-mask | 0.2919 | 0.0837 | 0.74 s |
  | 6mrr-fast6b-lm-dropout | 0.6410 | - | 0.90 s |
  | 5caj-6b-msa (1024 rows drawn) | 0.9885 | - | 29.9 s |
  | 5caj-6b-msa-options (64 rows) | 0.9876 | - | 27.1 s |

Three things found on the way, fixed here:

- 🔴 **THE ROW DRAW WAS NEVER CUDA'S ON A MAC.** `msaEncode` shuffles rows with `std::shuffle` over `std::mt19937_64`,
  and libc++ and libstdc++ shuffle differently from one seed: every one of 20 (depth, seed) pairs gave another order
  (Homebrew g++-15 against clang). So past `msaMaxDepth` (and under any `--msa-max-depth` below the alignment's depth)
  Metal drew other rows than CUDA, on `main` too, and so did its slot donors. The column mask's
  `uniform_real_distribution<float>` agrees (400,000 of 400,000). `ef2/shuffle.h` is libstdc++'s algorithm written
  out (two swaps a draw, Lemire's 128-bit downscale: GCC 11 on), and `ef2/check_shuffle.sh` holds it to g++'s own
  `std::shuffle` on 840 cases, the generator's next draw included. It assumes the A100's g++ is 11 or later. No gate
  case reaches it (none folds the 6B model with an alignment), so no baseline moved.
- `--out=x.cif` named the files `x.cif_confidences.json`: ef2's stem stripped `.pdb` only (CUDA strips both).
- `--frames=<dir>` was not made where it was missing (CUDA's `framesDirReady`, now `core/host.cpp`'s).

Found and NOT fixed - a gap this list does not have: **`cf-ef2 --out=x.cif` writes PDB text under a `.cif` name**
where CUDA's ef2 writes mmCIF (`ef2/src/sampler.cuh` `writeStructure`, through `cpp/structure.h`); `cf-af3` on Metal
writes mmCIF, and `cf-af2` looks like ef2 (its stems strip `.pdb` only, `af2/main.mm` ~376 and ~397).

