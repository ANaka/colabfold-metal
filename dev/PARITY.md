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
