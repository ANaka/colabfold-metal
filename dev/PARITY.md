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
| AF2 | `--relax` | `af2/src/af2.cu` (line ~432), `omm/relax/` | **Ported (2026-12-18)**: the procedure moved into colabfold-cpp's `relax/` and both ports supply only the device half - here `af2/relax.metal`, `af2/relax_backend.h`, `af2/relax.mm`; `af2/relax_gate.py` checks it |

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

### ESMFold2's language-model dropout on the experimental models (written on the A100 box, measured on the M2, 2026-12-19)

colabfold-cuda #67: biohub's `fold()` sets `lm_dropout` 0.3 on the experimental tier too (`ef2-fast-600m`, the default
model), and `EsmFold2ExperimentalModel` drops out `lm_z` once before adding it to z_init. CUDA did not, and refused
`--lm-dropout` there; it now drops it out once a fold (`zInitLmDropout`). This branch does the same in `ef2/main.mm`:
one `ef2_dropout` over `lmZ` before `zInit`, stream `0x4c5a` from the fold's seed - CUDA's draw, element for element.
The released models are unchanged.

Superseded (colabfold-cuda #84, this repository's #31): those checkpoints are Synthyra's (ESMFold2-600/-300), not
biohub's, and their own pipeline does not drop out - config `lm_dropout` 0.0 with `force_lm_dropout_during_inference`
false, and FastPLMs' `fold()` takes no `lm_dropout` (`modeling_esmfold2_experimental.py`'s forward reads 0 at eval). The
default there is 0 now; `--lm-dropout=P` still gives the one-mask-a-fold draw above.

To check on the Mac:
- it builds; `./cf-ef2 ... --lm-dropout=0` on 6MRR gives this Mac's previous fold byte for byte;
- `python3 ef2/gate.py`: the default model's fold cases MOVE (on the A100: 5CAJ 2.046 -> 1.782 A, 6MRR 1.674 -> 1.683,
  6MRR-gol 1.650 -> 1.570, kras-sotorasib pLDDT 88.3 -> 87.0); re-record this chip's baseline with `--write` once
  they look right, served and batched still held to their cold folds;
- against CUDA (#67's build): the default fold of 6MRR and 5CAJ within the usual band.

Measured on the M2 (rebased on #25's `--samples`):
- builds; `--lm-dropout=0` on 6MRR is main's fold byte for byte (the PDB and both JSONs);
- `python3 ef2/gate.py`: the default model's cases moved - 5CAJ 2.305 -> 2.238 A (pLDDT 91.96 -> 91.67), 6MRR
  0.816 -> 1.314 A (78.51 -> 77.79), 6MRR-gol 1.653 -> 1.550 A, kras-sotorasib pLDDT 88.22 -> 86.91 - and the
  rest within the bars; `gate-baseline.m2.json` re-recorded with `--write`. Served, batched and the `samples` arm
  (dropout on) all held to their cold folds. 6MRR is the one that moves the other way from the A100 (1.674 -> 1.683
  there): the M2's previous 0.816 was the low side, and 1.314 is nearer the A100's 1.42 baseline;
- not run: against CUDA (no CUDA machine here).

### ESMFold2 `--samples=N` (written on the A100 box, measured on the M2, 2026-12-19)

colabfold-cuda's `ef2-samples` branch adds `--samples=N` to `cf-ef2` (the cold fold and a served or batched job's
flags), and colabfold-cpp's `ef2-samples` passes it through the front end. This branch ports it to `ef2/main.mm` the
same way: sample k is the sampler from `seed + (k << 32)`; the confidence head, which takes the trunk's `z` and frees
it, gets a fresh `z` from a host copy taken before sample 0's call (so sample 0's call is the one-sample fold's); every
sample is written as `<stem>_sample<k>` with its two JSONs, and `--out` is the best by pTM (0.8 ipTM + 0.2 pTM for a
complex). `ef2/gate.py` is CUDA's, with its new `samples` arm.

To check on the Mac:
- it builds, and `python3 ef2/gate.py` passes - every case at this Mac's baseline (`--samples` defaults to 1, so none
  moves), and the `samples` arm: sample 0 byte for byte the one-sample fold, `--out` the best sample, sample 1 the
  same at N = 2 and 3, N = 3 served and batched held to its cold fold;
- against CUDA: `--samples=3` on 6MRR and 1BRS within the usual band, sample by sample.

Measured on the M2 (colabfold-metal #25, before it merged): builds; `python3 ef2/gate.py` passes - all eight cases at
this Mac's baseline, and the `samples` arm, cold, served and batched; the AF2 gate (12 cases, served, batch) and the
AF3 gate (all 20 cases, AlphaFold 3's nine included, batch, `--defaults`) pass, for the four cpp commits the pin
brought. Not run: against CUDA.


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

### 3. AF3's sampler variants (M2, 2026-12-17)

`--schedule-split=<A>:<K>`, `--multistep-below=<A>`, and the `--update=multistep` they belong with (CUDA's
`diffusionFlag` takes it as an `--update=` value, so Metal had no way to ask for the update `--multistep-below` limits).
Ported line for line from `af3/src/sampler.cuh`: the flags in `samplerFlag` (so the cold fold, each served job - reset
from the server's own - and a `--batch` line take them), the split schedule, the weight `w = h / (2 hPrev)` and its
guards, and `multistepK` as `af3_multistep`. `af3_augment` now stores each sample's centroid where asked, which the
multistep kernel needs to carry the previous prediction into the step's frame. Multistep runs the denoiser unfused
(its prediction kept) and steps after; boltz2's realigning sampler aligns the noisy copy first, as CUDA's does. Chai-1
refuses all three and a model whose schedule ends its own way refuses the split, with CUDA's sentences. Out of
`notHere` (colabfold-cpp `metal-af3-sampler`, stacked on #31).

- **`af3/check_sampler.py`** passes. Its identities hold exactly (rms 0.0000): a split at the level the plain schedule
  reaches at step K is the plain fold; multistep with `--multistep-below=0` (w always 0) is the plain fold, through the
  unfused path, on af3 and on boltz2; `--update=exponential` after `--update=multistep` is byte-identical to the
  default; a `--batch` setting them matches the cold folds. Refusals: chai-1 (both), boltz2's split, four malformed
  splits, a split with K >= steps.
- 🔴 **At the default 25 steps, `--multistep-below` above ~1 A changes nothing**, and that is CUDA's arithmetic, not a
  gap: churn multiplies a level by 1.8 above 1 A, the 25-step levels fall by only 1.68x a step, so `h > 2 hPrev` and w
  is held at 0 on every churned step. Multistep acts from 1.1 A down (w 0.23, then 0.5). At 12 steps the levels fall
  2.9x a step and w is 0.77 on every churned step - which is where CUDA measured it moving chains. Metal, 6MRR seed 7:

  | 6MRR, af3 (CA RMSD to the crystal) | 25 steps | 12 steps |
  |---|---:|---:|
  | default | 1.032 | 0.758 |
  | `--update=multistep` | 1.030 | 0.979 |
  | `--update=multistep --multistep-below=4` | 1.030 | 0.747 |
  | `--schedule-split=4:10` | 0.689 | |

  (`--recycles=1`, from `af3/check_sampler.py`; boltz2 0.494 -> 0.602 with multistep.) The direction is CUDA's -
  "everywhere it moves chains (af3's crystals 1.106 -> 1.344 A at 12 steps), below 4 A it keeps them" - on one target.
- **The gate**: 42 of 42 at this Mac's baselines, 20 of 20 batched. No default moved.
- **Against CUDA: not yet.** `dev/parity.py af3` folds seven cases (the default, the split, multistep at 25 and 12
  steps, multistep below 4 A at 12, boltz2 with multistep). Metal's, at the binary's own defaults:

  | case | CA RMSD to 6MRR |
  |---|---:|
  | 6mrr | 2.285 |
  | 6mrr-split | 0.840 |
  | 6mrr-multistep | 2.285 |
  | 6mrr-12 | 0.716 |
  | 6mrr-12-multistep | 0.958 |
  | 6mrr-12-multistep-below4 | 0.706 |
  | boltz2-6mrr-multistep | 0.437 |

### 4. AF3's --motif and --motif-until (M2, 2026-12-17)

Ported from cuda/af3: the file read into dense slots as `af3.cu` reads it (`resolveMotif`: a 0-based token, or a
negative one for a whole chain by atom name; rf3's written names; at least three atoms; each refusal in CUDA's words),
and `inpaintMotif` as `sampler.cuh`'s - per sample, the target fitted onto the estimate's own atoms by `rigid.cuh`'s
Kabsch in float64 on the host, written over them. A step where the motif applies runs the denoiser unfused (its answer
kept, inpainted, then stepped by `af3_step`, the fused step's arithmetic) - on the AF3 lineage, boltz2's realigning
sampler, multistep, and Chai-1's sampler, whose every denoiser call is inpainted at the level it was asked at (CUDA's
f6a40e37). The front end already made `--motif`'s path absolute; out of `notHere` (colabfold-cpp `metal-af3-motif`).

- **`af3/check_motif.py`** passes, on 6MRR from its sequence with the crystal's N, CA, C over residues 20-34 (45 atoms)
  as the motif. Its atoms' Kabsch RMSD to the target's shape:

  | model | plain | `--motif` |
  |---|---:|---:|
  | af3 | 0.249 | 0.001 |
  | af3, `--update=multistep` | 0.244 | 0.001 |
  | boltz2 (realigning) | 0.184 | 0.000 |
  | chai1 (its own sampler) | 0.312 | 0.004 |
  | 6MRR + GOL, the chain's six atoms by name, the target its own shape enlarged 1.15x | 0.254 | 0.001 |

  `--motif-until=1e9` is byte-identical to the plain fold; `--motif-until=4` 0.240 (the last steps the model's own).
  The target moved by a rigid motion folds the same structure to 0.018 A (not 0: written to 0.001 A, carried through
  25 steps). Refusals: two atoms, a token past the end, a name the token lacks, an unreadable file, OpenDDE. A
  `--batch` with a `--motif` line then a plain one matches both cold folds (rms 0.0000) - the motif does not carry
  over. Its cost: a host round trip a step, 6.55 -> 6.70 s of diffusion at 200 steps (+2%).
- **The gate**: 42 of 42 at this Mac's baselines, 20 of 20 batched (a motif runs only when a file is given).
- **Against CUDA: not yet.** `dev/parity.py af3` has `6mrr-motif` and `chai1-6mrr-motif`, with the same motif
  file (`fixtures/6mrr-motif-20-34.txt`, the lines `af3/check_motif.py` writes).

### 5. --save-embeddings and --embeddings-only, AF3, AF2, ESMFold2 (M2, 2026-12-17)

Ported from colabfold-cuda's af3.cu, af2.cu and ef2.cu, with their files and refusals:

| port | files (float32 .npy) | where |
|---|---|---|
| AF3 | `_single_embeddings` (tokens x 384), `_pair_embeddings` (tokens x tokens x 128) | the trunk's final, before OpenDDE's expansion |
| AF2 | `_single_embeddings` (L x 384), `_pair_embeddings` (L x L x 128) | the last pass's, as the structure module reads them |
| ESMFold2 | `_single_inputs` (T x 451), `_pair_embeddings` (T x T x 256 on the 600M) | s_inputs and the trunk's z (it updates only z) |

`--embeddings-only` writes the same and stops after the trunk. Refusals, in CUDA's words: AF3's `--embeddings-only`
with frames, a server or a distogram, more than one sample or seed, or `/dev/null`; AF2's and ESMFold2's export with a
server, frames, `/dev/null` (AF2's with `--tolerance` too), ESMFold2's `--embeddings-only` with the distogram or the
confidence arrays. AF3 takes `--save-embeddings` per job (its server and `--batch` lines; out of `notHere`,
colabfold-cpp `metal-save-embeddings`); AF2 and ESMFold2 refuse it on a server, as CUDA's do.

🔴 **AF3 with several seeds whose trunks differ now keeps the best seed's arrays**, CUDA's rule (`npyPath`: a later
seed group's files go to `<name>.part` and replace the first's only if that seed ranks best). `--save-distogram`
follows it too; on Metal a later seed group's distogram used to overwrite the first's whatever the ranking - the
comment there said that was cuda/af3's, which it no longer is.

- **`dev/check_embeddings.py`** passes on all three: the shapes; the fold byte-identical with and without
  `--save-embeddings`; `--embeddings-only` the same bytes and no structure; AF3 `--seeds=1,2` on 5CAJ with its
  alignment drawn each pass (a trunk a seed) keeps seed 2's arrays and distogram - the best - byte-identical to
  `--seeds=2` alone, and `--seeds=2,1` keeps them and deletes seed 1's `.part`; an AF3 `--batch` line's arrays are its
  cold fold's; `--embeddings-only` on a line is refused; every refusal above.
- 🔴 **`--seed=N` and `--seeds=N` are different AF3 inputs** (found writing the check, and not this work's): the
  exporter takes `--seed` as its conformer seed too (`af3_export.h`: `conformerSeed`, default 20260831), so 5CAJ folds
  pLDDT 95.29 with `--seed=2` and 95.26 with `--seeds=2` - and `--seeds=2,1` is `--seeds=2`'s trunk exactly. The
  page's rule and CUDA's alike; a comparison of seeds has to hold that flag fixed.
- **The gates**: af2 45/45, ef2 27/27, af3 42/42 at this Mac's baselines, every served and batched arm ok.
- **Against CUDA: not yet.** `dev/parity.py` has `6mrr-embeddings` for af3 and ef2 and an `af2` list (`6mrr-embeddings`,
  `5caj-msa-embeddings`), compared array by array.

### 6. Against CUDA (M2 against A100, 2026-12-18)

`dev/parity.py` for ef2, af3 and af2: the M2 at colabfold-metal `main` 19fdc08, the A100 at colabfold-cuda 4d3119f3 (cpp
a5aae9c; its folds on branch `parity-a100`). All 18 cases fold on both. A difference between the machines is read
against the same case without its flag. Each flag's effect, the case's CA RMSD to its control, on each machine:

| flag (control -> case) | M2 | A100 |
|---|---:|---:|
| af3 `--schedule-split=4:10` (25 steps) | 2.639 | 2.435 |
| af3 `--update=multistep` (25 steps: w held at 0 above ~1 A) | 0.005 | 0.002 |
| af3 `--update=multistep` (12 steps) | 0.559 | 0.396 |
| af3 `--update=multistep --multistep-below=4` (12 steps) | 0.057 | 0.070 |
| af3 `--motif` | 0.122 | 0.120 |
| af3 `--save-embeddings` | 0.000 | 0.000 |
| ef2 `--lm-mask-rate=0.3` (two chains) | 15.980 | 15.655 |
| ef2 `--msa-max-depth=64 --msa-column-mask-rate=0.2 --lm-dropout=0.1` (5CAJ, 6B) | 0.236 | 0.274 |

The motif's atoms land 0.001 A from the target's shape on both (0.215 and 0.233 without it; Chai-1's 0.005 and
0.006). Between the machines, case by case:

- **ESMFold2**: CA 0.18-0.40 A where the fold is confident (5CAJ 0.181/0.182, two-chain 6MRR 0.245, the fast 6B with
  `--lm-dropout` 0.399); pTM within 0.0035 everywhere, ipTM within 0.004. The arrays: distogram logits relRMS
  1.2-2.4e-2, pAE 2.7e-2 to 2.4e-1, pLDDT 2.2e-2 to 2.3e-1 (largest with all three MSA options, whose fold still agrees
  to 0.182 A, pTM 0.9876/0.9871), `pair_chains_iptm` 2.6-3.1e-2. The masked-LM fold (pLDDT 53) is 2.9 A apart, and the
  single-chain 6MRR at 1.7 A, at pLDDT 78. Embeddings: `single_inputs` 3.4e-5, the pair 2.3e-2.
- **AF3**: the 12-step folds 0.37-0.74 A apart and 0.72-0.96 A from the crystal on both. At 200 steps seed 7 (every
  case's seed) is one of the trajectories that part: the plain fold is 2.29 A from the crystal on the M2 and 0.77 on
  the A100, pLDDT 88.05 and 87.17. That is the control, and every 200-step case carries it (the gate's seed 42 is 0.737
  and 0.612). boltz2 with multistep 0.45 A apart. Embeddings: single relRMS 7.4e-4, pair 2.4e-2.
- **AF2**: CA 0.015 A (6MRR) and 0.017 A (5CAJ with its alignment) apart, pLDDT within 0.1, pTM to 4 places.
  Embeddings: pair 1.9-2.0e-2, single 0.9-1.8e-2.

Each flag does the same thing on both machines. What differs between them is what every control already shows: the
trunk's half-precision pair (relRMS ~2e-2 in every pair array) and where a low-confidence trajectory lands.
