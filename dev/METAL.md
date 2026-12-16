# colabfold-metal

The Apple-native port: **AlphaFold 3's lineage (all nine models, chai-1 with its ESM2 3B and Mol-1 with its split trunk), AlphaFold 2 (monomer and multimer, models 1-5) and
ESMFold2, written for Metal** - no CUDA translation, no patches. Each port reads the same featurised input as
colabfold-cuda's (`cpp/featurise`, shared with it byte for byte and linked in) and the same published weights, and folds to the same structures; the
arithmetic is chosen for Apple's GPUs (8 x 8 simdgroup matrices, unified memory, no integer divider).

```
bash build.sh af3 af2 ef2                      # -> cf-<port>; only the command-line tools needed
./cf-af3 --out=6mrr.pdb --model=boltz2 --sequence=GWSTELEKHREEL...
./cf-ef2 --out=6mrr.pdb --sequence=GWSTELEKHREEL...
```

The binaries take the CUDA binaries' flags (`--help`), fetch their weights into `~/.cache/localfold` (or
`--weights-dir=`), and need macOS 13 (Metal 3: a buffer's GPU address) on Apple silicon. Kernels are Metal source
compiled at run time; the GEMM instances a run used are listed in `~/.cache/localfold/metal/native-<port>-<hash>.specs`
(a wheel ships one) and compiled up front, in parallel, the next time.

## Layout

```
./
  build.sh       builds cf-<port> (and selftest, bench)
  core/          what every port is written against:
    core.h/.mm     the device, memory (shared buffers addressed by GPU address), dispatch, the GEMM and its fused
                   epilogues, the gated flash attention, LayerNorm and elementwise kernels, profiling
    args.h         every kernel's argument struct, one declaration read by C++ and by Metal
    common.metal   the core's kernels (attention, LayerNorm, the bundle decoder, conversions)
    gemm.metal     the GEMM on 8 x 8 simdgroup matrices, compiled per instance
    model.h/.cpp   weights and inputs by name: page bundles and af3-any-model blobs decoded on the device, through
                   cpp/featurise's weight walks (af2_weights.h, af3_weights.h), delta bundles, featurised inputs
    host.h/.cpp    the drivers' shared host pieces: --serve, frame superposition, whole-file writes
  rfd4p/         RFD4-Proteina, the design model (webgpu/rfd4p and cuda/rfd4p are the readings): the trunk, the
                 autoencoder's two halves, the flow sampler and the writer, reading NVIDIA's checkpoint as
                 af3-any-model publishes it (rfd4p/rfd4p.int8.bin.zst: its state dict as records, so the walk is
                 renames only). `--job=<spec>` is one process with no JavaScript (cuda/rfd4p's featuriser linked in, its
                 bytes identical to the JavaScript exporter's); a 54-residue design is 60 steps in 3.7 s at
                 CA-CA 3.81 A, half by default with `--f32` the 3.5x slower control. Held stage by stage to
                 cpu/rfd4p/reference.js over those same weights and step by step to its trajectory (`--oracle=`,
                 `--gen=`; main.mm has the recipe, the speeds and the bounds). `--metrics=` writes upstream's
                 design metrics and pre-oracle verdict, `--dump-sample=` the decoded sample a checker reads;
                 the records, both writers, the insertion grafting and the metrics themselves are cuda/rfd4p's
                 own code, extracted from it at build time by derive.sh (design.h says why)
  af3/ af2/ ef2/ one per port, flat: the port's kernels (kernels.h, <port>.metal), its stages (*.mm), main.mm,
                 fold, gate.py, gate-baseline.<chip>.json
  bioemu2/       BioEmu2: --job= on af3-any-model's int8 blob, read as the page's bundle through a weight walk
                 (weights.mm); held stage by stage to webgpu/bioemu2 on the int5 bundle (--bundle=, --oracle=,
                 LocalFold's tools/dump-bioemu2-webgpu.mjs and docs/BIOEMU2.md). On LocalFold's worker (`localfold serve`); steering by
                 colabfold-cuda's bioemu2/steer.h
                 (edm_gd, edm_fk) - edm_fkc refused: it needs the denoiser's backward
  selftest/      the GEMM, attention and LayerNorm against host references
  bench/         GEMM and attention arms, interleaved, each checked against the first
```

A port's Metal source is `core/args.h + <port>/kernels.h + core/common.metal + <port>/*.metal`, embedded in the
binary by `build.sh`; the GEMM's is `args.h + gemm.metal`, compiled per (types, tile, epilogue) instance on demand.

## The website on this machine: `localfold serve`

LocalFold's `localfold serve` (LocalFold's python/localfold/serve.py there, in its wheel) serves the website's own page on 127.0.0.1 and sends
every fold to these ports instead of the browser's WebGPU - LocalFold's python/localfold/server.py and worker.py, the same
broker and worker Colab's runtime runs, driving these ports here and colabfold-cuda's on NVIDIA. From a LocalFold checkout:
`python3 LocalFold's python/localfold/server.py --native --local --open`. The page says where it folds ("Local server · Apple M2 ·
Metal"); its link is plain, with no token - it is this machine's own server on loopback.

`python3 tools/check-native-worker.py --offline --no-af3` (`npm run test:native`) holds it here: every case of the
CUDA backend's gate - 21 folds over every family but AlphaFold 3 itself (whose weights need DeepMind's terms), the
refusals, and a real page folding three families through the server - passes on the M2, one bar at Metal's own
number (protenix2 6MRR, 1.6 A). A warm fold on the page: AF2 6MRR 2.0 s click to result, ESMFold2 7.2, protenix2 4.9.

## Pocket and contact constraints: written, not yet built here

A job's `constraints` (cuda/af3/README.md, Input) reach Metal as they reach CUDA: the featuriser is the shared
cpp/featurise one, and `constraint_tables.h` adds each site's term from its table with `af3_add_table` after the
kernels that build the pair - Boltz-2's z-init (trunk.mm) and confidence re-embed (confidence.mm), chai-1's z-init and
diffusion structure pair (diffusion.mm). Written on a Linux box with no Mac, so it has not been compiled or run: build,
then fold `tools/fixtures/constraints/contact.json` with `--model=boltz2` and with `--model=chai1` against the CUDA
port's numbers before trusting it.

A job's `crosslinks` (cuda/af3/README.md, Input) need nothing Metal-specific: the shared featuriser turns each into a
built-in bridge ligand and two declared bonds, which the existing kernels already fold.

## Is it right? The gates

The CUDA gates' cases, scored against crystals, with this Mac's baseline in `<port>/gate-baseline.<chip>.json`
(0.05 A and 0.5 pLDDT) and the A100's printed beside each case:

```
python3 af3/gate.py [--write] [--only=<case or model>]         # 19: nine models, ligand + phosphoserine, DNA,
python3 af2/gate.py [--write]                                   #   methylated DNA, kitchen sink, glycan, templates
python3 ef2/gate.py [--write]                                   # AF2 5, ESMFold2 8
python3 bench/gate.py [--write]                                 # lf_gemm's SPEED, this chip's own times (below)
```

A chip without its own answer baseline is held to its generation's (an M5 Pro to the M5's), else the M2's. The answer
gates cannot see a kernel slow down - 5646656b made every `lf_gemm` 15x slower on the M2 and passed them all on the M5
(LocalFold's docs/M2-TO-M5.md) - so `bench/gate.py` times the bench's plain and extended-epilogue arms against
`bench/bench-baseline.<chip>-<cores>c.json` and fails at 1.3x. Speed is not shared between chips: a new chip
records its own. A change to `gemm.metal` wants it run on an M1/M2 (static registers) as well as on the chip that wrote
it.

On an M2 (10-core GPU), 2026-10-09: every case passes. Against the CUDA-translated port this replaced, case by case:

| | native | translated |
|---|---|---|
| AF3 6MRR | 0.771 A, pLDDT 86.16 | 0.768, 86.15 |
| protenix2 / boltz2 / intellifold2 6MRR | 1.561 / 0.578 / 1.539 A | 1.561 / 0.577 / 1.539 |
| rosettafold3 / openbind0 / opendde 6MRR | 1.699 / 1.759 / 1.457 A | 1.706 / 1.756 / 1.454 |
| AF3 5CAJ / 1BRS self-template | 0.205 / 0.457 A | 0.205 / 0.454 |
| AF2 6MRR / 5CAJ + template / 1BRS multimer + template | 1.899 / 0.216 / 0.272 A | 1.900 / 0.216 / 0.272 |
| ESMFold2 6MRR / 1QYS / 5CAJ / 1BRS | 1.353 / 0.865 / 2.105 / 0.912 A | 1.362 / 0.865 / 2.104 / 0.911 |
| chai-1 6MRR / + GOL and SEP@3 (ligand bonds) | 0.976 / 1.744 A (0.075) | 1.020 / 1.733 (0.077) |

🔴 **THAT TABLE IS THE EULER SAMPLER'S.** Since 2026-10-17 every AF3-lineage fold samples as the page and cuda/af3
do (LocalFold's opus-55-opt d6a37b64, its docs/AF3.md "The default sampler"): the exponential update `x' = r^S x + (1 - r^S) D` on
noise levels even in log sigma, with churn - `SamplerOptions` in af3.h. `--update=euler --schedule=karras` is
AlphaFold 3's own and reproduces the table; `--no-churn` drops the injection; `--flow` is refused by name. chai-1
keeps its own schedule and step, now the exponential one at its scale of 2 (LocalFold's opus-55-opt 8469ca1: its 200 steps' bonds
at 25), and takes the flags; `--update=euler` is its sampler before. The baselines are re-recorded on it (AF3 6MRR 0.850 A at the gate's 200
steps). ef2/ takes the same three flags; its default stays biohub's Euler.

The AF3 trunk's pair after one pass agreed with the translated port's at relRMS 8.5e-4 (single 5.6e-4) on the first
build. (The seam hook that wrote AF3's stage outputs as `.f32` files for that comparison was removed in the
2026-11-16 cleanup.)

chai-1's ESM2 3B tower (`af3/esm2.mm`) keeps its int8 matrices resident as their codes, read where they lie in
the mapped blob and expanded to half a GEMM at a time: the whole chai-1 fold peaks at 1.4 GB.

### biohub's released ESMFold2-Fast, on ESM-C 6B (2026-10-17)

It folds here: the parcae recycle (`trunk.mm`, cuda/ef2's), ESM-C 6B kept RESIDENT as the page's own quantised codes
and expanded a matrix at a time (`Model::loadBundle`'s `resident`, `Model::expand`; any tower whose float16 would pass
4 GB), and the language model's pair in float where the tower's states are
large (`tower.mm`: 6B's reach |a| 160-190, and a * a passed half's range - a NaN pair; 600M's and 300M's reach 29-50 and
keep their half path byte for byte). Built from biohub's own MIT checkpoints, nothing else:

```
hf download biohub/ESMC-6B --local-dir ESMC-6B                                   # 25.4 GB, float32
hf download biohub/ESMFold2-Fast --revision c6c7958d63 --local-dir ESMFold2-Fast  # the parcae_* layout cuda/ef2 reads
python3 tools/export_esmc_model.py --esmc <abs>/ESMC-6B --esmfold2 <abs>/ESMFold2-Fast --out <abs>/model-esmc-6b-fast-f32
python3 tools/quantize_af3.py --source <abs>/model-esmc-6b-fast-f32 --out <abs>/model-esmc-6b-fast-int3 --bits 3 --group 128
python3 tools/export_esmfold2_trunk.py --esmfold2 <abs>/ESMFold2-Fast --confidence <abs>/ESMFold2-Fast/model.safetensors \
    --out <abs>/model-esmfold2-fast-f32 && python3 tools/quantize_af3.py --source <abs>/model-esmfold2-fast-f32 --out <abs>/model-esmfold2-fast-int5
./cf-ef2 --out=out.pdb --model=ef2-fast --sequence=... --weights-dir=<dir>
```

`--model=ef2-fast` (cpp/featurise/fetch.h) reads `<dir>/model-esmfold2-fast-f32` and `<dir>/model-esmc-6b-int8` by
those names, whatever they hold: link the int5 folding bundle and the tower you want there. The exporter now reads the
published sharded layout (q|k|v and gate|up concatenated by rows, as `esm`'s checkpoint_layout.py does) and derives the
residual scale, sqrt(layers / 36): 1.4907 at 80 layers.

**The tower at 3 bits loses almost nothing.** Six crystals x two seeds, the folding model int5 g32 in every arm, CA RMSD
against the int7 tower (the quantiser's widest, 5.5 GB):

| tower | bundle | mean abs dRMSD | worst | mean dRMSD |
|---|---:|---:|---:|---:|
| int7 g128 | 5.49 GB | - | - | - |
| int5 g32 | 4.44 GB | 0.008 A | 0.043 | -0.004 |
| int4 g32 | 3.70 GB | 0.007 A | 0.016 | -0.004 |
| **int3 g128** (the 600M tower's recipe) | **2.46 GB** | 0.028 A | 0.117 (5CAJ) | +0.024 |

int7: 6MRR 1.620 / 1.681 A, 1QYS 0.931 / 0.936, 5K9P 1.732 / 1.302, 5CAJ 1.710 / 1.779, 1TIM A 1.114 / 1.099, 1BRS
A:D 0.608 / 0.631. int3 is the only arm that moves anything: 5CAJ ~0.1 A worse on both seeds, and 1TIM's pLDDT up 3.7
(90.0 -> 93.9) at the same RMSD - a confidence it has not earned. int4 g32 is as good as int7 at two thirds of its
size. On an M2: the language model 1.5-2.7 s (6.2 B weights expanded a GEMM at a time), the trunk 0.9 s at 68 tokens.

**And ESMFold2 itself, with its MSA encoder** (`msaEncode` in trunk.mm, cuda/ef2's msa.cuh): biohub/ESMFold2 at
8fc3ff4710, its own adapter on the same 6B tower (`model-esmc-6b-full-int3`, exported with `--esmfold2` pointing at it),
folded with `--model=ef2 --a3m=<a3m per chain>` and `<dir>/model-esmfold2-f32` linked to its bundle. Against biohub's
own `MSAEncoder` (`tools/esmc/probe-esmfold2-msa-encoder.py`: esm 3.4.1's module on the port's z_init, s_inputs and
rows, float32 on the CPU), 1,024 rows x 59 tokens: **8.7e-4**, the pair blocks' half floor, with the encoder held float32
in the bundle (`quantize_af3.py --prefix-bits msaEncoder/=32`: 194 MiB against 169); at int5 it reads 5.9e-2 and the
fold moves 0.02 A. Its outer product mean is a float GEMM, because a sum over 1,024 rows passes half's range (inf at 59
tokens through lin's half rounding). 6MRR from its sequence: 1.563 A, pLDDT 71.4; the encoder 0.2 s, the 48-block trunk
1.7 s at 68 tokens.

**On the page, through `localfold serve`.** The server's `/health` lists the native-only models whose exports are on
disk (`models`: `ef2-fast`, `ef2`), and the page shows their options only then. ESMFold2 is one entry on the model row
and the variant row picks the checkpoint: Fast on ESM-C 600M or 300M (the page's own, WebGPU), Fast on ESM-C 6B and
Full on ESM-C 6B (native only: shown when the server has them). Every variant folds from its language model, and an alignment is an opt-in: the 600M and
300M checkpoints read none and have no MSA row; for the 6B two the row starts at "ESM-C only" and offers a search or an
upload (the worker runs the search through AlphaFold 3's featuriser). The released Fast reads an alignment only as two
profile features, and on the 59-residue gate protein its 8,076 rows move pLDDT 83.18 -> 83.12; Full's encoder takes the
same alignment 89.8 -> 91.4. The worker reads them where
`fetch-weights` does - `--weights-dir=`, else `~/.cache/localfold` on a Mac - by fetch.h's names, whatever they
hold: `model-esmfold2-fast-f32` (Fast's folding bundle), `model-esmfold2-f32` (ESMFold2's, its encoder float32) and one
`model-esmc-6b-int8` (the 6B tower: each folding bundle carries its own adapter, `lm/*`, which `tower.mm` prefers over
the tower's, so one tower serves both). LocalFold's `tools/check-native-worker.py` folds them where present: Fast 6MRR 1.606 A in
3.4 s, ESMFold2 6MRR 1.564 A, and 5CAJ with a searched alignment 1.963 A at pLDDT 97.3 (the CUDA port: 1.97 / 97.4),
and through the page in 8-10 s.

Fixed: a float32 folding bundle died on loading here ("Insufficient Memory" at its first command): 4 of its 16 shards
are a whole number of pages, and `mapFile`'s two bytes past the end needed a page past the file, which a file mapping
cannot back. The span is anonymous memory with the file over its front (core.mm); it folds 6MRR at 1.608 A.

**The 300M tower's residual scale was wrong everywhere, and is derived now.** `tools/export_esmc_model.py` wrote
residualScale 1.0 for every tower; ESM-C scales by sqrt(layers / 36), and biohub's own 300M runs 0.912871. Held against
biohub's language-model pair (`tools/esmc/probe-esmfold2-lm-pair.py`, `esm` 3.4.1 in float32, 6MRR), the float32 300M
tower reads 8.1e-3 with 1.0 and 2.2e-3 with 0.9129 on Metal (half GEMMs), and **7.97e-5** on WebGPU's float32 path.
ef2/main.mm and LocalFold's webgpu/esmc/tower.js derive it from the depth (1 at 600M, 1.4907 at 6B), so the published 300M
bundle folds right unchanged; WebGPU folds the division into the device decode's group scales
(planBlockUpload's `multiplier`), where a scale other than 1 used to send the tower to the host. The CUDA port still
reads the manifest's 1.0 (cuda/ef2/src/ef2.cu:116).

## How fast

On the M2, warm, the fold alone unless said:

| | time | |
|---|---|---|
| AF3 6MRR (68 tokens, 3 recycles, 200 steps) | 6.3 s: trunk 1.3, diffusion ~5 | 6.2 s translated, 12.0 WebGPU |
| AF3 5CAJ self-template (255 tokens) | 31 s with start-up | |
| ESMFold2 6MRR / 5CAJ | 0.3 / 0.8 s | |
| AF2 6MRR / 5CAJ + template | 1.2 / 3.9 s | 14.4 s translated |

On an M5 (8-core GPU, macOS 26.6), warm, the matrix units on (gemm_tensor.metal) against the M5's own old kernels:

| | M2 | M5, old kernels | M5, matrix units |
|---|---|---|---|
| AF3 6MRR (68 tokens, 3 recycles, 200 steps) | 6.1 s | 3.79 s | 1.62 s |
| a diffusion step, 68 tokens | 24 ms | 15.3 ms | 6.4 ms |
| AF3 trunk pass, 261 tokens (5CAJ with its template) | 3.9 s | 2.64 s | 1.17 s |
| attention, 255 keys, 4 heads of 32, 255 rows | | 3.88 ms | 1.37 ms |
| GEMM, 4096 square | 2.93 TFLOP/s | 3.05 | 12.0 |
| weights load, AF3's int5 bundle (warm) | | 178 ms | 96 ms |

(As of 523aaed3. The matrix units' column: the half GEMMs on matmul2d with their epilogues in registers, attention v3
(the online softmax in cooperative tensors) from 48 keys, the triangle gate in registers, fast math in those
epilogues, the bundle decoder's and the MSA kernels' indices in 32 bits, the diffusion's conditioning batched over
noise levels; LocalFold's docs/M5-HANDOFF.md's last sections have each step's numbers and what lost.)

Profile any fold with `--profile` (every labelled dispatch its own command buffer: an upper bound, good for
proportions) and AF3's denoiser by stage with `--stages` (a sync between stages: real time). `--mem` prints each
stage's device-memory peak, what was held at it, and the fit check's estimate.

What won, natively:

- **The diffusion transformer's GEMMs on rows rounded up to 16.** A short n (68 tokens) takes one tile row of 80, and a
  ragged tile runs the GEMM's bounds-checked staging and scalar stores: 0.31 against 0.22 ms on 768 x 3072. The
  transformer 33.7 -> 22.6 ms a step at 68 tokens; the padding rows compute values nobody reads.
- **The atom attention on simdgroup matrices** (`af3_atom_attention_mma`: 32 queries against 128 keys a threadgroup,
  the softmax in registers): the encoder and decoder 3.4 -> 1.8 ms a step each. The scalar kernel stays for shapes the
  MMA form does not fit; its forcing switch went in the 2026-11-16 cleanup.
- **Every attention on one flash kernel** (`core/common.metal`, heads 8-64 wide): the grid attention's column
  direction, AF2's MSA column and ending-node attentions, ESMFold2's diffusion - read ACROSS a tensor's leading axis
  through strides, so nothing is transposed. 1.22 TFLOP/s at D 32 on the M2 (0.15 before its loops were unrolled).
- **The diffusion transformer's 96 conditioning projections folded into two GEMMs** (the per-block LayerNorm scales
  folded into the weights, the biases as GEMM biases).

- **LayerNorm's row array sized to the row** (`lf_layernorm4_<V>`, `lf_center_norm_<NK>`): one sized for the widest row
  took a 128-channel row's occupancy - 42.6 against 83.5 GB/s on 68121 x 128 (`cf-bench ln`), the trunk 6-7% at
  261 tokens. (The wide control arm was removed in the 2026-11-16 cleanup.)

What was tried and **lost**, so nobody repeats it blind:

- **The flash attention reading K and V straight from the device** (`simdgroup_load` from device memory, no staging and
  no barrier, the last tile staged): both arms fell to about half - 0.72 / 0.67 against 1.33 TFLOP/s at 261 tokens - the
  second path cost the kernel its registers. It is register-bound, as its comment says.
- **The diffusion transformer's gated residual and the next adaLN in one kernel** (colabfold-cuda's ef2 fusion, from LocalFold's `opus-55-opt`,
  48 launches a step fewer): byte-identical and level - 2.49 / 2.47 / 2.47 against 2.49 / 2.43 / 2.46 s at 68 tokens,
  0.7% at 261. Launches from one serial encoder cost almost nothing here; on CUDA the gain was the launches.
- **The gated residual and the next adaLN in one kernel, again (2026-10-11, the M5)**: byte-identical, the two kernels'
  565 -> 501 ms of a profiled 255-token diffusion, and level or 1-2% slower in wall time (a simdgroup a row starves the
  GPU at 68 tokens). The kernel already moves ~125 GB/s, this machine's bandwidth at that size.
- **A 72-row GEMM tile** (simdgroups 1 x 4) so 68 tokens pad to 72, not 80: 0.181 against 0.189 ms on 3072 x 768, level
  on the conditioning, worse on 768 columns (no 16-column tile) - about 2% of a step, not worth a second layout.

- **Split K for the skinny GEMMs** (partial products a K slice, then one reduction applying the epilogue): 0.395
  against 0.334 ms on 3072 x 68 x 768, and the trunk slower. These GEMMs are not short of threadgroups.
- **Matrix stores for the whole 8-row blocks of a ragged tile**: 0.31 -> 0.30 ms, and one instance hit a Metal
  compiler internal error. Padding the rows (above) does it for free.
- From the translated port's measurements, which hold here: double-buffered GEMM tiles (1.13-1.37x the time), eight
  simdgroups a threadgroup (1.04x), 64 x 128 or 128 x 64 tiles (spilled registers), MPS (level at best, more error),
  a "skinny" GEMM reading W straight into the matrix units (uncoalesced), register prefetch (2.43 -> 1.48 TFLOP/s).

🔴 **A STEP THAT WAITS FOR THE HOST IDLES THE GPU ~0.45 ms, AND BOLTZ-2'S SAMPLER DID IT 200 TIMES A FOLD
(2026-11-14).** Its realign - the noisy copy rigid-aligned onto the denoiser's answer - ran on the host in float64
between a `sync()` and the next step's first commit. Measured with the union of the command buffers' GPU spans on an
M5: the diffusion was **93% busy at 64 tokens, 95% at 128, 97% at 255**, about 100 ms idle a fold whatever the length.
Committing sooner after the wait recovers none of it (a first commit after 1, 4, 8, 16 or 32 dispatches instead of 128:
the same idle and the same bytes out), so it is the round trip and the GPU's restart, not the encoding. The alignment
is a kernel now (`af3_rigid_align`, a sample a threadgroup: centroids, covariance, and the rotation as the leading
eigenvector of Horn's 4 x 4 quaternion matrix by Jacobi - nothing squared, so float is enough: within 1e-5 of the
coordinates' scale of rigid.cuh's float64 Kabsch over 4000 random cases, 3 to 3000 atoms, noise 0.01 to 2560 A).
The host arm was the control until the 2026-11-16 cleanup removed it. Boltz-2, 200 steps, host against kernel,
interleaved three times:

| tokens | M5 diffusion ms | M5 fold ms | M2 diffusion ms |
|---:|---|---|---|
| 32 | 1146 -> 1071 | 1290 -> 1216 | |
| 64 | 1383 -> 1313 | 1688 -> 1618 (-4.2%) | 4842-4885 -> 4792-4846 |
| 128 | 1957-1975 -> 1883-1905 | 2978-3007 -> 2907-2927 (-2.4%) | 8686-9051 -> 8566-8837 |
| 255 | 3827-3901 -> 3790-3858 | level (the trunk's drift is larger) | |

Both gate cases hold on both chips (M5 `boltz2-6mrr` 0.574 A / 96.61 against the host arm's 0.573 / 96.59,
`boltz2-5caj-template` 0.533 / 97.58 against 0.534 / 97.59; M2 0.573 / 96.60 and 0.533 / 97.59). 🔴 A fold the model
has not determined moves, as it does for any last-place change: the single-sequence 5CAJ prefix at pLDDT 31-55 differs
by 0.04 A rms at 32 residues and 1.7 A at 255 between the two arms. ESMFold2's sampler aligns on the host too, but
its whole step is host-driven (the noise is the host's seeded stream) and it runs 11 steps, so it was left.

**And what the same pass ruled out on the M5 (Boltz-2, 5CAJ's 255 residues, whole folds interleaved).** No forced
GEMM tile beats the launcher's choice at 64, 128 or 255 tokens (32x128 is level within drift; every other
tile loses 2-60%), and no forced attention tile either (both forcing switches went in the 2026-11-16 cleanup). The diffusion's large products are at 10.5-10.6 TFLOP/s in
place. What is left of a step at 255 tokens is its small dispatches - two `af3_ada_ln_768` a block cost 17 us each by
dispatching each twice (4.3% of the diffusion), and a second attention dispatch costs 3 us, so attention is starved rather
than slow. 🔴 **A SHORT FOLD'S DIFFUSION IS BOUND BY READING ITS WEIGHTS, NOT BY ARITHMETIC OR DISPATCH COUNT.** A
transformer block's five products read 15.3 MB of half weights, 368 MB a step, and up to 64 rows a product takes the
time its weight matrix takes to arrive: `cf-bench 3072 32 768` (3000 reps) is 0.033 ms, 4.7 MB at ~140 GB/s, and
scales with K and with the width alike (0.006 / 0.017 / 0.033 / 0.071 ms at K 192 / 384 / 768 / 1536); 64 rows cost
0.036 ms, and only from 128 rows (0.055 ms, 11.0 TFLOP/s) is it the matrix units. In the fold at 32 tokens the
duplicates cost the same - a second swiglu 34 us, a second up-gate 17 us - so ~2.7 ms of a 5.4 ms step is weight
traffic that no tile changes. Switching kernels is not a cost: a no-op dispatch of another pipeline before each
duplicate adds 1.5-2.3 us. 🔴 And the per-dispatch profile over-reads small dispatches by ~5 us each (a command buffer
apiece): its sum at 32 tokens is 1373 ms where the unprofiled diffusion is 1146, and `af3_ada_ln_768` reads 13 us
there against 3.4 us by the duplicate. Rank small kernels by the duplicate, not the profile.

🔴 **EVERY ALLOCATION WAITED FOR THE GPU, BECAUSE A COUNTER WRAPPED (found 2026-11-14 on ESMFold2, fixed in core).**
`release()` added a buried buffer's allocation SIZE to `buried` and `bury()` subtracted the buffer's LENGTH, 64 KB
more, so the unsigned total wrapped at the first burial and `alloc()`'s `if (buried >= bound) sync()` - meant for 128 MB
of released buffers still in flight - was true from then on: every scratch buffer, every derived weight and every
upload table waited for everything issued. **256 waits in a 64-residue ESMFold2 run and 740 in a Boltz-2 run; 39 and
49 with the count right**, the same bytes out (ESMFold2 at 64 / 128 / 255 residues and Boltz-2 at 64 / 128 / 255
tokens, `cmp`), the same peak. Each wait is the round trip above. Whole process, old against new:

| | M5 | M2 |
|---|---|---|
| ESMFold2, 64 residues | 0.39 -> 0.36 s (load 0.17 -> 0.14, sampler 48.7 -> 45.2 ms) | 1.12 -> 1.08 s |
| ESMFold2, 128 | 0.87 -> 0.84 s | 3.17 -> 3.14 s |
| Boltz-2, 64 tokens | 1.94 -> 1.80 s | |
| Boltz-2, 128 | 3.21-3.28 -> 3.06-3.11 s | |
| Boltz-2, 255 | 8.06-8.26 -> 7.89-8.01 s | |

🔴 The graveyard now really holds up to its 128 MB before a wait where it held next to
nothing, and the fit check's factors were measured with the wait on every allocation: the peaks above did not move,
but a fold at the very edge of memory has not been re-measured.

**ESMFold2 on the M5, where the rest of it stands (255 residues: trunk 2.19 s of 2.50).** The trunk's products are at
the units' limit in place - the triangle gate 11.2 TFLOP/s, the SwiGLU 11.7, transition2 10.1 - the contractions 8.1,
the dual gated add 8.5 while moving ~230 MB a call, and the centre norm at ~108 GB/s. Nothing there is a tile's.
🔴 **TWO THINGS THAT LOOKED LIKE STARTUP FINDINGS AND WERE THE MEASUREMENT.** The first fold at a new length is
0.3-0.5 s slower once (a tile a row count up to 128: new instances compiled where first used) - real, and once a
length class a machine. But "the precompile list grew and startup went 0.17 -> 0.53 s" was two BINARIES run
alternately: each launch after the other binary's recompiles (Metal's cache follows the last one), and either binary
run twice loads in 0.14-0.17 s with 60 instances listed. Compiling the most recently used instances first and
waiting only for a dispatch's own was built on that reading and measured WORSE - the chunks' source text changes
with the order, so the cache misses whenever the order does (128 residues 0.96 s against 0.87) - and is not kept.
Compare two builds in blocks of runs, never alternately, when the start is what is measured.

**AF2's pass (2026-11-14): 5CAJ, 261 residues, its 7,907-row alignment (512 clusters, 1024 extra), a pass.** M5 3.74
s, M2 15.3 s, GPU-bound on both. The products are at the units' limit in place - M5: MSA transition1 11.6 TFLOP/s,
the q|k|v|g 11.5, the outer product 11.7, transition2 10.1; M2 (2.9 ceiling): 2.54, 2.54, 2.49, 2.43 - and the
attention is what is below it (M5 5.4-7.7, M2 1.65-1.78). Two changes, both the matrix units' path only:

- **v3's 32 x 32 tile past 128 keys wherever there are ~1000 threadgroups.** The rule priced a ragged n as padded to
  128 queries, which the kernel does not do, and refused the tile at most lengths. `cf-bench attn`, three tiles
  interleaved: 9-25% at 129 to 2000 keys (the table in core.mm's attention()). In the fold, binaries alternated on a
  cooled machine, five pairs: an AF2 pass **3765-3799 -> 3712-3730 ms**; a Boltz-2 trunk pass at 300 tokens 1437-1444
  -> 1412-1428.
- **The column attention's blocks 128 rows where its q|k|v|g is batched** (qkvgBlockRows): 3720-3732 -> 3686-3691 ms
  a pass, five pairs. The M2 keeps its even split.

🔴 **A PER-DISPATCH PROFILE'S GAIN IS NOT A PASS'S, AGAIN.** On the M2 the profile put 64-row blocks 230 ms ahead
(q|k|v|g 1624 -> 1440 ms) and the unprofiled pass was level, 15.30 s both ways, the same bytes out. 🔴 **AND AN M5
THROTTLES WITHIN MINUTES OF BACK-TO-BACK FOLDS**: the same pass read 3.74 s cool and 4.4 s after ten minutes of them,
and a 1% change vanished into it. Alternate the two binaries on single passes with a pause between (6 s held 3.72 s
steady), after letting the machine sit.

Measured and left: a first fold at 261 residues spends nothing a tile fixes outside attention; the extra MSA's
row attention (head width 8, `lf_attention` on both chips, 0.97 TFLOP/s on the M5) is 2% of a pass and has no
matrix-unit kernel; the M2's 521 separate LayerNorm dispatches are 2.6%.

## Memory

Every weight held once, in the precision it is used in: large tensors decoded straight to float16 at load (never
through a float32 copy), the rest float32. A weight read only through a derived form - a triangle's interleaved
projection and gate, an attention's q|k|v|g, a SwiGLU interleaving, the token transformer's folded conditioning - gets
its own allocation at load, the derived form is built up front (`af3/weights.mm`) and the source given back
(`Model::retire`). ESMFold2 gives its language model back once it has run (not under `--serve`) and interleaves its
tower's weights in place. Scratch buffers are named and grown as asked; each stage gives its own back when it is done,
and the pair track's stages, which run one after another, share theirs (one buffer is the grid attention's q|k|v|g or
the triangle's planes) and give it back at the end of each pass. The sampler's scratch is given back before the
confidence head builds its own. The pair recycles in place (its recycle term projected back over itself, a row reading
only its own normalised row): a copy of it and an f32 term were two pairs more, 1.1 GB at 1044 tokens. (From cuda/af3's
big-input work on `opus-55-opt`, whose pair stays bf16 past the trunk; its launch fusions were measured here and lost.)

**Where the matrix units run, the trunks' residual streams are half** (the float control arm removed in the 2026-11-16 cleanup): AF3's
pairformer stack, AF2's whole evoformer (the MSA, the extra MSA and the pair) and ESMFold2's folding blocks each take a
half copy on entry and hand float back on exit, so every stage outside them is unchanged. Every residual is summed in
float and rounded once on its store (saturating at 65504; the largest values seen are ~13000, openbind0's pair); every
norm reads the stored half values. The updates' last GEMMs are bandwidth-bound on the residual, so it is speed - AF3
-5 to -6% a trunk pass, AF2 -4.5 to -8%, ESMFold2 -2.5 to -3.6% - and, since 2026-10-15, memory too: the float copy is
given back while a stack runs on the half one (below). bf16 was 3-15 A off on the low-confidence
folds where half sat at the f32 noise floor; LocalFold's docs/M5-HANDOFF.md has the numbers.

**The triangle's contraction is stored in half too, scaled by 2^-10** (`halfProductScale`; its unscaled
control removed in the 2026-11-16 cleanup): the float product is a pair update's largest write and the centre LayerNorm's whole read, and the norm is
scale-free (its epsilon scaled to match). Seen per update at rms 4 to 97,000 and peaks of 2.5e6 (IntelliFold-2, 5CAJ),
so the scale keeps the smallest in half's full precision and the peak 27x under 65504 (the store saturates past it).
Per pass the contraction is 16-18% faster and the norm 10-18% (AF3: 80 -> 67 and 64 -> 54 ms; ESMFold2: 226 -> 185 and
176 -> 144), about 2-3% of a trunk.

🔴 **A RELEASED BUFFER IS STILL RESIDENT UNTIL THE WORK ISSUED BEFORE IT IS DONE**, and the host runs far ahead of the
GPU: a 522-token trunk pass held 0.9 GB of released buffers beside its own 1.9, invisible to the allocation count and
exactly the gap to the process footprint. Past 128 MB of them the allocator waits for the GPU
instead - no measurable cost (5CAJ self-template 31.7 / 31.9 s against 31.8 / 41.0 without). `--mem` prints both
peaks and the scratch by name.

| peak | before | now |
|---|---|---|
| AF3 6MRR: allocation / process footprint | 2.21 / 2.28 GB | 0.85 / 1.14 GB |
| ESMFold2 5CAJ: allocation / footprint | 2.90 / 2.92 GB | 1.70 / 2.23 GB |
| AF3, 522 tokens, one pass: footprint | 2.96 GB | 2.00 GB |
| AF3, 1044 tokens, one pass: allocation / footprint | 9.0 / 11.3 GB | 5.2 / 5.3 GB |
| AF3, 1044 tokens, two passes: footprint | | 4.7 GB |

**Scratch shared between modules, and the scribble that proves it** (`shareScratch`, core.h; cuda's version and its
lessons are LocalFold's docs/CUDA-TO-METAL.md on `opus-55-opt`). A port names its scratch FAMILIES (name prefixes) and which are
nested - live around another's turn; a buffer of 32 MB or more aliases a slot no buffer of its own family, or of a
nested one, holds. AF3's MSA stack shares the pair track's slots; AF2's block modules (attentions, triangle
multiplications, outer product, transitions) are families of their own, so its evoformer holds its largest module's
scratch rather than the sum. A scribble arm filled every slot with NaN bytes at each change of family, and a fold had to stay byte-identical to
one with no shared scratch, at 32 MB and at a 64 KB slot minimum (a long fold's sizes). That proof was removed with the
other debug hooks in the 2026-11-16 cleanup; a future change to shared scratch wants it back as a selftest. It found two, both cuda's: AF2's outer-product mask norm,
written once a stack and read by every block after (in no family now), and the triangle's planes' padding zeroed once
and remembered by pointer, in AF2 and ESMFold2 (`padZero` every call, as AF3's pair track did). Every AF3 gate case and
four AF2 inputs pass it. **Where the stacks run half, the float pair is given back while they run** (AF3's pairformer
and confidence head, AF2's evoformer with its MSAs, ESMFold2's trunk), AF2's recycled pair is normalised in place, the
triangles' centre norm and gated value are written over their planes, and each confidence head gives the pair track's
scratch back before its heads. `--mem` prints each stage's peak and what was held at it.

**The triangle's middle in one buffer, and attention's q|k|v|g a block at a time** (the second round, same day). Core's
`triContract`: the gate GEMM writes a and b interleaved by channel, and the contraction runs a quarter of the channels
at a time, each quarter's product written over the planes the quarter before read - so the product ends up contiguous
at the buffer's start, with room for one quarter ahead of the planes; where the product is half, the centre norm fits
after it and the gated value over it. 2.25 pair-sized planes where there were 4 plus two pair buffers: 0.63 GB at 1044
tokens and 128 channels against 1.7. AF3's grid attention and AF2's every attention build q|k|v|g for at most 256 MB of
batch rows at a time, the blocks balanced (1.1 GB for the whole pair at 1044; below ~500 tokens one block). And AF2 gives
its structure module and heads back at the start of each next pass: kept, the next evoformer's buffers landed in the
slots they had grown. All bit-identical to before on every input compared (AF3 and AF2 at 522 and 1044 tokens, ESMFold2
at 1044), and level in time (interleaved: AF2 522 22.24 / 22.41 s, 1044 127.9 / 128.2 s warm; ESMFold2 1044 67.85 / 67.80
s). (Their control arms went in the 2026-11-16 cleanup.)

| peak at 1,044 tokens (5CAJ x4, each templated; ESMFold2 untemplated) | before | now |
|---|---:|---:|
| AF3 | 5.33 GB | 4.20 GB, then 3.54 GB |
| AF2 multimer | 8.88 GB | 4.08 GB, then 2.76 GB |
| ESMFold2 | 8.67 GB | 5.32 GB, then 4.90 GB |

**A fold that will not fit is refused up front** (`foldFits`, core.h): its peak estimated from the bytes held once the
input is loaded plus measured factors times the f32 pair and MSA, against `recommendedMaxWorkingSetSize` (12.71 GB on a
16 GB M5). Past that, unified memory pages and the fold runs many times slower instead of failing. The factors (bytes
at the peak per f32 pair byte) were measured by folding at 1,044 tokens on both paths: AF3 5.1 (5.4 where its stacks run
float, as on an M2), AF2 4.7, ESMFold2 4.2 (5.3; 3.7 since 2026-10-19, each pair update emitting its next norm over its own input) for its trunk's stage with its tower given back; the MSA's 3.2 (AF3) and
2.2 (AF2); OpenDDE's structural stage, asked before the trunk, 6 per byte of its structural f32 pair (measured on
the M2 at 544 residues, 1,040 structural tokens, where the trunk's estimate alone read 3.66 GB of an 11.08 GB peak). The estimates sit 1-3% over the peaks they were fitted to; below ~600 tokens a fold's fixed costs dominate and
they can read 5-10% under, which decides nothing there. On this M5 the longest folds are about AF3 2,100 tokens, AF2
2,250 residues, ESMFold2 1,690 (before this round 1,900, 1,850 and 1,620). A fold that does not fit is refused, and a `--serve` process
answers the job with the refusal and stays up.

## Traps, each paid for

🔴 **AN ARRAY OF SIMDGROUP MATRICES MUST BE UNROLLED** (`_Pragma("clang loop unroll(full)")` on every loop over one),
or it spills to memory: the flash attention ran at 0.15 TFLOP/s until it was.

🔴 **APPLE'S GPUs HAVE NO INTEGER DIVIDER.** `a / d` by a runtime `d` is a software routine at any width; a kernel that
divides an element runs at a fraction of its bandwidth. `lf_udiv` (`core/common.metal`) divides through a float
reciprocal with one correction, exact below 2^24.

🔴 **A BLOB'S DATA IS NOT ALIGNED.** af3-any-model's records have headers of any length, so a float32 tensor can start
at any byte; four-byte loads read garbage and protenix2 folded NaN. The decoder assembles words from bytes.

🔴 **32 KB OF THREADGROUP MEMORY, AND NO `double`.** A kernel staging more does not compile on Apple's GPUs (the CUDA
ports assume 48 KB or more); rf3's chirality gradient, double precision on CUDA, is float here with a larger step.

🔴 **THIS MACHINE THROTTLES, AND THE GPU IS SHARED WITH THE WINDOW SERVER.** The same GEMM read 0.22 and 0.42 ms in two
runs minutes apart. Compare arms interleaved in one process (`bench/`), never two runs.

🔴 **AN M5's GPU RAMPS: A SHORT BENCH AFTER IDLE READS HALF SPEED.** `./cf-bench 128 65025 128 1064128 hhh` ten times
back to back (2026-11-14): 0.565, 0.590, 0.445, 0.376, 0.341, 0.324, 0.348, 0.332, 0.333, 0.345 ms - 3.8 TFLOP/s for
the first two processes and 6.2-6.6 once the GPU has been busy a few seconds. It is the whole process that is slow or
fast, so interleaved arms agree with each other and a number still cannot be compared with another run's. A fold does
not pay it (AF2 at 255 residues after 30 s idle and back to back: 696 / 688 / 689 / 689 ms a pass both ways). Run a
bench several times and read the settled ones.

🔴 **A FLOAT ATTENTION MASK IS ADDITIVE AND FINITE.** The flash kernel's sentinels are -1e30 past the keys and -1e9 for
a masked one, so a row whose every key is masked is uniform rather than NaN - as the references are.

🔴 **`MTLCreateSystemDefaultDevice()` RETURNS nil TO A COMMAND-LINE PROCESS** sometimes; `MTLCopyAllDevices()` does not.
And a pipeline can silently refuse the threads it is dispatched with (`maxTotalThreadsPerThreadgroup` falls as a kernel
uses more registers): no error, the output untouched.

## Next

1. The skinny GEMMs (a single sample's diffusion): weights read at ~25 GB/s where the M2 has ~100. On the M5 (matrix
   units) 38-96 GB/s: a 68-token step is ~311 MB of transformer weights, and its floor (6.0 ms at 16 tokens, 7.6 at
   68) is those reads - not the dispatches (72 fewer a step: level). Int8-resident weights (3.) or more samples a batch
   are what move it.
2. Fusions the CUDA port has: the gated residual into the next adaptive LayerNorm, the trunk's transition and
   triangle kernels.
3. An int8-weight GEMM for ESM2 3B (its matrices are expanded to half a GEMM at a time).
4. An M5: its GPU's matrix hardware through Metal 4's tensor APIs - done (`core/gemm_tensor.metal`, chosen at run
   time on an Apple10 GPU): the half GEMMs with their epilogues in registers, the f32-X GEMMs that allow half staging,
   attention from 48 keys at heads 16-64 wide (v3, the online softmax in cooperative tensors). Left: heads 8 and 24
   wide (AF2's extra MSA, AF3's single attention) on lf_attention, and attention itself at 6-7 TFLOP/s against the
   GEMMs' 10-12 - 37% of a 1020-token trunk. LocalFold's docs/M5-HANDOFF.md's last sections have the numbers and what lost.
5. The pair LayerNorm emitted by the previous GEMM's epilogue (Gemm::lnOut, the matrix units): done for the 128-wide
   pairs on 64 x 128 tiles and the 256-wide on 32 x 256 (05c066c5).

## The writer, the metrics, and the one offset no native port has

`--metrics=` is upstream's own evaluation of a design - the metrics
`shared/rfd4p/metrics.js` computes and the pre-oracle verdict - and
`python3 tools/check-metal-rfd4p-writer.py` holds both halves of the output to
the PAGE's: six presets in both formats against `check-writer.mjs`'s text, and
their metrics value for value against `design-metrics.mjs`, which is
cuda/rfd4p/gate.py's `writer` and `metrics` arms pointed at this binary. All
twelve files and all six metric sets agree.

🔴 **AND THE ARITHMETIC IS cuda/rfd4p's, DERIVED AT BUILD TIME RATHER THAN
PORTED.** `metrics.h` is already CUDA-free and `generate.cuh` is host code but
for three kernels, so `rfd4p/derive.sh` extracts the host surface of the
one and repoints the includes of the other on every build. A declaration that
moves or changes shape fails the build instead of going stale, which a copy in
this directory would not - and the copy this port HAD diverged in six separate
ways that every geometry gate was blind to: atoms named by their atom37 **slot**
rather than the residue's own atom order, no `HEADER`/`TITLE` and no `TER`, the
two mmCIF annotation columns missing, coordinates through `snprintf` where the
reference rounds with `toFixed`, no source component at all, and **no alignment
to the input's frame**, so a motif design came out in the sampler's centred
frame and superposed on nothing. Ten green arms and a correct CA-CA spacing
throughout. The fold did not change when this landed: matched atom for atom, the
internal distances are flat to the third decimal the writer prints and only the
centroid moves (0.023 A on a motif job, 0.100 on a PPI, **0.000** on the
small-molecule one, which has no anchors and so no alignment to do).

🔴 **AND THE ONE TRANSLATION THAT WAS LEFT IS CLOSED, BY EXPORTING A NUMBER THE
FEATURISER WAS THROWING AWAY.** `shared/rfd4p/output.js` adds
`inputAtoms.center_shift` back after aligning - the centroid
`centerAndFeaturizeCentroid` subtracted when it featurised the conditioning,
upstream's `3a7cda9d` - and no native port could, because that centroid was a
local variable in the featuriser and nothing carried it out: `coords` and
`condCoord` are both written already centred, measured centroids 1e-7, so a work
directory held nothing to derive it from. `Centroid::shift` carries it now,
`meta/centerShift*` exports it, and `buildDesign` adds it back on exactly the
page's condition - any anchor at all and a non-zero shift, the anchor COUNT
deciding rather than the fit, because one anchor does not fix a frame but the
translation still applies. All twelve files match the page's text outright.

🔴 **AND THE FIRST ATTEMPT EXPORTED THE WRONG QUANTITY, which one job would not
have caught.** `Centroid::v` is the `chain_centroid` FEATURE - the centroid of
the atoms that are NOT coordinate-conditioned, taken on the already-centred
coordinates - and the featuriser carries it as `centroidWithoutCond`, which
reads exactly like the name of the thing wanted. On `ppi_pdl1` it came out
`-0.0431, +0.0782, -0.0416` against a true shift of `+0.0431, -0.0782, +0.0416`:
the negation, to nine digits, because that job's non-conditioned atoms happen to
sit near the origin. A sign flip looks like a sign bug and is a wrong tensor.
Exported in **double**, because the add-back is computed in double on the page's
side and rounded to float here the two writers' files differ in the last place.

🔴 **AND ITS SIZE WAS OVERSTATED HERE.** This section used to say the offset is
"sub-milliangstrom on an input that was already centred and ANGSTROMS on one
that was not (`sm_sam` is over 3 A off the origin)". Measured per preset:
`uncond_short` 0, `motif_idx_1prw` / `motif_unidx_1prw` / `dna_7m5w` 0.0005 A,
`ppi_pdl1` **0.0985 A**, and `sm_sam` **6.07 A** - but `sm_sam` has no
coordinate-conditioned atom, so it has no anchor, so neither the alignment nor
the add-back runs on it and its 6 A is never applied. The cases where the offset
applies ran 0.0005 to 0.0985 A here; it is large only for a job whose
conditioned atoms sit far from the origin, which these presets are not.

🔴 **AND cuda/rfd4p's WRITER HAD THE SAME GAP**, for the same reason, so
`check-writer.mjs` differed there too on any job with an anchor. The export fixes
the half that was missing; wiring its own `alignToInputFrame` to read
`meta/centerShift*` is the other half and is not done here.

## Is it fully ported? Every capability, and the gate that exercises it

🔴 **AND IT IS CHECKED END TO END AGAINST THE SAME REFERENCE cuda/rfd4p IS,
WHICH IS THE ONLY COMPARISON A MAC CAN MAKE.** There is no NVIDIA card here, so
the two ports cannot be run against each other - but neither is held to the
other: both are held to the PAGE. `tools/check-metal-rfd4p-writer.py` now runs
every case `cuda/rfd4p/gate.py`'s own writer arm runs - all ten presets in both
formats, plus the unindexed one converged at 60 steps where the insertion
mapping actually grafts - and requires the same text from
`shared/rfd4p/output.js` and the same values from `shared/rfd4p/metrics.js`:
**22 of 22 files byte-identical and 11 of 11 metric sets**, with four superposed
RMSDs agreeing to the last place of a double (2.0e-16 to 5.7e-16) and nothing
else differing at all. That is the feature matrix: not "these files map" but
"this port and the page produce the same bytes on every capability either has".

"Fully ported" is a claim, so here is the checkable form. Every file under
`cuda/rfd4p/src/` has a counterpart: `assign.h`, `schedule.h`, `superpose.h`,
`symmetry.h` and `metrics_tags.h` are **included directly**; `metrics.h` and
`oracle.h` and the host half of `generate.cuh` are **derived at build time**
(derive.sh); and `bundle.cuh`, `chirality.cuh`, `decoder.cuh`, `encoder.cuh`,
`ops.cuh`, `partial.cuh`, `rfd4p.cu`, `sampler.cuh` and `trunk.cuh` are written
for Metal as `weights.mm`, `chirality.mm`, `decoder.mm`, `encoder.mm`,
`ops.mm`+`rfd4p.metal`, `sampler.mm`, `main.mm`, `sampler.mm` and `trunk.mm`.

| capability | what exercises it |
|---|---|
| unconditional design | `uncond_short` in `tools/check-metal-rfd4p-writer.py` |
| motif scaffolding, indexed | `motif_idx_1prw`; `gate-oracle-motif` |
| motif scaffolding, **unindexed** (insertion head and grafting) | `motif_unidx_1prw` - 40 tokens grafted, and `--no-insertion` leaves them |
| protein-protein interfaces | `ppi_pdl1`; `gate-oracle-ppi` |
| small molecules and chirality | `sm_sam`; `gate-oracle-sm` |
| DNA | `dna_7m5w` |
| coordinate groups (labels permuted every step) | `gate-crdgroups`, `gate-groups-5o45` (three groups each) |
| partial diffusion and the encoder | `rfd4p-pd` + `--encoder=`, 90 comparisons |
| inverse folding | the input's own backbone back to 0.0005 A |
| hotspots, C_SEC, sequence probabilities | `gate-conditions` |
| the writer, mmCIF and PDB | 12 of 12 files byte-identical to the page's text |
| the design metrics and the pre-oracle verdict | 6 of 6 against `design-metrics.mjs` |
| the **refolding oracle**, af3 and af2 | `--refold=af3` / `=af2` on `gate-oracle-motif-60` |
| internal-coordinate conditioning | `yaml_5o45_binder` - its own tag, and the only case whose motif reference is a per-group fit |
| a contig with no input structure at all | `custom_cath_monomer` - no anchors, so no alignment and no centring offset |
| the trunk, decoder, encoder and trajectory | 86 / 84 / 86 / 90 / 100 comparisons at 54 and 67 tokens |
| ...and the same at **183 tokens** (33,489 pairs, 11.5x) | 86 stages, 100 with the trajectory, 86 under `--f32` |
| length, where no oracle reaches (400 tokens) | deterministic over 3 runs, converged CA-CA 3.85 A over [3.76, 3.94] |
| half and float32 arithmetic | every arm runs both; `--f32` is the control |

🔴 **AND THE TWO THINGS A READER WOULD ASK ABOUT THE OTHER PORTS' GATES.**
af3/'s RMSD column is empty for four cases - the DNA duplex, the methylated
duplex, the kitchen sink and the glycan - and that is BY DESIGN, not an
unexercised check: those cases are defined with `ref=None` (there is no crystal
for a designed duplex or for AF3's kitchen sink) and the gate asserts them on
pLDDT within `TOL_PLDDT` **and on ligand and nucleic BOND geometry within
0.01 A**, which is the `ligand 0.043 nucleic 0.045` in those rows. bioemu2/
is held to **five** webgpu reference dumps now, not one, and they were chosen for
what they cover rather than for size:

| reference | what it reaches | worst stage |
|---|---|---|
| `6mrr` (71 tokens) | a plain protein | 8.4e-3 |
| `6mrr-gol-sep` (86) | a ligand and an atomised residue (glycerol, phosphoserine) | 9.3e-3 |
| `heteromer` | two different chains | 5.1e-3 |
| `rna-dna` | nucleic acids | 8.3e-3 |
| `6mrr-nag-ret` | a glycan and a cofactor | 6.1e-3 |

🔴 **AND A SIXTH CANNOT BE PRODUCED, FOR A REASON IN THE TOOL.** `5caj` at 255
tokens needs ~400 MB of stages, and `tools/gpu/dump-bioemu2-stages.js` hands
them back as ONE base64 string: its own comment already records chunking `btoa`
because "btoa over a 150 MB string at once throws", but the chunks are still
concatenated, and at this size V8 refuses the result (`RangeError: Invalid
string length` at that line). The Node side would hit the same wall, since it
does `Buffer.concat(chunks).toString("utf8")`. Fixing it means streaming - the
page logging each chunk and the reader decoding straight to the file, never
holding one big string - which is a change to the transport rather than to any
port, and is not done here.

### What the mapping proves, and what the arms do

The table below says WHERE each piece of colabfold-cuda's rfd4p/ lives in rfd4p/ here. It
does not, on its own, say the arithmetic agrees - the arms do that, and they
compare **stage by stage rather than in aggregate**. One run of
`--oracle= --encoder=` names and bounds: the conditioning `c`; the trunk's
`s_init` and `z_init`; every one of the 14 token layers as `s0..s13`; every pair
update as `z0, z2, ... z12`; the four heads (`bb_ca`, `local_latents`, `logits`,
`insertion`); the same 14 layers again CHAINED, where each reads the last one's
output rather than the oracle's; every one of the decoder's 12 layers both ways,
plus its `ada0`, `attn0`, `coors` and `presence`; and the encoder's `feats`,
`mean`, `logScale` and `zLatent`. 90 named comparisons on that input, 86 and 84
on the other two, 100 with the sampler's per-step trajectory. A renamed helper
cannot hide in that: if `adalnPre` did not compute what `adaLn` computes, `s0`
would say so on the first layer.

### The symbol-level audit, resolved rather than asserted

Matching cuda/rfd4p's entry-point NAMES against rfd4p/'s text here leaves 28
unmatched, and that is a measure of naming rather than of coverage - every one
is a host helper or a small struct whose Metal counterpart is called something
else. Resolved, one at a time:

| colabfold-cuda rfd4p/ | rfd4p/ here |
|---|---|
| `loadInt8Bundle`, `readBlob` | `weights.mm` through core/'s `loadBundle`, which reads the shards |
| `aew`, `dwn` | the autoencoder's weight-name helpers; `decoder.mm` and `encoder.mm` build the names where they use them |
| `biasAdd`, `biasRelu` | core's `Gemm.bias` and `Gemm.relu` epilogues |
| `linearPlanes`, `gatePlanes`, `fromPlanes`, `mulSigmoidAddPlaneGate` | the channel-major triangle: the operand swap in `trunk.mm`, and now core's `gemmTriGate` |
| `gateAddThenLn`, `hadamardThenLn`, `mulSigmoidAddGate` | core's `gemmGatedAdd` and `centerNorm` |
| `pairBias` | the `to_bias` projection plus `rfd4p_bias_scale` |
| `Corrupted`, `corruptBatch` | `drawStream` and `initialNoise` in `sampler.mm`, which draw the same two noise blocks in the same order (the comments name `corrupt_batch`) - and the partial-diffusion arm is what proves it, since a wrong corruption is a trajectory that does not match |
| `CondPack`, `buildCondPack`, `buildCondPackT` | `precomputeCond` in `ops.mm` |
| `adaLn`, `adaLnPacked` | `adalnPre`, `rfd4p_adaln_rows`, `rfd4p_adaln_bcast` |
| `hadamardWrite` | `rfd4p_pair_write_h` |
| `pairBiasAttention` | the attention - core/'s flash kernel since this round |
| `pairReprUpdate` | `pairUpdate` |
| `swiGluTransition`, `swiGluTransitionT` | `transitionH` and `rfd4p_swiglu_h` |
| `triangleT` | `triangle` |
| `longForm` | **nothing, and nothing is needed** - see below |

🔴 **AND THE ONE THING cuda/rfd4p's SOURCE HAS THAT THIS PORT DOES NOT IS
`longForm`, which it does not need.** That is a second triangle shape taken
above ~40,000 pairs because the short one degrades with length. This port has
one shape and it is the long form's equivalent already: at 400 tokens (160,000
pairs, 5.88x the 165-token case) a step is **626.7 ms against 113.5 - 5.52x,
sub-linear in pairs** - and the mix is flat to a tenth of a point (triangle gate
24.8% against 24.9%, gated add 15.6% against 15.8%). There is no crossover to
put two shapes on either side of.
