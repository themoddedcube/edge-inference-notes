# Shrinking π0.5's action expert, part 3: on the Thor, sharing the expert's attention and MLP weights saved memory, not time

!!! abstract "Series: Shrinking π0.5's action expert"
    [Prologue: why and how](pi05-shrinking-expert-prologue.md) ·
    [Part 1: sharing layers vs dropping them](pi05-loop-vs-prune.md) ·
    [Part 2: closing the gap to the full expert](pi05-looped-expert-part2.md) ·
    **Part 3: what looping costs on the Thor**

The [prologue](pi05-shrinking-expert-prologue.md) argued that a smaller action expert should run faster on a
board like the Thor, because the expert's weights are read from memory at every one of its 10 denoising steps.
[Part 1](pi05-loop-vs-prune.md) and [Part 2](pi05-looped-expert-part2.md) asked whether a looped expert still acts
well. This part measures what it costs on the Thor in time, energy and memory.

## Foreword

We timed the original expert, Part 1's two shrunk experts and Part 2's per-pass-norm looped expert on a Jetson
Thor, at batch 1, in openpi's PyTorch code with and without `torch.compile`. Sharing the expert's attention and MLP
weights saved memory and no time. The looped expert with per-pass norms stores 0.52 GB less, and runs at 1.01 times
the original's time per action chunk without compiling and 0.99 times with it. Part 1's tied-norm looped expert was
12% faster when compiled, but that saving comes with its tied norms: the per-pass-norm expert, which shares the same
layers, got none of it. Each norm projection's input depends only on the denoising step, so its outputs can be computed once and stored;
we call replacing the projections with those stored outputs folding. Compiled, folding gave the original expert a
similar saving, 13%, without any looping. Pruning saved time
at every setting: 0.57 to 0.62 of the original's chunk time. This post covers what we timed, what may explain why
the expert's time does not follow its size, and what looping buys instead.

## 1. Four experts, timed the same way

The four experts are the ones from Parts 1 and 2. All except the original keep one sixth of its 311.4M attention
and MLP weights.

| Expert | Structure | Passes per denoising step | Success, Part 2's 1,200 perturbed tasks |
|---|---|---|---|
| Original | 18 layers | 18 | 85.5% |
| Looped, per-pass norms (Part 2) | 3 blocks, each run 6 times, own norms on every pass | 18 | 84.5% |
| Looped, tied norms (Part 1) | 3 blocks, each run 6 times, one set of norms per block | 18 | 81.75% (the timed training run; 81.1% mean of two) |
| Pruned (Part 1) | 3 of the 18 layers | 3 | not tested; below the looped expert in Part 1 |

Every run used the same setup: BF16, batch 1, the Thor in its maximum power mode with the GPU clock locked at
1,575 MHz, and 64 saved LIBERO observations, cycled in a fixed order. Each run started in a fresh container on an
otherwise idle board, made 30 warm-up calls and 300 timed calls, and then 300 more while the board's on-board power
sensors were read at 20 Hz. A call is one full action chunk: pre-processing, the vision-language model (VLM) once,
10 denoising steps of the expert, and post-processing. Each comparison was run twice, in opposite orders, and every
ratio below compares two runs from the same session. The comparisons and the bands for calling a difference
(a ratio within 0.90 to 1.10 is "no change") were written down before the runs, and each experiment was checked by
a separate adversarial review.

We ran two settings. Eager is openpi's PyTorch code without compiling, the setting Parts 1 and 2 used for every
episode. Compiled is openpi's `torch.compile(mode="max-autotune")`, with one change: openpi's compiled path fails on
this PyTorch version, so the attention is set to its eager implementation before the first call, as the uncompiled
code does. On the Thor the autotuner tuned no matrix multiplies (it reports too few SMs). Compiling changed the
actions by 1.2 to 2.3% of what drawing a new noise sample changes them by, for every expert, so the compiled numbers
describe the same policy.

## 2. Without compiling, the looped experts take as long as the original

<figure markdown>
  ![Time per action chunk of each expert relative to the original, eager and compiled](../assets/figures/pi05-looped-part3-time.svg)
  <figcaption>Figure 1. Neither looped expert is faster than the original without compiling. Compiled, the
  tied-norm expert is 12% faster, and folding the norms gives the original a similar saving.</figcaption>
</figure>

Each dot is one expert's median time per action chunk divided by the original's in the same session, averaged over
the two orders. The dots come from three sessions. Left of the dashed line is faster. Purple dots are the looped
experts, teal dots are experts whose norm projections were folded into tables (section 3), and the grey dot is the
pruned expert.

| Eager | Chunk ms, orders 1 and 2 | Original in the same session, ms | Ratio to the original | Board energy ratio |
|---|---|---|---|---|
| Looped, tied norms | 233.5, 232.4 | 233.4, 235.0 | 1.000, 0.989 | 1.006, 1.006 |
| Looped, per-pass norms | 231.2, 231.4 | 228.4, 229.0 | 1.012, 1.011 | 1.005, 1.014 |
| Pruned | 133.6, 134.3 | 233.4, 235.0 | 0.572, 0.572 | 0.702, 0.703 |

Both looped experts make 18 passes per denoising step from one sixth of the weights, and take within about 1% of
the original's time for its 18 distinct layers. Energy per chunk is within 1.5% of the original for both. The pruned
expert makes 3 passes and takes 57% of the original's time and 70% of its energy.

The prologue's argument does not hold here. The original expert spends about 13 ms per denoising step. Each step
reads 1.09 GB of weights, 623 MB of BF16 attention and MLP weights and 466 MB of FP32 norm projections; at the Thor's
[measured memory bandwidth](../baselines/thor-roofline.md) of about 242 GB/s that takes about 4.5 ms, a third of the
13 ms. So without compiling, time is not set by the bytes read. It fits an expert limited by launching its many
small GPU operations from Python [inferred, not profiled]. A looped expert should launch as many operations as the
original, since it makes the same 18 passes, and it takes as long; the pruned expert should launch about a sixth as
many [inferred; we did not count kernels].

## 3. Compiled, the tied-norm saving comes with its tied norms

| Compiled | Ratio to the original, orders 1 and 2 | 95% interval, per order | Board energy ratio |
|---|---|---|---|
| Looped, tied norms | 0.881, 0.886 | 0.877-0.885, 0.884-0.889 | 0.912, 0.913 |
| Looped, per-pass norms | 0.992, 0.991 | 0.988-0.995, 0.988-0.994 | 1.007, 1.014 |
| Original, norms folded | 0.872, 0.872 | 0.870-0.875, 0.869-0.873 | 0.885, 0.885 |
| Per-pass norms, folded | 0.868, 0.867 | 0.866-0.870, 0.865-0.869 | 0.885, 0.898 |
| Pruned | 0.623, 0.620 | 0.620-0.625, 0.618-0.622 | 0.721, 0.711 |

Compiled, the tied-norm expert ran 12% faster than the original (117.6 and 118.4 ms against 133.5). The per-pass
expert, which shares the same attention and MLP weights but keeps its own norms, did not: it ran within 1% of the
original. The two were timed in different sessions, each against an original in its own session; the original's
compiled time agreed within 0.8% across all three sessions (132.7 to 133.8 ms). So the saving comes with tying the
norms, not with sharing the layers. The tied norms are also what cost success in Part 2: 81.75% for this training
run against 84.5% for the per-pass expert.

π0.5's expert layers have adaptive norms: each turns the denoising step into a scale, a shift and a gate through a
dense FP32 projection of 12.6 MB, and the original has 37 of them. Their input depends only on the step, and openpi's
`sample_actions` uses a fixed 10-step schedule by default, so each projection only ever sees 10 inputs. Tying the
norms leaves 7 distinct projections instead of 37, and the time it saved matches the time to read the 30 removed
projections from memory [inferred].

Folding removes the projections altogether. Since each one only ever sees the same 10 inputs, it also only ever
produces the same 10 outputs. Folding computes those outputs once, when the model is loaded, stores them in a table
with one row per denoising step, and deletes the projection's weights. At each step, the layer reads its row from
the table instead of running the projection. The tables for all 37 norms take 6 MB, against 466 MB of projection
weights. Nothing is retrained, and the expert computes the same thing: the folded actions differ from the unfolded
ones by less than 1.5% of the model's noise-to-noise spread, eager or compiled.

Compiled, folding made the original 13% faster (0.872), and the folded per-pass expert ran at 0.868 of the unfolded
original. Folded, the looped expert is within 0.5% of the folded original (0.995 in both orders). Without compiling,
folding as we wrote it was 6 to 9% slower, likely because each lookup runs several small operations where the
projection ran one [inferred, not traced; a synchronisation inside the lookup is not ruled out]. By the band we set
in advance, that is "no change", but both orders' intervals exclude 1.

## 4. What looping buys is memory

<figure markdown>
  ![Stored expert parameters by design, split into attention and MLP weights and norm projections](../assets/figures/pi05-looped-part3-storage.svg)
  <figcaption>Figure 2. Not counting an output layer the code never calls, 43% of the original expert's stored bytes
  are FP32 norm projections. Folding removes them; looping shrinks the attention and MLP weights to a sixth.</figcaption>
</figure>

Each bar is one expert's stored parameters, split into its attention and MLP weights (purple) and its adaptive-norm
projections (amber). openpi's expert also carries a 527 MB output layer that openpi's code never calls; the bars
leave it out.

| Expert | Expert parameters | Whole model, with the VLM |
|---|---|---|
| Original | 1.09 GB | 7.47 GB |
| Original, folded | 0.62 GB | 7.01 GB |
| Looped, per-pass norms | 0.57 GB | 6.95 GB |
| Looped, per-pass norms, folded | 0.10 GB | 6.49 GB |
| Looped, tied norms; pruned | 0.19 GB | 6.58 GB |

Looping takes the attention and MLP weights from 0.62 to 0.10 GB. Folding the norms saves another 0.47 GB in either
expert; with both folded, the per-pass looped expert stores 0.10 GB, 17% of the folded original expert. The VLM is
most of the model, so the whole model shrinks less: 7.47 GB to 6.49 GB with both. The unfolded savings also show as
lower peak GPU memory (0.52 GB for the per-pass expert, 0.90 GB for the tied and pruned ones). The tied-norm and
pruned experts' expert bytes follow from their whole-model sizes. The folded rows are parameter counts; for the
per-pass expert, our timed runs kept the unused projections allocated.

## 5. What this does not show

**Other software.** Every number is openpi's PyTorch code at batch 1. NVIDIA's Jetson AI Lab
[reports](https://www.jetson-ai-lab.com/tutorials/openpi_on_thor) about 132 ms for the same model compiled in
PyTorch on the Thor, close to our 133 ms, and about 54 ms with TensorRT in FP8 [reported]. A runtime like that
removes much of the per-operation overhead, and then the bytes read could matter more. Even so, each looped pass
re-reads its block's weights, so a runtime limited by memory reads would not by itself turn sharing into time. We
did not test one.

**Why the expert is slow, or fast.** That the eager expert is limited by launching operations is inferred from its
time per step against the memory-read floor, not profiled. The same holds for why tying or folding the norms saves
time when compiled.

**Variation between runs.** Each comparison is two orders of one run each; for Part 1's two experts in eager mode,
the two orders ran on different days. Two runs that overlapped other GPU work were discarded and repeated before any
comparison was made. The intervals cover call-to-call noise within a run; the same model's time differed by up to
about 3% between runs, more than any interval. Energy was measured over a second set of 300 calls, which in eager
mode ran 1 to 5% slower than the timed calls. Part 2's looped expert with adapters, and the tied-norm expert with
folded norms, were not timed.

**Other step counts.** The folded tables hold exactly openpi's 10 denoising steps. The lookup does not check its
input, so another schedule, training, or a batch with mixed denoising times needs the projections back.

**Accuracy.** Timing used saved observations, not robot episodes. How well each expert acts comes from Parts 1 and 2.

## 6. What it means

**Sharing the attention and MLP weights does not make π0.5's expert faster here.** In openpi on the Thor at batch 1,
a looped expert still makes 18 passes per step, and it took as long as the original, eager and compiled. What saved
time was making the expert do less per step: pruning (0.57 to 0.62, at a cost in success, Part 1) and, compiled,
folding the norm projections (0.87). Why the eager expert is slow is inferred, not profiled.

**Looping buys memory.** The per-pass looped expert, 1.0 point below the original in Part 2 (−3.9 to +1.8, not
resolved), stores 0.52 GB less, within about 1% of the original's time and energy. That is worth having where memory
is the limit. The 12% compiled saving we first saw in Part 1's design comes with its tied norms, which cost success,
and folding gave a similar saving, compiled, to both experts we tried, with openpi's 10-step schedule.

**This ends the series.** At one sixth of the attention and MLP weights, a looped expert stays within Part 2's
interval of the original in success and within about 1% of it in time, and the saving is memory. Whether a
lower-overhead runtime changes the time picture for looping is open.

## Data and code

| What | Where |
|---|---|
| Every timed run, 30 rows | [runs.csv](https://github.com/themoddedcube/edge-inference-notes/blob/main/data/pi05-looped-expert-thor-cost/runs.csv) |
| Every timed call, 9,000 rows (the power-window calls are not included) | [calls.csv](https://github.com/themoddedcube/edge-inference-notes/blob/main/data/pi05-looped-expert-thor-cost/calls.csv) |
| Stored bytes, and the compiled and folded action checks | [storage.csv](https://github.com/themoddedcube/edge-inference-notes/blob/main/data/pi05-looped-expert-thor-cost/storage.csv), [equivalence.csv](https://github.com/themoddedcube/edge-inference-notes/blob/main/data/pi05-looped-expert-thor-cost/equivalence.csv) |
| Ratios, intervals, the figures | [pi05_looped_expert_thor_cost.py](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/pi05_looped_expert_thor_cost.py) |
| The students | [pi05_looped_expert.py](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/pi05_looped_expert.py) |

The CSVs were exported from the per-run records of our timing runs; each row keeps the run's name.
