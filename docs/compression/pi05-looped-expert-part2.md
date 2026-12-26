# Shrinking π0.5's action expert, part 2: on 1,200 perturbed tasks, Part 1's looped expert fell below the original

!!! abstract "Series: Shrinking π0.5's action expert"
    [Prologue: why and how](pi05-shrinking-expert-prologue.md) ·
    [Part 1: sharing layers vs dropping them](pi05-loop-vs-prune.md) ·
    **Part 2: closing the gap to the full expert** ·
    [Part 3: what looping costs on the Thor](pi05-looped-expert-thor-cost.md)

[Part 1](pi05-loop-vs-prune.md) cut π0.5's action expert to one sixth of its weights in two ways and found that
looping, which keeps 3 blocks and runs each 6 times, kept the robot succeeding more often than pruning, which keeps
3 of the 18 layers. It left open whether a looped expert can match the original. This part judges three looped
experts against the original on harder tasks than Part 1's.

## Foreword

We tested three looped experts against the original on 1,200 perturbed LIBERO-Plus tasks, with a decision rule
fixed in advance. Part 1's looped expert, which ties each block's norms across its 6 passes, succeeded 4.4 points
less often than the original (95% interval −7.4 to −1.6), and each of its two training runs is below the original
on its own. A looped expert with its own norms on every pass was 1.0 point below (−3.9 to +1.8): closer, but this
test could neither call it a match nor call it worse. Adding small per-pass adapters showed no benefit. This post
covers the three designs, the test, and why 1,200 tasks were not enough to show a match.

## 1. Three looped experts, one sixth of the weights each

All three keep 3 blocks of the original expert's 18 layers and run each 6 times, so they store 51.9M of the
original's 311.4M attention and MLP weights. They differ in what each pass is allowed to keep for itself.

| Looped expert | Adaptive norms | Per-pass adapters | Trainable in distillation | Training runs |
|---|---|---|---|---|
| Tied norms (Part 1's) | one set per block, shared by its 6 passes | none | 70.8M | 2 (seeds 0 and 1) |
| Per-pass norms | one set per pass, 18 in all | none | about 165M | 1 |
| Per-pass norms + adapters | one set per pass | LoRA rank 64 on attention | 175.3M | 1 |

π0.5's expert layers have adaptive norms: small projections that turn the denoising step into a scale and shift for
each layer. Tying them means a block behaves the same way on all 6 of its passes, except for which layer of the
vision-language model (VLM) it reads. Giving each pass its own norms lets the passes differ, at the cost of more
trainable weights: the norm projections are large, about 3.1M weights each. All three were distilled from the
original expert the same way as in Part 1: VLM frozen, 5,000 steps, the public LIBERO demonstrations.

## 2. Judged on tasks none of them were trained or chosen on

Part 1's tasks came from LIBERO's own scenes. Here we used the 1,200 [LIBERO-Plus](https://arxiv.org/abs/2510.13626)
tasks from the [4-bit series, part 4](../quantization/pi05-nvfp4-vs-mxfp4.md): perturbed versions of LIBERO's 40
standard tasks, with the camera moved, the lighting or table texture changed, the objects rearranged, the robot
started elsewhere, the camera image made noisy, or the instruction reworded. Each task ran once per model, with the
same client, order, and random noise. The original expert's episodes are the BF16 run from that series.

The decision rule was fixed in advance. For each looped expert, take its success minus the original's over all
1,200 tasks, with a bootstrap that resamples the 40 original tasks and then the perturbed tasks within each. Call
it a match if the 90% interval lies within 3 points either side of zero. Call it below the original if the 95%
interval lies entirely below zero. For Part 1's design, average its two seeds.

## 3. Tied norms fell below the original; per-pass norms did not resolve

<figure markdown>
  ![Each looped expert's change in success against the original on 1,200 perturbed tasks](../assets/figures/pi05-looped-part2-vs-original.svg)
  <figcaption>Figure 1. Part 1's design, with tied norms, is clearly below the original. The two with per-pass
  norms are closer, but their intervals reach both below and above the 3-point band.</figcaption>
</figure>

Each row is one looped expert: the dot is its success minus the original's, the band its 95% interval, and the
shaded strip the 3 points either side of zero within which a match could be called. Left of the dashed line is
worse than the original.

| Model | Success (1,200 tasks) | Minus the original, points | 95% interval | Call |
|---|---|---|---|---|
| Original expert | 85.50% | - | - | - |
| Per-pass norms | 84.50% | −1.00 | −3.89 to +1.82 | not resolved |
| Per-pass norms + adapters | 83.17% | −2.33 | −5.55 to +0.73 | not resolved |
| Tied norms, seed 0 | 81.75% | −3.75 | −7.04 to −0.52 | below |
| Tied norms, seed 1 | 80.42% | −5.08 | −8.47 to −1.82 | below |
| Tied norms, mean of seeds | 81.08% | −4.42 | −7.36 to −1.61 | below |

On Part 1's tasks, the tied-norm expert was 1.4 to 3.5 points below the original, with intervals that just reached
zero. On these harder tasks it is 4.4 points below, and each of its two training runs is below on its own. The
expert with per-pass norms was 1.0 point below the original, but its interval runs from 3.9 below to 1.8 above, so
it neither matched nor fell below. Adapters showed no benefit: that expert scored 1.3 points below the
per-pass-norms one (−3.9 to +1.1), from a different training run.

## 4. This test could not have shown a match

With 1,200 tasks and the spread we measured, a "match" call needed an observed gap within about 0.6 points of zero,
and even a student exactly as good as the original would have earned one only about a third of the time. If the
true gap is 1 point, showing a match would take roughly 1,700 tasks per model for an even chance and 3,900 for a
good one. We did not run them.

Two more checks change the picture slightly but not the conclusion. Forty-four of the lighting tasks replay another
task's episode exactly, because the two render the same image. Without them, every gap widens by about 0.9 points:
the per-pass-norms expert is 1.8 points below (−4.5 to +0.9), still not resolved, and the adapter expert becomes
resolved as below (−3.2, −6.1 to −0.4). And per-pass norms against tied norms, one training run each, is +2.75
points (0.00 to +5.67). That comparison is not clean: the per-pass expert trains 94M more weights, and on an earlier
set of 14 LIBERO-90 tasks the same two checkpoints differed the other way (−2.7 points, −9.8 to +4.3).

## 5. What this does not show

**Whether the per-pass-norms expert matches the original.** It is 1.0 point below, and 1,200 tasks could not
separate that from either a match or a 3-point loss.

**Training variation.** The per-pass experts are one training run each, and every interval treats the trained
checkpoints as fixed. Part 1's two tied-norm runs differed by 1.3 points here.

**Why per-pass norms help, if they do.** They come with 94M more trainable weights, and the two effects are not
separated.

**The pairing with the original.** Its episodes come from a separate run with a different serving script. Both used
the same tasks, order, and noise, but the students' runs did not log the images they received, so that every pair
saw identical frames is inferred, not checked.

**Compute.** Nothing here measures time, memory or energy on the Thor; that is Part 3.

**Simulation.** Every success rate comes from LIBERO-Plus in simulation, with one π0.5 checkpoint and the students
in BF16.

## 6. What it means

**Tying the norms costs success on hard tasks.** Part 1's looped expert, the design that won against pruning, is
clearly below the original once the tasks get harder, at both of its training runs.

**Per-pass norms come closer, but closer is not a match.** The per-pass-norms expert is 1.0 point below the
original, and showing that it matches would take several times as many tasks.

**Next: what the looped expert costs on the Thor.** Part 3 times the looped experts against the original on the
Thor, in memory, time per action chunk and energy, which decides whether the smaller expert is worth its extra
passes.

## Data and code

| What | Where |
|---|---|
| Every episode, 6,000 rows | [episodes.csv](https://github.com/themoddedcube/edge-inference-notes/blob/main/data/pi05-looped-expert-part2/episodes.csv) |
| Intervals, the dedup check, the figure | [pi05_looped_expert_part2.py](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/pi05_looped_expert_part2.py) |
| The students (`loop3_r0`, `loop3_r64`, `loop3_r0_sn`) | [pi05_looped_expert.py](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/pi05_looped_expert.py) |
