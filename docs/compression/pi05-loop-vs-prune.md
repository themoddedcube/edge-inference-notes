# Shrinking π0.5's action expert, part 1: at equal size, sharing layers beat dropping them

!!! abstract "Series: Shrinking π0.5's action expert"
    **Part 1: sharing layers vs dropping them** ·
    Part 2: closing the gap to the full expert (upcoming) ·
    Part 3: what looping costs in compute on the Thor (upcoming)

## Why shrink a robot's model at all

A robot that acts on its own cannot wait on a data center. It has to react within a fraction of a second, keep
working when the network drops, and run on a battery from a computer that fits inside it. That is why robot
models are increasingly run on the robot itself, on boards like NVIDIA's Jetson Thor. The difficulty is that the
models keep growing. π0.5, a widely used open robot policy, pairs a 3-billion-parameter vision-language model
(VLM) with an action expert of about 300 million parameters that turns what the VLM sees into motor commands.

The action expert matters more than its size suggests. π0.5 produces actions by denoising: it starts from random
noise and refines it into a chunk of robot motions over 10 steps, running the whole expert at every step. So for
every chunk of actions the robot takes, the expert's weights are read from memory 10 times, while the VLM's are
read once. On a board like the Thor, reading weights is often slower than doing the arithmetic on them: our
[roofline measurements](../baselines/thor-roofline.md) found that layers working on only a few tokens at a time
are limited by memory bandwidth, not compute. An action expert with fewer weights reads fewer bytes at every one
of those 10 steps. That makes it a natural thing to shrink, whether the goal is a faster control loop, a
cheaper board or a longer battery life.

## Two ways to shrink it

The obvious way is pruning: keep a few of the expert's 18 layers and drop the rest. That cuts both the weights
and the work, but it also cuts depth, and depth is where a network builds up what it computes.

The other way is looping, also called weight sharing: keep a few blocks and run each of them several times. The
expert stays 18 passes deep, but those passes reuse a fraction of the weights. The idea is old in language
models, from the [Universal Transformer](https://arxiv.org/abs/1807.03819) to recent
[recursive transformers](https://arxiv.org/abs/2410.20672) that loop a few layers, but we know of no
one who has looped a robot's action expert. It has a clear cost: looping saves weights, not arithmetic. Whether
that trade is worth making depends on whether the looped expert still acts as well as the original, and on how
much its extra arithmetic costs on real hardware.

This series takes those questions in order:

1. At the same size, does looping beat pruning? (this part)
2. Can a looped expert match the original? (Part 2)
3. Does it actually run faster on the Thor once its extra arithmetic is counted? (Part 3)

## Foreword

We built both: one sixth of the expert's weights, kept either as 3 of its 18 layers (pruned) or as 3 blocks
each run 6 times (looped). Both were distilled from the original expert, trained twice with different seeds, and
given exactly the same number of trainable weights. On 58 LIBERO tasks, the looped expert succeeded more often
than the pruned one: by 2.6 points on LIBERO's four standard suites and by 6.3 points on 18 harder LIBERO-90
tasks. Pruning failed badly on a few specific tasks, and looping did not fail that way on any. Neither matched
the original expert, which is where Part 2 picks up.

!!! note "Evidence level"
    Confirmed, in simulation. The test, its task sets and its decision rule were written down before it ran,
    after exploratory runs with one training seed had pointed the same way without settling it. Every number
    was re-derived from the raw episode logs by an independent review. The scope is two training runs per
    design: the intervals cover which tasks and starting states were drawn, not how much a third training run
    would differ.

## 1. The two experts

π0.5's action expert has 18 layers of width 1,024, with 311.4M weights in its attention and MLP layers. Each
layer reads the key-value cache of the matching layer of the vision-language model (VLM), which runs once per
chunk. Each layer also has adaptive norms that depend on the denoising step.

| Expert | Structure | Stored linear weights | Trainable in distillation | Passes per denoising step |
|---|---|---|---|---|
| Original | 18 layers | 311.4M | - | 18 |
| Looped | 3 blocks, each run 6 times | 51.9M | 70.8M | 18 |
| Pruned | layers 5, 11 and 17 of the original | 51.9M | 70.8M | 3 |

In the looped expert, pass $i$ uses block $i \bmod 3$ and still reads the VLM cache of layer $i$, so the weights
are shared but every pass sees a different depth of the VLM. Each block starts as the average of the 6 layers it
replaces, and so does its one set of adaptive norms, which all 6 of its passes share. The pruned expert keeps 3
original layers, with their own norms, and reads VLM layers 5, 11 and 17. Both designs store and train the same
number of weights. What differs is that the looped expert runs its weights 6 times as often.

## 2. How they were trained and tested

Both students were distilled the same way, with the VLM frozen. The loss matches the original expert's output
(its flow-matching velocity) at the same noisy input and denoising time, plus a small weight (0.1) on the usual
flow-matching target. Training used the public LIBERO demonstrations that π0.5's LIBERO checkpoint was
fine-tuned on: 5,000 steps at batch 32, AdamW at a learning rate of 5e-5. Each design was trained twice, with
different random seeds, giving four students.

All four students and the original expert were evaluated with openpi's unmodified LIBERO client, on two task
sets, with the same tasks, starting states and episode order for every model:

- LIBERO's four standard suites: all 40 tasks, 20 starting states each (states 10 to 29), 800 episodes per
  model. These are the tasks in the distillation data, but these starting states were never used to compare
  the designs.
- 18 LIBERO-90 tasks: every LIBERO-90 task, outside an earlier set of 14, on which the original expert succeeded
  at least 2 times in 10 in an earlier screen. 40 new starting states each (states 10 to 49), 720 episodes per
  model. Seventeen of the 18 instructions do not appear in the distillation data; the other appears there only
  in a different scene.

The decision rule was fixed in advance. Average each design's two seeds and take looped minus pruned. Resample
whole tasks, then starting states within each task, 10,000 times. Call it a win for looping only if the lower end
of the 95% interval is above zero.

## 3. Looping won on both task sets

<figure markdown>
  ![Looped minus pruned success, averaged over two training seeds, on both task sets](../assets/figures/pi05-loop-vs-prune.svg)
  <figcaption>Figure 1. On both task sets, the looped expert succeeded more often than the pruned one, and both
  intervals lie entirely on looping's side.</figcaption>
</figure>

| Model | Standard suites (800 episodes) | 18 LIBERO-90 tasks (720 episodes) |
|---|---|---|
| Original expert | 97.25% | 90.14% |
| Looped, seed 0 | 96.88% | 89.03% |
| Looped, seed 1 | 94.75% | 84.17% |
| Pruned, seed 0 | 92.75% | 80.83% |
| Pruned, seed 1 | 93.75% | 79.72% |

Averaged over seeds, the looped expert succeeded 2.56 points more often than the pruned one on the standard
suites (95% interval 0.38 to 4.88), and 6.32 points more often on the LIBERO-90 tasks (1.39 to 12.08). The looped
student beat the pruned student of the same seed on both task sets, at both seeds. Taken one seed at a time,
though, only seed 0's comparison is resolved. Seed 1's looped student scored below seed 0's, and its lead over
its pruned counterpart (1.0 and 4.4 points) has intervals that include zero.

## 4. Where the gap came from: pruning broke on specific tasks

Most of the difference sits in a few tasks. On three of the 58, the pruned expert succeeded at least 15 points
less often than the looped one, at both seeds:

| Task | Looped, seed 0 / 1 | Pruned, seed 0 / 1 | Original |
|---|---|---|---|
| Pick up the butter and put it in the tray (LIBERO-90) | 75.0 / 72.5 | 45.0 / 27.5 | 82.5 |
| Pick up the book and place it in the left compartment of the caddy (LIBERO-90) | 45.0 / 47.5 | 22.5 / 7.5 | 45.0 |
| Open the middle drawer of the cabinet (goal suite) | 100 / 95 | 85 / 75 | 100 |

On no task was the reverse true. The first two are outright breakdowns, at both seeds. The third is a smaller,
consistent deficit. Without the two LIBERO-90 tasks, the LIBERO-90 gap shrinks to about 2.8 points. So the
looped expert is not uniformly better: it is better mainly because the pruned expert loses specific skills that
looping keeps.

## 5. Neither student matched the original

<figure markdown>
  ![Each student's change in success against the original expert, on both task sets](../assets/figures/pi05-loop-prune-vs-original.svg)
  <figcaption>Figure 2. The pruned expert fell clearly below the original on both task sets. The looped expert's
  intervals only just reach zero.</figcaption>
</figure>

Averaged over seeds, the pruned expert succeeded 4.0 points less often than the original on the standard suites
(−6.4 to −1.6) and 9.9 points less often on the LIBERO-90 tasks (−17.2 to −3.6). The looped expert was 1.4 and
3.5 points below the original. Its intervals (−3.3 to +0.6 and −7.9 to +0.1) include zero, but only barely. Its
seed-1 student, on its own, is clearly below the original on both sets. This test does not show that the looped
expert matches the original; it shows that it stays much closer than the pruned one does.

The looped expert's successful episodes were not slower in robot terms. On the standard suites, they used about
5 fewer control steps than the pruned expert's (about 4%). On the LIBERO-90 tasks, the difference was not resolved.
These are steps of the simulated robot, not time on a computer.

## 6. What this does not show

**Two training runs per design.** The intervals treat the four trained students as fixed. A third training run
of each design could land elsewhere, and seed 1 shows how much it can move: its looped student lost 2 to 5 points
against seed 0's, while its pruned student moved by about 1. The claim is about these two pairs, on these 58
tasks.

**Compute.** Looping keeps the weights to one sixth but not the work: the looped expert still makes 18 passes per
denoising step, where the pruned expert makes 3. Nothing here measures memory traffic, time or energy; that is
Part 3.

**What was not varied.** The pruned layers (5, 11 and 17) are the only choice we tried, and both designs were
trained for the same 5,000 steps. A longer-trained pruned expert might narrow the gap; this test did not try one. The two seed-0 students also saw their training data in different orders: the pruned one was
trained in the same run as another student, sharing one data stream.

**Simulation.** Everything ran in LIBERO's simulator, with one π0.5 checkpoint, the students in BF16, and the
same random noise for every model at the same observation.

## 7. What it means

**At the same size, sharing layers beat dropping them.** Given one sixth of the expert's weights to train, the
looped design succeeded more often on both task sets, mostly because the pruned design lost specific skills.

**Neither is the original.** The looped expert came within a few points of it; the pruned expert did not.

**Next: closing the gap, and paying for it.** Part 2 asks what the looped expert needs to match the original, such
as per-pass norms or small per-pass adapters, judged by the same kind of confirmation test. Part 3 measures what
the 6 times more compute costs on the Thor, which decides whether the smaller expert actually runs faster.

## Data and code

| What | Where |
|---|---|
| Every episode: model, task, starting state, success and step count (7,600 rows) | [`data/pi05-loop-vs-prune/episodes.csv`](https://github.com/themoddedcube/edge-inference-notes/blob/main/data/pi05-loop-vs-prune/episodes.csv) |
| Intervals, per-task comparisons and figures | [`code/pi05_loop_vs_prune.py`](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/pi05_loop_vs_prune.py) |
| Building, distilling and serving the students (`loop3_r0_sn` is the looped expert, `pruned` the pruned one) | [`code/pi05_looped_expert.py`](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/pi05_looped_expert.py) |
