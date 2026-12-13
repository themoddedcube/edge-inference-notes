# 4-bit π0.5, part 2: activations too, and tasks it can fail

!!! abstract "Series: π0.5 at 4 bits"
    [Part 1: 4-bit weights](pi05-weight-quant.md) · **Part 2: activations and harder tasks** ·
    Part 3: how much 4-bit moves the actions (in progress)

## Foreword

[Part 1](pi05-weight-quant.md) rounded π0.5's weights to 4 bits and found no loss that LIBERO
could detect, but it left the activations at BF16 and ran on suites where π0.5 almost never
fails. This part closes both gaps. With weights and activations both at 4 bits, in the two
common block-scaled formats, π0.5 still succeeds 96.5 to 98.0% of the time on LIBERO's
standard suites against 97.0% for BF16, which is no more than a reseeded BF16 run moves. On 14
harder tasks where BF16 itself fails 4 times in 10, NVFP4 succeeds 59.8% and rotated MXFP4
57.8%, against 58.9% for BF16. No format is distinguishable from BF16, but on the harder tasks
the data still allow a loss of 4 to 9 points.

!!! note "Evidence level"
    Single run per configuration, on a Jetson AGX Thor (2026-12-06 to 12-09). Each protocol,
    prediction and pass/fail rule was written down before the run, and each result was checked
    by an independent review that re-derived the numbers from the raw episode logs. No second
    seed yet.

## 1. What was tested

The setup is Part 1's: π0.5 (`pi05_libero`, openpi's PyTorch checkpoint), served by openpi's
own policy server and evaluated by its unmodified LIBERO client. What changes is that every
linear layer now rounds its input activations to 4 bits as well as its weights (W4A4), then
multiplies with FP32 accumulation. Norms, embeddings and the attention score computations stay
in BF16. This simulates the number formats exactly; it is not a deployed FP4 kernel.

| Format | Elements | Block | Block scale | Activation tensor scale |
|---|---|---|---|---|
| NVFP4, dynamic | E2M1 | 16 | E4M3 | recomputed on every call |
| NVFP4, static | E2M1 | 16 | E4M3 | fixed, calibrated offline |
| MXFP4 | E2M1 | 32 | power of two | none |
| MXFP4, rotated | E2M1 | 32 | power of two | none, after a random-sign Hadamard transform |

The rotation in the last row mixes each block's values before rounding, so a single large value
no longer forces a coarse scale on its neighbours. The matching transform on the other operand
undoes it exactly, so only the rounding error changes.

Two benchmarks follow. The first is LIBERO's four standard suites, 10 tasks each at 10 trials,
400 episodes per format. The second is 14 tasks from LIBERO-90, which this checkpoint was not
fine-tuned on, chosen because BF16 solved 2 to 4 of 5 screening trials on each; every format
then ran 45 fresh trials per task, 630 episodes. All formats see the same tasks and initial
states, so they are compared episode by episode. On the harder tasks the format's effect varies
from task to task, so their intervals resample whole tasks rather than episodes, which makes
them about twice as wide and more honest.

## 2. No format differs from BF16 on either benchmark

<figure markdown>
  ![Drop in success vs BF16 for each 4-bit format, on LIBERO's standard suites and on 14 harder LIBERO-90 tasks](../assets/figures/pi05-w4a4-drop.svg)
  <figcaption>Figure 1. Every interval crosses BF16's line, on both benchmarks. On the harder
  tasks the intervals are wide enough to hide a loss of 4 to 9 points.</figcaption>
</figure>

Each dot is one format's drop in success against BF16, and its bar the 95% interval; left of
the dashed line is better than BF16, right is worse. On the standard suites every format lands
within a point of BF16, including plain MXFP4, whose action error measured offline is about
three times NVFP4's. The best yardstick is BF16 itself: rerunning it with a different random
seed moved its success by 0.75 points, with 19 episodes changing outcome. The 4-bit formats move
by about the same, so at this resolution NVFP4 with 4-bit activations cannot be told apart from
a reseeded BF16 run. With BF16 at 97%, though, these runs can only rule out drops larger than
2 to 3 points.

The harder tasks give a loss room to show, and none does: NVFP4 lands 0.95 points above BF16
and rotated MXFP4 1.1 points below. But the intervals stretch much further than on the standard
suites. At 95% confidence rotated MXFP4 could be as much as 9 points worse than BF16, and NVFP4
4.4 points worse, so whether the two formats are within 5 points of each other is still open.

| Format | Standard suites | Drop (95% CI) | Harder tasks | Drop (95% CI) |
|---|---|---|---|---|
| BF16 | 97.00% | - | 58.9% | - |
| NVFP4, dynamic | 97.75% | −0.75 (−2.75 to +1.25) | - | - |
| NVFP4, static | 98.00% | −1.00 (−2.75 to +0.75) | 59.8% | −0.95 (−6.2 to +4.4) |
| MXFP4, rotated | 97.75% | −0.75 (−2.50 to +0.75) | 57.8% | +1.11 (−6.5 to +9.1) |
| MXFP4 | 96.50% | +0.50 (−1.75 to +2.75) | - | - |

## 3. Why the harder-task intervals stay wide

On average the formats tie, but task by task they do not. Rotated MXFP4 swings individual tasks
by 10 to 30 points in either direction, more than sampling alone explains: on "put the black
bowl on the plate" it succeeded 18 times in 45, against 29 for BF16 and 32 for NVFP4, while on
"pick up the black bowl on the left and put it in the tray" it succeeded 30 times against 23 for
both. NVFP4 shows no such task-level effect. This pattern was found after the fact, so it is a
lead rather than a result, but it explains the width of the intervals: when a format helps some
tasks and hurts others, the answer depends on which tasks you happen to test.

That also means more trials would not help. The uncertainty comes from having only 14 tasks,
not from too few episodes per task. A test that could decide whether the formats are within 5
points of each other needs roughly 100 or more tasks of this difficulty, and LIBERO-90 has only
14 of them for this checkpoint.

## 4. What this does not show

The formats are simulated: the rounding follows each format's definition with FP32
accumulation, and was not compared bit for bit against a native FP4 matrix multiply, whose
accumulation may differ. NVFP4's static scale was calibrated on the same 14 harder tasks, a
small advantage that MXFP4, which needs no calibration, did not get. "Not fine-tuned on" is not
"unseen": LIBERO-90 shares scenes and objects with the suites π0.5 was fine-tuned on. Other
4-bit recipes can fail outright; one published benchmark (VLAQuantBench, arXiv 2609.25376)
reports 0% success for π0.5 with INT4 weights and activations using per-token scales, so these
results cover block-scaled FP4 only. And everything here is one seed in one simulator, with no
physical robot.

## 5. What it means

**Block-scaled 4-bit holds up beyond the weights.** With activations at 4 bits as well, π0.5
keeps its LIBERO success on the standard suites and shows no detectable loss on tasks where it
often fails.

**No detectable drop is not the same as no drop.** The standard suites leave room for a loss of
2 to 3 points and the harder tasks for several more. Separating the formats needs many more
mid-difficulty tasks, or a real robot.

**Next: why success barely moves.** Measured offline, 4-bit changes π0.5's actions by amounts
that look large, yet success does not follow. π0.5 samples every action from random noise, so
two BF16 runs on the same input already disagree. Part 3 measures how 4-bit error compares with
that built-in variation, and whether 4-bit shifts the actions in a consistent direction.

## Data and code

| What | Where |
|---|---|
| Per-episode results, one line per episode in LIBERO's fixed order | [`data/pi05-w4a4/`](https://github.com/themoddedcube/edge-inference-notes/tree/main/data/pi05-w4a4) |
| 4-bit format simulation (NVFP4, MXFP4, rotation) | [`code/fp4_simulation.py`](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/fp4_simulation.py) |
| Intervals and figure | [`code/pi05_w4a4_figures.py`](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/pi05_w4a4_figures.py) |
