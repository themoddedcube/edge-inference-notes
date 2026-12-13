# 4-bit π0.5, part 2: activations too, and tasks it can fail

!!! abstract "Series: π0.5 at 4 bits"
    [Part 1: 4-bit weights](pi05-weight-quant.md) · **Part 2: activations and harder tasks** ·
    Part 3: how much 4-bit moves the actions (in progress)

## Foreword

[Part 1](pi05-weight-quant.md) found that rounding π0.5's weights to 4 bits costs nothing LIBERO
can detect, and listed what that could not show: the activations were left at BF16, LIBERO is
near its ceiling for π0.5, and there was one seed. This part takes on the first two. The
activations are rounded to 4 bits as well, in two common 4-bit formats, and the policy is then
run on LIBERO-90 tasks where it fails about 40% of the time even in BF16.

!!! note "Evidence level"
    Single run per configuration, on a Jetson AGX Thor (2026-12-06 to 12-09). Each protocol,
    prediction and pass/fail rule was written down before the run, and each result was then
    checked by an independent review that re-derived the numbers from the raw episode logs.
    The numbers have not been repeated on a second seed.

## 1. What was tested

- **Model and serving.** As in Part 1: π0.5 (`pi05_libero`, openpi's PyTorch checkpoint),
  openpi's policy server and its unmodified LIBERO client.
- **Quantization: weights and activations (W4A4), simulated.** Every linear layer's weights
  and its input activations are rounded to the 4-bit format, then multiplied with FP32
  accumulation. Norms, embeddings and attention score computations stay in BF16. This is a
  simulation of the number formats, not a deployed FP4 kernel.

| Configuration | Elements | Block | Block scale | Activation tensor scale |
|---|---|---|---|---|
| NVFP4, dynamic | E2M1 | 16 | E4M3 | recomputed on every call |
| NVFP4, static | E2M1 | 16 | E4M3 | fixed, calibrated offline |
| MXFP4 | E2M1 | 32 | power of two (E8M0) | none |
| MXFP4, rotated | E2M1 | 32 | power of two (E8M0) | none; a random-sign Hadamard transform is applied to both operands before rounding |

The rotation spreads outliers across a block before rounding and is undone exactly by the
matching transform on the other operand, so it changes only the rounding error.

- **Two benchmarks.**
  1. LIBERO's four standard suites, 10 tasks each, 10 trials per task: 400 episodes per
     configuration.
  2. 14 tasks from LIBERO-90, which this checkpoint was not fine-tuned on, chosen because
     BF16 succeeded on 2 to 4 of 5 screening trials. Then 45 new trials per task, 630
     episodes per configuration.
- **Statistics.** Configurations see the same tasks and initial states, and are compared
  episode by episode. On the 14 harder tasks the format's effect varied from task to task,
  so the confidence intervals there resample whole tasks, not episodes. That makes them about
  twice as wide, and more honest.

## 2. Standard suites: 4-bit activations cost nothing visible either

Drop = BF16's success rate minus the configuration's, in points, as in Part 1 (positive means
worse than BF16).

| Configuration | Spatial | Object | Goal | Long | Mean | Drop vs BF16 (95% CI) |
|---|---|---|---|---|---|---|
| BF16 | 100 | 98 | 95 | 95 | 97.00 | - |
| NVFP4, dynamic | 100 | 97 | 98 | 96 | 97.75 | −0.75 (−2.75 to +1.25) |
| NVFP4, static | 97 | 99 | 98 | 98 | 98.00 | −1.00 (−2.75 to +0.75) |
| MXFP4, rotated | 100 | 99 | 98 | 94 | 97.75 | −0.75 (−2.50 to +0.75) |
| MXFP4 | 99 | 98 | 98 | 91 | 96.50 | +0.50 (−1.75 to +2.75) |

## 3. Harder tasks: still no visible drop, but wide uncertainty

| Configuration | Success (630 episodes) | Drop vs BF16 (95% CI, clustered by task) |
|---|---|---|
| BF16 | 58.9% | - |
| NVFP4, static | 59.8% | −0.95 (−6.2 to +4.4) |
| MXFP4, rotated | 57.8% | +1.11 (−6.5 to +9.1) |

<figure markdown>
  ![Drop in success vs BF16 for each 4-bit format, on LIBERO's standard suites and on 14 harder LIBERO-90 tasks](../assets/figures/pi05-w4a4-drop.svg)
  <figcaption>Figure 1. With activations at 4 bits too, no format's success differs from BF16 on
  either benchmark: every 95% interval crosses zero. On the harder tasks the intervals are wide
  enough to hide a loss of 4 to 9 points.</figcaption>
</figure>

- **The yardstick is BF16 itself.** Rerunning BF16 on the standard suites with a different
  random seed moved its success by 0.75 points, with 19 episodes changing outcome. The 4-bit
  configurations move by about the same amount. At this resolution NVFP4 W4A4 is
  indistinguishable from a reseeded BF16 run.
- **Even plain MXFP4 holds on the standard suites**, although its offline action error is
  about 3 times NVFP4's. The ceiling is still the limit there: with BF16 at 97%, these runs
  rule out drops of more than about 2-3 points, no smaller.
- **On the harder tasks, a drop of several points is not ruled out.** At 95% confidence,
  rotated MXFP4 could be up to about 9 points worse than BF16, and NVFP4 up to about 4.4.
  Whether the two formats are within 5 points of each other is unresolved.
- **Rotated MXFP4 moves individual tasks; NVFP4 does not detectably.** Task by task, rotated
  MXFP4 swings by 10 to 30 points in either direction, more than sampling explains. On "put the
  black bowl on the plate" it succeeded 18 times in 45, against 29 for BF16 and 32 for NVFP4; on
  "pick up the black bowl on the left and put it in the tray", 30 against 23 for both. NVFP4
  shows no such task-level effect. This was found after the fact, so it is a lead, not a
  result.
- **Why more trials would not help.** The uncertainty comes from how few tasks there are, not
  how few episodes: the format's effect changes sign from task to task. A deciding test needs
  roughly 100 or more mid-difficulty tasks, which LIBERO-90 does not have for this checkpoint.

## 4. What this does not show

- **Simulated formats.** The rounding follows the format definitions, with FP32
  accumulation. It was not compared bit for bit against a native FP4 matrix multiply, and
  real FP4 kernels may accumulate differently.
- **NVFP4 static was calibrated on the same 14 tasks.** MXFP4 needs no calibration, so this
  gives NVFP4 a small advantage on the harder set.
- **"Not fine-tuned on" is not "unseen".** LIBERO-90 shares scenes and objects with the
  suites π0.5 was fine-tuned on.
- **Other recipes can fail.** One published benchmark (VLAQuantBench, arXiv 2609.25376)
  reports 0% success for π0.5 with INT4 W4A4 using per-token activation scales. These results
  cover block-scaled FP4 only.
- **One seed, one simulated robot.** Nothing here has run on a physical arm.

## 5. What it means

- **Block-scaled 4-bit holds up beyond weights.** With activations at 4 bits as well, π0.5
  keeps its LIBERO success on the standard suites and shows no detectable loss on tasks where
  it often fails.
- **Absence of a drop is not proof of parity.** The harder tasks leave room for a loss of
  several points, and the standard suites leave room for 2-3.
- **Next: why the success rate barely moves.** Offline, 4-bit changes π0.5's actions by
  amounts that look significant, yet success does not follow. π0.5 samples every action from
  random noise, so two BF16 runs on the same input already differ. Part 3 measures how 4-bit
  error compares with that built-in variation, and whether 4-bit shifts the actions in a
  consistent direction.

## Data and code

- Per-episode results (one line per episode, in LIBERO's fixed order):
  [`data/pi05-w4a4/`](https://github.com/themoddedcube/edge-inference-notes/tree/main/data/pi05-w4a4)
- Analysis, intervals and figure:
  [`code/pi05_w4a4_figures.py`](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/pi05_w4a4_figures.py)
