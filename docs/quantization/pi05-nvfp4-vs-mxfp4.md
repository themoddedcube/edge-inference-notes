# 4-bit π0.5, part 4: on 1,200 perturbed tasks, NVFP4 and MXFP4 are within about 4 points

!!! abstract "Series: π0.5 at 4 bits"
    [Prologue: why and how](pi05-4bit-prologue.md) · [Part 1: 4-bit weights](pi05-weight-quant.md) ·
    [Part 2: activations and harder tasks](pi05-w4a4-harder-tasks.md) ·
    [Part 3: 4-bit error vs the model's own noise](pi05-action-noise.md) ·
    **Part 4: NVFP4 or MXFP4 on 1,200 perturbed tasks**

## Foreword

[Part 2](pi05-w4a4-harder-tasks.md) left one question open: on tasks π0.5 can fail, is one 4-bit format better
than the other? Its 14 hard tasks were too few to say. This part runs both formats on 1,200 tasks, each a version of
one of LIBERO's 40 standard tasks changed in one way: the camera moved, the lighting or table texture changed, the
objects rearranged, the robot started elsewhere, the camera image made noisy, or the instruction reworded. NVFP4
succeeded on 86.1% of them and rotated MXFP4 on 84.5%. The 1.6-point gap is not resolved: the data allow anything
from MXFP4 being 0.9 points better to NVFP4 being 4.3 points better. Nor do they show the two within 3 points of
each other, the bar we set in advance. What they do show is that neither format is far behind the other.
The unquantized model, in BF16, succeeded on 85.5%, between the two, and neither 4-bit format is
measurably better or worse than it.

## 1. What was tested

The formats and setup are Part 2's: π0.5 (`pi05_libero`, openpi's PyTorch checkpoint) with every linear layer
rounding both its weights and its input activations to 4 bits, simulated exactly with FP32 accumulation.

| Format | Block | Block scale | Activation scale |
|---|---|---|---|
| NVFP4, static | 16 | E4M3 | fixed per tensor, calibrated offline on unperturbed LIBERO-90 frames |
| MXFP4, rotated | 32 | power of two | none; a random-sign Hadamard transform mixes each block before rounding |
| BF16 | - | - | reference, no rounding |

The tasks come from LIBERO-Plus (arXiv 2510.13626), which builds 10,030 perturbed versions of LIBERO's 40 standard
tasks across seven kinds of change. We drew 300 per suite at random, 1,200 in all, and ran each once, as
LIBERO-Plus specifies. Every model saw the same tasks in the same order, with the same random noise at the same
observation, so the formats are compared task by task.

One fix was needed first. LIBERO-Plus builds each task's instruction from its file name, so for six of the seven
kinds of change, the robot is told things like "put the bowl on the plate table 1" or "... view 0 0 100 0 0". We
sent the original LIBERO instruction instead, and for reworded instructions the rewording LIBERO-Plus intends. This
means our success rates are not comparable with LIBERO-Plus's published table, which used the original loader.

The decision rule was fixed before any task ran. Take NVFP4 minus MXFP4 over all 1,200 tasks. Because perturbed
versions of the same original task tend to succeed or fail together, the intervals resample whole original tasks,
then perturbed tasks within each, 10,000 times. Call a winner only if the 95% interval excludes zero. Call the two
equivalent only if the 90% interval lies inside ±3 points.

## 2. No winner, and no proof of a tie

<figure markdown>
  ![NVFP4 minus MXFP4 success over all 1,200 tasks and for each kind of change](../assets/figures/pi05-nvfp4-vs-mxfp4.svg)
  <figcaption>Figure 1. NVFP4 minus MXFP4. Over all 1,200 tasks the interval crosses zero, so neither format wins,
  and it reaches past +3, so a tie within 3 points is not shown either. No single kind of change separates
  them.</figcaption>
</figure>

| | NVFP4 | MXFP4, rotated |
|---|---|---|
| Success, 1,200 tasks | 86.1% | 84.5% |
| Tasks only this format solved | 61 | 42 |

NVFP4 succeeded 1.58 points more often (95% interval −0.90 to +4.27). The two formats disagreed on 103 of the 1,200
tasks, 9%; on the other 91% both succeeded or both failed. That is why the interval is as narrow as it is: most of
what decides a task is the task, not the format.

By kind of change, the gap ranges from −0.8 points (lighting) to +5.1 (camera noise), and every interval includes
zero. Camera noise is where a format difference seemed most likely before the run, because it changes the image
the most, and it does show the largest gap. But it is one of seven comparisons, not corrected for that, and its
interval (−1.0 to +11.7) includes zero, so we read it as a place to look, not a finding. Against BF16
(section 3), the gap there comes from MXFP4 doing worse, not NVFP4 doing better. By suite the gap is +0.3
to +2.7, again with every interval including zero.

## 3. Against BF16

<figure markdown>
  ![Each 4-bit format's change in success against BF16 over all 1,200 tasks](../assets/figures/pi05-nvfp4-mxfp4-vs-bf16.svg)
  <figcaption>Figure 2. Each 4-bit format against the unquantized model, on the same 1,200 tasks. Both intervals
  cross zero: neither format is measurably better or worse than BF16.</figcaption>
</figure>

We ran the unquantized model, in BF16, on the same 1,200 tasks with the same noise, as a reference. It succeeded on
85.5%. Against it, NVFP4 is +0.6 points (95% interval −2.0 to +3.3) and MXFP4 −1.0 (−3.8 to +1.7). At this
sample size, neither format's cost is distinguishable from zero; the data allow at most a few points either way.

By kind of change, MXFP4 falls furthest below BF16 on camera noise, −6.7 points (95% interval −13.7 to 0.0), and on
reworded instructions, −4.3 (−8.8 to −1.0). These are two of 14 comparisons, not corrected for that, so they are
places to look, not findings. Both 4-bit formats did better than BF16 on lighting, but most of that gap comes from
a few original tasks whose lighting variants repeat the same episode (section 5); without the repeats the
intervals are wide and include zero.

## 4. What would settle it, and whether it is worth it

At the spread we measured, showing the two within 3 points would need about 2,800 tasks per format, and resolving
a true 1.6-point gap with reasonable confidence about 6,700, most of LIBERO-Plus. We did not run either. A
difference this small, on tasks this hard, is unlikely to decide which format to use. What will is how fast each
runs on the hardware at hand.

## 5. What this does not show

The formats are simulated, not run on native FP4 kernels, whose accumulation may differ. NVFP4's activation scales
were calibrated on unperturbed frames; calibrating on perturbed ones might help it. Each task ran once, as
LIBERO-Plus intends, so a single task's outcome is noisy; only the totals carry weight. Everything ran with one π0.5
checkpoint, in simulation.

Some of LIBERO-Plus's lighting variants render the same image as another variant of the same task. Because each
model's random noise is derived from the image, those tasks replay the same episode, so 44 of the 1,200 tasks, all
lighting, are repeats rather than new trials. Keeping one of each repeated set, 1,156 tasks remain and the results
barely move: NVFP4 minus MXFP4 is +1.6 (−1.0 to +4.3), NVFP4 minus BF16 −0.2 (−2.5 to +2.2), and MXFP4 minus BF16
−1.7 (−4.4 to +0.8).

## 6. What it means

**On harder, varied tasks, the two 4-bit formats stay close.** Over 1,200 perturbed tasks NVFP4 led by 1.6 points,
and the 95% interval allows a lead of at most about 4.3 for NVFP4 or 0.9 for MXFP4.

**This test cannot pick a winner.** Neither "better" nor "within 3 points" holds as we defined them. Choosing
between the formats is a question of speed and hardware support, not accuracy at this level.

**Neither 4-bit format is measurably worse than BF16 on these tasks.** Neither is distinguishable from the
unquantized model over 1,200 perturbed tasks; the data allow NVFP4 anything from 2.0 points worse to 3.3 better,
and MXFP4 from 3.8 worse to 1.7 better.

## Data and code

| What | Where |
|---|---|
| Every episode: model, suite, task, original task, kind of change, success, steps, whether it repeats an earlier episode (3,600 rows) | [episodes.csv](https://github.com/themoddedcube/edge-inference-notes/blob/main/data/pi05-nvfp4-vs-mxfp4/episodes.csv) |
| Intervals and figures | [pi05_nvfp4_vs_mxfp4.py](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/pi05_nvfp4_vs_mxfp4.py) |
| 4-bit format simulation | [fp4_simulation.py](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/fp4_simulation.py) |
