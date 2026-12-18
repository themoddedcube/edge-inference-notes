# 4-bit π0.5, part 3: its own noise is bigger than 4-bit's error

!!! abstract "Series: π0.5 at 4 bits"
    [Part 1: 4-bit weights](pi05-weight-quant.md) ·
    [Part 2: activations and harder tasks](pi05-w4a4-harder-tasks.md) ·
    **Part 3: 4-bit error vs the model's own noise** ·
    Part 4: NVFP4 or MXFP4 on harder tasks (in progress)

## Foreword

Parts [1](pi05-weight-quant.md) and [2](pi05-w4a4-harder-tasks.md) found that rounding π0.5 to
4 bits, weights and activations, causes no loss of LIBERO success that we could detect, even though the
4-bit actions measured offline look clearly different from BF16's. This part puts that difference on the right scale. π0.5
draws every action chunk from random noise, so two BF16 runs on the same camera frame already
disagree, and they disagree more than 4-bit does. On the arm actions the robot executes, static NVFP4
lands about half as far from BF16 as a second BF16 sample does (0.47 of the distance, 95% interval
0.43 to 0.51), and rotated MXFP4 about the same (0.55). 4-bit does leave one consistent mark: it makes
arm commands about 3% smaller, which FP8 does not. The post closes on the question the series now
turns to: which 4-bit format to use.

!!! note "Evidence level"
    Confirmed, offline. An earlier exploratory run on 64 recorded observations found the same
    pattern; this test was written down in advance, run on 256 new observations, and checked by an
    independent review that re-derived every number from the raw actions. It measures actions, not
    closed-loop success.

## 1. What was measured

We took 256 camera frames, with the robot's state and instruction, recorded during Part 2's LIBERO-90
screening episodes, covering 74 different instructions. For each frame, π0.5 produced an action chunk in
BF16 and in three simulated formats (NVFP4 static, MXFP4 rotated and FP8, each quantizing weights and
activations), all from the same 8 noise draws: draw $k$ is identical for every format. BF16 also ran 8
more, independent draws.

That gives two distances on the same scale. The noise distance is how far BF16 moves when only the noise
changes: BF16 at draw $k$ against BF16 at draw $k + 8$. The format distance is how far a format moves when
only the arithmetic changes: the format against BF16, both at draw $k$. We compare them on what the robot
actually does with a chunk: the first 5 steps, which it executes before asking for a new chunk, and the 6
arm dimensions. The gripper is reported separately.

## 2. 4-bit moves the arm about half as far as π0.5's own noise

<figure markdown>
  ![Distance from BF16 for NVFP4, MXFP4 and FP8, relative to the distance between two BF16 samples](../assets/figures/pi05-action-noise.svg)
  <figcaption>Figure 1. Both 4-bit formats change the executed arm actions about half as much as
  drawing fresh noise does; FP8 about an eighth.</figcaption>
</figure>

Each bar is a format's RMS distance from BF16, divided by the RMS distance between two BF16 samples of the
same frame, so the dashed line at 1 is π0.5's own sample-to-sample spread. Static NVFP4 sits at 0.47 (95%
interval 0.43 to 0.51, resampling whole instructions), so a fresh noise draw moves the arm actions about 2.1
times as far as NVFP4's rounding does. Rotated MXFP4 sits at 0.55 (0.49 to 0.61), and FP8 at 0.13.

The pooled figure is dominated by frames where π0.5 itself is uncertain. On a typical frame the margin is
smaller: NVFP4's distance is about two thirds of the noise distance, and on 73 of the 256 frames (28%) it is
larger than the noise distance. So 4-bit's error is usually, not always, inside the variation the policy
already produces. The gripper agrees: the number of frames where 4-bit flips open or close within the
executed steps (56 for NVFP4, 58 for MXFP4) is the same as for two BF16 samples (55).

## 3. One consistent change: slightly smaller arm commands

| Format | Arm command size vs BF16, median (95% CI) | Frames smaller | Instructions smaller |
|---|---|---|---|
| NVFP4, static | −2.9% (−3.4 to −2.4) | 187 of 256 | 61 of 74 |
| MXFP4, rotated | −2.1% (−3.1 to −1.6) | 163 of 256 | 48 of 74 |
| FP8 | +0.1% (−0.2 to +0.3) | 122 of 256 | 39 of 74 |

The distances above say how far 4-bit moves the actions, not in which direction. Here the direction is
consistent: at the same noise draw, both 4-bit formats make the arm commands a few percent
smaller than BF16's, on most frames and most instructions. FP8 shows no such shift, so it comes from the
4-bit rounding, not from quantization as such. Taken as whole distributions over noise draws, the 4-bit
actions are detectably shifted from BF16's, which is this shrinkage showing up.

In closed loop, a slightly shorter step is the kind of error a policy that replans every few steps
can correct: the next chunk starts from where the arm actually is. That fits Parts 1 and 2, where
success did not move, but this test does not show it; it only shows that the change 4-bit makes is small
and mostly a gentle shrink, not a scramble.

## 4. Choosing a format: what is settled and what is not

| | NVFP4, static | MXFP4, rotated |
|---|---|---|
| Success, LIBERO standard suites (BF16 97.0%) | 98.0% | 97.75% |
| Success, 14 harder tasks (BF16 58.9%) | 59.8% | 57.8% |
| Arm-action distance vs π0.5's own noise | 0.47 | 0.55 |
| Arm command size vs BF16 | −2.9% | −2.1% |
| Task by task (Part 2, a lead) | no task-level swings seen | individual tasks moved by 10 to 30 points |
| Bits per value | 4.5 (an 8-bit scale per 16 values) | 4.25 (an 8-bit power-of-two scale per 32) |
| Setup | static activation scales calibrated on sample inputs | no calibration; a Hadamard transform on both operands |

What is settled is that both formats work on π0.5: neither loses success that LIBERO can detect, and both
change the executed actions less than the model's own noise. What is not settled is which is better. The
success rates on the harder tasks differ by 2 points with intervals several times wider, the two offline
distances were not tested against each other, and the difference in shrinkage is within its interval. The
one qualitative difference, rotated MXFP4 moving individual tasks up and down where NVFP4 does not, was
found after the fact in Part 2 and is still a lead.

The other rows are trade-offs, not results. NVFP4's static scales need calibration inputs from the kind
of tasks the robot will run; MXFP4 needs none, but the rotation adds a transform to every layer. MXFP4
stores slightly fewer bits. And both exist to cut the bytes the model reads, which
[Thor's roofline](../baselines/thor-roofline.md) shows is what sets the speed of layers that process
only a few tokens at once; this series has simulated the formats and has not yet timed either on
hardware.

## 5. What this does not show

This is an offline measurement on recorded frames; it does not test closed-loop success, and the link to
Parts 1 and 2 is consistent, not proven. The 256 frames are new to this test but come from episodes whose
other frames were used before, and from one π0.5 checkpoint on one simulator. The formats are simulated
with FP32 accumulation, not run on FP4 hardware. NVFP4's static scales were calibrated on frames from the
same set of episodes, an advantage MXFP4, which needs no calibration, did not get. And the distances are
on the arm actions of a chunk's first 5 steps; later steps, which the robot replaces before executing,
were not compared.

## 6. What it means

**4-bit's error is smaller than π0.5's own noise.** On the actions the robot executes, its rounding moves
the arm about half as far as π0.5's own sampling does, and its one consistent effect is a slight shrink in
arm movement. Together with Parts 1 and 2, where no loss of success could be detected, that makes 4-bit a
sound choice for π0.5 on these benchmarks; that the small error is why success holds fits the data but was
not tested directly.

**The open question is the format.** No measurement so far separates NVFP4 from MXFP4. They differ in
calibration and storage, and possibly in how evenly they treat tasks. Part 2 found that the harder-task intervals stay wide
because 14 tasks are too few, not because there are too few trials.

**Next: NVFP4 or MXFP4, on many more hard tasks.** Part 4 tests the two formats on a much larger set of
tasks π0.5 can fail, enough to say whether one is better or whether they are equivalent within a few points,
and whether MXFP4's task-to-task swings are real.

## Data and code

| What | Where |
|---|---|
| Action chunks for all formats and noise draws, and each frame's instruction | [`data/pi05-action-noise/`](https://github.com/themoddedcube/edge-inference-notes/tree/main/data/pi05-action-noise) |
| Distances, shrinkage, intervals and figure | [`code/pi05_action_noise.py`](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/pi05_action_noise.py) |
| 4-bit format simulation (NVFP4, MXFP4, rotation) | [`code/fp4_simulation.py`](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/fp4_simulation.py) |
