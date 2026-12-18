# 4-bit weights and π0.5: what LIBERO can and can't tell you

!!! abstract "Series: π0.5 at 4 bits"
    **Part 1: 4-bit weights** · [Part 2: activations and harder tasks](pi05-w4a4-harder-tasks.md) ·
    [Part 3: 4-bit error vs the model's own noise](pi05-action-noise.md) ·
    Part 4: NVFP4 or MXFP4 on harder tasks (in progress)

## Foreword

Vision-language-action models are large for an edge device. π0.5 has about 2.8 billion
parameters in its linear layers, and at BF16 those weights alone take about 5 GiB. On an edge board
that size is also time: a layer that processes only a few tokens at once, as π0.5's action expert does,
runs at the speed weights can be read from memory, not at the speed of its arithmetic
([Thor's roofline](../baselines/thor-roofline.md)). Rounding
them to 8 or 4 bits is the obvious way to shrink the model; the question is what it costs the
robot. On the LIBERO simulation benchmark the answer is nothing that can be measured: with its
weights in FP8, NVFP4 or INT4, π0.5 succeeds 96.0 to 98.1% of the time against 97.25% for BF16,
and every difference is within noise. That is a weaker statement than "4-bit is safe", because
LIBERO is nearly solved by π0.5 and cannot see small losses. This note measures the cost and is
just as careful about what the measurement cannot see.

!!! note "Evidence level"
    Single run per configuration, on a Jetson AGX Thor. Each result was checked by an
    independent review that re-derived the numbers from the raw episode logs.

## 1. What was tested

The model is π0.5 (`pi05_libero`, openpi's PyTorch checkpoint), served by openpi's own policy
server in eager mode and evaluated by its unmodified LIBERO client. LIBERO's four suites
(spatial, object, goal and the long-horizon "libero_10") have 10 tasks each; every task ran 20
trials from LIBERO's fixed initial states, 800 episodes per configuration.

Quantization here is weight-only and simulated: every linear layer's weights are rounded to the
target format and written back, while activations, embedding tables, norms, biases and the
patch-embedding convolution stay in BF16.

| Configuration | Format |
|---|---|
| BF16 | Reference |
| FP8 | E4M3, one scale per output channel |
| NVFP4 | E2M1 values in blocks of 16, an E4M3 scale per block, an FP32 scale per tensor |
| INT4 | Symmetric round-to-nearest, groups of 128, BF16 scales |
| Mixed | NVFP4, with the layers most sensitive to it kept at FP8 (about 10% of parameters) |

Every configuration sees the same tasks and initial states, so they are compared episode by
episode. The drop is BF16's success rate minus the configuration's, in percentage points, with
a 95% interval from a paired bootstrap that resamples (task, trial) within each suite 10,000
times.

## 2. No weight format produces a measurable drop

<figure markdown>
  ![Drop in LIBERO success by weight format](../assets/figures/pi05-weight-quant-drop.svg)
  <figcaption>Figure 1. Every interval crosses BF16's line. A real drop of more than about 1.4
  points at INT4, or 0.4 points at NVFP4, would have shown.</figcaption>
</figure>

Each dot is one format's drop against BF16 and its bar the 95% interval; right of the dashed
line is worse than BF16. All four intervals include zero, and exact McNemar tests on the paired
episodes agree (p = 0.15 for FP8, 0.25 for NVFP4, 1.00 for INT4 and 0.43 for the mixed
configuration). Our BF16 mean of 97.25% is within half a point of openpi's published 96.85%.

| Configuration | Spatial | Object | Goal | Long | Mean |
|---|---|---|---|---|---|
| BF16 | 97.5 | 99.5 | 96.5 | 95.5 | 97.25 |
| FP8 | 99.0 | 99.5 | 94.5 | 91.0 | 96.00 |
| Mixed | 98.0 | 99.5 | 97.0 | 91.5 | 96.50 |
| NVFP4 | 99.0 | 99.5 | 97.5 | 96.5 | 98.13 |
| INT4 | 98.5 | 99.0 | 98.0 | 93.5 | 97.25 |

The ordering between formats is not meaningful. FP8, the format closest to BF16, has the
largest point drop, and most of it comes from a single long-horizon task, putting both moka pots
on the stove; at this resolution the differences between formats are noise. Offline, the formats
do rank as expected: on 64 recorded observations with the same noise, the action chunks stay
close to BF16 and the error grows from FP8 to mixed to NVFP4 to INT4 (relative MSE 4.6e-5 to
8.5e-4). That error simply does not show up as failed episodes.

## 3. What this does not show

LIBERO is near its ceiling for π0.5. BF16 fails only 22 of 800 episodes, so there is little room
for a drop to show: the experiment rules out drops larger than about 1.4 points and cannot tell
4-bit from BF16 below that. A common accuracy target is 99% of the reference, which allows a
drop of about 1 point here; INT4 is not shown to meet it, NVFP4 is.

There is one seed. Episodes share initial states across configurations, but the policy's
sampling noise drifts out of step once an episode's length differs, and episode-to-episode noise
was not measured with a second seed. Only the weights were quantized, while deployed FP8 and FP4
engines usually quantize activations too, so these results are an upper bound for them. And only
round-to-nearest was tested: no calibration-based method such as GPTQ or AWQ was needed, but none
was tried either.

Published results disagree. LoopQ (arXiv 2611.05093) and ActQuant (arXiv 2605.24011) also find
π0.5 essentially unchanged at 4-bit weights on LIBERO, but HoloQ-VLA (arXiv 2605.28803) reports
LIBERO success collapsing to 10-16% when the whole of π0.5 is quantized to 4-bit weights. We do
not see that, and have not found out why.

## 4. Takeaway

On LIBERO, rounding π0.5's weights to 4 bits costs nothing that the benchmark can detect. That is
a weaker statement than "4-bit is safe": LIBERO is too easy for π0.5 to separate small
differences, and a harder benchmark, more seeds or real hardware is needed before counting on it.

[Part 2](pi05-w4a4-harder-tasks.md) takes on two of these limits: activations at 4 bits too, and
harder tasks where π0.5 often fails.

## Data and code

| What | Where |
|---|---|
| Per-episode results | [`data/pi05-weight-quant/`](https://github.com/themoddedcube/edge-inference-notes/tree/main/data/pi05-weight-quant) |
| Quantizers | [`code/quantize_weights.py`](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/quantize_weights.py) |
| Analysis and figure | [`code/pi05_quant_figures.py`](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/pi05_quant_figures.py) |
