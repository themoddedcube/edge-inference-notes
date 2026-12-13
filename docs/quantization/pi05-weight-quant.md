# 4-bit weights and π0.5: what LIBERO can and can't tell you

!!! abstract "Series: π0.5 at 4 bits"
    **Part 1: 4-bit weights** · [Part 2: activations and harder tasks](pi05-w4a4-harder-tasks.md) ·
    Part 3: how much 4-bit moves the actions (in progress)

## Foreword

Vision-language-action models are large for an edge device. π0.5 has about 2.8 billion
parameters in its linear layers, and at BF16 those weights alone take about 5 GiB. Rounding
them to 8 or 4 bits is the obvious way to shrink the model. The question is what it costs
the robot. This note measures that cost for π0.5 on the LIBERO simulation benchmark, and is
just as careful about what the measurement cannot see.

!!! note "Evidence level"
    Single run: one seed, 800 episodes per configuration, on a Jetson AGX Thor
    (2026-12-02 and 12-03). The protocol, prediction and pass/fail rule were written down
    before the first run. The numbers have not been repeated, and the conclusions below are
    limited accordingly. This page will be updated as results firm up.

## 1. What was tested

- **Model.** π0.5 (`pi05_libero`, openpi's PyTorch checkpoint), served by openpi's own
  policy server, in eager mode.
- **Benchmark.** LIBERO, four suites (spatial, object, goal, long-horizon "libero_10"),
  10 tasks each, 20 trials per task with LIBERO's fixed initial states. That is
  800 episodes per configuration, run by openpi's unmodified LIBERO client.
- **Quantization.** Weight-only, simulated. Every linear layer's weights are rounded to the
  target format and written back. Activations stay in BF16. Embedding tables, norms, biases
  and the patch-embedding convolution stay in BF16.

| Configuration | Format |
|---|---|
| BF16 | Reference |
| FP8 | E4M3, one scale per output channel |
| NVFP4 | E2M1 values in blocks of 16, an E4M3 scale per block, an FP32 scale per tensor |
| INT4 | Symmetric round-to-nearest, groups of 128, BF16 scales |
| Mixed | NVFP4, with the layers most sensitive to it kept at FP8 (about 10% of parameters) |

- **Statistics.** Configurations are compared episode by episode: each one sees the same
  tasks and the same initial states. The drop is BF16's success rate minus the
  configuration's, in percentage points. Its 95% confidence interval comes from a paired
  bootstrap, resampling (task, trial) within each suite, 10,000 times.

## 2. Results

| Configuration | Spatial | Object | Goal | Long | Mean |
|---|---|---|---|---|---|
| BF16 | 97.5 | 99.5 | 96.5 | 95.5 | 97.25 |
| FP8 | 99.0 | 99.5 | 94.5 | 91.0 | 96.00 |
| Mixed | 98.0 | 99.5 | 97.0 | 91.5 | 96.50 |
| NVFP4 | 99.0 | 99.5 | 97.5 | 96.5 | 98.13 |
| INT4 | 98.5 | 99.0 | 98.0 | 93.5 | 97.25 |

Our BF16 mean of 97.25% is within half a point of openpi's published 96.85%.

<figure markdown>
  ![Drop in LIBERO success by weight format](../assets/figures/pi05-weight-quant-drop.svg)
  <figcaption>Figure 1. No weight format produces a drop distinguishable from zero: every
  95% interval crosses it. A real drop of more than about 1.4 points at INT4, or 0.4
  points at NVFP4, would have shown.</figcaption>
</figure>

- **No measurable drop.**
  - Every interval includes zero.
  - Exact McNemar tests on the paired episodes agree: p = 0.15 for FP8, 0.25 for NVFP4,
    1.00 for INT4 and 0.43 for mixed.
- **The ordering is not meaningful.**
  - FP8, the format closest to BF16, has the largest point drop. Most of it comes from a
    single long-horizon task: putting both moka pots on the stove.
  - At this resolution, the differences between formats are noise.
- **Offline error ranks the formats as expected.** Run on 64 recorded observations with
  the same noise, the action chunks stay close to BF16, and the error grows FP8 < mixed
  < NVFP4 < INT4 (relative MSE 4.6e-5 to 8.5e-4). It just doesn't show up as failed
  episodes.

## 3. What this does not show

- **LIBERO is near its ceiling for π0.5.**
  - BF16 fails 22 of 800 episodes, so there is little room for a drop to show.
  - The experiment can rule out drops larger than about 1.4 points. It cannot tell 4-bit
    from BF16 below that.
  - A common accuracy target is 99% of the reference, which allows a drop of about 1
    point here. INT4 is not shown to meet it; NVFP4 is.
- **One seed.**
  - Episodes share initial states across configurations, but the policy's sampling noise
    drifts out of step once an episode's length differs.
  - Episode-to-episode noise was not measured with a second seed.
- **Weights only.** Deployed FP8 and FP4 engines usually quantize activations too. These
  results are an upper bound for them.
- **Round-to-nearest only.** No calibration-based method (GPTQ, AWQ) was needed, but none
  was tested either.
- **Published results disagree.**
  - LoopQ (arXiv 2611.05093) and ActQuant (arXiv 2605.24011) also find π0.5 essentially
    unchanged at 4-bit weights on LIBERO.
  - HoloQ-VLA (arXiv 2605.28803) reports LIBERO success collapsing to 10-16% when the whole
    of π0.5 is quantized to 4-bit weights.
  - We don't see that, and haven't found out why.

## 4. Takeaway

On LIBERO, rounding π0.5's weights to 4 bits costs nothing that the benchmark can detect.
That is a weaker statement than "4-bit is safe": LIBERO is too easy for π0.5 to separate
small differences. A harder benchmark, more seeds, or real hardware would be needed before
counting on it.

[Part 2](pi05-w4a4-harder-tasks.md) takes on two of these: activations at 4 bits too, and
harder tasks where π0.5 often fails.

## Data and code

- Per-episode results: [`data/pi05-weight-quant/`](https://github.com/themoddedcube/edge-inference-notes/tree/main/data/pi05-weight-quant)
- Quantizers: [`code/quantize_weights.py`](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/quantize_weights.py)
- Analysis and figure: [`code/pi05_quant_figures.py`](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/pi05_quant_figures.py)
