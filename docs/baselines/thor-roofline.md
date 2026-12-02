# Thor's roofline, measured

## Foreword

A roofline model needs two numbers per chip: peak compute and memory bandwidth. Most
analyses of the Jetson AGX Thor use NVIDIA's specification values for both. This note
measures them on a Thor developer kit instead and redraws the roofline from the
measurements. The result changes where the memory-bound region ends.
(For the roofline model itself, see
[Roofline at Batch Size 1](https://rhuangx.github.io/Physical-AI-Inference/gpu-fundamentals/roofline-batch-1.html)
in the Physical AI Inference series.)

!!! note "Evidence level"
    All measured numbers come from one day of runs (2026-12-01), each point the median of
    at least 100 timed samples. They have not yet been repeated on a second day, so treat
    them as preliminary. This page will be updated as results are confirmed.

## 1. Spec against measured

### 1.1 The setup

| Item | Value |
|---|---|
| Board | Jetson AGX Thor Developer Kit, 128 GB LPDDR5X |
| Software | JetPack 7.2.2 (L4T R39.2.2), CUDA 13.2, `nvcr.io/nvidia/pytorch:26.05-py3` |
| Power mode | MAXN with `jetson_clocks` (20 SMs) |
| Bandwidth test | Copy and triad kernels over working sets from 1 MiB to 4 GiB |
| Compute test | Square GEMMs, $n$ = 1,024 to 16,384, BF16 and FP8 (e4m3) through PyTorch |

### 1.2 What the board delivers

<figure markdown>
  ![Measured bandwidth and GEMM throughput as a share of spec](../assets/figures/thor-share-of-spec.svg)
  <figcaption>Figure 1. Thor delivers most of its memory bandwidth but well under half of
  its compute.</figcaption>
</figure>

- **Bandwidth is close to spec.** Large working sets sustain 242 GB/s, 88% of the
  273 GB/s specification.
- **Compute is not.** Sustained dense GEMM reaches 111 TFLOPS in BF16 and 209 in FP8,
  about 40% of the spec values.
- **The two shortfalls differ.** FP8 hits the board's over-current limits. BF16 at
  $n$ = 8,192 does not, and the cause of its gap is still open.

??? info "Derivation: the spec compute figures"
    NVIDIA publishes 2,070 TFLOPS for sparse FP4 only. Halving for each precision step and
    again to remove 2:4 sparsity gives the dense values used here:

    $$
    \begin{aligned}
    P_{\text{FP8}} &= \frac{2070}{2 \cdot 2} \approx 518 \text{ TFLOPS} \\
    P_{\text{BF16}} &= \frac{2070}{2 \cdot 2 \cdot 2} \approx 259 \text{ TFLOPS}
    \end{aligned}
    $$

    These are derived, not published, so the fractions in Figure 1 depend on them.

## 2. Memory bandwidth

### 2.1 Two paths to the SMs

<figure markdown>
  ![Diagram of DRAM, L2 and the SMs with measured bandwidth on each link](../assets/figures/thor-memory-path.svg)
  <figcaption>Figure 2. Every byte a kernel uses reaches the SMs either from DRAM at
  about 240 GB/s or, if it is already cached, from L2 at about 1,600 GB/s.</figcaption>
</figure>

- **Two roofs, not one.** Which path the data takes sets the bandwidth slope of the
  roofline in Section 4.
- **L2 is small.** At 32 MiB it is about 1/4,000 of the 128 GB DRAM.

### 2.2 The working-set sweep

<figure markdown>
  ![Copy and triad bandwidth against working-set size](../assets/figures/thor-working-set.svg)
  <figcaption>Figure 3. Data that fits in the 32 MiB L2 moves 4-7 times faster than
  data that has to come from DRAM.</figcaption>
</figure>

- **The DRAM plateau.** Above 128 MiB, copy holds 234-241 GB/s and triad 241-244 GB/s.
- **The L2 plateau.** Working sets of 16-32 MiB run at 1,059-1,708 GB/s, 4.4-7.1 times
  the DRAM rate. Smaller sets go higher still, partly because the L1 caches serve some of
  the traffic.
- **The knee sits at the L2 size.** At 64 MiB bandwidth has already halved, and at
  128 MiB it has reached the DRAM plateau.

## 3. Compute throughput

| Precision | Sustained | Share of spec | What limits it |
|---|---|---|---|
| BF16 | 101-117 TFLOPS | about 43% | Not power at $n$ = 8,192; cause open |
| FP8 (e4m3) | 193-215 TFLOPS | about 40% | GPU and board over-current protection |

- **FP8 is power-limited.** Its over-current counters fire hundreds of times per second,
  and single GEMMs swing between about 180 and 300 TFLOPS.
- **BF16 is something else.** At $n$ = 8,192 it draws about 89 W on the GPU rail with no
  over-current events, yet holds at about 110 TFLOPS. The likely suspects are the
  library's kernel choice or a per-SM rate below what the spec implies.
- **Bursts go higher.** In early runs, single BF16 GEMMs at $n$ = 4,096 reached about
  170 TFLOPS before the 100 W GPU limit pulled the sustained rate to about 125. Not yet
  repeated.

## 4. The measured roofline

### 4.1 Ridge points

A kernel is compute-bound when its arithmetic intensity $I$ exceeds the hardware's ridge
point $I^* = P/B$:

| Roof | $P$ | $B$ | $I^*$ (FLOP/byte) |
|---|---|---|---|
| Spec | 259 TFLOPS (BF16) | 273 GB/s | about 950 |
| Measured, DRAM | 111 TFLOPS (BF16) | 242 GB/s | about 460 |
| Measured, DRAM | 209 TFLOPS (FP8) | 242 GB/s | about 860 |
| Measured, L2 | 111 TFLOPS (BF16) | 1,606 GB/s | about 70 |

<figure markdown>
  ![Spec and measured rooflines for Thor](../assets/figures/thor-roofline.svg)
  <figcaption>Figure 4. Measured, a BF16 kernel on Thor needs about 460 FLOP per byte
  from DRAM to become compute-bound, half the 950 the spec implies.</figcaption>
</figure>

- **The ridge halves.** Compute falls much further below spec than bandwidth does, so
  the measured ridge sits at about 460, not 950.
- **L2 moves it much lower.** Served from L2, the ridge drops to about 70.

### 4.2 In tokens

For a linear layer applying one weight matrix to $N$ tokens, the weights dominate the
bytes when $N$ is small, so $I \approx N$ in BF16 (and $2N$ in FP8).

??? info "Derivation: intensity of a linear layer"
    With activations $X \in \mathbb{R}^{N \times D}$, weights $W \in \mathbb{R}^{D \times F}$
    and 2 bytes per element:

    $$
    \begin{aligned}
    I &= \frac{2NDF}{2ND + 2DF + 2NF} \\
      &\approx \frac{2NDF}{2DF} = N \quad \text{when } N \ll D, F
    \end{aligned}
    $$

    FP8 weights take 1 byte each, which doubles $I$.

- **One token at a time** ($N = 1$) reaches about 0.24 TFLOPS from DRAM, 0.2% of the
  BF16 ceiling. Weight reads set the time.
- **About 460 tokens** must share each weight read before BF16 becomes compute-bound
  from DRAM. A long prompt or a large image can get there; one robot control step
  usually cannot.
- **From L2, about 70 tokens** are enough, but 32 MiB holds only a slice of a model.

## 5. What it means

- **Use measured roofs, not spec.** On Thor the spec overstates compute by more than 2x
  and bandwidth by about 13%, which moves every ridge-point argument.
- **Batch-1 decoding is memory-bound either way.** What changes is the middle: kernels
  between about 460 and 950 FLOP per byte, such as large prefills, are compute-bound on
  the real board even though the spec says they are memory-bound.
- **Next:** repeat these runs on a second day, measure the 70, 90 and 120 W modes, and
  test whether TensorRT or tuned cuBLASLt kernels close the BF16 gap.

## Data and code

| Item | Link |
|---|---|
| Raw data | [`bandwidth.csv`](https://github.com/themoddedcube/edge-inference-notes/blob/main/data/thor-roofline/bandwidth.csv), [`gemm.csv`](https://github.com/themoddedcube/edge-inference-notes/blob/main/data/thor-roofline/gemm.csv) |
| Measurement | [`bandwidth_sweep.cu`](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/bandwidth_sweep.cu), [`gemm_ceiling.py`](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/gemm_ceiling.py) |
| Figures | [`make_figures.py`](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/make_figures.py) |
| Method | Each point is the median of at least 100 samples over at least 5 s; bands in Figure 3 are the 1st-99th percentiles |
