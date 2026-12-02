# Thor's roofline, measured

A roofline model needs two numbers: how fast the chip can compute and how fast it can move
data. NVIDIA publishes both for the Jetson AGX Thor, but a roofline built from
specifications describes the ideal case, not what code actually gets. This note measures
both ceilings on a Thor developer kit and redraws the roofline from the measurements.

!!! note "Evidence level"
    Every measured number here comes from a single day of runs (2026-12-01), with at
    least 100 timed samples per point. The results have not yet been repeated on a
    second day, so treat them as preliminary.

## 1. Setup

| Item | Value |
|---|---|
| Board | Jetson AGX Thor Developer Kit, 128 GB LPDDR5X |
| Software | JetPack 7.2.2 (L4T R39.2.2), CUDA 13.2, container `nvcr.io/nvidia/pytorch:26.05-py3` |
| Power mode | MAXN with `jetson_clocks`; 20 SMs visible |
| Bandwidth test | Copy and triad kernels on `float4` arrays, working sets from 1 MiB to 4 GiB ([`bandwidth_sweep.cu`](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/bandwidth_sweep.cu)) |
| Compute test | Square GEMMs, n = 1,024 to 16,384: BF16 through `torch.matmul`, FP8 (e4m3) through `torch._scaled_mm` ([`gemm_ceiling.py`](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/gemm_ceiling.py)) |
| Statistic | Median of at least 100 samples over at least 5 s per point; shaded bands are the 1st-99th percentiles |

The specification figures used for comparison are 273 GB/s of DRAM bandwidth and
2,070 TFLOPS of sparse FP4. NVIDIA does not publish a dense BF16 figure. Halving for each
step from FP4 to FP8 to BF16 and halving again to remove sparsity gives about 259 TFLOPS
dense BF16. That number is derived, not published.

## 2. Memory bandwidth

![Copy and triad bandwidth against working-set size on Thor](../assets/figures/thor-working-set.png)

*Figure 1. Data that fits in the 32 MiB L2 cache moves 4-7 times faster than data in
DRAM. Large working sets reach 86-89% of the 273 GB/s specification.*

- **DRAM.** Working sets large enough to stay out of cache plateau at 234-241 GB/s for
  copy and 241-244 GB/s for triad, or 86-89% of the specification.
- **L2.** Working sets of 16-32 MiB, which only the L2 can hold, run at 1,059-1,244 GB/s
  for copy and 1,505-1,708 GB/s for triad, 4.4-7.1 times the DRAM rate. Sets of 8 MiB
  and below go higher, up to 2,166 GB/s, but the L1 caches can also serve some of that
  traffic, so they are not a clean L2 number.
- **The knee.** Bandwidth falls between 32 and 128 MiB: 64 MiB still runs at
  534-677 GB/s, and 128 MiB is already at the DRAM plateau. That matches the 32 MiB L2
  that CUDA reports in this power mode (24 MiB in the 70 W mode).

## 3. Compute throughput

| Precision | Sustained (n = 1,024-16,384) | Fraction of derived spec | Limited by |
|---|---|---|---|
| BF16 | 101-117 TFLOPS (111 at n = 8,192) | about 43% | Not the power limit at n = 8,192; cause still open |
| FP8 (e4m3) | 193-215 TFLOPS | about 40% | GPU and board over-current limits |

Sustained dense GEMM reaches well under half of the derived specification. The two
precisions fall short for different reasons. FP8 runs into the board's over-current
protection: its counters fire hundreds of times per second, and individual GEMMs swing
between about 180 and 300 TFLOPS. BF16 at n = 8,192 triggers no over-current events
and draws about 89 W on the GPU rail, so something other than power, either the library's
kernel choice or a lower per-SM rate than the specification implies, holds it at about
110 TFLOPS. In early runs, individual BF16 GEMMs at n = 4,096 reached about 170 TFLOPS
before the 100 W GPU limit pulled the sustained rate down to about 125. Those runs have
not been repeated yet.

## 4. The roofline

![Spec and measured rooflines for Thor](../assets/figures/thor-roofline.png)

*Figure 2. Measured, a BF16 kernel on Thor needs about 460 FLOP per byte from DRAM to
become compute-bound, half the roughly 950 the specification implies, because the
measured compute ceiling falls much further below spec than the bandwidth does.*

| Roof | Ridge point (FLOP per byte) |
|---|---|
| Specification: 273 GB/s, 259 TFLOPS BF16 | about 950 |
| Measured: DRAM 242 GB/s, BF16 111 TFLOPS | about 460 |
| Measured: DRAM, FP8 209 TFLOPS | about 860 |
| Measured: L2 1,606 GB/s, BF16 111 TFLOPS | about 70 |

The ridge points are easiest to read in tokens. A linear layer that applies one BF16
weight matrix to *T* tokens does 2*T* FLOPs for every 2 bytes of weight it reads, so its
arithmetic intensity is about *T* FLOP per byte when the weights dominate the traffic.
FP8 weights halve the bytes and double the intensity.

- **Batch-1 decoding** (*T* = 1) sits at about 1 FLOP per byte, so Thor's DRAM caps it at
  about 0.24 TFLOPS, roughly 0.2% of the measured BF16 ceiling. The time is set almost
  entirely by how fast the weights can be read.
- **Becoming compute-bound** from DRAM takes about 460 tokens sharing each weight read
  in BF16. Prefill of a long prompt or a large image can get there. A single robot
  control step usually cannot.
- **From L2** the ridge falls to about 70 tokens, but 32 MiB holds only a small layer
  or a slice of a model's weights.

## 5. Caveats

- All results are from one day, in one power mode, with one software stack. The
  70 W, 90 W and 120 W modes have not been measured yet.
- The BF16 spec figure is derived, so the 43% fraction depends on that derivation.
- GEMM ceilings were measured through PyTorch's default kernels. A different library
  (TensorRT, cuBLASLt with tuned kernels) may do better. That is the next thing to test.
- The bandwidth kernels are simple streaming loops. Real models mix access patterns, and
  measured model kernels will sit below these roofs.

## Data and code

- Raw results: [`bandwidth.csv`](https://github.com/themoddedcube/edge-inference-notes/blob/main/data/thor-roofline/bandwidth.csv),
  [`gemm.csv`](https://github.com/themoddedcube/edge-inference-notes/blob/main/data/thor-roofline/gemm.csv)
- Figures: [`make_figures.py`](https://github.com/themoddedcube/edge-inference-notes/blob/main/code/make_figures.py)
