# Edge Inference Notes

Measurements of robot-model inference (vision-language-action and world models) on edge
hardware, starting with the NVIDIA Jetson AGX Thor.

## Introduction

Most published numbers for edge AI hardware are vendor peaks. This series measures what a
board actually delivers, then uses those measurements to explain where the time goes in
real robot models. Every number links to the script and raw data behind it, and each post
says how far the evidence goes: a single day's run, or repeated and confirmed.

## Notes

<div class="notes-table" markdown>

| Section | Note | Summary |
|---|---|---|
| Baselines | [Thor's roofline, measured](baselines/thor-roofline.md) | DRAM and L2 bandwidth, GEMM throughput, and the ridge points they imply, against the spec |
| Quantization | [4-bit weights and π0.5: what LIBERO can and can't tell you](quantization/pi05-weight-quant.md) | Weight-only FP8, NVFP4 and INT4 on π0.5: no drop LIBERO can detect, and why that is a weaker claim than it sounds |

</div>

## Method

- Each measurement reports a median over at least 100 samples and the 1st-99th percentile
  range.
- Power mode, clocks and software versions are recorded with every result.
- Scripts are in [`code/`](https://github.com/themoddedcube/edge-inference-notes/tree/main/code)
  and raw data in [`data/`](https://github.com/themoddedcube/edge-inference-notes/tree/main/data).

## About

ECE undergrad @ UT Austin, class of 2028.

- **Intern**: Silicon Validation @ Qualcomm → Undergraduate Research Fellow @ Anthropic
- **Building**: Co-founder of Longhorn Silicon, UT Austin's first student-led silicon team, leading architecture for an LLM decode-attention accelerator
