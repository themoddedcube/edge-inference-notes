# Edge Inference Notes

Measurements of robot-model inference (vision-language-action and world models) on edge
hardware, starting with the NVIDIA Jetson AGX Thor.

## Introduction

Most published numbers for edge AI hardware are vendor peaks. This series measures what a
board actually delivers, then uses those measurements to explain where the time goes in
real robot models. Every number links to the script and raw data behind it.

The thread running through the notes: on an edge board, much of a robot model's work runs
at the speed its weights can be read from memory, not at the speed of its arithmetic. So a
useful question is how far a model's bytes can be cut before the robot notices, and each
series below asks that of one way of cutting them.

## Notes

<div class="notes-table" markdown>

| Section | Note | Summary |
|---|---|---|
| Baselines | [Thor's roofline, measured](baselines/thor-roofline.md) | DRAM and L2 bandwidth, GEMM throughput, and the ridge points they imply, against the spec |
| π0.5 at 4 bits | [Why round a robot model's numbers, and how to tell if it hurt](quantization/pi05-4bit-prologue.md) | Can π0.5 run with its weights and activations in 4 bits without the robot noticing? Three parts so far, a fourth in progress |
| Shrinking π0.5's action expert | [Why make a robot's brain smaller, and two ways to do it](compression/pi05-shrinking-expert-prologue.md) | Pruning layers or looping them: which keeps the robot succeeding, and what it costs. Parts 1 and 2 out |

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
