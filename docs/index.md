# Edge Inference Notes

Measurements of robot-model inference (vision-language-action and world models) on edge
hardware, starting with the NVIDIA Jetson AGX Thor.

## Introduction

Most published numbers for edge AI hardware are vendor peaks. This series measures what a
board actually delivers, then uses those measurements to explain where the time goes in
real robot models. Every number links to the script and raw data behind it, and each post
says how far the evidence goes: a single day's run, or repeated and confirmed.

The thread running through the notes: on an edge board, much of a robot model's work runs
at the speed its weights can be read from memory, not at the speed of its arithmetic. So a
useful question is how far a model's bytes can be cut before the robot notices, and each
series below asks that of one way of cutting them.

## Notes

<div class="notes-table" markdown>

| Section | Note | Summary |
|---|---|---|
| Baselines | [Thor's roofline, measured](baselines/thor-roofline.md) | DRAM and L2 bandwidth, GEMM throughput, and the ridge points they imply, against the spec |
| π0.5 at 4 bits, part 1 | [4-bit weights and π0.5: what LIBERO can and can't tell you](quantization/pi05-weight-quant.md) | Weight-only FP8, NVFP4 and INT4 on π0.5: no drop LIBERO can detect, and why that is a weaker claim than it sounds |
| π0.5 at 4 bits, part 2 | [Activations too, and tasks it can fail](quantization/pi05-w4a4-harder-tasks.md) | Weights and activations at 4 bits, on LIBERO and 14 harder tasks: no format distinguishable from BF16 |
| π0.5 at 4 bits, part 3 | [Its own noise is bigger than 4-bit's error](quantization/pi05-action-noise.md) | 4-bit moves the executed arm actions about half as far as π0.5's own sampling noise; which format to use is still open |
| Shrinking π0.5's action expert, prologue | [Why make a robot's brain smaller, and two ways to do it](compression/pi05-shrinking-expert-prologue.md) | Why the action expert is the part worth shrinking on a robot's own computer, and the trade between pruning and looping |
| Shrinking π0.5's action expert, part 1 | [At equal size, sharing layers beat dropping them](compression/pi05-loop-vs-prune.md) | A looped and a pruned expert with the same weights: looping succeeds more often, mainly because pruning breaks on specific tasks |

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
