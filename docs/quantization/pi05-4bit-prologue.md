# π0.5 at 4 bits: why round a robot model's numbers, and how to tell if it hurt

!!! abstract "Series: π0.5 at 4 bits"
    **Prologue: why and how** · [Part 1: 4-bit weights](pi05-weight-quant.md) ·
    [Part 2: activations and harder tasks](pi05-w4a4-harder-tasks.md) ·
    [Part 3: 4-bit error vs the model's own noise](pi05-action-noise.md) ·
    [Part 4: NVFP4 or MXFP4 on 1,200 perturbed tasks](pi05-nvfp4-vs-mxfp4.md)

## Why fewer bits

A robot model that runs on the robot has to fit the robot's computer, in memory and in time. π0.5, a widely used
open robot policy, has about 2.8 billion parameters in its linear layers. Stored in BF16, 16 bits each, those
weights alone take about 5 GiB. On an edge board that size is also time: a layer that works on only a few tokens
at once, as π0.5's action expert does, runs at the speed its weights can be read from memory, not at the speed of
its arithmetic ([Thor's roofline](../baselines/thor-roofline.md)).

Storing each number in 4 bits instead of 16 reads a quarter of the bytes. Newer chips, including the Blackwell
GPU in NVIDIA's Jetson Thor, also do arithmetic directly on 4-bit floating-point numbers. The catch is precision:
a 4-bit number can take only 16 values, so every weight and every intermediate result is rounded hard. Whether a
robot still does its job after that rounding is the question this series asks.

## What "4 bits" means

A 4-bit format cannot cover the range of a layer's numbers by itself, so numbers are stored in small blocks that
share one scale factor. The formats differ in block size and in how precise that scale is:

| Format | Values | Block | Scale per block |
|---|---|---|---|
| NVFP4 | 4-bit float (E2M1) | 16 | 8-bit float (E4M3), plus one per tensor |
| MXFP4 | 4-bit float (E2M1) | 32 | power of two |
| INT4 | 4-bit integer | 128 | BF16 |

Rounding only the weights saves memory and bandwidth. Rounding the activations as well, the numbers flowing
between layers, is what lets the arithmetic itself run at 4 bits, and it is harder, because activations change
with every input and can contain rare, very large values.

## How to tell if the robot noticed

The direct test is to run the robot and count successes. In simulation that is cheap, but it has a blind spot:
on LIBERO, the benchmark most robot policies report, π0.5 already succeeds about 97% of the time, so a small loss
hides inside the run-to-run noise. The series therefore looks three ways: success on LIBERO, success on harder
tasks where π0.5 fails more often, and, offline, how far 4-bit moves the robot's actions compared with how far
π0.5's own random sampling moves them.

## The series

1. [Part 1: 4-bit weights](pi05-weight-quant.md). Weights alone in FP8, NVFP4 or INT4: no drop LIBERO can detect,
   and why that is a weaker claim than it sounds.
2. [Part 2: activations and harder tasks](pi05-w4a4-harder-tasks.md). Weights and activations at 4 bits, on
   LIBERO and 14 harder tasks: no format distinguishable from BF16.
3. [Part 3: 4-bit error vs the model's own noise](pi05-action-noise.md). 4-bit moves the executed arm actions
   about half as far as π0.5's own sampling noise.
4. [Part 4](pi05-nvfp4-vs-mxfp4.md): NVFP4 or MXFP4, compared across 1,200 perturbed versions of LIBERO's tasks.

Everything runs on one π0.5 checkpoint, in simulation, with the 4-bit formats simulated in software. Every
result links to the episode logs and the code that produced it.
