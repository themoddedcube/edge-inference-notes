# Shrinking π0.5's action expert: why make a robot's brain smaller, and two ways to do it

!!! abstract "Series: Shrinking π0.5's action expert"
    **Prologue: why and how** ·
    [Part 1: sharing layers vs dropping them](pi05-loop-vs-prune.md) ·
    [Part 2: closing the gap to the full expert](pi05-looped-expert-part2.md) ·
    [Part 3: what looping costs on the Thor](pi05-looped-expert-thor-cost.md)

## Why shrink a robot's model at all

A robot that acts on its own cannot wait on a data center. It has to react within a fraction of a second, keep
working when the network drops, and run on a battery from a computer that fits inside it. That is why robot
models are increasingly run on the robot itself, on boards like NVIDIA's Jetson Thor. The difficulty is that the
models keep growing. π0.5, a widely used open robot policy, pairs a 3-billion-parameter vision-language model
(VLM) with an action expert of about 300 million parameters that turns what the VLM sees into motor commands.

The action expert matters more than its size suggests. π0.5 produces actions by denoising: it starts from random
noise and refines it into a chunk of robot motions over 10 steps, running the whole expert at every step. So for
every chunk of actions the robot takes, the expert's weights are read from memory 10 times, while the VLM's are
read once. On a board like the Thor, reading weights is often slower than doing the arithmetic on them: our
[roofline measurements](../baselines/thor-roofline.md) found that layers working on only a few tokens at a time
are limited by memory bandwidth, not compute. An action expert with fewer weights reads fewer bytes at every one
of those 10 steps. That makes it a natural thing to shrink, whether the goal is a faster control loop, a
cheaper board or a longer battery life.

## Two ways to shrink it

The obvious way is pruning: keep a few of the expert's 18 layers and drop the rest. That cuts both the weights
and the work, but it also cuts depth, and depth is where a network builds up what it computes.

The other way is looping, also called weight sharing: keep a few blocks and run each of them several times. The
expert stays 18 passes deep, but those passes reuse a fraction of the weights. The idea is old in language
models, from the [Universal Transformer](https://arxiv.org/abs/1807.03819) to recent
[recursive transformers](https://arxiv.org/abs/2410.20672) that loop a few layers, but we know of no
one who has looped a robot's action expert. It has a clear cost: looping saves weights, not arithmetic. Whether
that trade is worth making depends on whether the looped expert still acts as well as the original, and on how
much its extra arithmetic costs on real hardware.

<figure markdown>
  ![The passes each expert design makes per denoising step, coloured by which stored weights each pass uses](../assets/figures/pi05-expert-designs.svg)
  <figcaption>Figure 1. Pruning keeps 3 of the 18 layers and makes 3 passes. Looping keeps 3 blocks and runs each
  6 times, so it stores as little as pruning but stays 18 passes deep.</figcaption>
</figure>

This series takes those questions in order:

1. At the same size, does looping beat pruning? ([Part 1](pi05-loop-vs-prune.md))
2. Can a looped expert match the original? ([Part 2](pi05-looped-expert-part2.md))
3. Does it actually run faster on the Thor once its extra arithmetic is counted? ([Part 3](pi05-looped-expert-thor-cost.md))

## What is coming

Each part reports one experiment, written down before it ran and checked by an independent review before it is
published. Everything runs on one π0.5 checkpoint in the LIBERO robot simulator, with every episode's result and
the code to reproduce it published alongside. [Part 1](pi05-loop-vs-prune.md) builds both designs at one sixth of
the expert's weights and asks which one keeps the robot succeeding.
