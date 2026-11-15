# Benchmarks

Current numbers against other architectures, on the development machine (RTX 5080). Every model
below is trained by backprop: the reference a rule with no backward pass is measured against
([architecture.md](architecture.md), The bar); no rule has run yet ([to-do.md](to-do.md), 1). Every
model is at equal parameters and at its best measured learning rate on its own recipe (the Lobe 16 x
1,024 bytes a step, the others 64 x 256 unless stated), Muon, one seed unless a range is given. Why
the numbers are what they are: [successes.md](successes.md), [failures.md](failures.md).

## Text

**enwik8**, bits a byte, reset / carried (independent 256-byte validation windows / the state
carried through the validation set). 2,500 steps:

| size | Lobe | conv transformer | RWKV-7 | Gated DeltaNet | Sparse Delta Memory |
|---|---|---|---|---|---|
| 0.1M (d 40) | 2.045 / 1.827 | 2.163 | 2.155 / 2.109 | 2.228 / 2.170 | 2.230 / 2.188 |
| 0.9M (d 128) | 1.714-1.716 / 1.518-1.520 (3 seeds) | 1.747 | 1.802 / 1.706 | 1.901 / 1.832 | |
| 12.9M (d 512) | 1.545 / 1.364 | 1.568 | 1.595 / 1.469 | 1.703 / 1.610 | |

10,000 steps:

| size | Lobe | conv transformer | RWKV-7 |
|---|---|---|---|
| 0.1M | 1.984 / 1.771 | 2.075 | |
| 0.9M | 1.621 / 1.432 | 1.645 | 1.673 / 1.560 |
| 12.9M | 1.427 / 1.253 | 1.436 | |

The plain transformer reads 1.895 at 0.9M and Transformer-XL (cache 256) 1.981 / 1.929, both under
AdamW.

**Code** (`--data code`: Python sources, 174M bytes of training files), bits a byte over the 603
validation files (10.6M bytes), each read whole from a fresh state; the conv transformer slides
half its 1,024-byte window at a time and trains at 16 x 1,024, its better recipe here (64 x 256:
1.118). Every model at its enwik8 rate, the conv transformer's two reading 1.013 and 1.017. 2,500
steps:

| size | Lobe | conv transformer | RWKV-7 | Gated DeltaNet |
|---|---|---|---|---|
| 0.9M | 0.887 | 1.013 | 1.160 | 1.268 |
| 12.9M | 0.774 | 0.855 | | |

By position in the file at 0.9M:

| bytes into the file | 256-1k | 1k-4k | 4k-8k | 8k-16k | 16k-32k | 32k on |
|---|---|---|---|---|---|---|
| Lobe | 1.075 | 0.919 | 0.878 | 0.856 | 0.867 | 0.872 |
| conv transformer | 1.123 | 1.011 | 0.998 | 0.989 | 1.003 | 1.016 |
| RWKV-7 | 1.228 | 1.167 | 1.155 | 1.139 | 1.141 | 1.170 |

**TinyStories**, 12.9M, bf16, equal time (about 8 minutes), the whole validation file in
1,024-byte windows:

| | steps | bits a byte |
|---|---|---|
| Lobe | 12,000 | 0.588 (0.554 carried) |
| Lobe without memories | | 0.612 (0.577 carried) |
| conv transformer | 11,400 | 0.609 |

**Parameter golf** (github.com/openai/parameter-golf): bits a byte on FineWeb's first 50,000
documents from a 16,000,000-byte artifact, here trained 10 minutes on the 5080 (the leaderboard: 10
minutes on 8 H100s, 26.6 times the budget):

| | steps | bits a byte, packed | artifact |
|---|---|---|---|
| the challenge's baseline transformer (17.1M, sp1024) at 131,072 tokens a step | 1,773 | 1.3797 | 14.74 MB |
| the same at its own 524,288 tokens | 518 | 1.4696 | 10.32 MB |
| Lobe on bytes (12.9M) | 15,000 | 1.4201 | 12.13 MB |
| Lobe on sp1024 (13.7M) | 14,499 | 1.3641 | 12.90 MB |
| Lobe on sp4096 (16.8M) | 16,884 | 1.3236 | 15.82 MB |
| Lobe on sp8192 (21.0M) | 15,322 | 1.3160 | 14.53 MB |
| the same with test-time training | | 1.3091 | |
| 60 minutes, sp8192, each document from a fresh state | 92,409 | 1.2305 | 15.98 MB |

## Images and agents

**MNIST** as 49 patches, 3 epochs, three paired seeds:

| model | parameters | test accuracy |
|---|---|---|
| transformer, bidirectional, mean of steps | 202k | 0.9805-0.9813 |
| Lobe, causal, last step | 203k | 0.9851-0.9876 |
| Lobe, dense squared slow code | 203k | 0.9862-0.9884 |
| Lobe, four product-keyed memories of 256 x 8 | 203k | 0.9866-0.9883 |

**Agents**, actor-critic, 256 environments. CartPole with the velocities hidden (steps survived of
200); a water maze whose hidden goal moves every episode (goals an episode):

| agent | parameters | CartPole | water maze |
|---|---|---|---|
| Lobe | 101-102k | 180.5-182.5 | 8.45-11.61 |
| LSTM | 67-69k | 180.5-183.4 | 5.37-5.63 |
| transformer | 101k | 180 | 4.99 |

## Structure

`lobe/structure.py`, d 64 and 2 layers, exact answers on what training never showed.

| exact on the unseen split | Lobe | transformer 107k / 164k | nearest neighbour | associative memory |
|---|---|---|---|---|
| combine, held-out pairs | 0.85-0.86 | 0.42 / 0.63 | 0.00 | 0.00 |
| rename, one hop | 0.98-0.99 | 1.00 / 1.00 | 1.00 | 0.95 |
| rename, two hops | 0.62-0.63 (0.96 with `st01`, 5 seeds of 6) | 0.20 / 0.20 | 0.17 | 0.16 |
| increment, 8 / 32 bits | 0.45-0.55 / 0.35-0.43 (means 0.53 / 0.45 with `chain2b`) | 0.44 / 0.27 | 0.31 / 0.10 | 0.04 / 0.01 |
| held-out rules, 8 / 32 bits | 0.57-0.60 / 0.33-0.38 | 0.59 / 0.13 | 0.43 / 0.18 | 0.41 / 0.20 |

Recall, n key-value pairs then every key again (512 and 1,024 pairs read by a model trained at 256):

| pairs | 16 | 64 | 256 | 512 | 1,024 |
|---|---|---|---|---|---|
| transformer | 1.000 | 0.001 | 0.001 | | |
| Lobe, 256 addresses | | | 1.000 | 0.902 | 0.520 |
| Lobe, 1,024 addresses | | | 1.000 | 0.999 | 0.989 |

Tracking a running count, trained at length 64, scored at 1,024:

| model | parity | mod 5 | S3 | mod 7 |
|---|---|---|---|---|
| transformer | 0.50 | 0.24-0.25 | 0.17 | |
| Lobe, 16 phase rings | 0.51-0.53 | 1.00 | 0.20 | |
| Lobe, 16 quaternion rings in 2I | 1.00 | 0.93-1.00 | 1.00 | 0.16 |
| Lobe, registers over F_3, F_5 and F_7 (`aff357`) | 1.00 | 1.00 | 1.00 | 1.00 |

Nesting (`nest`): the bracket type on top of a stack of two types, trained at length 64 and depth
8 or less, scored on the steps after a closer, 2 seeds:

| model | length 1,024, depth 8 | 256, depth 16 | 1,024, depth 16 |
|---|---|---|---|
| transformer | 0.30-0.46 | 0.78-0.79 | 0.34-0.52 |
| LSTM (67k parameters) | 0.98-0.99 | 0.95 | 0.91-0.93 |
| Lobe, no rings | 0.88 | 0.91-0.92 | 0.80-0.84 |
| Lobe, 16 phase rings | 0.89-0.95 | 0.90 | 0.84-0.86 |
| Lobe, 16 quaternion rings in 2I | 0.89-0.90 | 0.90-0.91 | 0.83 |
| Lobe, registers over F_3, F_5 and F_7 | 0.83-0.87 | 0.89-0.90 | 0.84 |
| Lobe, 16 Boolean registers | 0.87-0.90 | 0.91-0.92 | 0.84-0.85 |

## Step time

A training step with its optimizers, replayed as one CUDA graph, each model at its own shape:

| d (parameters) | Lobe | conv transformer | Gated DeltaNet | RWKV-7 | Sparse Delta Memory |
|---|---|---|---|---|---|
| 40 (0.1M) | 4.4 ms | 9.7 | 14.9 | 24.2 | 20.9 |
| 128 (0.9M) | 7.8 | 9.1 | 20.6 | 42.3 | 383 |
| 512 (12.9M) | 51.3 | 54.8 | 95.0 | 229 | |
| 512, bf16 | 39.3 | 35.3 | | | |

Gated DeltaNet, RWKV-7 and Sparse Delta Memory are this repository's plain-torch chunked solvers,
not their authors' kernels, so their times are an upper bound; models are compared at equal steps.
Eager, the 0.9M Lobe's step is 13.13 ms and the conv transformer's 10.34.

Decoding a byte a call on the carried state, the step one captured graph:

| | time | state a stream |
|---|---|---|
| the 0.9M candidate, batch 16 / 1 | 0.27 / 0.21 ms | 520.8 KiB fp32, 152.8 KiB int8 |
| the 12.9M TinyStories model, with sampling | 0.53 ms (3.96 ms on 4 CPU threads) | |
| an agent's step, 256 environments, d 64 | 0.188 ms (2.36 eager) | |
