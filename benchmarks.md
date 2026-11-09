# Benchmarks

Current numbers on the development machine (RTX 5080, 16 cores), 2026-11-08. Earlier
measurements are in git history.

**The training step at the candidate's shape.** The text candidate (four product-keyed memories
of 1,024 x 16 in layers 2-3, their reads gated by agreement, 828,142 parameters) at 16 x 1,024
bytes against the conv transformer at its own 64 x 256 (861,696), Muon and fused AdamW, the whole
step with the optimizers, median of seven interleaved rounds of 10:

| step | eager | forward and backward one CUDA graph |
|---|---|---|
| Lobe, 4 layers | 13.13 ms | 7.78 ms |
| the same without `agree` | 11.82 | 7.37 |
| the same as a sequential block (`seq`), against the parallel one in the same process | | 7.78 against 7.57 |
| Lobe, 6 layers (memories in the top two, equal parameters) | 16.53 | 9.09 |
| conv transformer | 10.34 | 9.07 |

At the Lobe's shape, 16 x 1,024 bytes, d 512 in bf16 (TinyStories, the whole step as `tasks text` reports it), the conv transformer's step is 41.3 ms against the Lobe's 39.3; at its own 64 x 256 it is 35.3. Its attention over 1,024-byte windows costs it 17%.

On FineWeb (parameter golf, design.md section 5) the same step is 39.27 ms on bytes and 41.39 ms on sp1024 tokens. On sp4096 (16.8M) it was 47.9 ms; profiled (CUDA time, eager, the optimizers included) it held Muon's Newton-Schulz in fp32/TF32 (5.4 ms), the embedding's backward as a one-hot fp32 product with TF32 off (a 16,384 x 4,096 one-hot, about 3 ms with its fill and casts), the cross-entropy through fp32 logits (about 3.5 ms) and 70 casts of the same fp32 inputs to bf16 (2.3 ms). Newton-Schulz in bf16, the embedding's backward as a sorted segment sum (prefix sums in fp64 along the contiguous axis: along the other, 5.6 ms), one cross-entropy kernel and a layer's input cast once: 40.27 ms graphed. The convolution channels-last as four shifted products (its transposes were 16 copies of 33 MB a step) and the latch's gates one kernel: 35.73. What remains: the products the model needs (about 22 ms), Muon 4.0 (100 GFLOP of Newton-Schulz, eight 512 x 2,264 matrices the most), the latch's scan 2.6. The challenge's baseline transformer (17.1M, sp1024, its own script with cuDNN and memory-efficient attention, as flash attention is not in this Windows build) takes 1,159 ms a step at its 524,288 tokens and 339 ms at 131,072, against 43.5 ms on 8 H100s.

The sequential block costs 2.8% of the graphed step at d 128 and 2.5% at d 512 (57.16 against 55.78
ms in one process; across processes the d 512 step varies by 8%, so compare within one). Its residual
add, LayerNorm and the convolution's term as separate kernels cost 6.9% and 3.8%; one compiled
kernel each way (`layer.mixed`) removes most of it. Median of seven interleaved rounds of 10, the
step with its optimizers.

bf16 autocast (`--amp`) at d 512, the sequential candidate's graphed forward and backward, median of
seven rounds of 10, one graph a process (several graphs in one process fault): 33.55 ms with the
dense squared slow code one fused kernel each way (`kernels.squared`: a GEMM with relu^2 as its
epilogue, c saved in bf16, and the backward's product with 2 sqrt(c) as its epilogue), 34.81 with
GEMM, the bf16 `relu2` kernel and GEMM, 41.1 with the activation in fp32 between bf16 products (as
autocast left it), 45.70 in fp32 with TF32. Each repeats to 0.02 ms across processes. The whole
step, as `tasks text` reports it: 39.3 ms against 51.3 in fp32; the conv transformer 35.3 against
54.8 (its graphed forward and backward 30.2-36.0 against 51.8-55.7 over three process pairs). The
quality is fp32's for both (design.md section 6). The fused kernel's tiles are fixed (128 x 128 x 32
forward, 64 x 128 x 64 backward, timed at this shape), so runs repeat; inductor's max-autotune
finds the same 0.6 ms a layer but picks its kernels by timing, and under the deterministic flag
falls back to cuBLAS (2.89 ms a layer against the eager 2.82). Its gradients match fp32 as closely
as the unfused bf16 path's (relative 0.017-0.022 against 0.018-0.023). fp32 runs keep cuBLAS and
`relu2`, bit for bit.

`relu2`'s backward writes dL/da to a new tensor rather than over a clone of dL/dy: the whole step
7.80 to 7.67 ms at d 128 and 52.9 to 51.3 at d 512, the same arithmetic.

Optional text `+lookahead`, five fast steps followed by a half average with the slow weights,
adds no forward or backward passes. In paired 2,500-step research loops at d 128, both ordinary
updates and Lookahead take 20.0-20.1 s, excluding validation and forward/backward capture.
At d 512 they take 133.66 and 133.70 s. These sequential runs show no material timing change,
not a speedup. Its one extra fp32 weight copy costs 3.16 MiB at 828,142 parameters and
49.10 MiB at 12,871,294. It adds no parameters or state to the served model.
Raw runs: `data/research-constraints/`. Quality and the rejected constraint rules: design.md section 6.

A graphed step takes its GPU time; eager, the Lobe step is bound by the CPU's launches (4.4 ms
to enqueue the forward and 7.0 the backward against 7.4 of GPU work), the transformer's by the
GPU. `tasks text` replays every training step as one CUDA graph (`tasks.Graphed`; with state
carried between steps, `GraphedCarry`, the state in fixed buffers): a 2,500-step candidate run
takes 0.5 min with its validations, and Gated DeltaNet's carried run at d 40 0.9 min, not 9.8. What took the
Lobe's GPU time from 11.06 to 7.40 ms: the product-keyed code fused (`pk_code`: each side's top 8,
the top 8 of their 64 sums, rectified and normalized, 0.09 ms a layer forward and backward, where
three `torch.topk` sorts took 0.65) and the squared rectifier fused (`relu2`, one kernel each way
for five; together 11.06 to 8.11), then the chunked sparse delta rule (1.55 ms to 0.73 for the
two memory layers). The compiled forward matches eager to 4e-5 with or without carried state.

| What | Time | Notes |
|---|---|---|
| sparse delta rule, forward and backward, 1,024 steps, N 1,024, 16 values, k 8 (`sparse_delta`), GPU time | 16 / 64 / 256 sequences 0.28 / 0.40 / 2.08 ms | with atomic adds in any order 0.23 / 0.34 / 1.83; the post kernel at 1 / 2 / 4 warps 0.11 / 0.16 / 0.25 ms at 64 |
| decoding one byte a call, carried, the candidate: fp32 / int8 F, the step replayed as one CUDA graph (`tasks.Actor`) | 0.266 / 0.274 ms at batch 16; 0.205 / 0.219 at 1 | eager 4.21 / 4.18 and 3.89 / 3.82 (this harness, a synchronize a call), 15-19 times longer; logits identical over 300 bytes; the graph reserves 18-44 MiB more; state 520.8 / 152.8 KiB a stream |
| the same, eager, 256 bytes a call | 3.86 / 3.78 ms at batch 16 | |
| a story decoded from a prompt (`tell`), the TinyStories candidate (12.9M, d 512): the step one graph, nucleus sampling and a sync a byte | 0.53 ms a byte (1,400 bytes/s streamed by `serve`); the prompt a byte a call, 10-15 ms | the prompt as one eager call recompiled `mixed` at each new length, 3-4 s; on the CPU (`--cpu`, eager, no compiler) 3.96 ms a byte at 4 threads, 4.28 at 8 |
| top k 28 of 448 over 64 x 256 rows (`top`, any N) | 0.122 ms; 16-bit 0.076 ms | `torch.topk` 0.456 ms |
| linear scan `lscan`, 64 x 256 x 128, forward and backward | 0.49 ms | |
| optimizer step, the text Lobe: Muon on 24 hidden matrices (3 shape batches), its step one CUDA graph | 0.61 ms (1.96 uncaptured) | fused AdamW on the other 43: 0.125 ms; AdamW on all, foreach 0.55, fused 0.16 |
| the candidate's step as kernel time, eager: forward / backward | 2.06 / 4.44 ms | the 30 hidden matrices' weight-gradient GEMMs 0.96 ms (24.7 GFLOP) |
| the slow compartment run on the 75% / 50% of tokens a router keeps (not kept, design.md section 6), graphed steps | d 128: 7.99 ms against 7.47; d 512 (16 x 1,024, 11.8M): 48.4 against 51.0; d 1,024 (46M): 158 / 140 against 169 | 5-17% of the step where the compartment is 72% of a layer's multiply-adds |
| the slow compartment's share of the sequential candidate's graphed step (its slow code 64 wide against 500 / 2,264, scaled to the width removed) | d 128: 6.45 against 8.25 ms, 25%; d 512: 29.5 against 56.3, 49% | median of 7 and 5 interleaved rounds of 10, the step with its optimizers; the ceiling of computing it at a share of bytes (design.md section 6) |
| quaternion prefix product, 64 x 256 x 8, forward and backward | 0.36 ms (Triton scan, closed-form gradient) | 13.65 ms as torch doubling steps |
| affine registers over F_p (`Affine`): 128 x 64, 16 over F_7, forward and backward | 2.58 ms | as p x p matrix products 14.79; 8 over F_3 / F_5 3.24 / 2.33 against 4.62 / 5.32; forward at 16 x 1,024, 16 over F_7, 1.14 against 23.54 |
| `structure` mod7, `lobe2-norings+aff7` / `+aff357`, one worker, one softmax over the p^2 maps | 30 / 43 s | as matrix products 67 / 77 s |
| `structure` recall256, `lobe2-text`, one worker | 1.6 min | 1.00 / 0.90 / 0.53 at 256 / 512 / 1,024 pairs |
| `structure` rename, `lobe2` x 2 seeds, 2 workers | 0.9 min | |

**The sparse delta rule** solves 16 steps at a time. Within a chunk, (I + diag(beta) A) delta =
diag(beta) (u - K F) with A_tj = k_t . h_j and the reads Q F + P delta with P_tj = q_t . h_j, both
from the index matches of the chunk's codes: a parallel kernel a chunk finds them and inverts I +
diag(beta) A by forward substitution. One program a sequence then walks the chunks: it gathers the
rows the chunk's keys and reads select, solves with two 16 x 16 products, and adds the writes
(atomic adds; in int8, each written row requantized once with every step's share, so a row repeated
in a chunk is written alike), loading the next chunk's inputs meanwhile. The backward walks F back
from F_T a chunk at a time with dL/dF carried, and a parallel kernel adds the gradients through the
matches. Every output and gradient agrees with a float64 recurrence to 1e-5 relative (mostly 1e-7)
in each mode, write vectors and value blocks included; the layer's kernel path matches its dense
path to 2e-7 and one call matches two carried ones to 2.4e-7. The step kernel it replaced took one
dependent L2 round trip a step (0.26 us forward, 0.5 backward): latency, not arithmetic, since four
values a program in place of sixteen gained 9% and sixteen times the sequences cost 2.4 times.
Chunks shorten that chain sixteenfold for about three times the arithmetic, so the chunked kernel
wins up to about one sequence an SM and ties at 256. Chunks of 32 read the same loss at 7.95 ms a
step against 7.47 (the solve grows as the chunk squared and the tiles spill), so 16 stays.
Scheduling writes by their dependencies instead (two writes with disjoint supports commute) cannot
shorten the chain: on the candidate's codes the longest dependent chain of writes through shared
addresses is 143 and 197 steps over 1,024 (layers 2 and 3), longer than 64 chunks. F carried is
updated in place, so a decoded byte touches only the rows its codes select: the int8 bank is no
longer converted whole each call, and the backward copies F only when the caller keeps it (no
carried training state at `--chunks 1`, so no copy). Runs repeat to the bit. The kernels' atomic
adds go in rank rounds: a slot's rank is the count of earlier steps in its chunk with a nonzero
value on the same unit (counted in the prep kernel from the chunk's match tiles), and round r adds
only rank-r slots, a barrier between rounds, so each row takes its adds in step order. Together
with the embedding's backward as a one-hot GEMM and Muon's Newton-Schulz compiled static, the
candidate's parameters after 300 steps are bit-identical across runs. The rounds cost the kernels
14-18% and the step nothing (7.38 ms graphed). Before, repeats of a seed differed as much as seeds
do (carried 1.531-1.534), and an agent's returns by a goal. The post kernel stays at one warp: its
tiles (16 x 8 x 16) fit one, and more only add synchronization. Over 12 seeds of the maze (uniform
product-keyed memories) the chunked kernel reads 5.81 (sd 1.15) against the step kernel's 6.30
(0.96), paired -0.50 +- 0.43, the last six seeds even (5.91 against 5.95).

What did not pay: the gathered rows saved for the backward (67 MB a layer, 160 us to read back
against walking F back); each match tile as one 3-D compare (twice the time of a loop over
slots); one warp a sequence in the backward (registers spill, 4.5 times slower); earlier, the
input projections fused into one GEMM (a weight copy a step and non-contiguous slices into `top`)
and a CUDA kernel with each lane owning one value column in shared memory (2.2 ms against the step
kernel's 0.42 without software-pipelined index loads; nvcc 12.8 on sm_120 faulted unless a
never-taken bounds check guarded the indices).

Earlier text-layer savings, at 64 x 256 (git history): the kernel for the chunked solve (16.9 to
12.5 ms), `top` for any N (the slow code at N 448 had fallen back to `torch.topk`, 12.0), the fast
compartment in two of four layers, 16-bit selection, and the slow code kept in place by its k-th
value (`kth`: `where(a >= kth, relu(a), 0)`, no indices, scatter or gather). Product keys for the
slow code step 134.5 ms at d 1,024 against the dense code's 182.3 and the transformer's 174.7, and
cost 0.05 bits at d 128 and 512.

Step time against width, four layers and 64 x 256 bytes, eager fp32 with TF32 and fused AdamW,
with the step-by-step kernel and unfused rectifier. The slow code is 4d wide. Five interleaved
rounds of 20, after pruning unused readouts. Dense squared saves memory but is about 3.5% slower
than sparse at these widths:

| d | parameters, Lobe / transformer | sparse Lobe | dense squared Lobe | transformer |
|---|---|---|---|---|
| 512 | 12.61M / 12.87M | 57.27 ms | 59.22 ms | 52.99 ms |
| 1,024 | 49.34M / 50.91M | 155.80 ms | 161.34 ms | 150.64 ms |

Peak extra allocations at d 1,024 are 5,234, 4,977 and 4,835 MiB respectively. Raw measurements
are in `data/research-nov7/`.

**Steps at the scaling points** (design.md section 5), graphed, as `tasks text` reports them: the
Lobe at 16 x 1,024 bytes, the others at 64 x 256. Gated DeltaNet, RWKV-7 and Sparse Delta Memory
are this repository's plain-torch chunked solvers, not their authors' kernels, so their times are
an upper bound; the models are compared at equal steps.

| d (parameters) | Lobe | conv transformer | Gated DeltaNet | RWKV-7 | Sparse Delta Memory |
|---|---|---|---|---|---|
| 40 (0.1M) | 4.4 ms | 9.7 | 14.9 | 24.2 | 20.9 |
| 128 (0.9M) | 7.8 | 9.1 | 20.6 | 42.3 | 383 (dense solve over 1,024 slots) |
| 512 (12.9M) | 51.3 | 54.8 | 95.0 | 229 | |
| 512, bf16 | 39.3 | 35.3 | | | |

Importance-sampled weight gradients (54% of tokens; not kept, code in git history) lengthen the d 512 step: the Lobe's
from 52.2 to 55.8 ms, the conv transformer's from 54.6 to 57.5. In the transformer's kernels the
weight-gradient GEMMs fall from 7.27 to 2.98 ms, while the tokens' norms (2.07 ms) and the gathers
(2.02) are full passes over the activations.

A captured step reserves what one eager step does: `Graphed` releases the warm-up's cached blocks
before capture, which the capture's private pool would otherwise double (RWKV-7 at d 512, batch
64: 10.1 GiB, about 20 without, past the card). Each process is capped at 85% of the card, since
past it Windows spills into system RAM rather than failing.

At d 1,024 the slow code's dense (B, T, 4d) tensor and the top k over 4,096 units lead. Under TF32
a sequence read in pieces of other lengths changes the GEMMs' rounding (1e-4), and a code's
selection can flip on it; in fp32 a stepwise read matches one call to 7e-7.

Forgotten use counts, warmed GPU calls, including their final state and scratch allocations:

| B, T, N_f, k | dense scan | event counts | dense peak scratch | event peak scratch |
|---|---|---|---|---|
| 64, 256, 256, 8 | 0.153 ms | 0.111 ms | 48 MiB | 0.75 MiB |
| 128, 768, 1,024, 8 | 6.00 ms | 0.159 ms | 1,152 MiB | 5.00 MiB |
| 4, 4,096, 4,096, 8 | 3.32 ms | 0.799 ms | 768 MiB | 0.75 MiB |

`counts` applies decay only when a unit is touched, then decays the final N_f values once.
Scratch is O(B N_f + B T k), not O(B T N_f). Maximum count error against the dense scan is
8e-6 in these cases.

The same capture serves text: the candidate decodes a byte in 0.27 ms a call at batch 16, against
4.2 eager (above), bit for bit. One actor step, 256 environments, d 64, two layers, median of ten interleaved rounds of 100:
eager 2.36 ms, `tasks.Actor` CUDA graph 0.188 ms, 12.5 times faster. The graph adds 36.8 MiB
of allocated tensors and 88 MiB of reserved device memory to 16.55 MiB of recurrent state for
the batch. This is an execution-cache tradeoff, not smaller model state. Input strides are
preserved for exact TF32 parity, and the captured step matches eager stepping exactly with F
updated in place. Episodes start eagerly, and graph kernels read updated weights. Quaternion and
Boolean-register configurations are captured too: their constant tables (2I, the rotation map,
the Boolean maps) are copied to the device once and cached (`layer.on`). At d 64, two layers, 256
environments, the shared-code layer with quaternion, Boolean or mixed (quaternion, Boolean and
affine) registers: 0.84-0.95 ms a captured step against 6.1-7.5 eager, outputs identical over 30
steps.
