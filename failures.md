# Failures

What was tried and not kept: the result, then why, with the measurement that checks the reason. A
reason not yet checked is marked as a hypothesis with the check that would decide it. How the layer
works now: [architecture.md](architecture.md). What worked: [successes.md](successes.md). What is
next: [to-do.md](to-do.md).

Text is enwik8 in bits a byte, written reset / carried: independent 256-byte validation windows /
the state carried through the validation set. 2,500 steps and one seed unless stated; seeds differ
by about 0.002. Results are against the layer of their day, so compare each number with the
baseline beside it, not across entries. Code for a failed part is not in the repository; it is in
git history.

## What the failures have in common

- Changes that began from "this should help", with no measured pathology behind them, were flat
  (write gates, NorMuon, consolidation, Gated DeltaNet-2's gates).
- The memory's interface is not its limit. Its useful similarity and its noise are two ends of one
  statistic (how many addresses a pair shares), so bounding, organizing or sparing collisions
  removes the wrong end, and nothing known at a write or a read says whether it will harm.
- A part's gradient into the shared stream is a cost charged to every layer below, paid only when
  it carries signal (the dense key, the straight-through code on text).
- An exact helper is mixed after the network, never fed to it: fed in, it starves the slow weights
  of what it makes easy.
- A part that cannot help, read at full weight from the start, lends its random state to an inexact
  fit. Started nearly unread, it is read only once its state pays.
- A discrete choice fails where the gradient has no direction toward the right one (turning frames,
  PSL(2, F_29)'s shears, mod 35).
- The training recipe is near its optimum: the loss is flat in each rate within a factor of two,
  and every cost is priced in steps (5% of the step buys about 0.004 bits; depth, clocks and routers
  all buy less).
- The lead narrows with size and steps, and no fixed size, rate or teacher has explained it.

## Without a backward pass

Measured before the rules of rules.py, with backprop inside each layer or after training: what they
start from.

- **Credit without chaining** (each layer learns from the top stream's error alone, a broadcast
  teacher): costs 0.2 bits on both models. A lower layer's true credit runs through the layers above:
  the cosine between the top error and the true error at layers 0-2 is 0.16, 0.25 and 0.44. A
  teacher fitted to supply the missing transformation reaches 0.18, 0.28 and 0.44: it is the upper
  layers' per-token Jacobian, which no map of activations recovers. Cheap steps on a teacher's
  credit with randomized exact corrections cannot pay either: each layer's own backward remains
  (4.44 of 6.50 ms of the step).
- **A compartment that learns after training with no backward pass** (a gated linear network's
  form: on the frozen model each byte's logits become z' = z + sum_i v_i B_i over the 64 active
  units i of the eight memories' codes, B a 256-wide row a unit, moved by the convex loss's gradient
  of the byte just scored). On 1M carried validation bytes against score-first test-time training
  by backprop:

  | model | compartment | test-time training |
  |---|---|---|
  | 0.9M, 2,500 steps (1.5180) | -0.0068 | -0.0055 |
  | 0.9M, 10,000 steps (1.4322) | -0.0053 | -0.0062 |
  | 12.9M, 10,000 steps (1.2528) | -0.0028 | -0.0076 |

  It matches backprop on the small model and fades with steps and size, where backprop's gain
  grows, at 2.1M values of state a stream. The gain is even across a stream's quarters, so it holds
  recent context, not the stream; keyed by layer 2's codes alone it keeps most of it at 0.9M
  (-0.0046 against -0.0053 at one rate), by layer 3's or by one memory's it gains nothing or costs
  bits; a learned gain on the logits is worth 0.0014 alone. Hypothesis: it is a second fast memory
  with logits for values, and holds what the model's own memories hold better as they grow; the
  check is its gain with their reads zeroed.
- **Dynamics from moments** (observable operators, no temporal backprop): recovers a 4-state hidden
  Markov source at the true rank and fails off it; on enwik8 4.46-5.43 bits a byte, worse than its
  own bigram's 3.85. Text's predictive rank outgrows what the moments condition.

## The layer

Against the layer of the day, 1.801/1.636 unless a baseline is given:

- **A homeostatic threshold** holding each fast unit near k/N of steps: costs 0.024 without a latch
  (it forbids the latch the trained code builds) and adds nothing with one.
- **A dense rectified slow code** (no square): 0.007 worse on two seeds, 1.2 ms faster.
- **Sparse squared features**: 1.6235 carried against dense squared's 1.6280 on one seed, inside the
  seeds' spread; the dense form drops the selection work, and sparse squared hurts the rule tests.
  Squared fast keys: 1.6296, no gain.
- **A narrower dense squared code**: 224 wide costs 0.043 carried, 384 wide reads 1.631, the sparse
  baseline's loss at 8% fewer parameters. The full width stays.
- **Product keys for the slow code** (729 units scored from two halves of 27): 1.691; at d 512, 3,600
  units against 2,048 dense read 1.517 against 1.466. It is 26% faster than the transformer at d
  1,024 and costs 0.05 bits at d 128 and 512.
- **The slow code less its (k+1)-th value** (APL's inhibition as subtraction): 2.062, training goes
  backward.
- **1,024 fast units 32 values wide** at equal state: 1.790 reset.
- **Signed fast keys** (the k largest in magnitude): 1.647 carried. They help recall in capacity
  (1.00) and cost rename's two hops (0.54-0.56).
- **A latch divided by its gates' mass** (an average from the first step): 1.645. The cold start is
  not the latch's cost.
- **Reading F before the write**: rename falls to 0.55-0.58. **W_m tied to W_u^T**: rename 0.44-0.51.
- **No weight decay on biases and norms**: 1.635 (the transformer 1.897). The gate biases' time
  constants decay under it; the loss does not mind at 2,500 steps.
- **Training streams**: 32 consecutive chunks a stream 1.782 reset; streams that jump elsewhere at a
  chunk with chance 0.25 read 1.686 carried (unrelated text then costs the memory 0.059 bits, not
  0.089); 512-byte gradient spans at half the batch 1.628 carried, 1.809 reset.
- **Rings on text**: 0.07-0.1 bits worse, so text runs without them. Phase rings (one angle a ring)
  drift, and rounding them to whole steps stops them learning.
- **A dihedral ring** (an orientation sign and an integer phase modulo 210, no element table, 12,320
  fewer parameters than 2I at 16 rings): 1.00 on modulo 5 but 0.997 parity, 0.989 S3 and 0.988 modulo
  7 at length 1,024, where 2I and the affine registers are exact.

## Training

- **NorMuon** (each output unit's update divided by its running root-mean-square): the Lobe
  1.753/1.590 against Muon's 1.751/1.589, no model moved. Why: the imbalance it corrects does not
  accumulate. Under Muon the rarest tenth of fast units get 0.56-0.58 of the commonest tenth's update
  norm a step, but travel 0.82-0.94 of their distance from initialization over the run, and carry 3%
  of the reads either way.
- **More momentum in Muon.** Nesterov 0.95 reads 1.714/1.518; plain 0.95 1.721/1.526, Nesterov 0.98
  1.735/1.543, plain 0.98 1.742/1.548, in the order of the weight each puts on the step's own
  gradient. At 10,000 steps 0.98 reads 1.640/1.454 against 1.621/1.432. The per-batch gradient is
  about 89% noise, yet averaging more of it loses: the update pays for being current.
- **Muon on the expansions alone** gives the Lobe a third of Muon's gain (1.770/1.608); the
  expansions' input less a running mean costs 0.05-0.08. The mean direction is used, not wasted.

## The memory

- **Product keys at 256 addresses**: worse per unit (1.775/1.613 with the freed parameters spent on
  the slow code); the keys overlap past reads more (1.36 and 1.64 against 1.29 and 1.52).
- **Values narrower than 16 or fewer active units**: 4,096 x 8 carried falls back to 1.582; four
  active units of 256 or 1,024 read 1.595 and 1.581. A write gate adds 0.005 at 32 values and
  nothing at 16.
- **Other memory counts** at equal parameters: 4 x 512 x 16 1.758/1.554 (each memory needs 1,024
  addresses); 8 x 1,024 x 16 1.755/1.530 (their key projections are paid in slow code and reset);
  half the values cost 0.013-0.024 carried.
- **A rule that drops harmful writes.** Half the writes do net harm, but a linear score of everything
  known at write time finds them at AUC 0.53 (held-out R^2 0.013-0.016); dropping the quarter it
  calls worst would save 0.005 bits a write of an oracle's 0.043.
- **Longer spans teaching writes to last**: refuted (successes.md, gradient spans): the memory's
  window does not extend (gain 0.177, 0.201, 0.207 by chunks 1, 2-8, 8-32).
- **Moving the latch's long channels.** Width moved from layer 0 to layer 3 at equal parameters reads
  1.710-1.715/1.514-1.520, inside the seeds: training moves long integration between layers rather
  than lacking it. Layer 3's gate bias decayed toward its log-uniform start: 1.716/1.520.
- **Growth by OWM's protected-edit signal** (grow when sum_a k_a^2 / n_a passes a threshold): it fires
  at every 1,024-byte call until the cap. On text a code is always full, so growth is a budget, not
  a moment. Growing 64 times reads 1.5341 against 16 times' 1.5278: a context's neighbours fall on
  other sides of the planes, so what similar contexts shared is split among children.
- **More memories once keys are cheap** saturate: eight of 1,024 x 8 match four of 1,024 x 16
  (1.736/1.529); eight of 1,024 x 16 1.738/1.523, sixteen of 1,024 x 8 1.745/1.527, eight of 2,048 x
  16 1.737/1.518. Values keep paying about 0.005 a doubling past twice. At 12.9M sixteen of 1,024 x
  16 (an outside review's) read 1.548/1.358 against 1.545/1.364 at 36.4 ms a step against 32.7, and
  1.559/1.368 at equal time. On code they gain (successes.md).
- **A trimmed mean across sixteen memories** in place of `agree` (the 4 largest and 4 smallest
  dropped a coordinate; a count sketch's read): 1.551/1.361 against 1.548/1.358 at 4.5 times the
  step. The memories' outputs are parts of a sum, not repeated estimates of one vector (mean pairwise
  cosine 0.02 with 16 memories, 0.06-0.09 with 4), so the trim finds no outlier and removes 38-42% of
  the sum.
- **Under four memories**, one seed each against 1.736/1.530: memories in layers 1-3 1.753/1.537;
  four active units 1.745/1.534; the write gate 1.744/1.527; the latch 64 wide 1.743/1.532; the
  memory storing what the slow compartment's last output did not predict 1.747/1.535; the head tied
  to the byte embedding 1.765/1.560; no convolution 1.794/1.581.
- **State allotted unevenly between layers 2 and 3** (four splits at equal state and parameters):
  1.740-1.747/1.564-1.572, inside the even split's seeds. Layer 2's associations already outlive its
  chunk, so more of its state has little to fix.
- **One bank shared by layers 2 and 3** (2,048 x 16 memories): 1.724/1.530; the layers collide in it
  (each layer's writes kept to itself reads 1.5275 against 1.5303).
- **int4 at twice the addresses**: 1.5320 carried against int8's 1.5316; the rounding costs what the
  addresses gain.
- **The next byte's embedding as the value**, no value map: 1.723/1.532. Each byte's mean value
  already explains 69% and 50% of the stored values.
- **A code keeping only the addresses that hold a share p of its energy** (Lufkin 2026): the trained
  code's energy is near-flat over its 8, so p 0.8 keeps 6.9 and changes nothing; p 0.6 costs 0.001.
- **A gate within a memory by how far its addresses corroborate one another.** The top tenth of
  reads by corroboration carry 0.031 bits each, but low corroboration does not mark harm (harmful
  share 0.50-0.51), it ranks harmful reads no better than the read's size or `agree` (AUC 0.51-0.54),
  and zeroing the lowest fifth would cost bits. It marks the useful reads, which the gates already
  scale.
- **A write vector that spares recent queries** (v . k = 1 against a sketch of recent reads): a
  sketch of 4 or 16 reads would hold 0.9% or 3.6% of the harm, and for the harmful pairs, which share
  one address, the protection is diagonal, which is the forgotten counts' write vector: null on text
  at every horizon (`forget` 0.99: 1.722/1.532; 0.998: 1.725/1.535).
- **Addresses as an error-correcting code** (Reed-Solomon over F_127, distinct codes sharing at most
  one address): 1.751/1.575. Its trained codes share one address or all eight: the bound removed the
  graded similarity and kept the collisions, and its memories are worth 0.148 against 0.174.
- **Addresses as pairs of primitives** (4 of 45 primitives, their 6 pairs of 990 rows): worse on
  three seeds by 0.005-0.007 reset. The compatible share of overlap rises (0.282 against 0.257) and
  the memories are worth no more, so interference is not the cost. Hypothesis: one set of 45 scores
  is a coarser view than two sides of 32; the check is the pair code over the product key's own two
  sides.
- **Values that are the keys' latent** (each memory stores the rank-16 projection its addresses come
  from, so a read could key a second read): worse on three seeds by 0.002-0.009. A read sums the
  latents its eight addresses stored, and a sum of latents is no latent (a read's code holds 6-9% of
  the next step's addresses); the second read was not built.
- **Values in turning frames** (F = P M with P a running product of input-driven rotations):
  1.743/1.567 as phases, 1.861/1.813 as quaternions. The controller leaves the identity (layer 3's
  phases turn a median 202 rad over 256 bytes) and the memory is then worth 0.001: a value read back
  turned by every rotation since its write is noise unless the data turned alike, and text has no
  frame.
- **A first write larger than later ones** (a recursive-least-squares gain: a write's rate times G =
  (1 + lambda) s / (lambda + s), s = sum_i k_i^2 / n_i over its addresses' forgotten use counts). The
  probe passed: an address's innovation at its first revisit correlates +0.34 and +0.40 with its
  first write's (layers 2 and 3; +0.33 and +0.35 at 12.9M), so a write leaves error behind. Trained
  it gains nothing: lambda 1 reads 1.722/1.550 with the counts forgotten at 0.1% a step and
  1.715/1.520 at 1%, lambda 0.3 1.717/1.533, against 1.716/1.520 through the same code; lambda
  learned a memory from 0.5 falls to 0.04-0.11, where G is near 1, and reads 1.712/1.519. A
  revisit's innovation is still 0.78 and 0.89 of a first visit's size, so later writes are not
  refinements of a settled value, and layer 2's correlation turns to -0.21 past ten visits at the
  rate it learned (0.60). The carried cost at slow forgetting is counts that outgrow training's
  1,024 bytes. On the structure tests (lambda 1, 3 seeds, against lambda 0 through the same code)
  it costs: rename's two hops 0.605-0.615 against 0.616-0.627, recall at 256 / 512 pairs 0.83-0.84 /
  0.48-0.49 against 0.90-0.92 / 0.55-0.57. Hypothesis: those learners' write vector already divides
  by the use counts, so the gain shrinks a reused address's write twice, below the exact write
  recall needs; the check is the gain with the counts' write vector off.
- **A write rate apart from the erase rate** (`wgate`): 0.005 carried better on the earlier layer,
  nothing once values are 16 wide. One ratio a step saturates near its bound and is a gain W_m
  absorbs; the earlier gain was which channels a step writes.
- **Recall on text** (a second compartment keyed by a query): costs 0.1 bits.
- **Transformer-XL trained on consecutive chunks** reads worse than the transformer on random
  windows (1.981/1.929 against 1.895).
- **Exact predictors mixed after the network**, each by its own confidence. A stack over brackets and
  tags decides only a closer's type, which costs the Lobe 0.00015 bits a byte: enwik8's nesting is
  shallow, and a closer's cost is when it comes. A corpus n-gram (orders 1-24 over the training set)
  saves 0.142 at 0.9M and 0.031 at 12.9M: knowledge the weights absorb with size, held in a 90M-byte
  table. PAQ's match model saves 0.019 and 0.009, two thirds from repeats 1k-16k back. As an input
  the match model gains 0.020 carried and costs 0.031 reset; removed at evaluation that model is
  0.045 worse than one trained without it, its memory worth the same: the input starved the slow
  weights of the repeats it made easy. All three are lookups over the context; not built.

## Training recipe

- **State carried across optimizer steps**: two chunks a stream cost 0.011 reset against fresh
  windows (four: 1.746/1.530). 512 x 32 trades reset for carried (1.710/1.532 against 1.714/1.518):
  its reset gain is a window's first 64 bytes, from twice the stream starts a step. Half the batch
  continuing the other half's streams (staggered carry): 1.714/1.523.
- **Depth at equal parameters**: six layers 1.719-1.721/1.522-1.525 at an 18.5% longer step, eight
  1.721/1.524 at 36% longer. Steps beat depth (successes.md).
- **The baselines on the Lobe's recipe**: at 1,024-byte spans the conv transformer reads 1.805 and
  Gated DeltaNet 1.926/1.850, so each keeps its own best, 64 x 256.
- **Recipe values retried** against 1.744/1.552: rate 6e-3 1.753/1.562; weight decay 0 1.751/1.561
  (0.1 as 0.05); spans past 1,024 keep carried and cost reset (2,048 x 8: 1.760; below 16 sequences
  a batch the slow weights see too little variety); the convolution 8 wide 1.747/1.557; beta up to 2
  1.742/1.550, inside the noise; Muon on the byte embedding and head 1.745/1.552.
- **The front end**: the fast key through its own convolution 1.748/1.556; a convolution on the
  write-back 1.743/1.553; the convolution gated by the input 1.741/1.548, a small gain that does not
  stack with several memories. The width-4 convolution is the largest single part (0.38 bits
  without it) and the latch already supplies the rest of what local mixing gives.
- **More active units**: 16 of 2,048 in one memory 1.745/1.548, 32 no better, and 16 does not stack
  with several memories.
- **A write rate that sees the memory's error** (two passes, the error from the first): 1.745/1.554.
  The learned weight on log |u - F k| is positive (0.11, 0.16), so the memory writes harder when
  surprised, but weakly. Hypothesis: the input already predicts most of what the error would tell
  the rate; the check is how much of log |u - F k| a linear map of x explains.

## The block

- **The cascade completed** (the latch first, the memories reading LN(h + its output), then the slow
  code): 1.7128-1.7153/1.5183-1.5205 on three seeds against 1.7137-1.7160/1.5181-1.5204. The latch's
  output moves 36-42% of the memories' addresses, yet neither their compatible overlap (0.255
  against 0.257) nor their worth (0.142/0.299 against 0.141/0.299) changes: different addresses, no
  better. Hypothesis: the latch, a local mixer of about 4 steps, gives the keys nothing the
  convolution's 4 bytes have not; the check is the cascade with the convolution's term taken off the
  memories' input.
- **A pass-invariant key**: on a passage repeated 1,024 bytes on, layer 3 keeps 0.920 of its pass-1
  addresses; keyed as if layer 2 had read as on pass 1 the repeat reads 1.1533 against 1.1676, so it
  is worth at most 0.014 on exact repeats.
- **Memories in layers 1-3 under the sequential block**: neutral (1.719/1.522; 12.9M 1.546/1.362).
- **A content-selected local mixer for a window's first 8 bytes** (16 bytes, 4 heads): 1.729/1.532;
  the 16-wide convolution it needs alone 1.726/1.530. The deficit there is 0.001 of the mean.

## Scaling

The lead narrows with size; none of these explains or stops it at 12.9M (parallel block,
1.553/1.373, one seed each):

- **Fixed sizes**: four times the addresses 1.551/1.365; four times the values at equal parameters
  1.578/1.392; keys through rank 64 1.572/1.378. The memory is worth a little less there (every read
  zeroed 0.117/0.248 against 0.137/0.293 at 0.9M).
- **Rates by part.** Muon's update scale leaves the fixed-width maps moving their outputs less at d
  512 (the product-key maps 0.53 times, the fast output map 0.64). Each update rescaled by the
  spectral condition restores them and reads 1.554/1.373, the opposite rescaling 1.555/1.374: the
  loss is flat in these rates within a factor of two either way. Key-map updates scaled to a quarter
  at 0.9M: 1.715/1.521 against 1.713-1.716/1.519-1.520; frozen from step 250 they cost 0.006/0.010,
  so they still learn from a gradient that repeats on 1-2% of its energy.
- **Importance-sampled weight gradients** (the exact token-mean term kept, the residual sampled at
  54% of tokens): cost 0.054-0.059 at 12.9M and lengthen the step (52.2 to 55.8 ms: the GEMMs it
  thins fall from 7.27 to 2.98 ms, but the tokens' norms and gathers are full passes over the
  activations). The mean term is not the lever (22% of the gradient's energy trained, 66% at
  initialization), and the GEMMs are 13% of the step. Hypothesis: Muon's orthogonalization promotes
  the sampling noise in the gradient's small singular directions to full-size steps (its update
  from a sampled gradient has cosine 0.72-0.87 with the exact one); the check is the same sampling
  under AdamW.

## Other text

- **TinyStories at 6e-3**: validation rose from 0.912 at step 500 to 1.069 at 1,000 before
  recovering; a rate held near its peak for 1,000 steps destabilizes the Lobe where 2,500-step runs
  leave the peak sooner. Best of three rates is 3e-3 (0.696 against 0.701 and 0.723). A later run
  did not repeat the rise (0.904, 0.819), but its gradient norm spikes fourfold at steps 900 and
  1,500 where 3e-3's does not.
- **Parameter golf, null or worse** (sp4096, 10 minutes, against 1.3236-1.3267 unless stated):
  training windows of 2,048 tokens (1.3642 against 1.3641 on sp1024; hypothesis: the memory's reach
  is bounded by its capacity, not the span it trains on, the check loss by distance in a long
  carried stream for both); six layers at equal parameters 1.3334 (equal per step, each step 15%
  longer); training carried over 4 chunks +0.007 carried and +0.013 reset (hypothesis: consecutive
  chunks of the same streams correlate the steps' gradients, the check 4 chunks at 4 times the
  streams); 2,048 addresses a memory +0.006;
  twice the batch doubles the step; Polar Express's Newton-Schulz coefficients 1.3172 against 1.3160.
  On bytes the Lobe trails the challenge's transformer on sp1024 by 0.040; on the same tokens it
  leads by 0.016.
- **Direct weight edits** on the hour model, chosen on a dev set never trained on. Of 25 scalar edits
  (the head's temperature, each part's read gain, each convolution's curvature, gate and write-rate
  biases) all but the memories' cost bits both ways: training left them at their optimum. The
  memories' were a workaround for earlier documents' state (successes.md, each document from a fresh
  state); read per document they sit at their optimum too. A closed-form least-squares graft on the
  head: +-0.00001. The head's residual holds nothing linear in its input.

## Other domains

- **A snake scan for images** (odd rows reversed): 0.9789-0.9803 against raster order's 0.9826-0.9856.
- **The dense squared code for agents**: CartPole 180.71 against 181.60, the maze 9.63 against 10.08
  (three paired seeds); not adopted.
- **A latch read gate that starts open**: the maze 7.18 against 8.45-11.61.

## Training time

Fewer bytes to a quality:

- **The slow compartment written, not descended** (W -= beta (sum_t g_t c_t^T) S^-1, K-FAC's
  input-side factor): on Shakespeare faster off the start (3.54 against Adam's 3.74 at step 50) and
  equal after (2.62 against 2.62 at step 300).
- **A suffix trained alone** on some steps (the prefix forward only): the suffix step is 5.8 ms
  against 7.7, yet at equal wall time no schedule pays (alternating from step 1,250 1.724/1.529, the
  prefix frozen from 1,250 1.745/1.547, against 1.718/1.524; alternating from the start diverges).
  The prefix is not settled by mid-training. Hypothesis: on a frozen input Muon's fixed-size steps
  add coherently (layer 3's W_e norm 49.7 against 34.9); the check is the suffix's rate halved on
  its own steps.
- **Consolidation** (a shared starting F, learned): 1.722/1.530 against 1.723/1.532 at 131k more
  parameters. Zeroing the trained F_0 costs 0.003 reset, front-loaded; it holds too little, and only
  until a stream's own writes replace it.
- **A larger model's distribution as the target** (the 12.9M, 10,000-step Lobe's softmax in place of
  the label). At 2,500 steps the 0.9M candidate reads 1.672-1.674/1.480-1.482 (three seeds) against
  1.713/1.519 and the conv transformer 1.698 against 1.750; at 10,000 steps 1.596/1.409 against
  1.621/1.432. It acts as steps do: its fall in KL from the teacher is 0.52-0.61 of 10,000 label
  steps' at every letter of a word, about 1.75 times the steps. But the step is 16.3 ms against 7.1,
  and labels for that time (5,783 steps) read 1.652/1.460, 0.020 better.
- **Batch and replay**, at the baseline's training time: batch 8 for 4,200 steps 1.729-1.734, batch 32
  for 1,200 steps 1.732/1.537; 4 replayed windows beside 16 fresh 1.735/1.544 (fresh windows beat
  replay); a hinge penalty on replayed windows' loss 1.820-2.056.
- **Step sizes chosen by remembered-window loss** (multipliers tested every 16 steps): 1.750-1.795. At
  step 500 a fourfold update lowers its own batch's loss and raises independent text's; the selector
  answers with a quarter of the rate and learns less by the end.
- **Input-covariance protection of each update**: 1.719-1.727, worse the stronger. Hypothesis:
  protecting each map's outputs separately restricts useful joint changes.
- **Solving the head directly** (L-BFGS on frozen features): improves validation by 0.054 at step 100
  and worsens it by 0.019 at step 2,500. Exact preservation of a linear map needs dW X = 0, and the
  head needs 114 of its 128 input directions.
- **Later weights as a target.** Joint interpolation between a run's checkpoints lowers loss
  monotonically, but any one layer replaced with its later weights raises it, and extrapolating a
  displacement by 25% raises it to 2.054. The gradient has cosine 0.014 with the future
  displacement, Muon's update 0.079.
- **The rate set by how much of the gradient repeats** (the twin statistic: a step's batch as two
  halves, c = <g_a, g_b> / mean |g|^2 the share of a half's gradient that repeats, 2c / (1 + c) the
  batch's). Under the cosine the batch's share falls from 0.94 at step 50 to 0.46 at 250, 0.29 at
  1,000 and 0.03 at 2,500; the key maps' is 0.01-0.02 from step 250, the embedding's, head's and
  biases' 0.2-0.4. The rate held at 0.024 times the share, with no schedule or declared length,
  settles near 0.007 with the share at 0.26-0.31 and reads 1.732/1.535 at 10,000 steps against the
  cosine's 1.621/1.432 (1.609 against 1.518 carried at 2,500). The loop holds the share up, where
  the cosine anneals into the noise and collects its gain there. The statistic costs a second
  backward (14.6 ms a step against 7.1). As a warning of divergence it adds nothing to the gradient
  norm (at rate 0.048 the share falls from 0.35 to 0.07 in the same 50 steps in which the norm
  triples), and by part it misleads: the latch's share stays at 0.55 while every other part's falls
  to 0.01, yet with the latch's updates quartered the run diverges outright (4.350/4.347) and with
  the slow code's quartered it is stable.
- **Four times the rate for everything but the slow code** (rate 0.048, W_e's and the slow maps'
  updates quartered): 1.722/1.526 against 1.713/1.519 at 0.012. The slow code's rate sets the edge
  of stability (0.048 on every part: 2.073/1.957), and the other parts gain nothing from more.

Fewer multiply-adds a byte:

- **The slow compartment on a share of tokens** (a learned router, Mixture-of-Depths): 0.003/0.004
  with a tenth skipped, 0.011/0.010 with a quarter, 0.028/0.027 with half. A trained policy beats a
  narrower code two to one, but the time saved is small (7.99 ms against 7.47 at d 128, the gather
  costing more than it saves; 48.4 against 51.0 at d 512): five percent of the step for 0.011 bits is
  dearer than more steps.
- **The slow compartment on a clock** (computed at events, its output held): every 4th byte
  1.906/1.688, word starts 1.865/1.674, against 1.714/1.518; at d 512 word starts cost 0.122. Content
  events beat periodic ones by 0.040, but the compartment completes words and needs each new
  letter.
- **Two clocks, the memories at every byte** (two latch-and-slow-code layers at SpaceByte's
  boundaries, 15.4% of bytes; 12.9M, flat step 32.7 ms). The clocked pair above the memory layers
  1.600/1.419 at 23.4 ms and 1.568/1.389 at equal time against that order flat, 1.550/1.374; between
  them 1.551/1.373 at equal time against 1.552/1.372, a tie; the candidate's order with its one
  clockable layer clocked 1.546/1.364 against 1.545/1.364. No order leads the flat stack. The loss
  is the earlier clock's: 0.026 at a word's first byte, 0.047-0.057 past its fifth letter.

## Structure

- **The write vector divided by each unit's key energy** rather than its count: two hops collapse to
  0.08. A unit with a tiny value gets a huge share of the write. Counts never forgotten: 0.59-0.62.
- **Opening two hops at the query without a surrogate gradient**: a separate write-key projection in
  layer 1 (0.606-0.608), a read code also addressed by layer 0's read (0.605-0.610), 32 of 128 units
  active (0.607-0.611), three times the steps (0.633-0.640). A dense key in layer 1 composes on 1
  seed of 6; the straight-through code in both layers on none.
- **The straight-through code on text**: diverges (2.892/2.842). Its gradient into W_f is 277 against
  the network's true gradient of 0.136, at cosine -0.07: every row of a text memory holds content,
  so a read's gradient through unselected units is unrelated content, where rename writes 6 pairs
  into 128 rows.
- **Registers trained on their state's exact marginal** (no straight-through argmax): increment 0.30-0.35
  at 32 bits against 0.29-0.45. Neither controller resolves into operations (the softmax peaks at
  0.64-0.84), so both run the registers as analog mixers. The limit on increment is identifying the
  rule from two demonstrations: errors sit in the first three bits (0.76-0.83 right, later bits
  0.94-0.95), and execution does not drift.
- **A program inferred from the demonstrations and executed**: would remove the 37-47% of outputs that
  fit no rule, but its candidates would be this task's family of rules, a benchmark-specific
  primitive. Not built.
- **The mixture head on text**: two softmaxes mixed 1.7175/1.5208, with the chain 1.7193/1.5241,
  against 1.7137/1.5181. The mixture beats its mean state but not the parameters it takes.
- **Phase rings for counting**: parity 0.51-0.53 at 1,024; rounded to whole steps they do not learn
  (0.58-0.67 at 64); a free phase ring beside 2I lets a seed learn its count there, where it drifts.
- **A group that cannot hold the count**: 2I on mod 7 (0.16 at 1,024), registers over F_7 alone on mod
  5 and S3 (AGL(1, 7) has no element of order 5 and no S3).
- **One softmax over all p^2 maps**, as matrices: the same accuracy at 236-251k parameters against
  178-181k and 5.7 times slower.
- **mod 35** on the F_3, F_5, F_7 bank: fails at length 64 (0.22, 0.13), three times the steps no
  better. The controller is not the limit (over the same 35 symbols mod 5 alone is exact).
  Hypothesis: the joint count is a search the 35-way target does not guide, a register holding one
  residue paying only once the readout decodes it against the other; the check is each residue as
  an auxiliary target.
- **Nesting** (`nest`). The Lobe reads 0.88 at length 1,024 where an LSTM of half its parameters
  reads 0.98-0.99 (benchmarks.md), and no ring or register changes it: phase rings 0.89-0.95, 2I
  0.89-0.90, affine registers 0.83-0.87, Boolean registers 0.87-0.90. Where it misses (seed 0):
  after a closer that empties the stack it is right on 0.36 of steps (the LSTM 1.00), 14% of
  closers and two thirds of its error; with a bracket still open 0.91-0.99, falling with the
  distance back to that bracket's opener (1.00 within 4 steps, 0.89 at 16-64, 0.65 at 64-256; the
  LSTM 0.99 and 0.81). Hypothesis: it holds no count of depth that lasts 1,024 steps (the latch is a
  leaky average), and the registers that could hold one get no gradient toward it from the top's
  type, as mod 35's do not; the check is depth as an auxiliary target.
- **A stack as a prefix product** (for `nest`: a register whose state is a 2 x 2 integer matrix, each
  step times one of I, A, A^-1, B, B^-1 with A = [[1, 2], [0, 1]] and B = [[1, 0], [2, 1]], free
  generators, so the running product is the stack of pushes and is back at the enclosing state
  after any nested span; by doubling in int64, whose wraparound keeps every prefix exact where
  float64 fails from depth 16). With the controller set by hand its read ((0, 1) M leans to y after
  an A, to x after a B) is the top of the stack on every step through depth 32 and length 4,096.
  Learned, four registers a layer read `nest` as the layer without them does: 0.84-0.90 at length
  1,024 and 0.82-0.85 at depth 16 against 0.88 and 0.80-0.84 (3 seeds; the top as a one-hot or as
  the matrix's direction alike). No register finds a push and its pop: each token settles on one
  operation that is not its opener's inverse, also when a register's pushes are given (its closers
  settle on A and B, never A^-1 and B^-1). The read pays only once every pop is right: with a share
  q of the closers' steps right it is the top on 0.41, 0.51, 0.73 and 0.89 of steps at q 0, 0.5,
  0.9 and 0.97 and on 1.00 at 1 (length 64), and the straight-through gradient prices one step
  changed alone.
- **One group for every count** (registers in PSL(2, F_29), each step four shears): chance on every
  count. The controller never settles (a symbol's commonest element takes 1-14% of its steps): a
  shear moved by one is an unrelated element, so the gradient has no path toward an order, where
  2I's continuous turn and F_p's (a, b) each give one.

## Speed

- **Chunks of 32 in the sparse kernel**: the same loss at 7.95 ms a step against 7.47; the solve grows
  as the chunk squared and the tiles spill.
- **Scheduling writes by their dependencies** (disjoint writes commute): the longest dependent chain
  through shared addresses is 143 and 197 steps over 1,024, longer than 64 chunks of 16.
- **In the kernel**: the gathered rows saved for the backward (160 us to read back against walking F
  back); each match tile as one 3-D compare (twice a loop's time); one warp a sequence in the
  backward (registers spill, 4.5 times slower); more than one warp in the post kernel; the input
  projections fused into one GEMM (a weight copy a step); a CUDA kernel with each lane owning a value
  column (2.2 ms against 0.42).
- **inductor's max-autotune** for the fused slow code: the same 0.6 ms a layer, but it picks kernels
  by timing, and under the deterministic flag falls back to cuBLAS.
- **bf16 parity with the transformer**: in bf16 the Lobe's 12.9M step is 39.3 ms against the conv
  transformer's 35.3; its memories, scans and codes stay fp32.
- **Eager execution**: 13.13 ms against the conv transformer's 10.34, bound by kernel launches.
