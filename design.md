# Lobe: one learning layer for images, games and text

The general learner after `learning/general.py`. The bar: one layer that serves an image
classifier, a reinforcement-learned game agent and a text generator; that scales; that
generalizes by structure rather than by lookup; that keeps learning after training; and that
reaches a given loss in less training time than a transformer. At prototype scale it meets the
first four and not the fifth. This document holds the layer, what the prototype measured (0.1-1M
parameters, 2026-11-06/07), where training time goes and what the layer can take back, and the
build order. The prototype lives outside the repository in `../l2f-scratch/lobe-review/`
(`lobe_net.py` the layer, `tasks.py` every run below).

## 1. The layer

The fly has two learning systems. The mushroom body binds what it senses to outcomes: a sparse
Kenyon-cell code addresses output synapses that dopamine neurons write in one shot, compartment
by compartment, each compartment with its own rule. The central complex computes: heading is a
bump's phase on the EPG ring, PEN neurons rotate it by angular velocity (Green 2017), and PFN
and hDelta neurons add vectors as sinusoids (Lyu 2022; Lu 2022). A Lobe layer is both around one
sparse code. On the residual stream h (B, T, d), with x = LN(h) plus a causal width-4 depthwise
convolution:

    c_t = normalize(top-k(W_e x_t))                 Kenyon cells: N units, k = N/16 active
    s_t = W_s c_t                                   slow compartment, learned by backprop
    F_t = F_{t-1} + delta_t khat_t^T                a fast compartment, written in context
      delta_t = beta_t (u_t - F_{t-1} key_t),  u_t = W_u x_t,  beta_t = sigmoid(w_b . x_t)
      khat_t = (key_t / n_t) / (key_t . (key_t / n_t)),  n_t = each unit's use count so far
      predict: key_t = c_{t-1}, read with c_t       what followed contexts like this one
      recall:  key_t = c_t, read with q_t = normalize(top-k(W_q x_t))  what is known about q
    phi_t = phi_{t-1} + W_th LN(h)_t                rings: one phase each
    h <- h + s_t + sum over compartments of W_m F_t read_t + W_p [cos phi_t, sin phi_t]

- **Fast compartments.** A write at beta 1 makes the read exact. The write key divides each unit
  by its use count, so units many contexts share move least: rules stay in shared units and
  exceptions go to rare ones (ROME's closed-form edit with the diagonal of the key covariance).
  A whole sequence solves at once, (I + diag(beta) A) delta = diag(beta) u with A_tj = key_t .
  khat_j for j < t, one unit-triangular solve per chunk. The state (F, n, last code) carries
  across chunks, documents and episodes. The parallel form matches the step-by-step rule to
  1e-16, and two chunks match one.
- **Slow compartment.** Learned by backprop, or written by the same rule at the batch scale with
  backprop's error as its teacher (section 4): the one mechanism at two speeds.
- **Rings.** Pure rotations with no decay: they count, keep position, integrate paths, and run
  as a cumulative sum in parallel.
- **Silent start.** Ring and recall readouts start at 1% of the default initialization, so they
  add noise only once reading them pays. Rings read at full scale from the start cost 0.28 bits a
  character on Tiny Shakespeare.
- **Costs.** About 13 d^2 multiply-adds a token at N 4d, k N/16 and two compartments: 4 d^2 each
  for the expansion and the recall query, 5 d^2 for the compartments' projections, reads and
  writes, d^2/4 for the slow read; constant in the sequence's length. Memory per compartment is
  N d at k d a token, so N can grow (product keys at scale) without compute. Training costs L^2 a
  chunk of L.

| Part | In the fly | What it is for |
|---|---|---|
| Expansion, top-k | Kenyon cells, APL | addresses: a write touches k of N rows |
| Slow compartment | KC-to-MBON synapses learned over a lifetime | the layer's learned function |
| Predict, recall compartments | compartments that dopamine writes in one shot, each by its own rule | learning in context and after training |
| beta, u | the dopamine neuron's teaching signal | when and what to write; the reward as input makes it a reward teacher |
| Usage-divided write key | consolidated synapses that resist change | rules survive exceptions |
| Rings | EPG ring, PEN rotation, PFN and hDelta | counts, positions, paths |

## 2. Each domain

- **Text.** Bytes in, the next byte out. Predict binds each context to what followed it, which is
  induction. Carried, it keeps learning from everything read.
- **Images.** 4x4 patches in raster order, classified from the last step. The scan is a path the
  rings can integrate. Classes added after training are writes to the slow compartment that the
  usage-divided key keeps off the old classes' shared units.
- **Game agents.** Each step is the observation, last action and last reward in, a policy and
  value out, trained by actor-critic. With the reward as input, beta and u act as the dopamine
  teacher, and recall holds what an episode taught (where the goal was). Rings integrate
  self-motion and keep timers. For a real-time strategy game a frame is a set of entity tokens
  through the same layer, the compartments carry the match (where the enemy's base was is a
  recall), and the cost per token stays constant as the match runs, where attention over the
  match's history could not.

## 3. Measurements

One seed unless stated. Prototype kernels are plain PyTorch: a Lobe step costs 3.6 times a
transformer step at 256 tokens (47 against 13 ms). Text and images use d 128 and 64 with 4
layers; agents and tracking use d 64 with 2.

**Text: enwik8.** Raw bytes; 90M for training and the next 1M for validation. 2,500 steps of
64 x 256 bytes is 41M bytes, so no byte is seen twice.

| model | parameters | memory reset every 256 bytes | memory carried | minutes |
|---|---|---|---|---|
| transformer, 2,500 steps | 859k | 1.980 | 256-byte window | 0.7 |
| transformer, 6,875 steps (the Lobe's wall time) | 859k | 1.847 | 256-byte window | 1.6 |
| Lobe, predict only, N 512 | 752k | 1.991 | | 1.4 |
| the same, trained with memory carried | 752k | 2.070 | 1.920 | 1.5 |
| Lobe, predict and recall, N 320 | 852k | 2.086 | | 1.3 |
| the same, trained with memory carried | 852k | 2.135 | 1.942 | 1.4 |

At matched bytes the Lobe matches the transformer, and with its memory carried it beats it.
At matched wall time the transformer leads by 0.07 to 0.14 bits, the price of the prototype's
step. Recall costs text about 0.1 bits here, confounded with the smaller N. On Tiny Shakespeare
at equal steps: the transformer scores 2.263; the Lobe (predict only) 2.185; without rings
2.202; without rings or fast compartment 2.227. Longer training overfits there, since 2,500
steps already see each character about 40 times.

**Learning after training.** A validation passage, 4 others (1,024 bytes), the passage again,
64 times, by the models trained with memory carried:

| model | first reading | repeat, memory reset | repeat, memory carried | between, reset | between, carried |
|---|---|---|---|---|---|
| predict only | 2.021 | 2.021 | 1.635 | 2.071 | 2.125 |
| predict and recall | 2.082 | 2.082 | 1.768 | 2.131 | 2.170 |

The memory learns a passage from one reading, with no gradient, past any context window. It
costs unrelated text 0.04 to 0.05 bits. A model trained with its memory reset reads a carried
memory as foreign input and degrades (2.18 and 3.72 on contiguous validation): learning after
training has to be trained. The carried figures read validation as 16 streams of 244 chunks,
30 times the 8 chunks of carried memory in training.

**Images: MNIST** as 49 patches, 3 epochs.

| model | parameters | test accuracy |
|---|---|---|
| transformer, bidirectional, mean of steps | 202k | 0.981 |
| Lobe, causal, last step | 281k | 0.963 |

An earlier bidirectional Lobe with the mean read scored 0.955. The gap is open (section 7).

**Agents.** Actor-critic, 256 environments. CartPole hides the velocities, so they must be
inferred over time; 200 iterations. In the water maze on a 7x7 grid the goal is hidden and
moves every episode; reaching it pays 1 and drops the agent on a random cell; 100 steps,
300 iterations.

| agent | parameters | CartPole, steps survived of 200 | water maze, goals an episode |
|---|---|---|---|
| Lobe | 140k | 181 | 4.75 (5.43 with recall's readout at full scale) |
| LSTM | 67k | 185 | 5.63 |
| transformer | 101k | 180 | 4.99 |

All three solve CartPole. In the maze the transformer's 4.99 falls between the Lobe's two
initializations and the LSTM leads. Predict alone scored 3.92: recall is what an agent needs.

**State tracking.** The running sum mod 2 (parity) and mod 5 of a digit stream, predicted every
step, trained at length 64; ranges over 3 seeds; the Lobe has 140k parameters and the
transformer 100k.

| model | parity, 64 | 256 | 1,024 | mod 5, 64 | 256 | 1,024 |
|---|---|---|---|---|---|---|
| transformer | 0.54-0.56 | 0.51 | 0.50 | 0.83-0.92 | 0.38-0.39 | 0.24-0.25 |
| Lobe | 1.000 | 0.62-0.68 | 0.53-0.57 | 1.000 | 0.82-1.00 | 0.33-1.00 |
| Lobe without fast compartments | 1.000 | 0.67-0.84 | 0.50-0.55 | 1.000 | 1.00 | 0.71-1.00 |

The Lobe learns parity on every seed, and the transformer never does. Mod-5 counts stay exact
at 16 times the training length on most seeds; parity drifts past the training length, because
a continuous rotation learned near pi is not pi.

## 4. Training time

Training time is tokens to the loss, times multiply-adds a token, times wall per multiply-add.
The layer changes each by a different mechanism, and each mechanism has a measurement that
decides it. One is decided in the layer's favour in steps, none in wall.

**Multiply-adds a token.** A transformer block costs 12 d^2 + 2 T d (projections, the
feed-forward, attention over the T tokens in view); a Lobe layer about 13 d^2 (section 1),
constant in T. Equal at d 128 and T 256; half at d 1,024 and T 8,192; the ratio grows with the
context. The prototype runs 3.6 to 6 times slower because PyTorch forms the compartments as
T x T x N products and scatters N-wide. The kernel (stage 1) is where this factor is won or
not; until it exists the transformer wins every wall-clock comparison here.

**Tokens to the loss.** Three mechanisms.

- *Circuits at step 0.* Induction (predict), counting (rings) and retrieval (recall) are in the
  layer before training; a transformer finds each by descent. Measured: Shakespeare 2.185
  against 2.263 at 2,500 steps; enwik8 1.991 against 1.980; at 300 steps the Lobe trails,
  2.624 against 2.591. No gain measurable at this scale.
- *Memory written, not descended.* The fast compartments' write, applied to the slow
  compartment and the head after each backward: W -= beta (sum_t g_t c_t^T) S^-1, with g_t
  backprop's error at the layer's output and S the forgetting covariance of its codes. This is
  recursive least squares on the targets (output - error), ROME's edit every batch, the fly's
  rule with backprop as the teacher; an N x N solve a layer a step, nothing at N 512. Measured
  at 300 steps on Shakespeare, window 16 batches (`tasks.py text lobe-solve...`): the head
  written, 3.54 bits at step 50 against Adam's 3.74 and 2.65 against 2.62 at step 300; the
  slow compartments written at beta 1/4, 2.62 against 2.62; both at beta 1, 2.73 (several
  writers on one residual stream overshoot by their count; they must share the step or solve
  jointly). Faster off the start, equal after. The reason is arithmetic: Adam moves a weight
  about lr a step it has a gradient, so a unit visited every step covers a unit distance in
  1/lr steps, 500 here, after which Adam's running average equals least squares'. The exact
  write stays ahead for the whole run only for units a batch rarely visits, which at 16k
  tokens a step and k 32 means N in the millions (memory layers at 1.3B already match a dense
  model of twice the compute under Adam, Berges 2024), or a learner fed one token at a time, or
  targets that stand still: learning after training (section 3, a passage in one reading) and
  classes added after training. Prediction for stage 2: at N 2^20 under product keys the
  exact-write memory reaches the transformer's enwik8 loss in fewer tokens than the same
  memory under Adam. If not, the slow path stays Adam's everywhere.
- *Memory carried through training.* Trained with its state carried, the model offloads what
  it read to the compartments and its slow weights learn only what is general. enwik8, the full
  validation set at each step; the carried model reads it as 16 streams with its memory carried,
  the others in 256-byte windows; the Lobe here is predict and recall at N 512, 1.15M parameters:

| steps | 100 | 250 | 500 | 1,000 | 1,500 | 2,000 | 2,500 |
|---|---|---|---|---|---|---|---|
| transformer | 3.520 | 2.702 | 2.364 | 2.154 | 2.060 | 1.997 | 1.980 |
| Lobe, memory reset | 3.396 | 2.805 | 2.486 | 2.211 | 2.093 | 2.036 | 2.022 |
| Lobe, memory carried | 3.136 | 2.767 | 2.424 | 2.163 | 2.012 | 1.950 | 1.926 |

The carried Lobe leads at step 100 (induction before any training), trails to step 1,000,
leads by 1,500 and reaches the transformer's 2,500-step loss near step 1,800: 1.4 times fewer
steps, at 6 times the wall (79 against 10 ms a step). The reset Lobe trails throughout; this
configuration carries recall, which costs text (section 3).

**Wall per multiply-add.** The kernel. With it, the backward through the slow read and the
compartments is k-sparse, so a layer's backward is near its dense part (the expansion and the
query) rather than twice the forward as a transformer's is.

The bet, stated so it can lose: at 10-100M parameters and 8,192-byte contexts, constant cost a
token (2x), a large exact-write memory (Berges' 2x under Adam, more under the write) and memory
carried across documents (1.4x in steps above) together reach a given enwik8 loss in a third
of the transformer's wall time. Stage 2 measures each alone and all together. At 256-byte
contexts and N 4d the only advantage is the carried memory's 1.4x in steps, and the prototype
gives it back six times over in wall.

## 5. Why it is not a lookup table, and how it scales

A lookup table has one key an entry, no learned similarity and no composition. Here a value
written at one context is read by every context that shares its units, in proportion to the
overlap, and W_e learns which inputs share units; the slow compartments are the feed-forward's
role (keys and values, Geva 2021) on a sparse key; depth composes, since a value in layer l is
a cue in layer l+1. Attention is this layer's dense corner: one compartment, dense keys, every
token written without correction, a softmax read, no usage weighting, the state dropped at the
window's edge (Bricken and Pehlevan 2021; Schlag 2021). Against the field: delta-rule layers
(DeltaNet, Gated DeltaNet, RWKV-7) write a dense d by d state with a scalar rate, where the
sparse key gives N d of capacity at k d a token and lets disjoint contexts not interfere;
memory layers and PEER retrieve from millions of product-key slots learned offline, where the
same addresses here take one-shot writes in context and after training; test-time training and
Titans take a gradient step a token or chunk, where a write here is closed-form and touches k
rows; diagonal state spaces cannot count parity without negative eigenvalues (Grazzi 2024),
where rings reach every cyclic group. Each part has a precedent at scale: product-key memories
to 128B parameters (Berges 2024), chunked delta-rule layers to 1-7B, rings at m d. The
unmeasured risk is retrieval: a top-k key with exact zeros is a hard match, but whether it
holds softmax attention's precision on needle tasks at 100k tokens is stage 2's question, and
the fallback is the field's, a few attention layers in the stack.

## 6. Build order

Each stage says what it should show. A miss is a diagnosis: find what falls short and what
works in its place.

1. **Speed.** A chunked Triton kernel for the compartments (the triangular solve and the N-wide
   products dominate), sparse gathers of k of N, product keys for the expansion and the recall
   query (4 d^2 each today), `torch.compile`. Target: the transformer's step at 256 tokens, and
   below it past 1,000, where attention grows and the Lobe does not.
2. **Training time, decided.** enwik8 at 10-100M parameters against a transformer and Gated
   DeltaNet at matched compute, contexts of 256 and 8,192, steps and wall to each loss: memory
   reset, memory carried, and the exact-write memory at N 2^20 against the same memory under
   Adam. Section 4's bet lives or dies here; so does recall's cost on text. Needle retrieval at
   100k tokens against attention.
3. **Images.** Two rings per scan, one turned by a column step and one by a row step, so
   position is a 2-D phase; a bidirectional scan. Then CIFAR-10. Then classes added after
   training, written by the compartments alone, with old classes measured.
4. **Agents.** Several seeds in the maze, where the LSTM leads and recall must earn its place;
   then harder memory tasks; then a real-time strategy environment, with the BroodWarBot
   repository's game as the target.
5. **Exact rings.** Length curricula, ring selection, attractor clean-up: counts exact at any
   length on every seed.
6. **Teachers in place of backprop after training.** The slow compartment keeps learning online
   by section 4's write from a local error (synthetic gradients, the dopamine neurons' role),
   with the usage-divided key protecting what is shared.

## 7. Open problems

- Rings count exactly on some seeds, and parity drifts past the training length.
- Images trail the transformer by 1.8 points.
- Recall's cost on text, its N-wide query, and which compartments a layer needs.
- Persistent memory forgets only by overwrite. Whether that holds a long stream's knowledge, or
  a decay gate is needed, is measured at stage 2.
- Rotations commute. Stacks, brackets and other non-commuting state need a compartment that
  writes operators rather than values.
- Several exact writers on one residual stream: a joint solve over the layers' concatenated
  codes, or the step shared.

## 8. The proposals this replaces, checked

Three designs were reviewed against the bar in the first paragraph.

- **The Plastic Circuit Transformer** was right that `general.Learner.value` is one linear
  readout of the code at a fixed state, that restoration couples every write to forgetting,
  that compute is not evidence, and that the linear unit's failure in `bits.py` is the squared
  loss (every block is linearly separable). Its architecture is a pretrained mixture of experts
  with per-edge fast weights, a protected subspace per connection (OWM), structural growth and
  a controller trained on episodes to value edits. The edge search over an operator bank has no
  scaling story, and the controller adds training rather than removing it. Its protected-edit
  cost ||r||^2 / ||q||^2 is the usage-divided key's full-subspace form, and survives as the
  signal that a layer's code is full and N should grow.
- **The first Lobe draft** (compartment ladder, information clock, teachers meta-trained
  through unrolled episodes, relief term) was checked on its own bit task: a normalized delta
  rule on its code matched or beat it on every column, and a nearest-neighbour memory saturates
  the task. Its ladder repaired damage its own retention caused (one store without decay kept
  recurring patterns at 1.00 and early one-offs at 0.94, against the ladder's 0.96 and 0.65);
  its clock ticked on predicted events, 0.18-0.32 nats each, and aged another memory from 1.00
  to 0.20 over 50 of them; its relief term was 1/k of the write; meta-training through a
  plastic loop costs more than backprop. What held is in section 1: exact zeros in the code,
  signed vector values, one-shot delta writes, a read that is not a write, no restoration, and
  compartments with their own teachers.
- **The layer above**, before this revision, met generality, post-training learning and state
  tracking and said nothing about training time. The obvious lever, the exact write for the
  slow path, was built and measured (section 4): a wash at N 4d, with the condition under which
  it pays now known. The training-time case moved to where the arithmetic puts it, with its
  measurements in stage 2.

## Sources
Green et al. 2017, Nature 546:101. Lyu, Abbott and Maimon 2022, Nature 601:92. Lu et al. 2022,
Nature 601:98. Meng et al. 2022, ROME, arXiv:2202.05262. Schlag, Irie and Schmidhuber 2021,
arXiv:2102.11174. Yang, Kautz and Hatamizadeh 2025, Gated DeltaNet, arXiv:2412.06464. Peng et
al. 2025, RWKV-7, arXiv:2503.14456. Berges et al. 2024, memory layers at scale,
arXiv:2412.09764. Sun et al. 2024, TTT, arXiv:2407.04620. Behrouz et al. 2025, Titans,
arXiv:2501.00663. Grazzi et al. 2024, arXiv:2411.12537. Jaderberg et al. 2017, synthetic
gradients, arXiv:1608.05343. Geva et al. 2021, arXiv:2012.14913. Bricken and Pehlevan 2021,
arXiv:2111.05498. Zeng et al. 2019, OWM, Nat. Mach. Intell. 1:364. Albus 1975, CMAC, J. Dyn.
Sys. Meas. Control 97:220. Mahoney, enwik8, mattmahoney.net/dc/textdata.
