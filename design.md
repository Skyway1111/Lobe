# Lobe: one learning layer for images, games and text

The general learner after `learning/general.py`. The bar is the transformer's: one layer that
serves an image classifier, a reinforcement-learned game agent and a text generator, and that
scales. On top of that it must generalize by structure rather than by lookup and keep learning
after training. This document holds the layer, what a prototype measured (0.1-1M parameters,
2026-11-06/07), and the build order. The prototype lives outside the repository in
`../l2f-scratch/lobe-review/` (`lobe_net.py` the layer, `tasks.py` every run below).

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
      recall:  key_t = c_t, read with q_t = normalize(top-k(W_q x_t))   what is known about q
    phi_t = phi_{t-1} + W_th LN(h)_t                rings: one phase each
    h <- h + s_t + sum over compartments of W_m F_t read_t + W_p [cos phi_t, sin phi_t]

- **Fast compartments.** A write at beta 1 makes the read exact. The write key divides each unit
  by its use count, so units many contexts share move least: rules stay in shared units and
  exceptions go to rare ones (ROME's closed-form edit with the diagonal of the key covariance).
  A whole sequence solves at once, (I + diag(beta) A) delta = diag(beta) u with A_tj = key_t .
  khat_j for j < t, one unit-triangular solve per chunk. The state (F, n, last code) carries
  across chunks, documents and episodes. The parallel form matches the step-by-step rule to
  1e-16, and two chunks match one.
- **Rings.** Pure rotations with no decay: they count, keep position, integrate paths, and run
  as a cumulative sum in parallel.
- **Silent start.** Ring and recall readouts start at 1% of the default initialization, so they
  add noise only once reading them pays. Rings read at full scale from the start cost 0.28 bits a
  character on Tiny Shakespeare.
- **Costs.** A token costs d N for each code, k d for each compartment's read and write, and m d
  for the rings, whatever the sequence's length so far. Memory per compartment is N d at k d per
  token, so N can grow (product keys at scale) without compute. Training costs L^2 a chunk of L.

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
  rings can integrate.
- **Game agents.** Each step is the observation, last action and last reward in, a policy and
  value out, trained by actor-critic. With the reward as input, beta and u act as the dopamine
  teacher, and recall holds what an episode taught (where the goal was). Rings integrate
  self-motion and keep timers. For a real-time strategy game a step is a set of entity tokens,
  and the cost per token stays constant as a match runs.

## 3. Measurements

One seed unless stated. Prototype kernels are plain PyTorch: a Lobe step costs about twice a
transformer step at 256 tokens. Text and images use d 128 and 64 with 4 layers; agents and
tracking use d 64 with 2.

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

An earlier bidirectional Lobe with the mean read scored 0.955. The gap is open (section 6).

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

## 4. How it got here

- **A lookup store first.** Multi-resolution conjunction cells with the usage-weighted exact
  write kept a rule, one-shot exceptions and context renewal where a uniform write, a two-layer
  network and nearest neighbour each failed one. It was still a lookup table, and it neither
  scales nor generalizes. Stored as one affine map, bit-local operators were learned from 12
  examples instead of 128, and composed with no demonstration. Increment, which the lookup
  reached at 0.71 on held-out inputs, was learned as a rule with one latent carry bit from 2
  examples, exact at 8, 16 and 32 bits. Knowledge has to be transformations and state, so the
  write rule became a compartment in a learned layer.
- **Rings, four tries.** Continuous rotations drift. Snapping each rotation to a lattice of q
  positions (straight-through) made counts exact at 16 times the length on seeds that trained,
  but about half did not, and text paid 0.08 bits. Snapping halfway through training scrambled
  the solution. Fixing afterwards only the rings near their lattice changed nothing, because
  networks spread a count over several rings. Continuous, silent rings are the default.
- **Two compartments.** Reading with the current code is prediction, and it carries text. A
  game agent needs to ask a question from anywhere, such as where the goal was. A learned read
  code alone lifted the maze from 3.92 to 4.90 but cost text 0.2 bits and its learning after
  training. Two compartments with different rules keep both, as the fly's compartments do.

## 5. Against the field

- **Delta-rule recurrent layers** (DeltaNet, Gated DeltaNet, RWKV-7) write a dense d by d state
  with a learned scalar rate. Here the key is a sparse N-dimensional code: capacity N d at k d a
  token, and contexts with no shared unit cannot interfere. RWKV-7 separates the write key from
  the read key; here usage sets it, and compartments differ in what they key.
- **Memory layers and PEER** retrieve from millions of slots by product keys learned offline.
  Here the same addresses take one-shot writes in context and after training.
- **Test-time training and Titans** take a gradient step every token or chunk. Here a write is
  closed-form, exact, and touches k rows.
- **State tracking.** Diagonal state spaces with positive transitions cannot count parity;
  negative eigenvalues fix it (Grazzi 2024). Rings rotate, so every cyclic group is in reach.
- **Transformers** pay a context that grows with every token, and they forget it at the
  window's edge. A Lobe pays a constant per token and keeps what it wrote.

## 6. Build order

Each stage says what it should show. A miss is a diagnosis: find what falls short and what
works in its place.

1. **Speed.** A chunked Triton kernel for the compartments (the triangular solve and the N-wide
   products dominate), sparse gathers of k of N, and `torch.compile`. Target: the transformer's
   step at 256 tokens, and below it past 1,000, where attention grows and the Lobe does not.
2. **Text at scale.** enwik8 at 10M to 100M parameters against a transformer and Gated DeltaNet
   at matched compute, with memory carried past 10,000 bytes.
3. **Images.** Two rings per scan, one turned by a column step and one by a row step, so
   position is a 2-D phase. Then CIFAR-10. Then classes added after training, learned by the
   compartments alone, with old classes measured.
4. **Agents.** Several seeds in the maze, then harder memory tasks, then a real-time strategy
   environment, with the BroodWarBot repository's game as the target.
5. **Exact rings.** Length curricula, ring selection, attractor clean-up: counts exact at any
   length on every seed.
6. **Teachers in place of backprop after training.** The slow compartment learns online from
   learned local error signals (synthetic gradients, the dopamine neurons' role), with the
   usage-divided write protecting what is shared.

## 7. Open problems

- Rings count exactly on some seeds, and parity drifts past the training length.
- Images trail the transformer by 1.8 points.
- Recall's cost on text, and which compartments a layer needs; maybe compartments per layer.
- Persistent memory forgets only by overwrite. Whether that holds a long stream's knowledge, or
  a decay gate is needed, is measured at stage 2.
- Rotations commute. Stacks, brackets and other non-commuting state need a compartment that
  writes operators rather than values.
- The slow compartment still learns by backprop through time.

## 8. The proposals this replaces, checked

The Plastic Circuit Transformer review was right that `general.Learner.value` is one linear
readout of the code at a fixed state, and that restoration couples every write to forgetting. It
was right that compute is not evidence, and that the linear unit's failure in `bits.py` is the
squared loss (every block is linearly separable). Its operator bank with routers and per-edge
fast weights is a pretrained mixture of experts with fast weights. The first Lobe sketch's
bit-task table is a normalized delta rule on its code: with everything else removed it matches
or beats the table on every column, and a nearest-neighbour memory saturates the task. Its
compartment ladder repaired damage its own retention caused. One store without decay kept
recurring patterns at 1.00 and early one-offs at 0.94, against the ladder's 0.96 and 0.65. Its
information clock kept ticking on predicted events, 0.18-0.32 nats each, and aged another memory
from 1.00 to 0.20 over 50 of them. Its relief term was 1/k of the write. The layer above keeps
what held: exact zeros in the code, signed vector values, one-shot delta writes, a read that is
not a write, no restoration, and compartments with their own teachers.

## Sources
Green et al. 2017, Nature 546:101. Lyu, Abbott and Maimon 2022, Nature 601:92. Lu et al. 2022,
Nature 601:98. Meng et al. 2022, ROME, arXiv:2202.05262. Schlag, Irie and Schmidhuber 2021,
arXiv:2102.11174. Yang, Kautz and Hatamizadeh 2025, Gated DeltaNet, arXiv:2412.06464. Peng et
al. 2025, RWKV-7, arXiv:2503.14456. Berges et al. 2024, memory layers at scale,
arXiv:2412.09764. Sun et al. 2024, TTT, arXiv:2407.04620. Behrouz et al. 2025, Titans,
arXiv:2501.00663. Grazzi et al. 2024, arXiv:2411.12537. Jaderberg et al. 2017, synthetic
gradients, arXiv:1608.05343. Albus 1975, CMAC, J. Dyn. Sys. Meas. Control 97:220. Mahoney,
enwik8, mattmahoney.net/dc/textdata.
