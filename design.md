# Lobe: one learning unit from raw bits

The general learner after `learning/general.py`. The bar: a unit built from the fly's circuits
that reads raw bits; serves an image classifier, a reinforcement-learned game agent and a text
generator; scales; generalizes by structure rather than by lookup; keeps learning after training;
and reaches a given quality in less training time than a typical transformer at every size of a
declared range (section 7). At 860k parameters on bytes, with its memory carried, it learns
enwik8 to 1.768 bits a byte against a tuned transformer's 1.895, reaching the transformer's loss in
1.9 times fewer bytes and 1.2 times less compiled time; without the memory it trails by 0.024.
Bits and scaling are untested. This document holds the measured reference layer (section
1), the proposed layer that must keep its advantage while winning on time (sections 2-3), the
measurements, and the build order. The code is `learn2fly/lobe/`: `layer.py` the layer and its
comparators (Transformer-XL is `xl256`), `tasks.py` the runs of section 5, `structure.py` section
8's tests.

## 1. The reference layer (measured)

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

- **Fast compartments.** A write at beta 1 makes the read exact for its key. The write key divides
  each unit by its use count, so for a given key the less-used units move most; whether this
  protects reusable features from interference is tested. This is a count heuristic, not the
  diagonal of the key covariance, and it is free of the counts' common scale. The update F (I -
  beta key khat^T) + beta u khat^T is the generalized delta rule's identity-plus-low-rank form,
  RWKV-7's family with the use count as its vector-valued rate. Its transitions do not commute,
  and with khat oblique to key their products are not bounded by their eigenvalues. A sequence
  solves at once, (I + diag(beta) A) delta = diag(beta) u with A_tj = key_t . khat_j for j < t,
  one unit-triangular solve per chunk.
- **Carried state.** Each compartment's F, counts and last code, the convolution's last three
  inputs and the rings' phase (mod 2 pi) carry across chunks, documents and episodes: one call
  over 512 bytes matches two of 256 to 2e-15 in float64. F stored in 8 bits between chunks (each
  row scaled, int8 or e4m3) reads enwik8 as fp32 does (two codes: 1.900 and 1.899 against
  1.901; every state in bf16, 1.901), a quarter of the bytes; counts and phases, a few hundred
  values, stay fp32. Training in bf16 (`tasks --amp`: codes, solve and turns kept fp32) costs
  0.008 bits and is slower at d 128, where TF32 already runs the small products. F's values
  spread over exponents (0.73 share bf16's top four exponent bits, where the weights' 0.9998 do;
  median 0.49, largest 32), so row scaling, not dropping shared exponent bits (NF12), compresses
  it. Decoding a token, a compartment reads and writes only the k columns of F its keys select,
  3 dv k values (3,072 at dv 128, k 8), whatever N_f and the context; attention reads 2 d T.
- **Slow compartment.** Learned by backprop; the covariance-preconditioned update tested in
  section 6 is the alternative.
- **Rings.** Pure rotations with no decay: they count, keep position, integrate paths, and run
  as a cumulative sum in parallel. Quaternion rings (`quats`) are unit quaternions the input
  turns, q_t = q_{t-1} exp(W x_t), a prefix product (`kernels.scan`), read through the rotation
  they apply: non-commuting, they track permutations (section 8). A float phase is exact only to its precision; exact counts at
  any length need integer state mod q (stage 8).
- **Silent start.** Ring and recall readouts start at 1% of the default initialization, so they
  add noise only once reading them pays. Rings read at full scale from the start cost 0.28 bits a
  character on Tiny Shakespeare. On enwik8 the rings cost text 0.07 bits even so (section 5's
  trials), so text runs without them; they serve counting (section 8).
- **Costs**, a token, with sparse reads: about 4 d^2 for the expansion, d^2/4 the slow read, 2
  d^2 a compartment's projections and 3 k d its state, so about 7 d^2 for predict alone and 7
  more for recall with its query; the state is computed densely, 12 d^2 more a compartment at
  N 4d. A transformer block costs 12 d^2 + 2 T d. Training adds a triangular solve a chunk. At
  256 bytes (benchmarks.md): 17.9 ms a step for predict alone, 14.0 compiled, 33.3 with recall,
  against the transformer's 10.0 and 7.5.

| Part | In the fly | What it is for |
|---|---|---|
| Expansion, top-k | Kenyon cells, APL | addresses: a write touches k of N rows |
| Fast and slow codes (section 2) | gamma and alpha-beta Kenyon cells | private short-term memory, shared long-term memory |
| Slow compartment | KC-to-MBON synapses learned over a lifetime | the layer's learned function |
| Predict, recall compartments | compartments that dopamine writes in one shot, each by its own rule | learning in context and after training |
| beta, u | the dopamine neuron's teaching signal | when and what to write; the reward as input makes it a reward teacher |
| Usage-divided write key | consolidated synapses that resist change | what is shared moves least (tested) |
| Rings | EPG ring, PEN rotation, PFN and hDelta | counts, positions, paths, frames |
| Quaternion rings | none claimed | non-commuting state: permutations, orientations |
| Bit path, boundaries (section 3) | receptor adaptation: the periphery transmits change | compute where the stream is not yet predicted |

## 2. The proposed layer: two codes

The reference shares one code between its slow and fast compartments, so private fast state
grows with N: N d values a compartment per stream, 512 MiB fp32 at N 2^20 and d 128. The
proposal separates them, as the fly does: gamma Kenyon cells feed the compartments that hold
short-term memory, alpha-beta cells those that hold long-term memory (Zars 2000; Isabel 2004;
Aso 2014). The anatomy motivates the split; capacity and kernels decide its sizes.

- **Fast code.** Its own top-k, width N_f fixed and independent of model size, k fixed.
  Private per stream: 2 N_f d values a layer for two compartments, 2 MiB fp32 at N_f 256 and d
  1,024. 256 is today's chunked-kernel width (fla's DPLR asserts it), an engineering bound.
- **Slow code.** Shared, no per-stream state; N grows at fixed k, under product keys at scale
  (Lample 2019). Trained by Adam first. The covariance-preconditioned update tested in section 6
  needs an N x N covariance, 4 TiB
  fp32 at N 2^20, so at scale only a budgeted approximation (diagonal, bounded blocks) can be
  tried, and it stays only by beating Adam on the same memory.
- **Cost** a token at d 1,024, N_f 256 and two compartments: their projections 4 d^2, their
  recurrent state 1.5 d^2, the fast code and recall query 0.5 d^2, the slow code's product-key
  query about 1 d^2 a head, plus chunk overhead; constant in context.

Measured (stage 2) on enwik8 as in section 5 at 2e-3, predict only, carried; private state a layer counts
F, use counts, last code, convolution tail and ring phases:

| layer | parameters | private state a layer | reset | carried |
|---|---|---|---|---|
| one code, N 512 (the reference) | 752k | 66,960 | 2.068 | 1.902 |
| two codes, N_f 512 | 1,016k | 66,960 | 2.030 | 1.871 |
| two codes, N_f 256 | 884k | 33,680 | 2.052 | 1.901 |
| two codes, N_f 256, slow N 2,048 | 2,463k | 33,680 | 1.918 | 1.774 |
| transformer | 859k | | 1.980 | |

Two codes keep the reference's 1.90 at half the private state, and lead it at equal state.
Widening the slow code adds parameters, not per-stream state; whether that beats a transformer
of equal parameters is section 7's question. At N_f 256 the compartments' products halve: 12.3 ms
a step compiled against the transformer's 7.5.

## 3. Raw bits

- **Input.** Signed bits, one a step, through an affine map: no vocabulary table, no assumed
  frame. A ring with q 8 can learn a byte's frame; others a pixel's or a row's.
- **Bit path.** A narrow causal layer reads every bit and predicts the next, so a prediction
  exists at every bit.
- **Boundaries.** Learned under a compute budget, they close chunks; the deep stack steps once a
  chunk and its output reaches every later bit (H-Net's routing and dechunking, Hwang 2025;
  BLT's entropy patches, Pagnoni 2024). The bit path's surprise is a candidate boundary signal,
  as receptors signal change (Nagel and Wilson 2011), not the definition: noise is surprising
  and useless, and surprise measures the predictor's ignorance, not what deeper computation
  adds.
- **Cost a bit** is C_local + C_deep / E[chunk length]. The local cost remains and chunks can
  shrink to one bit, so the saving is measured, not guaranteed.
- **Scoring.** Text is the total negative log-likelihood of the same bytes in bits per byte, each
  byte's eight conditional bit losses summed, the front end and boundary learning in the cost.
  Two comparisons: the whole system against a byte-level transformer, and the Lobe swapped for a
  transformer block inside the same front end, which attributes the gain.

## 4. Each domain

- **Text.** Bits in, the next bit out (bytes in the prototype). Predict binds each context to
  what followed it, which is induction. Carried, it keeps learning from everything read.
- **Images.** In the prototype 4x4 patches in raster order, classified from the last step; as
  bits, the pixel stream with rings for its frame. Classes added after training are writes;
  whether the usage-divided key keeps them off the old classes' shared units is measured (stage 6).
- **Game agents.** Each step is the observation, last action and last reward in, a policy and
  value out, trained by actor-critic. With the reward as input, beta and u act as the dopamine
  teacher, and recall holds what an episode taught (where the goal was). Rings integrate
  self-motion and keep timers. For a real-time strategy game a frame is a set of entity tokens
  through the same layer, the compartments carry the match, and the cost a token stays constant
  as the match runs, where attention over the match's history could not.

## 5. Measurements

One seed unless stated. Text and images use d 128 and 64 with 4 layers; agents and tracking use
d 64 with 2.

**Text: enwik8.** Raw bytes; 90M for training and the next 1M for validation. 2,500 steps of
64 x 256 bytes from random starts process 41M bytes, about 33M distinct. Reset: validation in
independent 256-byte windows. Carried: trained on 64 streams of 8 consecutive chunks, validation
read as 16 contiguous streams with every carried state kept.

Each model at its best learning rate, each pushed until it fell (the trials below); the Lobe is the trimmed layer
the trials found: predict only, two codes (N_f 256 with 8 active), no phase rings.

| model | learning rate | parameters | state carried a layer (values) | reset | carried |
|---|---|---|---|---|---|
| transformer | 1.2e-2 to 2.4e-2 | 859k | | 1.894-1.895 | |
| Transformer-XL, cache 256 | 1.2e-2 | 859k | 65,536 | 1.981 | 1.929 |
| Lobe | 8e-3 to 1.2e-2 | 860k | 33,664 | 1.908-1.919 | 1.768 |

At equal steps:

| steps | 100 | 250 | 500 | 1,000 | 1,500 | 2,000 | 2,500 |
|---|---|---|---|---|---|---|---|
| transformer | 3.151 | 2.534 | 2.291 | 2.130 | 2.017 | 1.926 | 1.895 |
| Transformer-XL, carried | 3.494 | 2.899 | 2.501 | 2.228 | 2.091 | 1.975 | 1.929 |
| Lobe, carried | 2.804 | 2.292 | 2.087 | 1.945 | 1.867 | 1.790 | 1.768 |

The Lobe's lead is its carried memory: reset it trails the transformer by 0.013-0.024 bits (1.908
at 1.2e-2, where it carries the same 1.768); carried it
leads by 0.127 at half Transformer-XL's state, reaching the transformer's final loss by about
step 1,330, 1.9 times fewer bytes, and in 1.2 times less compiled time (11.5 against 7.5 ms a
step). Transformer-XL trained on consecutive chunks does worse than the transformer on random
windows. Before the trials every model ran at 2e-3, which favoured the Lobe: the transformer
1.980, the reference Lobe 1.902 carried, and the leads quoted then (1.7 times fewer bytes) were
against that untuned transformer. Recall costs text 0.1 bits (at 2e-3, N 320).

**Trials** (enwik8 carried, one seed; seeds differ by 0.003-0.005). Against the two-code layer
at 2e-3 (1.901):

| change | carried | change | carried |
|---|---|---|---|
| no phase rings | 1.829 | rings 4 of 16 | 1.846 |
| value width 32 (F a quarter) | 1.887 | the same, no rings | 1.851 |
| value width 64 | 1.893 | value width 16, all smaller | 1.891 |
| 8 active fast units, not 16 | 1.888 | the same, no rings | 1.832 |
| 16 active slow units, not 32 | 1.901 | fast code 128 wide | 1.921 |
| convolution width 2 | 2.037 | none | 2.205 |
| no rings, convolution 8 | 1.823 | value 32, 8 fast, 16 slow, no rings | 1.878 |
| learning rate 1e-3 | 1.933 | 4e-3 | 1.924 |

Learning rates, carried for the no-rings layer (8 active fast units), reset for the transformer:

| | 1e-3 | 2e-3 | 4e-3 | 8e-3 | 1.2e-2 | 1.6e-2 | 2.4e-2 | 3.2e-2 |
|---|---|---|---|---|---|---|---|---|
| Lobe | 1.920 | 1.832 | 1.787 | 1.768 | 1.768 | 1.779 | 1.802 | 1.826 |
| transformer | 2.067 | 1.980 | 1.927 | 1.903 | 1.895 | 1.895 | 1.894 | 1.914 |

(the Lobe at 3e-3 and 6e-3: 1.807, 1.777). Both peak between 8e-3 and 2.4e-2, the Lobe lower.
Kept: no rings for text, 8 active fast units, values as wide as d. Untried: convolution wider
than 8; F below 8 bits; the slow code narrower than 512 or sparser without rings; weight decay,
warmup, batch and chunks a stream for either model; section 8's tests at tuned rates (all at
3e-3).

**Learning after training.** A validation passage, 4 others (1,024 bytes), the passage again, 64
times, by the carried predict-only Lobe: the first reading 2.015; the repeat with memory reset
2.015, carried 1.652; the passages between, reset 2.068, carried 2.132. The memory learns a
passage from one reading, with no gradient, across the tested 1,024 intervening bytes, and costs
unrelated text 0.06 bits. This shows memory, not structure (section 8). A model trained with its
memory reset degrades when read with it carried: learning after training has to be trained.

**Images: MNIST** as 49 patches, 3 epochs.

| model | parameters | test accuracy |
|---|---|---|
| transformer, bidirectional, mean of steps | 202k | 0.981 |
| Lobe, causal, last step | 281k | 0.963 |

**Agents.** Actor-critic, 256 environments. CartPole hides the velocities, so they must be
inferred over time; 200 iterations. In the water maze on a 7x7 grid the goal is hidden and
moves every episode; reaching it pays 1 and drops the agent on a random cell; 100 steps,
300 iterations.

| agent | parameters | CartPole, steps survived of 200 | water maze, goals an episode |
|---|---|---|---|
| Lobe | 140k | 181 | 4.75 (5.43 with recall's readout at full scale) |
| LSTM | 67k | 185 | 5.63 |
| transformer | 101k | 180 | 4.99 |

All three solve CartPole. In the maze the LSTM leads. Predict alone scored 3.92: recall is what
an agent needs.

**State tracking** is measured with the structure tests (section 8).

## 6. Training time

Training time is bytes to the quality, times multiply-adds a byte, times wall per multiply-add.

**Multiply-adds a byte.** Sections 1 and 2: constant in context, where attention grows with it;
the bit front end divides the deep stack's share by the chunk length.

**Bytes to the quality.** Three mechanisms.

- *Circuits at step 0.* Induction (predict), counting (rings) and retrieval (recall) are in the
  layer before training. Carried, the Lobe leads at step 100 (2.804 against 3.151, both tuned). Reset, no
  gain is measurable at this scale: at 300 steps on Shakespeare it trails, 2.624 against 2.591.
- *Memory carried through training.* 1.9 times fewer bytes than the tuned transformer, at half
  Transformer-XL's state (section 5), the one mechanism measured to pay. Whether it makes the slow weights specialize in
  general structure is untested.
- *The slow compartment written, not descended.* W -= beta (sum_t g_t c_t^T) S^-1, with g_t
  backprop's error at the layer's output and S the forgetting covariance of its codes:
  covariance-preconditioned descent, K-FAC's input-side factor (Martens and Grosse 2015), the
  fast compartments' write at the batch scale. On Shakespeare at N 4d, window 16 batches: the
  head written, 3.54 bits at step 50 against Adam's 3.74 and 2.65 against 2.62 at step 300; the
  slow compartments written at beta 1/4, 2.62 against 2.62; both at beta 1, 2.73 (writers on one
  residual stream overshoot by their count). Faster off the start, equal after: no advantage kept
  in these runs. At large N only budgeted approximations of S will be tested (section 2).

**Wall per multiply-add.** The kernel (stage 3). Sparse slow reads may reduce backward work;
dense DPLR training costs, and any gain from sparse compartment kernels, are measured.

The hypothesis, stated so it can lose: the two-code layer on the bit front end keeps the
reference's data efficiency and, with the kernel, reaches every target of section 7 in less wall
time than the transformer at every size of its range. It fails if the transformer reaches a
target first at any size. The fly-derived parts (usage keys, rings, the sparse slow code) earn
their place only by also beating Gated DeltaNet and RWKV-7.

## 7. The success condition

Budgeted scaling experiments: 0.1M, 1M and 10M parameters, each run under 15 minutes on the
development machine, and one 100M run with its projection stated before it starts. Three or four
sizes are evidence across the range, not proof at every size between.

- **Tasks and targets.** enwik8 as bits, in bits per byte, the target the transformer's loss at
  its own budget; the water maze, in return; MNIST from bits, in accuracy.
- **Baselines**, each tuned independently at an equal trial count (learning rate, warmup): a
  byte-level transformer, the immediate control; Gated DeltaNet and RWKV-7, the nearest
  relatives; a tokenized transformer before any claim about practical language training. Each
  result states which comparison it supports.
- **Reported separately:** time to quality, bytes to quality, peak memory. Repeated seeds for the
  comparisons that decide the claim.

## 8. Lookup or structure

A lookup table has one key an entry, no learned similarity and no composition. In the Lobe a
value written at one context is read by every context that shares its units, in proportion to
the overlap; W_e learns which inputs share units; the slow compartment is the feed-forward's role
(keys and values, Geva 2021) on a sparse key; depth composes, since a value in layer l is a cue
in layer l+1; rings count by rule. `learn2fly/lobe/structure.py` tests whether the trained model
uses it: exact answers on what training never showed, d 64 and 2 layers, against a
nearest-neighbour memory and an associative memory (a fixed random sparse code, read by least
squares or written by the delta rule) given the same examples. One seed; ranges are 3.

- **combine**: 64 symbols each stand for a hidden byte; 32 operators (bit rotations, with and
  without reversal and complement); a quarter of the (operator, symbol) pairs held out.
- **rename**: in context, 6 symbols and a permutation g as pairs (a, g(a)); queries ask g(a) or
  g(g(a)); trained on half the 256 8-bit codes, tested on the other half.
- **recall** (Zoology's multi-query associative recall): n key-value pairs from 1,024 keys and
  1,024 values, then every key again in a new order; trained at n, tested at n, 2n and 4n.
- **increment**: in context, two 8-bit demonstrations of a bit-serial rule with one latent bit,
  then a query run without feedback; trained on every behaviour of the 512 rules but increment's
  and a held-out tenth. Search over the rules consistent with both demonstrations says what they
  determine: 0.88 at 32 bits, 0.73 for the held-out rules.

| exact on the unseen split | Lobe | beta to 2 | transformer 107k / 164k | nearest | associative |
|---|---|---|---|---|---|
| combine, held-out pairs | 0.64 | 0.64 | 0.42 / 0.63 | 0.00 | 0.00 |
| rename, one hop, renamed | 0.99 | 0.99 | 1.00 / 1.00 | 1.00 | 0.95 |
| rename, two hops, renamed (trained symbols) | 0.63 (0.65) | 0.62 (0.66) | 0.20 (0.20) / 0.20 (0.21) | 0.17 | 0.16 (0.17) |
| increment, 8 / 32 bits | 0.51 / 0.41 | 0.57 / 0.37 | 0.44 / 0.27 | 0.31 / 0.10 | 0.04 / 0.01 |
| held-out rules, 8 / 32 bits | 0.59 / 0.36 | 0.62 / 0.38 | 0.59 / 0.13 | 0.43 / 0.18 | 0.41 / 0.20 |

The Lobe has 140-146k parameters; the transformer column gives d 64 / d 80 where they differ.
With 5 operators every learner memorizes combine; with bytes given as bits a Hamming
nearest-neighbour vote answers held-out pairs of bit-local maps (0.88): neither is a test.

**Recall** (the text layer: predict only, 8 active fast units, no rings; one seed, 3,000 steps):

| pairs | 16 | 64 | 256 | 512 (trained at 256) | 1,024 (trained at 256) |
|---|---|---|---|---|---|
| transformer, best rate (1e-3) | 1.000 | 0.001 | 0.001 | | |
| Lobe, N_f 256 (16k state values a layer) | 1.000 | 1.000 | 0.996 | 0.902 | 0.537 |
| Lobe, N_f 1,024 (65k) | 1.000 | 1.000 | 1.000 | 1.000 | 0.962 |

The fixed state holds about one to two pairs per fast unit: at 1,024 pairs the wide Lobe recalls
0.96 with a sixth of the 393k values a layer the transformer's cache would hold, and a decoded
token still touches only k columns, so capacity costs state, not per-token work. The transformer
learns recall at 16 pairs (1e-3; 3e-3 and 1e-2 do not) and at 64 at none of 3e-4, 1e-3 and
3e-3 within these steps: an optimization limit, not a capacity one, where the Lobe's predict
compartment is recall from step 0.

**Tracking**: the running parity, sum mod 5 and product in S3 (non-abelian), each step
predicted, trained at length 64; every Lobe is exact at 64 on parity and mod 5.

| model | parity 256 | 1,024 | mod 5, 256 | 1,024 | S3, 64 | 256 | 1,024 |
|---|---|---|---|---|---|---|---|
| transformer | 0.51 | 0.50 | 0.36-0.39 | 0.24-0.25 | 0.22 | 0.18-0.19 | 0.17 |
| Lobe | 0.55-1.00 | 0.53-0.77 | 0.90-1.00 | 0.37-1.00 | 0.38-1.00 | 0.19-0.67 | 0.18-0.24 |
| beta to 2 | 0.99-1.00 | 0.76-0.93 | 0.68-1.00 | 0.29-0.86 | 0.40-0.42 | 0.19-0.26 | 0.17-0.19 |
| beta to 2, key not usage-divided | 0.96-1.00 | 0.62-0.97 | | | 0.40-1.00 | 0.21-0.53 | 0.17-0.38 |
| without fast compartments | 0.45-0.90 | 0.49-0.53 | 1.00 | 1.00 | 0.29-0.39 | 0.18-0.30 | 0.17-0.19 |
| 8 of the 16 rings quaternions | 1.00 | 0.94-1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.62-1.00 |
| the same, without fast compartments | 1.00 | 0.96-0.98 | 1.00 | 0.59-1.00 | 1.00 | 1.00 | 0.92-0.99 |

What this shows. The trained Lobe is not a lookup: it answers held-out combinations as a
transformer with more parameters does, where lookups answer none. It composes a map written in
context with itself, on symbols it never saw, at three times the transformer's rate at either
size, which answers two hops like lookup: each layer's predict compartment binds a to g(a), and
the second reads with the first's answer. Renaming costs 0.02. From two demonstrations it runs
increment at 32 bits on 0.41 of queries, against 0.27-0.33 for the transformers and 0.10 for
lookup, and half of what the demonstrations determine. Rings count exactly and the fast
compartments add drift to their counts: mod 5 alone in rings is exact at 16 times the training
length on every seed. Beta to 2 holds parity to 256 and adds drift to mod 5, and learns S3 at 64
on 1 of 6 seeds against 2 of 3 at beta to 1. Quaternion rings track S3 exactly at 4 times the
training length on every seed, where the delta rule at any beta with phase rings reaches 0.67 at
best, and hold parity to 1,024 (0.94-1.00). They cost text: enwik8 carried 2.003 with 8
quaternion rings added to the 16 (1.902 without; 8 phase rings alone 1.883), so they are a
domain's choice, as recall is. So the scaled layer keeps beta in [0, 1] and the usage-divided
key; counts belong to the rings, non-commuting state to the quaternion rings (stage 8).

Relatives. Linear attention is the fast compartment's dense corner: one compartment, dense
keys, every token written without correction, the state dropped at the window's edge (Schlag
2021); softmax attention approximates a sparse distributed memory (Bricken and Pehlevan 2021).
DeltaNet and Gated DeltaNet correct each write with a dense key and a scalar rate; RWKV-7 adds a
vector-valued rate, of which the usage-divided key is one choice, where the sparse key here gives
disjoint contexts disjoint rows. Memory layers and PEER retrieve from millions of product-key
slots learned offline (Berges 2024; He 2024); test-time training and Titans take a gradient step
a token or chunk, where a write here is closed-form. Linear recurrences with only positive
eigenvalues cannot count parity (Grazzi 2024); rings rotate, and beta extended to 2 gives the
fast compartments negative eigenvalues (stage 1). Retrieval precision at 100k tokens is
unmeasured; recall's capacity follows N_f (section 8); the field's fallback is a few attention
layers in the stack.

## 9. Build order

Each stage says what it should show. A miss is a diagnosis: find what falls short and what
works in its place.

1. **Structure** (measured, section 8): not a lookup; depth composes in context; beta stays in
   [0, 1]; counts belong to the rings; quaternion rings track S3.
2. **Two codes** (measured, section 2): 1.901 at half the private state, 1.871 at equal state.
3. **Speed** (in progress, benchmarks.md): the text layer 17.7 ms a step eager and 11.5
   compiled against the transformer's 10.0 and 7.5; with its memory it reaches the tuned
   transformer's loss in 1.2 times less compiled time (section 5). Chunks do not pay at 256 bytes as
   separate kernels (more, smaller launches); what remains is one fused kernel: sub-chunks of 64,
   each sub-chunk's (I + diag(beta) A)^-1 by block substitution on tensor cores, F carried between
   sub-chunks in the same kernel (DeltaNet's chunked form), with sparse keys; then product keys
   for the slow code. Target: the transformer's step at 256 bytes.
4. **Bits.** Section 3's front end in bits per byte, with the unit swap.
5. **Scaling.** Section 7.
6. **Images.** Two rings per scan, one turned by a column step and one by a row step; a
   bidirectional scan; CIFAR-10; classes added after training, written by the compartments
   alone, with old classes measured.
7. **Agents.** Several seeds in the maze, where the LSTM leads and recall must earn its place;
   harder memory tasks; a real-time strategy environment, BroodWarBot's game.
8. **Exact rings.** Each ring's step fixed at 1/q of a turn for a bank of moduli (2, 3, 4, 5, ...)
   and gated by the input to -1, 0 or +1 (straight-through), so a token that should not count adds
   exactly nothing; the phase an integer mod q; length curricula: counts exact at any length on
   every seed. Quaternion rings snapped to a finite group the same way.
9. **Teachers in place of backprop after training.** The slow compartment keeps learning online
   from a local error (synthetic gradients, the dopamine neurons' role), with the usage-divided
   key tested as what protects the shared units.

## 10. Open problems

- Exact counting: parity drifts past 256 steps at any beta, and the fast compartments add drift
  to counts the rings alone keep exact (stage 8).
- Non-abelian state: one delta step a token is a rank-1 update with real eigenvalues (1, and
  1 - beta along the key), so at beta 2 it reflects but cannot rotate, and a 3-cycle is a rotation
  by 2 pi / 3; rings are abelian. Quaternion rings track S3 at 4 times the training length
  (section 8); S3 is the triangle's rotation group in SO(3). Open: why they cost text 0.1 bits,
  in reset windows as well as carried (not their starting turns alone: quiet turns 2.044 to
  2.003), and exactness at any length, which needs them snapped to a finite group (stage 8).
- Recall at scale: capacity follows N_f (section 8), so 100k tokens of distinct facts needs N_f in
  the tens of thousands, which per-token decode affords (k columns) and training does not yet
  (dense (B, T, N_f) codes and T x T x N_f products): the sparse compartment kernel (stage 3).
- Rules from examples: increment from two demonstrations at 0.41, half of what they determine.
- Images trail the transformer by 1.8 points.
- Recall costs text 0.1 bits; which compartments each domain needs.
- Persistent memory forgets only by overwrite: whether that holds a long stream's knowledge, or a
  decay gate is needed. Use counts do not concentrate writes over a long stream (62k contiguous
  bytes: the largest unit's share of a write 0.19-0.21 from 8k bytes on), so the counts need no
  decay; a decay gate is Gated DeltaNet's mechanism and is judged against it (section 7).
- Unit balance: in the enwik8 model's last layer one unit is active on 90% of steps and 94 of 512
  under a tenth of their share (layers 0-2: none dead, the busiest 32 take 0.13-0.14 of
  activity). The test: a threshold per unit that tracks its own rate toward k/N, as Kenyon cells'
  excitability does (`learning/general.py`), outside the gradient.
- More compartments: the fly's compartments share the Kenyon cells' axons and differ in their
  teacher and output neuron, so more compartments are more value maps and rates over the one
  code, as predict and recall are; not partitions of the code, which divide its capacity.
- Oblique transitions' products are unbounded in principle, and nesting (brackets, stacks) is not
  regular: negative eigenvalues alone do not give it.
- When a code is full: OWM's protected-edit cost ||r||^2 / ||q||^2 as the signal to grow N.

Not taken: a phase-locking term (sin K phi) on the rings, which makes them nonlinear in their own
state and no longer a parallel sum (fixed 1/q steps give exactness free); ring phases inside the
code, which give one context different addresses at different positions and break induction
(later layers see the phases through h); the code split into compartments of 32 with 4 active
each, which cuts the fast memory's capacity eightfold.

## Sources
Green et al. 2017, Nature 546:101. Lyu, Abbott and Maimon 2022, Nature 601:92. Lu et al. 2022,
Nature 601:98. Zars et al. 2000, Science 288:672. Isabel, Pascual and Preat 2004, Science
304:1024. Aso et al. 2014, eLife 3:e04577. Nagel and Wilson 2011, Nat. Neurosci. 14:208. Schlag,
Irie and Schmidhuber 2021, arXiv:2102.11174. Bricken and Pehlevan 2021, arXiv:2111.05498. Yang
et al. 2024, DeltaNet, arXiv:2406.06484. Yang, Kautz and Hatamizadeh 2025, Gated DeltaNet,
arXiv:2412.06464. Peng et al. 2025, RWKV-7, arXiv:2503.14456. Flash-linear-attention,
github.com/fla-org/flash-linear-attention. Lample et al. 2019, product keys, arXiv:1907.05242.
Berges et al. 2024, memory layers at scale, arXiv:2412.09764. He 2024, PEER, arXiv:2407.04153.
Sun et al. 2024, TTT, arXiv:2407.04620. Behrouz et al. 2025, Titans, arXiv:2501.00663. Grazzi et
al. 2024, arXiv:2411.12537. Dai et al. 2019, Transformer-XL, arXiv:1901.02860. Martens and Grosse
2015, K-FAC, arXiv:1503.05671. Pagnoni et al. 2024, BLT, arXiv:2412.09871. Hwang, Wang and Gu
2025, H-Net, arXiv:2507.07955. Geva et al. 2021, arXiv:2012.14913. Jaderberg et al. 2017,
synthetic gradients, arXiv:1608.05343. Zeng et al. 2019, OWM, Nat. Mach. Intell. 1:364. Mahoney,
enwik8, mattmahoney.net/dc/textdata.
