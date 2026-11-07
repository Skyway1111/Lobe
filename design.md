# Lobe: one learning unit from raw bits

The general learner after `learning/general.py`. The bar: a unit built from the fly's circuits
that reads raw bits; serves an image classifier, a reinforcement-learned game agent and a text
generator; scales; generalizes by structure rather than by lookup; keeps learning after training;
and reaches a given quality in less training time than a typical transformer at every size of a
declared range (section 7). The prototype (0.75-1.15M parameters, bytes rather than bits) learns
enwik8 in fewer bytes than a transformer at approximately matched persistent state and loses on
wall time; bits,
structure and scaling are untested. This document holds the measured reference layer (section
1), the proposed layer that must keep its advantage while winning on time (sections 2-3), the
measurements, and the build order. The prototype lives outside the repository in
`../l2f-scratch/lobe-review/` (`lobe_net.py` the layer, `tasks.py` every run, `xl_control.py` the
Transformer-XL control).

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
  over 512 bytes matches two of 256 to 2e-15 in float64.
- **Slow compartment.** Learned by backprop; the covariance-preconditioned update tested in
  section 6 is the alternative.
- **Rings.** Pure rotations with no decay: they count, keep position, integrate paths, and run
  as a cumulative sum in parallel. A float phase is exact only to its precision; exact counts at
  any length need integer state mod q (stage 8).
- **Silent start.** Ring and recall readouts start at 1% of the default initialization, so they
  add noise only once reading them pays. Rings read at full scale from the start cost 0.28 bits a
  character on Tiny Shakespeare.
- **Costs**, a token, with sparse reads: about 4 d^2 for the expansion, d^2/4 the slow read, 2
  d^2 a compartment's projections and 3 k d its state, so about 7 d^2 for predict alone and 7
  more for recall with its query; the prototype computes the state densely, 12 d^2 more a
  compartment at N 4d. A transformer block costs 12 d^2 + 2 T d. Training adds a triangular
  solve a chunk. Plain PyTorch at 256 bytes: 36 ms a step for predict alone, 79 with recall,
  against the transformer's 17.

| Part | In the fly | What it is for |
|---|---|---|
| Expansion, top-k | Kenyon cells, APL | addresses: a write touches k of N rows |
| Fast and slow codes (section 2) | gamma and alpha-beta Kenyon cells | private short-term memory, shared long-term memory |
| Slow compartment | KC-to-MBON synapses learned over a lifetime | the layer's learned function |
| Predict, recall compartments | compartments that dopamine writes in one shot, each by its own rule | learning in context and after training |
| beta, u | the dopamine neuron's teaching signal | when and what to write; the reward as input makes it a reward teacher |
| Usage-divided write key | consolidated synapses that resist change | what is shared moves least (tested) |
| Rings | EPG ring, PEN rotation, PFN and hDelta | counts, positions, paths, frames |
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

This is a hypothesis: it inherits the reference's data efficiency (section 5) only by matching
it (stage 2).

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

| model | parameters | state carried a layer (values) | reset | carried |
|---|---|---|---|---|
| transformer | 859k | | 1.980 | |
| transformer, 2.75 times the steps | 859k | | 1.847 | |
| transformer, 2,048-byte windows, 8 a step | 859k | | 2.072 | |
| Transformer-XL, cache 256 | 859k | 65,536 | 2.035 | 1.980 |
| Transformer-XL, cache 512 | 859k | 131,072 | 2.052 | 1.998 |
| Lobe, predict only | 752k | | 1.991 | |
| the same, trained carried | 752k | 66,960 | 2.067 | 1.900 |
| Lobe, predict and recall, N 320 | 852k | | 2.086 | |

At equal steps:

| steps | 100 | 250 | 500 | 1,000 | 1,500 | 2,000 | 2,500 |
|---|---|---|---|---|---|---|---|
| transformer | 3.520 | 2.702 | 2.364 | 2.154 | 2.060 | 1.997 | 1.980 |
| Transformer-XL, cache 256, carried | 3.737 | 2.911 | 2.461 | 2.201 | 2.083 | 2.007 | 1.980 |
| Lobe, predict only, carried | 3.034 | 2.509 | 2.270 | 2.071 | 1.967 | 1.913 | 1.900 |

At approximately matched persistent state the carried Lobe leads both at every measured
checkpoint and passes their 2,500-step
loss before step 1,500: about 1.7 times fewer bytes, with fewer parameters. A transformer gains
nothing here from a longer cache or window. At 36 against 17 ms a step that is about 0.8 times
the transformer's speed in wall time. Reset, the Lobe matches the transformer; recall costs text
0.1 bits, confounded with the smaller N. On Tiny Shakespeare at equal steps: the transformer
2.263; the Lobe (predict only) 2.185; without rings 2.202; without rings or fast compartment
2.227.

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
a float rotation learned near pi is not pi.

## 6. Training time

Training time is bytes to the quality, times multiply-adds a byte, times wall per multiply-add.

**Multiply-adds a byte.** Sections 1 and 2: constant in context, where attention grows with it;
the bit front end divides the deep stack's share by the chunk length.

**Bytes to the quality.** Three mechanisms.

- *Circuits at step 0.* Induction (predict), counting (rings) and retrieval (recall) are in the
  layer before training. Carried, the Lobe leads at step 100 (3.034 against 3.520). Reset, no
  gain is measurable at this scale: at 300 steps on Shakespeare it trails, 2.624 against 2.591.
- *Memory carried through training.* About 1.7 times fewer bytes at approximately matched state
  (section 5), the one mechanism measured to pay. Whether it makes the slow weights specialize in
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
in layer l+1; rings count by rule. That permits generalization by structure. It does not show
that the trained model uses it, and re-reading a passage shows memory. The tests (stage 1):
held-out combinations of seen parts, renamed symbols, compositions longer than any trained, and
increment from two examples run at 32 bits, each against a nearest-neighbour memory and an
associative-memory baseline.

Relatives. Linear attention is the fast compartment's dense corner: one compartment, dense
keys, every token written without correction, the state dropped at the window's edge (Schlag
2021); softmax attention approximates a sparse distributed memory (Bricken and Pehlevan 2021).
DeltaNet and Gated DeltaNet correct each write with a dense key and a scalar rate; RWKV-7 adds a
vector-valued rate, of which the usage-divided key is one choice, where the sparse key here gives
disjoint contexts disjoint rows. Memory layers and PEER retrieve from millions of product-key
slots learned offline (Berges 2024; He 2024); test-time training and Titans take a gradient step
a token or chunk, where a write here is closed-form. Linear recurrences with only positive
eigenvalues cannot count parity (Grazzi 2024); rings rotate, and beta extended to 2 gives the
fast compartments negative eigenvalues (stage 1). The unmeasured risk at scale is retrieval
precision at 100k tokens; the field's fallback is a few attention layers in the stack.

## 9. Build order

Each stage says what it should show. A miss is a diagnosis: find what falls short and what
works in its place.

1. **Structure**, cheap and first: section 8's tests, and beta in [0, 2] on the tracking tasks.
   What they show shapes what is scaled.
2. **Two codes** (section 2) against the reference on enwik8, carried, at matched state: it should
   keep 1.90.
3. **Speed.** The compartments on fla's chunked DPLR with identity decay, checked against the
   prototype's solve on outputs, gradients and carried state; a profile; a sparse kernel only
   where the profile shows what it must save; product keys for the slow code; `torch.compile`.
   Target: the transformer's step at 256 bytes.
4. **Bits.** Section 3's front end in bits per byte, with the unit swap.
5. **Scaling.** Section 7.
6. **Images.** Two rings per scan, one turned by a column step and one by a row step; a
   bidirectional scan; CIFAR-10; classes added after training, written by the compartments
   alone, with old classes measured.
7. **Agents.** Several seeds in the maze, where the LSTM leads and recall must earn its place;
   harder memory tasks; a real-time strategy environment, BroodWarBot's game.
8. **Exact rings.** Integer state mod q, length curricula, ring selection: counts exact at any
   length on every seed.
9. **Teachers in place of backprop after training.** The slow compartment keeps learning online
   from a local error (synthetic gradients, the dopamine neurons' role), with the usage-divided
   key tested as what protects the shared units.

## 10. Open problems

- Exact counting: parity drifts past the training length (stage 8).
- Images trail the transformer by 1.8 points.
- Recall costs text 0.1 bits; which compartments each domain needs.
- Persistent memory forgets only by overwrite: whether that holds a long stream's knowledge, or a
  decay gate is needed.
- Oblique transitions' products are unbounded in principle, and nesting (brackets, stacks) is not
  regular: negative eigenvalues alone do not give it.
- When a code is full: OWM's protected-edit cost ||r||^2 / ||q||^2 as the signal to grow N.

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
