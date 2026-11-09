# Lobe: one learning unit from raw bits

The general learner after Learn2Fly-Connectome's `learn2fly/learning/general.py`. The bar: a unit
built from the fly's circuits that reads raw bits; serves an image classifier, a
reinforcement-learned game agent and a text generator; scales; generalizes by structure rather than
by lookup; keeps learning after training; and reaches a given quality in less training time than a
typical transformer at every size of a declared range (section 7). On enwik8's bytes, 2,500 steps,
the current layer (four product-keyed fast memories a layer in the upper two, their reads gated by
agreement, a dense squared slow code that reads what they retrieved, Muon) reads 1.714-1.716 bits a
byte in independent 256-byte windows and 1.518-1.520 with its memory carried at 829k parameters,
three seeds. Each baseline is at its best measured rate: the transformer given the Lobe's width-4
causal convolution reads 1.747, RWKV-7 1.802 and 1.706 carried, Gated DeltaNet 1.901 and 1.832.
The Lobe leads at 0.1M, 0.9M and 12.9M parameters, by less as size grows (at 12.9M 1.545 and 1.364
against 1.568, and RWKV-7's 1.469 carried), because its lead is a head start that training narrows:
at four times the steps it holds 0.009 at 12.9M (1.427 against 1.436, section 5).
Bits are untested. This document holds the measured layer and what
training builds in it (section 1), the two codes (section 2), the measurements, and the build order.
The code: [architecture.md](architecture.md).

## 1. The layer (measured)

The fly has two learning systems. The mushroom body binds what it senses to outcomes: a sparse
Kenyon-cell code addresses output synapses that dopamine neurons write in one shot, compartment
by compartment, each compartment with its own rule. The central complex computes: heading is a
bump's phase on the EPG ring, PEN neurons rotate it by angular velocity (Green 2017), and PFN
and hDelta neurons add vectors as sinusoids (Lyu 2022; Lu 2022). A Lobe layer is both around two
learned codes. On the residual stream h (B, T, d), with x = LN(h) plus a causal width-4 depthwise
convolution:

    c_t = relu(top-k(W_e x'_t))                     slow code: N units, k = N/16, unnormalized
    s_t = W_s c_t                                   slow compartment, learned by backprop
    f_t = normalize(top-k(W_f x_t))                 fast code: N_f units, 8 active
    F_t = F_{t-1} + delta_t f_{t-1}^T               the fast compartment, written in context
      delta_t = beta_t (u_t - F_{t-1} f_{t-1}),  u_t = W_u x_t,  beta_t = sigmoid(w_b . x_t)
      r_t = F_t f_t                                 predict: what followed contexts like this one
    l_t = (1 - g_t) l_{t-1} + g_t u_t               the latch, g_t = sigmoid(W_g x_t), a gate a value
    Q_t = Q_{t-1} snap(exp(W_w x_t))                quaternion rings in 2I (counting domains)
    m_t = W_m (o_t r_t) + W_l (o'_t l_t) + W_r rot(Q_t),  (o_t, o'_t) = sigmoid(W_o x_t)
    h <- h + m_t + s_t,  x'_t = LN'(h_t + m_t) + (x_t - LN(h_t))    the slow code after what the layer read

- **Fast compartment.** A write at beta 1 makes the read exact for its key; the key is unit
  length, so the delta rule's write vector is the key itself. Where a sequence binds many items
  in context (section 8) the write vector divides the key by each unit's use count, forgotten at
  1% a step and rescaled to meet the key at 1: diagonal recursive least squares with forgetting,
  which steers a write onto the less-used units (`forget`; text 1.635 against 1.633, neutral).
  Each unit's next use applies `decay**gap` to skip idle steps. Counts allocate
  O(B N_f + B T k) scratch, not O(B T N_f). The CPU uses the same forgetting rule.
  On the GPU the memory runs 16 steps at a time
  (`kernels.sparse_delta`): within a chunk, (I + diag(beta) A) delta = diag(beta) (u - K F) with
  A_tj = k_t . h_j from the codes' index matches (DeltaNet's WY form on sparse keys); between
  chunks, a gather and a scatter of the rows the chunk's keys and reads select, so its cost is
  independent of N_f. The carried F is updated in place, in int8 rows too, and the backward walks
  back from F_T a chunk at a time. Recall (key f_t, read a query code) is the same kernel. In
  text the compartment sits in the upper half of the stack only.
  Its code can be product-keyed (`pk`): unit (i, j) of an m1 x m2 grid scored a_i + b_j, the
  top k found among each side's top k without forming the grid; with F's values from their own
  narrower map (`fast_dv`, the latch keeping d), 2,048 units 16 values wide hold today's state
  at equal parameters and read 0.027 better carried (section 5). Split into independent memories
  (`fast_heads`, each its own key, values and rate), four of 1,024 x 16 read 0.023 better again
  at twice the values, about half today's bytes in int8 (section 5). Each memory's read is gated
  by its agreement with the others (`agree`): times 2 sigmoid(w cos + b), with cos taken between
  its output and the others' summed. A collision in one memory is mostly not another's (shared a
  fifth to a quarter of the time, though 3.6-3.8 times chance, section 5), so the gate discounts
  it (0.003 carried at equal time, section 5). When served, every unit can
  split in two by fixed random planes on the shared key projection (`grown`). Each child inherits
  its parent's row, so the read is unchanged at the split and a passage holds longer (section 5).
  Trained straight-through (`st`: the forward's top k, the backward the code over every unit), a
  read gets a gradient toward an address it did not select, and the structure tests' upper layer
  composes at the query (section 8); text, whose every row is written, diverges under it.
- **Latch.** What training built for itself out of the fast compartment (below), given its own
  gate a value dimension, its own output map and a read gate, as the fast read has; a parallel
  linear scan (`kernels.lscan`). Its time constants start log-uniform over 1 to 256 steps.
- **Slow compartment.** Unnormalized, so its output carries the code's magnitude: normalized, it
  read 512 directions of one length, a lookup. It runs last in the layer (`seq`, a sequential
  block): its code reads the stream with the memories', latch's and rings' outputs added, through
  its own LayerNorm, plus the convolution's term, so the layer's nonlinearity acts on what the layer
  retrieved. Read in parallel from x, as before (x'_t = x_t), the top layer's memory reached the
  logits through a LayerNorm and a linear head only (section 5).
- **Rings.** Quaternion rings turn by the input, Q_t = Q_{t-1} exp(W_w x_t), a prefix product
  (`kernels.scan`), read through the rotation they apply. Snapped (straight-through) to the
  nearest of the binary icosahedral group's 120 elements, every product stays in the group, so a
  count or permutation is exact at any length. The read sees the rotation, so the states are 2I
  modulo sign, the icosahedral group A5: rotations of order 2, 3 and 5, and the triangle's group
  S3, which 2I itself (one element of order 2) does not contain. The carried quaternion is snapped back to its element at each chunk's
  end, so float drift (6e-5 after a million steps) never accumulates past a chunk. Boolean
  registers (`bregs`) are the same idea for maps that forget: each step one of keep, flip, clear
  and set, an exact affine scan. Affine registers over F_p (`aregs`) take that to counts modulo
  any prime: a one-hot state, each step one of the p^2 maps s -> a s + b (a and b chosen apart),
  composed as integer pairs, exact at any length, read at 0.01 at the start so that the registers
  that hold a count are the ones read (section 8). Phase rings (one angle a ring, a cumulative sum) remain an option; they
  drift, and whole-step rounding stops them learning. Rings cost text 0.07-0.1 bits, so text runs
  without them.
- **Carried state.** F, the last code, the latch, the convolution's last three inputs and the
  rings carry across chunks, documents and episodes: one call over 512 bytes matches two of 256
  to 1e-6 in float32 with TF32 off. The text model carries 33,296 values in each upper layer and
  512 in each lower, 67,616 in all, a quarter of Transformer-XL's 262,144 at cache 256. F stored in
  8 bits (each row scaled) read enwik8 as fp32 did in the earlier layer (1.900 against 1.901).
- **Costs**, a token: about 8 d^2 for the slow compartment, 2 d N_f for the fast code, 4 d^2 for
  the projections and gates, and 3 k d for the fast state; a transformer block costs 12 d^2 + 2 T
  d. Decoding, a compartment reads and writes only the k columns of F its keys select, whatever
  N_f and the context.

**Dense squared slow code.** In the two-code layer, `raw=True, square=True, k>=N` replaces the slow code with
`relu(W_e x)^2`. Each active feature is quadratic in x, with no extra projection or parameters.
The dense matrix products already visit every slow weight, so removing top-k saves selection
work. The fast code stays sparse. This follows Primer's squared rectifier, tested here beside
the Lobe's latch and sparse memory. The text model has 827,144 parameters. Latch-only layers
allocate neither fast readout weights nor recall queries.

Five paired seeds, 2,500 steps at 0.012, identical draws and initialization within each pair.
Section 5 holds validation results. On the untouched evaluation split:

| slow code | held-out reset | held-out carried |
|---|---|---|
| sparse rectified | 1.7442 | 1.5771 |
| dense squared | 1.7294 | 1.5652 |

Held-out means the final million enwik8 bytes, excluded from candidate selection. Every seed
improves. The paired 95% t interval for the carried reduction is 0.00993 to 0.01395 bits per byte,
and 0.01268 to 0.01694 reset. These intervals describe seed variation on this fixed corpus.
The initial one-seed screen also tried sparse squared features, 1.6235 carried, squared fast
keys, 1.6296, and native Muon on hidden matrices, 1.6061, against 1.6280 for AdamW. Muon's run
took 77 s against about 31 s for the other warmed trials, so it is not the default. No optimizer
implementation or new dependency is added. Halving the dense squared slow width to 224 gives
596,872 parameters and costs 0.043 bits carried on seed 0. Width 384 gives 761,352 parameters
and 1.631 carried, near the full sparse baseline. The full width stays for quality.

This activation is optional. In three paired seeds, held-out composition rises from
0.859-0.909 to 0.920-0.943, and MNIST improves on every seed. Renamed two-hop reasoning is
neutral, 0.628 versus 0.627 mean. Long increment is mixed, 0.322 versus 0.303 mean at 32 bits.
Sparse squared features give 0.335 there but hurt other rule rows. One dense squared modulo-5
seed fails, 0.54 at length 1,024, where all three sparse baselines are exact. Parity and S3
remain exact on all three dense squared seeds. Keep the sparse rectifier for counting and
rules. The text activation is not a universal replacement.

A separate dihedral-ring prototype stores an orientation sign and an integer phase modulo 210,
with no element table. At 16 rings it saves 12,320 parameters across two layers against 2I.
One seed reaches 1.00 on modulo 5, but only 0.997 parity, 0.989 S3 and 0.988 modulo 7 at length
1,024. It is not included in the module. Smaller periods and learned subgroup selection are untried.

Reproduce the text candidate with
`python -m lobe.tasks text lobe-predict+f256+fk8+r0+raw+uniform+latch+h2+b16+n448+square+kall+adamw+carry --data enwik8 --lr 0.012 --seed 0`.
Seeds 0 to 4 form the paired comparison. Omit `+square+kall` for its baseline. Raw trial results
and checkpoints are in `data/research-nov7/`. The current text candidate, Muon and the
product-keyed fast memory (section 5):
`python -m lobe.tasks text lobe-predict+f1024+pk32+fdv64+fh4+pkr16+fk8+r0+raw+uniform+latch+h2+b16+n500+square+kall+carry+agree+seq --data enwik8 --lr 0.012 --T 1024 --batch 16 --chunks 1`
(omit `+seq` for the parallel block).

**What training builds.** The earlier layer (one normalized code, usage-divided keys, the fast
compartment in every layer, 1.768 carried) was taken apart on enwik8's validation. Its fast code
was led in every layer by units active on every step: one unit carried 96% of layer 0's code
energy (value 0.979), three units 98% of layer 1's, 76% and 70% in layers 2 and 3. A column of F
read and written every step is a gated integrator: the trained compartment was mostly a latch of
d values, with the hashed memory a few percent of the read. Its slow code was limited by the
rectifier, not the top k (half the 32 selected were zero), and normalized to one length. The
usage-divided key is inert for a one-hot key. Given a latch, the fast code stops building one
(no unit active on every step; participation 2.6-5.5) and its memory is worth 0.2 bits (the latch
alone: 1.860). A homeostatic threshold that forbids always-active units without a latch costs
0.024 bits. Each change, carried and reset at 1.2e-2 against the earlier layer's 1.768 and 1.919:

| change | reset | carried |
|---|---|---|
| slow code unnormalized | 1.884 | 1.743 (8e-3) |
| use counts off | 1.898 | 1.752 (8e-3) |
| both | 1.854 | 1.713 |
| a scalar latch, 516 parameters | 1.857 | 1.700 |
| a latch with a gate a value (slow code 448 wide: equal parameters) | 1.830 | 1.663 |
| with a read gate | 1.834 | 1.666 |
| fast compartment in layers 2-3 only | 1.814 | 1.650 |
| and the slow code 512 wide (equal parameters) | 1.808 | 1.643 |
| the fast compartment in layer 3 only (826k) | 1.810 | 1.658 |
| 16-bit selection | 1.808 | 1.645 |
| the latch through its own output map (slow code 448: equal parameters) | 1.801 | 1.636 |
| and a read gate on the fast read (2 seeds) | 1.796 | 1.632-1.633 |

Seeds differ by 0.002-0.005. Not kept, against the row above each: a dense rectified slow code
(0.007 worse on two seeds, 1.2 ms faster); 1,024 fast units 32 values wide at equal state
(1.790); streams of 32 chunks (1.782); streams that jump elsewhere at a chunk (p 0.25: 1.686,
unrelated text then costs the memory 0.059 bits, not 0.089; p 0.05: unchanged, 0.079); fast keys
signed, the k largest in magnitude (1.647; recall in capacity 1.00, rename's two hops 0.54-0.56);
a latch divided by its gates' mass, an average from the first step (1.645: the cold start is not
the latch); the slow code less its (k+1)-th value, APL as subtraction (2.062: training goes
backward); reading F_{t-1} before the write (rename 0.55-0.58); W_m tied to W_u^T (rename
0.44-0.51); no weight decay on biases and norms (1.635, the transformer 1.897: the gate biases'
time constants decay, the loss does not mind at 2,500 steps); 512-byte gradient spans at half
the batch (1.628 carried, 1.809 reset); product keys for the slow code, 729 units scored from
two halves of 27 (1.691; at d 512, 3,600 units against 2,048 dense: 1.517 against 1.466, though
26% faster than the transformer at d 1,024).

| Part | In the fly | What it is for |
|---|---|---|
| Expansion, top-k | Kenyon cells, APL | addresses: a write touches k of N rows |
| Fast and slow codes (section 2) | gamma and alpha-beta Kenyon cells | private short-term memory, shared long-term memory |
| Slow compartment | KC-to-MBON synapses learned over a lifetime | the layer's learned function |
| Fast compartments | compartments that dopamine writes in one shot, each by its own rule | learning in context and after training |
| beta, u | the dopamine neuron's teaching signal | when and what to write |
| Latch | none claimed | what training built from an always-active unit |
| Use counts forgotten | none claimed | writes onto less-used units while a sequence binds |
| Rings | EPG ring, PEN rotation, PFN and hDelta | counts, positions, paths, frames |
| Rings snapped to a finite group | the EPG ring's discrete wedges | counts and permutations exact at any length |

## 2. Two codes

The earlier layer shared one code between its slow and fast compartments, so private fast state
grows with N: N d values a compartment per stream, 512 MiB fp32 at N 2^20 and d 128. The layer
separates them, as the fly does: gamma Kenyon cells feed the compartments that hold
short-term memory, alpha-beta cells those that hold long-term memory (Zars 2000; Isabel 2004;
Aso 2014). The anatomy motivates the split; capacity and kernels decide its sizes.

- **Fast code.** Its own top-k, width N_f fixed and independent of model size, k fixed.
  Private per stream: 2 N_f d values a layer for two compartments, 2 MiB fp32 at N_f 256 and d
  1,024. The sparse kernel's step costs the same at any N_f; its F lives in L2.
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
| one code, N 512 | 752k | 66,960 | 2.068 | 1.902 |
| two codes, N_f 512 | 1,016k | 66,960 | 2.030 | 1.871 |
| two codes, N_f 256 | 884k | 33,680 | 2.052 | 1.901 |
| two codes, N_f 256, slow N 2,048 | 2,463k | 33,680 | 1.918 | 1.774 |
| transformer | 859k | | 1.980 | |

Two codes keep the one-code layer's 1.90 at half the private state, and lead it at equal state.
Widening the slow code adds parameters, not per-stream state; whether that beats a transformer
of equal parameters is section 7's question.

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
- **Images.** In the prototype 4x4 patches in raster order, classified from the last step or the
  mean of steps; as bits, the pixel stream with rings for its frame. Classes added after training
  are writes; whether they stay off the old classes' units is measured (stage 6).
- **Game agents.** Each step is the observation, last action and last reward in, a policy and
  value out, trained by actor-critic. With the reward as input, beta and u act as the dopamine
  teacher, and the latch holds what an episode taught (where the goal was). Rings integrate
  self-motion and keep timers. For a real-time strategy game a frame is a set of entity tokens
  through the same layer, the compartments carry the match, and the cost a token stays constant
  as the match runs, where attention over the match's history could not.
  The Brood War agent is BroodWarBot's `rl/lobe` (the repository beside this one): per race four
  modules, each two Lobe layers over a match's ticks with each tick's unit rows pooled into its
  token, joined by neural pairing's link and trained from scratch by self-play; its results are
  in that repository's research.md, The Lobe bot.

## 5. Measurements

One seed unless stated. Text and images use d 128 and 64 with 4 layers; agents and tracking use
d 64 with 2.

**Text: enwik8.** Raw bytes; 90M for training and the next 1M for validation. 2,500 steps of
64 x 256 bytes from random starts process 41M bytes, about 33M distinct. Reset: validation in
independent 256-byte windows. Carried: trained on 64 streams of 8 consecutive chunks, validation
read as 16 contiguous streams with every carried state kept.

The comparators use their best measured learning rates. The Lobe is section 1's text
layer: predict only, the fast compartment (N_f 256, 8 active) in layers 2-3, the latch in every
layer, the slow code 448 wide, no rings.

| model | learning rate | parameters | state carried (values, 4 layers) | reset | carried |
|---|---|---|---|---|---|
| transformer | 1.2e-2 to 2.4e-2 | 859k | | 1.894-1.895 | |
| Transformer-XL, cache 256 | 1.2e-2 | 859k | 262,144 | 1.981 | 1.929 |
| transformer, the Lobe's convolution on the attention's input, 2 seeds | 1.2e-2, 2.4e-2 | 862k | | 1.802-1.817 | |
| Gated DeltaNet, 4 heads | 1.2e-2 | 867k | 20,992 | 1.928 | 1.865 |
| the earlier Lobe | 8e-3 to 1.2e-2 | 860k | 134,656 | 1.908-1.919 | 1.768 |
| Lobe, sparse rectified, 5 seeds | 1.2e-2 | 827k | 67,616 | 1.795 | 1.633 |
| Lobe, dense squared, 5 seeds | 1.2e-2 | 827k | 67,616 | 1.779 | 1.620 |

Gated DeltaNet (`gdn`) is fla-org's layer in plain torch, chunked: q, k and v through a width-4
convolution and SiLU, unit keys, Mamba-2's decay, the read normed and gated, an MLP 3.5d wide for
equal parameters. At 2 heads (`heads2`) its rates read 1.911 (3e-3), 1.881 (6e-3), 1.876
(1.2e-2) and 1.880 (2.4e-2) carried; 1 head, 70,144 values carried (the Lobe's state), 1.903;
4 heads, the default, 1.865. At the Lobe's state under Muon, one head 128 wide (70,144 values,
equal parameters) reads 1.983-1.984 reset and 1.864-1.871 carried against 4 heads' 1.905 and
1.836: more state widens its carried gain (0.119 against 0.069), and one decay and rate for the
whole state costs more in-window (0.078). Gated DeltaNet-2's separate erase and write gates
(arXiv:2605.22791, its decay kept a scalar a head) do decouple (the per-token correlation of
their means is -0.36 to 0.22) and help when added (1.891 and 1.826, 999k parameters), but cost
more than the MLP width that pays for them (2.5d: 1.913 and 1.849). The conv transformer
read 1.843 at 6e-3 and 1.844 at 1.6e-2; squared rectifiers in its MLP cost it 0.027 (1.829).
Given 2,048 bytes of context at equal bytes a step (batch 8), the length a carried Lobe stream
trains on, it reads 1.797 (1.2e-2) and 1.804 (6e-3) in 2,048-byte windows: attending further
back does not buy what the carried memory does.

**Muon.** Text runs train the hidden matrices (2-D, both sides 16 or more, not the byte embedding
or head) with Muon at AdamW's rate, its update scaled to AdamW's RMS, and the rest with AdamW;
`+adamw` gives every number above. Newton-Schulz runs on same-shape batches and the step replays
as one CUDA graph (benchmarks.md). Seed 0, AdamW against Muon:

| model | AdamW | Muon, 1.2e-2 | Muon, 2.4e-2 |
|---|---|---|---|
| Lobe, reset / carried | 1.778 / 1.617 | 1.751-1.753 / 1.589-1.590 | 1.754 / 1.590 |
| conv transformer, reset | 1.802-1.804 | 1.761 | 1.747-1.748 |
| Gated DeltaNet, reset / carried | 1.928 / 1.865 | 1.905 / 1.836 | 1.912 / 1.845 |

Muon closes the windowed lead (the conv transformer 0.004-0.006 ahead, one seed) and keeps the
carried one (0.246 over Gated DeltaNet). What the trained weights show: under AdamW one direction
dominates each matrix. The Lobe's expansions W_e and W_f have stable rank 6-10, their top
singular value twice the second and its direction the input's token-shared mean (|cos|
0.91-0.95); the transformer's mlp.0 has 9-10. Under Muon they have 24-54 and 50-61, and the slow
code is active on 0.15-0.23 of tokens, not 0.10-0.14 (no unit is dead under either). Where the
gain sits differs: Muon on qkv and mlp.0 alone gives the transformer all of it (1.759), Muon on W_e
and W_f alone gives the Lobe a third (1.770 and 1.608), and on its other matrices three quarters
(1.758 and 1.598). The mean direction is used, not wasted: the expansions' input less a running
mean, under AdamW, costs 0.05-0.08 (Lobe 1.857 and 1.674, transformer 1.848). AdamW gives the
dominant direction the minor directions' share of each step. Of W_e's cumulative update, projected
on its input's principal directions, AdamW puts 0.07-0.08 on PC1 (the mean, |cos| 0.94-1.00) and
0.58-0.66 on PCs 33-128 (stable rank 9-10); Muon puts 0.013-0.021 and 0.78-0.82 (stable rank
38-53). The product-keyed W_f's update avoids PC1 under both (0.001-0.002). Under Muon the fast code's
rarest tenth of units (active on 0.9% of bytes) gets 0.56-0.58 of the commonest tenth's (7-8%)
update norm, the slow code's rows nearly even (0.89-1.02); W_f's rows are no more coherent than
random under Muon (mean |cos| 0.074 against 0.071), 0.17 under AdamW. NorMuon (Li 2025: each output unit's
update divided by its running root-mean-square, rate 0.05), the trial of that imbalance, changes
nothing measurable: the Lobe reads 1.758/1.596, 1.753/1.590 and 1.750/1.587 at 6e-3, 1.2e-2 and
2.4e-2 against Muon's 1.761/1.599, 1.751/1.589 and 1.754/1.590; the conv transformer 1.753,
1.757 and 1.784 at 1.2e-2, 2.4e-2 and 4.8e-2 against 1.761, 1.747 and 1.783; Gated DeltaNet
1.897/1.830 against 1.905/1.836. Why: the imbalance does not accumulate. Over the run the
rarest tenth of fast units' rows travel 0.82-0.94 of the commonest tenth's distance from
initialization under Muon and 0.90-0.99 under NorMuon, and those units carry 3% of the fast
code's reads either way. The Lobe's rate under Muon is flat from 1.2e-2 to 2.4e-2. Muon's momentum
(the sequential candidate, an outside review's sweep): Nesterov at 0.95 reads 1.714/1.518, plain
momentum 1.721/1.526, Nesterov at 0.98 1.735/1.543, plain 1.742/1.548, in the order of the weight
each puts on the step's own gradient (0.0975, 0.05, 0.040, 0.020). At 10,000 steps 0.98 reads
1.640/1.454 against 1.621/1.432, its loss rising from 1.762 at step 1,000 to 1.809 at 1,500. The
per-batch gradient is about 89% noise (below), yet averaging more of it loses at both lengths:
the update pays for being current, not for being averaged. 0.95 with Nesterov stays.

**The fast memory, under Muon.** Three seeds at equal parameters against 1.751-1.758 reset and
1.589-1.594 carried. A write's disturbance to another key's read is a (rho u - F k)(k_t . f_s):
a write gate scales the useful change and the disturbance together, so only the code, its
overlap sum_s (k_t . f_s)^2 with the last 255 reads, moves their ratio.

- Product keys (`pk`, Lample 2019): fast unit (i, j) of an m x m grid scored a_i + b_j from two
  m-wide projections, 2md weights in place of m^2 d. At N_f 256 the code is worse per unit: 1.775
  and 1.613 with the 57,792 freed parameters spent on the slow code (504), 1.785 and 1.627
  without; its keys overlap the past reads more (1.36 and 1.64 in layers 2 and 3, against 1.29
  and 1.52) and it writes more weakly (erase rate 0.32 against 0.36). Its units are nearly free,
  so equal parameters buy 1,024 (32 x 32, slow code 496): 1.749-1.750 and 1.569-1.570, carried
  0.023 better and reset 0.005. Why: the overlap halves (0.67 and 0.74), and with half the
  interference the memory writes harder (erase rate 0.52 and 0.38, updates a |u - F k| twice the
  size; whether each is more useful is unmeasured). The carried state is 3.9 times larger.
- The same state, more addresses and narrower values (with Astra): F's values from their own map
  (`fast_dv`), the latch keeping 128, slow code paid by what the narrower maps free.

  | units x values | reset | carried | overlap, layers 2 / 3 |
  |---|---|---|---|
  | 256 x 128 | 1.751-1.758 | 1.589-1.594 | 1.29 / 1.52 |
  | 512 x 64 (one seed) | 1.755 | 1.585 | 0.80 / 1.26 |
  | 1,024 x 32 | 1.748-1.750 | 1.570-1.571 | 0.57 / 0.76 |
  | 2,048 x 16 | 1.742-1.747 | 1.563-1.567 | |
  | 4,096 x 8 (one seed) | 1.743 | 1.582 | |

  Carried follows the keys' overlap, not the value width: 2,048 x 16 reads 0.027 better carried
  and 0.010 reset at today's state, and 1,024 x 32 with the slow code held at 448 (8% fewer
  parameters) still 0.013 carried, so addresses are the cause. Values narrow freely because a
  fixed projection P commutes with the write, P (F + beta (v - F k) k^T) = P F + beta (P v - P F k)
  k^T: a narrow memory is a closed recurrence, and training picks its directions. Read through
  its best 32 output directions without retraining, the 1,024 x 128 memory loses 0.010 (64: 0.0002,
  16: 0.056); trained 32 wide, nothing. At 8 values carried falls back. Four active units of 256
  or 1,024 read worse (1.595, 1.581). The write gate adds 0.005 at 32 values, nothing at 16. The
  step was 6-8% slower eager, launches rather than arithmetic (equal parameters are equal
  multiply-adds here); graphed, launches cost nothing (benchmarks.md).
- Precision: the delta rule stepped with each written unit's row rounded after every write reads
  as fp32 to four places in int8 with a per-row scale, fp16 and bf16, on 8,192-byte streams of
  the 1,024 x 128 and 2,048 x 16 memories (the path is live: int4 costs 0.006, zeroing the writes
  0.283). In int8 with a 16-bit scale, 2,048 x 16 holds 37 KB a layer against today's 131 KB in
  fp32. Hypothesis: each write measures its error from the rounded F, so it corrects the last
  rounding; the check is the read's error against fp32 staying flat along a stream. Carried
  between calls in int8 (`int8_rows`, a 16-bit scale a unit's row), the trained 2,048 x 16 model
  reads the same decoding one byte a call (1.6460 against 1.6461) and in 256-byte chunks
  (1.5313), its state 80 KiB a stream against 264 KiB. The kernel updates the int8 rows in place,
  each written row requantized once a chunk with every step's share (bit-identical to that
  rounding emulated in float64): the candidate reads 1.6081 byte by byte from either state, 152.8
  KiB a stream against 520.8, and a byte takes no longer (3.62 ms against fp32's 3.67 at batch
  16; 10% longer when each call converted the whole bank).
- Where the gain lives (2,048 x 16 against 256 x 128). Zeroing a layer's read costs layer 2
  0.211 and layer 3 0.046, against 0.159 and 0.103. Of a write's overlap with past reads, the
  share whose read was followed by the byte now written (x[s+1] = x[t]) rises from 0.28 to
  0.46-0.52: the incompatible overlap falls fourfold (0.93 and 1.09 to 0.23 and 0.24), the
  compatible one by a third. Re-running a chunk with one write's rate at 0, a layer-2 write's net
  effect on the bytes after it is about the same (+0.114 bits against +0.108) but arrives later,
  91% of it after its own chunk against 32%: associations the others no longer overwrite serve
  reads hundreds of bytes on. In both models about half the writes (0.44-0.54) do net harm. The
  memory's gain over the same model reset is set within two chunks and flat to the end of the
  62.5k-byte streams (2,048 x 16: 0.167 in chunk 1, 0.195 in chunks 2-8, 0.168-0.194 after;
  256 x 128: 0.154, 0.175, 0.152-0.168): a window of the last 1-2k bytes, nothing older adding.
  Which half is not known when writing (the candidate, 32 windows, 5,120 writes a layer each
  removed alone, its utility the bits saved over the rest of its window): the rate, the error
  |u - F k|, the key's overlap with the last 256 reads, the surprise of the byte written and the
  key's largest value rank the harmful writes at AUC 0.49-0.53, a linear score of all of them at
  0.53 (held-out R^2 0.013-0.016), and dropping the quarter it calls most harmful would save 0.005
  bits a write of an oracle's 0.043 in layer 2 and 0.001 of 0.018 in layer 3. Writes help on
  average (0.003 and 0.006 bits) and individually as often harm: no rule that sees only the write
  could remove the harmful half.
- Gradient spans longer than the 256-byte chunk, at equal bytes a step and the same wall time
  (`--T 1024 --batch 16 --chunks 2`): carried 1.552-1.556 on three seeds against 1.563-1.567,
  0.011 better (512 x 32: 1.557; 2,048 x 8 with no state carried between steps: 1.556), reset
  unchanged. The prediction that writes would learn to last is refuted: a layer-2 write's
  benefit arrives sooner (within its chunk +0.032 against +0.010, after it +0.042 against
  +0.104), the share of writes that help is unchanged (0.51-0.55), and the memory's gain rises
  about 0.01 at every depth without extending its window (0.177, 0.201, 0.207 by chunks 1, 2-8,
  8-32). What moved: the two fast memories together are worth 0.309 against 0.295, the gain, and
  they cover for each other twice as much (zeroing both costs 0.076 more than zeroing each, against
  0.038), so either alone looks less critical (layer 2 0.180 against 0.211). The latch is a local
  mixer, not a long memory: its time constants have median 4 steps in every layer, at most 4% past
  256, under either span, and layer 0's is worth 0.22-0.30 bits. In the sequential candidate the
  top layer's is both: each channel's median 1/g over validation tokens is 4.3, 8.4, 4.9 and 21.9
  in layers 0-3 (the gate biases alone 4.3-5.4, from 16 at the start), and layer 3's 42 channels of
  128 past 64 steps have the largest outputs (RMS 3.2 against 2.0-2.4), 42% of its read energy and
  0.083 bits zeroed (layer 1's 28: 0.039). Slow channels are not starved by the gate's scale (an
  outside review's hypothesis); layer 0's latch is read through a gate averaging 0.14. Width moved
  from layer 0 to layer 3 at equal parameters (64 and 192 wide) reads 1.710-1.715/1.514-1.520 on
  three seeds against 1.714-1.716/1.518-1.520, within the seeds: layer 3 keeps the same third long
  (62 of 192 past 64 steps, worth 0.111 against 0.083), and layer 1's long channels fall from 28 to
  17 (0.039 to 0.020), so training moves long integration between layers rather than lacking it.
  Layer 3's gate bias decayed toward its log-uniform start instead of 0 reads 1.716/1.520: the bias
  holds (median 15.7 steps), 52 channels hold long, and they are worth 0.081. The input-dependent
  gate decides which channels last; neither is kept.
- Several independent memories a layer (`fast_heads`: each its own product key, values
  (fast_dv / heads wide) and rate, folded into the kernel's batch), against the 2,048 x 16
  candidate (1.744-1.746 and 1.552-1.556 with 1,024-byte spans), equal parameters:

  | memories x units x values | values a layer | reset | carried |
  |---|---|---|---|
  | 1 x 2,048 x 16 | 32,768 | 1.744-1.746 | 1.552-1.556 |
  | 2 x 1,024 x 16 | 32,768 | 1.745-1.748 | 1.544-1.546 |
  | 4 x 1,024 x 8 (one seed) | 32,768 | 1.745 | 1.543 |
  | 4 x 512 x 16 (one seed) | 32,768 | 1.758 | 1.554 |
  | 1 x 4,096 x 16 (one seed) | 65,536 | 1.741 | 1.550 |
  | 4 x 1,024 x 16 | 65,536 | 1.743-1.745 | 1.529-1.533 |
  | 4 x 2,048 x 16 (one seed) | 131,072 | 1.743 | 1.526 |
  | 8 x 1,024 x 16 (slow code 352, one seed) | 131,072 | 1.755 | 1.530 |

  Given twice the values, four memories gain 0.023 carried where one memory with more addresses
  gains 0.002: independent keys and rates are worth more than size, as Gated DeltaNet's heads were.
  Half the values cost 0.013-0.024 (1,024 x 16: 1.565; 2,048 x 8: 1.576; 2 x 512 x 16: 1.567). Each
  memory needs 1,024 addresses (512 read worse) and its own key projections, which is what eight
  memories pay for in slow code and reset. Four of 1,024 x 16 in int8 (lossless here too, 1.5543
  both ways) are 73.7 KB a layer, 0.56 of today's 131 KB. More addresses in one memory (4,096 to
  16,384) leave enwik8 flat but hold a passage far longer: one repeated after 1k, 4k and 16k bytes
  of other text is helped by 0.499, 0.221 and -0.058 bits at 2,048 units and 0.736, 0.500 and 0.176
  at 16,384. Retention is capacity-limited, though text past it repeats: a fifth of bytes continue
  an exact repeat of 6 or more bytes from 1k-16k back, worth 0.006 to an exact predictor at 12.9M
  (below).
  Addresses can be added at serving time without training (`grown`). Every unit splits in two by
  a fixed random plane on the shared rank-16 key projection and its children inherit its row, so
  the next read is unchanged (1e-6). The candidate holds a passage 1k/4k/16k/64k bytes on by
  0.441/0.256/0.050/0.009 bits ungrown and, split at once, by 0.624/0.500/0.199/0.041 at 4 times
  the rows, 0.727/0.676/0.387/0.140 at 16 and 0.783/0.778/0.534/0.281 at 64. Splitting at once
  beats splitting call by call (0.665/0.609/0.348/0.133 by 4k bytes to 16 times). OWM's protected-
  edit cost as the signal (sum_a k_a^2 / n_a, n_a the forgotten use count, against a threshold)
  fires at every 1,024-byte call until the cap: on text a code is always full, so growth is a
  budget, not a moment. On enwik8 carried, 16 times reads 1.5278 against 1.5316 and 64 times
  1.5341, better in a stream's first quarter and worse late: a context's neighbours fall on other
  sides of the planes, so what similar contexts shared is split among children.
- Exact predictors beside the trained sequential candidate (16 carried streams), each mixed in by
  its own confidence, p = (1 - w) p_Lobe + w q, w fit on half the streams and scored on the other
  half; at 0.9M and 2,500 steps, then 12.9M and 10,000. A stack over brackets and tags decides
  only a closer's type, for which the Lobe pays 0.007 and 0.003 bits a closer (0.00015 and 0.00007
  a byte; a stack is right on 0.999): enwik8's nesting is shallow and set by recent bytes, and
  what a closer costs is when it comes. A corpus n-gram over the 90M training bytes (orders 1-24,
  alone 1.915) saves 0.142 and 0.031, most where it is confident: knowledge the weights absorb
  with size and steps, held in a 90M-byte table. PAQ's match model (the byte after the most recent
  earlier occurrence of the longest of 6-64 bytes just read, within 64k; a prediction at 44% of
  bytes, right on 69%) saves 0.019 and 0.009, two thirds from repeats 1k-16k bytes back and 0.002
  and 0.001 from those within 256: retention past the memory's window, not its key. Read as an
  input (the predicted byte's embedding times a learned vector a match length, 1.4k parameters)
  it gains 0.020 carried at 0.9M but costs 0.031 reset and 0.047 in a stream's first 256 bytes,
  also with its history restarting as validation's streams do. Removed at evaluation, that model
  reads 0.045 worse than one trained without it while its memory is worth the same (reads zeroed:
  0.298 against 0.294; 0.169 with the input present): the input starved the slow weights of the
  repeats it made easy, not the memory. Mixed after a network trained as before it costs nothing
  reset; it is a lookup over the context, so it is not built (section 10).
- The memories' keys through one shared projection of rank r (`pk_rank`), each memory then
  scoring its two grid sides from those r numbers: rank 16 frees the slow code to 500 and reads
  1.735-1.737 and 1.529-1.532 on three seeds against 1.743-1.745 and 1.529-1.533, 0.008 better
  reset; rank 32 1.737/1.526, rank 8 1.743/1.545, rank 4 1.755/1.578 (one seed each): the
  addresses need a 16-dimensional view of the input, and the parameters the full projections
  held do more as slow code. With cheap keys, more memories saturate: at twice the values eight
  of 1,024 x 8 match four of 1,024 x 16 (1.736/1.529); at four times, eight of 1,024 x 16 read
  1.738/1.523 and sixteen of 1,024 x 8 1.745/1.527. Under four memories, not kept (one seed each):
  memories in layers 1-3 (1.753/1.537), four active units a memory (1.745/1.534), the write gate
  (1.744/1.527), the latch 64 wide (1.743/1.532; 32 wide 1.749/1.539), and the memory storing
  what the slow compartment's last output did not predict (1.747/1.535). Tying the head to the
  byte embedding costs 0.030 (1.765/1.560); without the convolution, latch or not, 1.794/1.581.
- Streams of one chunk, fresh windows every step and no state carried across optimizer steps
  (`--chunks 1`): 1.723-1.728 reset and 1.530-1.534 carried on three seeds against 1.735-1.737 and
  1.529-1.532 with two, 0.011 better reset (four chunks: 1.746/1.530). Carrying streams halves the
  independent windows a step sees, and reset depends on that variety, as on batches below 16 (2,048
  x 8: 1.760); the memory learns to use its state within each 1,024-byte window, so carried
  evaluation keeps its gain. 512 x 32 trades the two (the sequential block: 1.710/1.532 against
  1.714/1.518). Half the batch continuing the other half's streams of the step before, state
  carried (an outside review's staggered carry, 32 x 512 with 1,024-byte streams), reads
  1.714/1.523: by position in fresh 2,048-byte streams, read carried, 512 x 32's reset gain is a
  window's first 64 bytes (1.895 against 1.908), from twice the stream starts a step, which the
  staggered recipe's 16 starts do not give (1.910); past 512 its memory matches 1,024 x 16's with
  512 bytes of credit (1.552 against 1.551), past 1,024 it falls between (1.535 against 1.531 and
  1.541). Not kept. Six layers at equal parameters
  (memories in the top two) read 1.719-1.721/1.522-1.525 on three seeds at an 18.5% longer graphed
  step (8.77 ms against 7.40), and four layers given that time, 2,963 steps, 1.709-1.714/1.516-1.520:
  steps beat depth. The curve still falls 0.018 over its last 500 steps with the rate decayed, so
  the candidate is step-limited. Eight layers read 1.721/1.524 (one seed) at 36% longer; six at full
  width (1.19M parameters) 1.682/1.491. Not kept. Eight memories of 2,048 x 16 (eight times the values)
  read 1.737/1.518: values keep paying about 0.005 a doubling past twice. The baselines keep their
  own best recipe, 256 x 64: at 1,024-byte spans the conv transformer reads 1.805 and Gated DeltaNet
  1.926/1.850.
- Allotting state by layer is flat: layer 2 4,096 x 16 with layer 3 the latch alone, 2,048 x 24
  with 1,024 x 16, 4,096 x 12 with 1,024 x 16, and the mirror 1,024 x 16 with 2,048 x 24, at
  equal state and parameters, read 1.740-1.747 and 1.564-1.572 (one seed each), within the even
  split's seeds; layer 2's associations already outlive its chunk, so more of its state has
  little to fix.
- What the codes collide on (the candidate's seed 0, eight 1,024-byte validation windows; an
  outside review's proposals probed on it, musings.md's log 13-20). A write's squared overlap with
  the window's past reads is 1.85 and 2.88 a write in layers 2 and 3, two thirds of it with reads
  whose next byte differs from the one written. By the addresses a pair shares, the compatible
  fraction climbs from 0.06 at one (chance 0.04) through 0.31 at four to 0.85 at eight, and pairs
  sharing one or two addresses hold 40% of the mass: the concentrated overlap is the graded
  similarity the memory uses, and the sparse collisions are its noise. By lag, 86% of the
  incompatible mass sits past 64 bytes and 53% past 256. Three proposals fail on these. A write
  vector sparing a sketch of recent queries (v with v . k = 1, the queries' covariance on the
  key's eight addresses regularized): a sketch of 4 or 16 reads would hold 0.9% or 3.6% of the
  harm, and for the harmful pairs, which share one address, the protection is diagonal, which is
  the forgotten counts' write vector, null at every horizon (`forget` 0.99: 1.722/1.532; 0.995:
  1.723/1.534; 0.998: 1.725/1.535); the off-diagonal terms would spare only the multi-address
  pairs, the compatible ones. Addresses as a Reed-Solomon code over F_127 (eight bands of 127,
  the encoder choosing (a, b), band j holding a + j b, so distinct codes share at most one address;
  fixed weights 1/sqrt(8), each side's argmax straight-through from its softmax; the slow code 476
  for equal parameters): 1.751/1.575 on all four memories and 1.727/1.536 on one (slow code 488).
  Its trained codes share one address (29% of the overlap mass, 5% compatible) or all eight (71%,
  43% compatible): the bound removed the graded range and kept the collisions, its identities lump
  contexts whose next bytes agree less than half the time, and its memories are worth 0.148
  against 0.174 (every read zeroed, 32 windows). The chain of writes through shared addresses is
  143 and 197 deep over 1,024 steps (the field code's 145 and 149), longer than the kernel's 64
  chunks of 16: scheduling writes by their dependencies cannot shorten the critical path below
  chunking's, and chunks of 32 are slower (benchmarks.md).
- Across memories (the sequential candidate, seed 0, 16 windows; a third outside review's
  measurement, reproduced): on pairs past 64 bytes whose bytes differ and that share at most two
  addresses in any memory, the four memories' squared overlaps correlate 0.141 and 0.177 (layers 2
  and 3), and a collision in one (5.3% and 6.9% of such pairs) makes one in another 3.8 and 3.6
  times as likely: correlated, yet shared by another memory only 20-25% of the time.
- Addresses as pairs of primitives (the third review's degree-two ANOVA code: a memory
  scores 45 primitives from the shared rank-16 projection, keeps 4 and addresses their 6 pairs,
  990 rows weighted v_i v_j, so one shared primitive shares no row; slow code 504 for equal
  parameters): 1.719-1.721/1.523-1.525 on three seeds against 1.714-1.716/1.518-1.520, worse on
  each by 0.005-0.007 reset and 0.004-0.007 carried. The compatible share of a read's squared
  overlap with the window's writes rises (0.282 against 0.257 in layer 2, 0.251 against 0.240 in
  layer 3) while the memories are worth no more (every read zeroed: 0.138/0.297 against
  0.141/0.299), and the top 5 primitives' 10 rows read the same (1.7206/1.5248), so neither the
  interference nor the active rows are the cost. Hypothesis: one set of 45 scores is a coarser
  view of the input than two sides of 32; the check is the pair code over two sides (pairs (i, j)
  of side a's i and side b's j, the product key's own grid). Not kept.
- The values as the keys' latent (the third review's: each memory stores the shared rank-16
  projection z its addresses come from, W_uf removed, slow code 516 for equal parameters, so a
  read is a legal input to the key encoder and a second read could follow the first):
  1.716-1.720/1.524-1.528 on three seeds, worse on each by 0.002-0.006 reset and 0.005-0.009
  carried. Untied, a linear bridge fitted from the true values to their own addresses recovers
  30-32% (layer 2) and 44-46% (layer 3) of the eight (the review's 31% and 44%). Tied, a read's
  code holds 6-9% of the next step's addresses (chance 0.8%): a read sums the latents its eight
  addresses stored, and the sum of latents is no latent. All four memories store the same 16
  numbers, and they are worth less (0.131/0.284 against 0.141/0.299). The second read was not
  built: the first names no address.
- Values in turning frames (the third review's lazy change of coordinates: F_t = P_t M_t
  with P_t a running product of input-driven rotations, so M stores P^-1 u and is read P M q,
  exactly, touching no other row; 8 phases a memory or 4 quaternions, turned from the shared
  rank-16 projection, starting at the identity): 1.7425/1.5665 as phases and 1.8607/1.8132 as
  quaternions (seed 0, against 1.7137/1.5181). The controller leaves the identity: layer 3's
  phases turn a median 202 rad over 256 bytes and its memory is worth 0.001 (layer 2's stays near
  it and takes over, 0.120/0.256), and the quaternions turn about 2.7 rad a byte in both layers,
  whose memories are then worth nothing. With each turn scaled by 1/64 the phases still drift
  2.7-2.9 rad over 256 bytes (1.7165/1.5247). A value read back turned by every rotation since
  its write is noise unless the data turned alike; text has no frame to track and nothing holds
  the frames still, and neither MNIST nor the maze (whose agent sees its own cell) has one. Not
  kept.
- A read gated across the memories (`agree`, section 1), for the collisions above: a sparse
  collision in one memory is mostly absent from the others, while a shared context lights all four.
  At equal training time (the candidate given 2,618 steps for the gate's 4.7% of the step) it reads
  1.718-1.723/1.523-1.529 on three seeds against 1.719-1.724/1.526-1.530, 0.001 reset and 0.003
  carried better on every seed. Each gate fixed at its mean reads 1.738/1.555, so the gain is the
  per-token agreement. Layer 2's gates spread wide (mean 0.58-0.63, sd 0.33-0.38) and layer 3's
  amplify (1.27-1.50, sd 0.15-0.23). Kept. Not kept, one seed each: one bank shared by layers 2
  and 3 (memories of 2,048 x 16 in place of each layer's 1,024 x 16), 1.724/1.530, whose layers
  collide in it (read with each layer's writes kept to itself: 1.5275 against 1.5303); int4 at
  twice the addresses, 1.5320 carried against int8's 1.5316 at 82 KB a layer against 74, the
  rounding costing what the addresses gain (1.5265 in fp32 and int8); the next byte's embedding
  as the value with no value map, 1.723/1.532, where each byte's mean value already explains 69%
  and 50% of the stored values; a learned starting F (section 6). Not built: each code keeping its
  fewest addresses that hold a share p of its energy (the adaptive selection of hierarchical sparse
  attention, Lufkin 2026). On the trained candidate the code's energy is near-flat over its 8
  (0.158 to 0.105 by rank), so p 0.8 keeps 6.9 and changes nothing (1.5241 against 1.5243) and p
  0.6 keeps 5 and costs 0.001: the collisions sit on strong addresses as much as weak ones. Nor a
  gate within a memory by how far a read's addresses corroborate one another, c = (|sum_i y_i|^2 -
  sum_i |y_i|^2) / sum_i |y_i|^2 over its eight contributions y_i (0 for one address, 7 for eight
  alike; an outside review's), probed first: on 16 validation windows with each memory's read zeroed
  at one token in 16, the top tenth of reads by c carry 0.031 bits each against 0.001-0.005 for the
  bottom half, but the low-c reads are not harmful (harmful share 0.50-0.51, chance), c ranks the
  harmful reads no better than the read's size or `agree`'s gate (AUC 0.51-0.54 against
  0.51-0.55) and adds nothing to them (held-out R^2 of a read's utility 0.008 with or without it
  in layer 2, 0.003-0.004 in layer 3), and zeroing the lowest fifth by c would cost 0.0002-0.0003
  bits. c marks the useful reads, which the gates already scale, not the harmful ones.
- The write rate apart from the erase rate, F += beta (rho * u - F k) k^T with rho in (0, 2) a
  value channel (`wgate`, slow code 416): carried 0.005 better on each seed (1.583-1.589), reset
  unchanged. One ratio a step does nothing (1.753 and 1.590): it saturates near its bound (mean
  1.8) and rises with the erase rate (correlation 0.51), a gain W_m absorbs. A channel's mean
  ratio falls where W_m reads it most (correlation -0.63 and -0.52) and is unrelated to the
  latch's read, so on average it is a redundant scale; a learned constant ratio a channel gains
  nothing (1.753-1.757 and 1.590-1.596). The gain is the ratio's dependence on the input: which
  channels a step writes.
- Both: 1.748-1.753 and 1.563-1.568 (slow code 464), 0.026 carried better, about the sum.

Representative sparse-path learning curves at equal steps:

| steps | 100 | 250 | 500 | 1,000 | 1,500 | 2,000 | 2,500 |
|---|---|---|---|---|---|---|---|
| transformer | 3.151 | 2.534 | 2.291 | 2.130 | 2.017 | 1.926 | 1.895 |
| Transformer-XL, carried | 3.494 | 2.899 | 2.501 | 2.228 | 2.091 | 1.975 | 1.929 |
| Lobe, carried | 2.584 | 2.143 | 1.959 | 1.822 | 1.738 | 1.660 | 1.633 |

Reset, in the transformer's own 256-byte windows, the dense squared Lobe leads the plain
transformer by 0.116 bits and the transformer given its convolution by 0.026: the convolution is
most of the reset lead. Carried it leads Gated DeltaNet by 0.245 (RWKV-7 is the stronger
baseline: Scaling, below) bits at a third of the Lobe's state and by 0.283 at equal state. Gated DeltaNet gains 0.063
carrying its state; the Lobe 0.159, and the Lobe's latch alone read 1.860 (section 1).
The sparse key is not the carried lead: the candidate's fast key made dense over its 1,024
addresses (normalized, solved densely) reads 1.755/1.570 against 1.723/1.532. Its memory is worth
the same, 0.133 reset and 0.280 carried with every read zeroed against 0.134 and 0.288, and its
trained keys concentrate on their own (participation median 21 and 6 of 1,024; the top 8 units
hold 0.48 and 0.75 of key energy). The lead is the memory's addresses, which training makes
sparse either way; top-k makes them cheap. The 0.032 the dense model loses outside the memory is
its key's gradient into the stream (not TF32: 1.7549 without it). Trained, the dense key sends
layer 2's input 12 times the sparse key's gradient (rms 5.4e-6 against 4.4e-7; the slow code's
9.4e-6), orthogonal to the slow path's (cosine 0.001 in both): 59% of the stream gradient entering
layer 2 against 6.5%, and half the latch-only layers' weight gradient against 5%. There it is
noise: batch to batch its cosine is 0.007 against 0.066 for the rest, and its mean over 8 batches
sits at the noise floor (1.65e-2 against 4.5e-2 / sqrt 8). With the key reading the stream without
gradient (W_f still trained; one seed each) the dense model reads 1.732/1.549, and with every read
zeroed 1.857/1.818, the sparse model's 1.857/1.820: the gap outside the memory closes. What
remains against the sparse model trained the same way (1.726/1.535) is the dense memory, worth
0.006/0.014 less once its key cannot shape the stream (0.125/0.269 against 0.130/0.283). The sparse
key's stream gradient is worth 0.003/0.003, all through its memory: top-k confines the key's
gradient, as its work, to the addresses it reads. No other reader of the stream is such a source
(the sequential candidate, 8 batches): each part's share of the lower layers' weight gradient (latch
value 0.22-0.28, latch gate 0.19-0.25, read gates 0.10-0.15, values 0.13-0.15, write rate 0.10-0.12,
key 0.03-0.05, slow code 0.66-0.71) has batch-to-batch coherence 0.02-0.16 against the true
gradient's 0.11-0.12, the key least (0.02-0.03); that gradient is itself about 89% noise a batch. The sparse-path curve passes the conv
transformer's final loss at about step 1,100, 2.3 times fewer bytes (the plain transformer's at
730). The dense path's crossing step is unmeasured. Within a window the transformer gains nothing past 64 bytes (positions 128-256: 1.859);
the earlier Lobe read 1.769 at every position of a window, carried, so its memory lead was not
the window's start. Transformer-XL trained on consecutive chunks does worse than the transformer
on random windows. Recall costs text 0.1 bits (the earlier layer, at 2e-3, N 320).

**Scaling.** Each model on its own recipe (the Lobe at 16 x 1,024 bytes, the others at 64 x 256),
Muon, 2,500 steps, one seed, the same learning rates tried for every model at a size (0.1M: 1.2e-2
to 9.6e-2 by doubling; 12.9M: 3e-3, 6e-3, 1.2e-2), each at its best. Reset / carried:

| size | Lobe | conv transformer | RWKV-7 | Gated DeltaNet | Sparse Delta Memory |
|---|---|---|---|---|---|
| 0.1M (d 40) | 2.045 / 1.827 | 2.163 | 2.155 / 2.109 | 2.228 / 2.170 | 2.230 / 2.188 |
| 0.9M (d 128) | 1.714-1.716 / 1.518-1.520 (3 seeds) | 1.747 | 1.802 / 1.706 | 1.901 / 1.832 | |
| 12.9M (d 512) | 1.545 / 1.364 | 1.568 | 1.595 / 1.469 | 1.703 / 1.610 | |

The Lobe at 0.9M and 12.9M is the sequential block (below); at 0.1M the parallel one, which reads
0.002 better there. The trials after the leads below (memory worth, sizes, rates by part) measured
the parallel block (1.718-1.723 / 1.523-1.529 and 1.553 / 1.373).

The best rates: at 0.1M 4.8e-2 for the Lobe, the conv transformer (tied at 9.6e-2) and RWKV-7, and
2.4e-2 for Gated DeltaNet and Sparse Delta Memory; at 0.9M RWKV-7 at 1.2e-2 of 6e-3 to 2.4e-2,
the others as above; at 12.9M 6e-3 for all but RWKV-7, 3e-3 (its grid's edge). The Lobe leads at
every size, by less as size grows: reset over the conv transformer 0.118, 0.031 and 0.023;
carried over RWKV-7, the strongest baseline, 0.282, 0.186 and 0.105. The lead is a head start.
Along the curves the carried lead over RWKV-7 is 0.36-0.53 at steps 100-250 at every size and
shrinks through training, faster the larger the model (12.9M: 0.531 at step 100, 0.208 at 1,000,
0.096 at 2,500; 0.1M: 0.448, 0.379, 0.282). None of the Lobe's fixed sizes explains it at 12.9M
(one seed each): its memory is worth a little less (every read zeroed: 0.117/0.248 against
0.137/0.293 at 0.9M), four times its addresses gain 0.008 carried (1.551/1.365), four times its
values at equal parameters lose (1.578/1.392), as wider values did at 0.9M, and keys through rank
64 lose (1.572/1.378). Nor do its rates by part (an outside review's first proposal). Muon scales
each update to AdamW's RMS, 0.2 sqrt(max(m, n)), so with the rate halved at four times the width
the matrices whose sides both grow change their outputs as at d 128 (1.00-1.05 times as much at
step 100), and the fixed-width ones do not: the product-key maps after the shared rank-16
projection 0.53 times, the fast output map 0.64, the shared projection 1.17. Each update rescaled
by the spectral condition (||dW|| proportional to sqrt(out/in), anchored at d 128) restores them
(0.84-0.97) and reads 1.554/1.373, the opposite rescaling 1.555/1.374, against 1.553/1.373, the
curves within 0.004 at every evaluation: the loss is flat in these rates within a factor of two
either way, as in the global rate (3e-3: 1.555/1.375). The AdamW-trained write rates and read
gates do change their outputs 1.3-2.5 times as much at d 512; halving their rate and the head's
reads 1.552/1.372. Newton-Schulz's output spreads alike at both widths (largest singular value
1.28-1.53 times the median). So the Lobe reaches a quality sooner, which is section 7's bar; at
more steps per parameter the lead narrows (below). Sparse Delta Memory, run here as an exact dense solve over its N = (d/4)^2
slots, reads like Gated DeltaNet, whose mixer it is, at 0.1M. At 0.9M that solve costs 383 ms a
step (16 minutes a run), and at 12.9M it is out of reach; its sparse solve is this repository's
kernel with decay on the written slots added. The 100M point is not run yet. Importance-sampled
weight gradients cost 0.054-0.059 at 12.9M (section 6).

**More steps.** 10,000 steps, the rates above, one seed (RWKV-7 at 12.9M not run: 229 ms a step):

| size | Lobe, parallel | Lobe, sequential | conv transformer | RWKV-7 |
|---|---|---|---|---|
| 0.1M | 1.984 / 1.771 | | 2.075 | |
| 0.9M | 1.628 / 1.438 | 1.621 / 1.432 | 1.645 | 1.673 / 1.560 |
| 12.9M | 1.437 / 1.262 | 1.427 / 1.253 | 1.436 | |

The Lobe gains least from the extra steps (0.9M: 0.090 reset against the conv transformer's 0.102
and RWKV-7's 0.129; 0.1M: 0.061 against 0.088). Reset over the conv transformer the parallel lead
goes 0.029 to 0.017 at 0.9M, 0.118 to 0.091 at 0.1M and 0.015 to -0.001 at 12.9M; carried over
RWKV-7 at 0.9M 0.182 to 0.122. By position in the 256-byte windows (conv transformer less Lobe) the
erosion is the same with size as with steps, about 0.012 at every position past 8: at 0.9M, 2,500
steps, -0.020 / +0.014 / +0.020 / +0.028 / +0.041 at positions 0-8 / 8-32 / 32-64 / 64-128 /
128-256; at 10,000 steps -0.040 / +0.003 / +0.009 / +0.017 / +0.026; at 12.9M, 2,500 steps -0.029
/ +0.003 / +0.008 / +0.016 / +0.021. The deficit in a window's first 8 bytes is mostly the
training windows' (1,024-byte windows put 0.8% of the Lobe's tokens there, the transformer's 256
put 3.1%) and is 0.001 of the mean: a content-selected local mixer for it (16 bytes, 4 heads, equal
parameters) read 1.729/1.532, the 16-wide convolution it needs alone 1.726/1.530.

**The sequential block** (`seq`, section 1): the slow code after the memories, latch and rings,
reading LN'(h + their outputs) plus the convolution's term, where the parallel block's read x. The
layer was the one parallel block among its comparators (transformer, RWKV-7 and Gated DeltaNet
all mix, then run their MLP), so the slow code never processed what its own layer retrieved, and
layer 3's read reached the logits through a LayerNorm and a linear head only. 2d parameters a
layer, no multiply-adds; 2.8% of the step at d 128 and 2.5% at d 512 (benchmarks.md). Against the
parallel block, one seed unless stated:

| | parallel | sequential |
|---|---|---|
| 0.1M | 2.045 / 1.827 | 2.047 / 1.829 |
| 0.9M, seeds 0-2 | 1.718/1.524, 1.718/1.523, 1.723/1.529 | 1.714/1.518, 1.714/1.519, 1.716/1.520 |
| 0.9M, 10,000 steps | 1.628 / 1.438 | 1.621 / 1.432 |
| 12.9M | 1.553 / 1.373 | 1.545 / 1.364 |
| 12.9M, 10,000 steps | 1.437 / 1.262 | 1.427 / 1.253 |

Every 0.9M seed improves (0.005 reset and 0.006 carried on average, about 0.002 of it spent by the
step's 2.8% at equal time), and the gain grows with size and with steps, where the head start
erodes. Why, at 12.9M: layer 3's memory is worth more (every read zeroed: 0.029/0.058 against
0.023/0.047), layer 2's about the same (0.059/0.125 against 0.062/0.132), and the gain lies past a
window's first 8 bytes (parallel less sequential by position: -0.003, +0.007, +0.009, +0.009,
+0.009): the layer's nonlinearity now acts on what its memory retrieved. Memories in layers 1-3
stay neutral under it (0.9M 1.719/1.522; 12.9M 1.546/1.362, an earlier form of the block). The d 64
domains do not gain: MNIST with four product-keyed memories of 256 x 8 reads 0.9860-0.9881
against 0.9865-0.9879 (paired seeds 0-2), the maze 7.92-10.29 goals against 9.09-11.33, worse on
two seeds of three; like the 0.1M text model, too small for what the block adds. Kept for text
from 0.9M; the domains keep the parallel block.

The cascade completed (a third outside review's: the latch first, the memories reading
LN(h + its output) plus the convolution's term, then the slow code; one more LayerNorm a memory
layer): 1.7128-1.7153/1.5183-1.5205 on three seeds against 1.7137-1.7160/1.5181-1.5204, null. The
latch's output moves 36% and 42% of the memories' addresses (layers 2 and 3), yet neither the
compatible share of their overlap with past writes (0.255 against 0.257 in layer 2) nor their worth
(every read zeroed: 0.142/0.299 against 0.141/0.299) changes: different addresses, no better.
Hypothesis: the latch, a local mixer of about 4 steps, gives the keys nothing the convolution's 4
bytes and the lower layers' latches have not; the check is the cascade with the convolution's term
taken off the memories' input. Not kept. Layer 2's read moves layer 3's addresses less: zeroed, it
leaves 0.918 of them; on a passage repeated 1,024 bytes on, layer 3 keeps 0.920 of its pass-1
addresses (layer 2 0.983), and keyed as if layer 2 had read as on pass 1 (0.979 kept) the repeat
reads 1.1533 bits against 1.1676: a pass-invariant key is worth at most 0.014 on exact repeats.

**Text: TinyStories.** TinyStories V2 (2.19G bytes of children's stories, each after a 0 byte;
validation its 22.1M-byte file), 12.9M parameters at d 512, 16 x 1,024 bytes a step in bf16, one
seed, at equal time: the Lobe 12,000 steps (8.1 min with validations, 39.3 ms a step), the conv
transformer 11,400 (7.9 min, 41.3 ms). Each at its best of three rates (the Lobe at 1.5e-3, 3e-3
and 6e-3 0.701, 0.696 and 0.723 in 256-byte windows; the transformer at 3e-3, 6e-3 and 1.2e-2 0.725,
0.720 and 0.727), the whole file in 1,024-byte windows: the Lobe 0.588 (0.554 carried), the
transformer 0.609. Without memories (the latch alone in every layer, the slow code 2,304 wide for
equal parameters, 35.7 ms a step) the Lobe reads 0.612 (0.577 carried): the lead is the memories'.
Their worth grows with context, as recall's does: trained without them costs 0.003 in a window's
first 16 bytes, 0.001 at 16-64, 0.013 at 64-256, 0.025 at 256-512 and 0.031 at 512-1,024 (their
reads zeroed in the trained model: 0.002, 0.019, 0.093, 0.139, 0.151; 8M bytes). The lead over
the transformer is flat (0.022 in a window's first 16 bytes, 0.024 at 64-256, 0.021 at 512-1,024)
because two slopes cancel: the Lobe without memories predicts 0.02 better from a few bytes, and
past 512 bytes attention's recall puts it 0.010 behind, which the memories more than return. At
6e-3 the Lobe's validation rose from 0.912 at step 500 to 1.069 at 1,000 before recovering; at
3e-3, on the same draws, it fell throughout: a rate held near its peak for 1,000 steps (100 of
warmup, then a cosine over 12,000) destabilizes it, where 2,500-step runs leave the peak sooner.
Decoded a byte a call (`tasks write`, `serve`), its stories stay grammatical and on their subject
for a few hundred bytes and loop on their nouns ("he used the key to fill the key").

**Text: parameter golf (FineWeb).** OpenAI's challenge (github.com/openai/parameter-golf): the
best bits per byte on FineWeb's first 50,000 documents from a 16,000,000-byte artifact (code plus
compressed weights), its leaderboard trained 10 minutes on 8 H100s. Its data is sp1024 tokens
(a 1,024-piece SentencePiece BPE); `fineweb` decodes them to the bytes its metric counts (each
document after a 0 byte for its BOS, scored but not counted, as its BOS token is), 151,080,891 in
validation, equal to the challenge's own count; `fineweb-sp<V>` reads tokens, each standing for
its piece's bytes. `vocabulary` trains an sp4096 BPE on the first 100,000 training documents,
identity-normalized and so lossless on the decoded bytes (validation rebuilt from its pieces byte
for byte), 3.32 bytes a token against sp1024's 2.44. Scored on the whole validation set carried
(32 streams), the artifact `pack`'s rows rounded to the most bits that fit the cap and lzma'd,
plus `lobe/*.py`. On the 5080, 10 minutes of training each (`--minutes`), one seed, the
TinyStories candidate at d 512:

| | steps | bits a byte, packed | artifact |
|---|---|---|---|
| Lobe on bytes (12.9M), 3e-3 | 15,000, 39.3 ms | 1.4201 | 12.13 MB |
| the challenge's baseline transformer (17.1M, sp1024), its 524,288-token batch | 518, 1,159 ms | 1.4696 | 10.32 MB |
| the same at 131,072 tokens | 1,773, 339 ms | 1.3797 | 14.74 MB |
| Lobe on sp1024 (13.7M), 3e-3 | 14,499, 41.4 ms | 1.3641 | 12.90 MB |
| Lobe on sp4096 (16.8M), 3e-3 | 12,538, 47.9 ms | 1.3491 | 15.85 MB |
| the same at 6e-3 | 12,580 | 1.3415 | 15.82 MB |
| its step at 35.7 ms (below) | 16,795 | 1.3267 | 15.82 MB |
| the rate decayed linearly to 0, not by a cosine to 2% (seed 1: 1.3240) | 16,884 | 1.3236 | 15.82 MB |
| test-time training at 1.2e-4 (below), the 16,795-step cosine model | | 1.3212 | |
| sp8192 (21.0M), linear decay | 15,322, 39.2 ms | 1.3160 (6 bits) | 14.53 MB |
| the same with test-time training | | 1.3091 | |
| 60 minutes (24 shards, 1.56B tokens, one pass), 5e-3 | 92,409 | 1.2421 (6 bits) | 14.45 MB |
| packed at 7 bits, the embedding at 5 | | 1.2403 | 15.98 MB |
| each document from a fresh state (`documents`, below) | | 1.2305 | 15.98 MB |
| the same with test-time training | | 1.2301 | |

Seeds 0 and 1 (initialization and draws) read 1.3236 and 1.3240: differences of 0.003 are
measured. On the same tokens the Lobe leads the transformer by 0.016; on bytes it trails by 0.040.
Up to sp4096 the vocabulary sets the bytes a step reads, and per byte read the inputs learn
alike: sp4096 at step 1,500 (81.6M bytes read) 1.592 and sp1024 at 2,000 (79.8M) 1.593; bytes at
2,000 (32.8M) 1.660 and sp1024 at 1,000 (39.9M) 1.673 (each curve on its own first 1M tokens, so
the prefixes differ). sp8192 (3.735 bytes a token, lossless as sp4096) reads 2.4% more bytes a
second (12% more a step, a 9.6% longer step for its head) and gains 0.008, more than its read
rate: at equal bytes read it leads (1.576 at 91.8M against sp4096's 1.582 interpolated).
Hypothesis: a window's 1,024 tokens span 3.8 KB, not 3.4, or the embedding's 4.2M parameters
hold what the slow code would; the check is sp8192 at 920-token windows (sp4096's bytes a
window). Its 21.0M parameters fit 16 MB at 6 bits (about 0.0015, measured on sp1024).
Training windows of 2,048 tokens (8 a step) read 1.3642 carried against 1.3641: the memory gains
nothing from longer training windows; hypothesis: its reach is bounded by its capacity, not the
span it trains on (the check: loss by distance in a long carried stream for both). Six layers at
equal parameters (the slow code 1,280 wide, memories in the top two) read 1.3334 (packed at 7
bits): equal per step (1.569 at step 2,000 against 1.565-1.577), each step 15% longer for two more
latches. Doubling the batch doubles the step (83.4 ms at 32 x 1,024): 16 x 1,024 fills the card.
Training carried over 4 consecutive chunks a stream reads 1.3302 carried and 1.3589 reset
(+0.007, +0.013), behind from step 500; hypothesis: consecutive chunks of the same 16 streams
correlate the steps' gradients, the check is 4 chunks at 4 times the streams. 2,048 addresses a
memory head (`f2048+pk32x64`) read 1.3294 (+0.006) at the same step, equal through step 2,000.
What the parts hold (the sp4096 model, first 8M validation tokens): every memory read zeroed
costs 0.122 carried and 0.101 reset, every latch read 0.700.

Rates. sp1024 at 2e-3, 3e-3 and 4.5e-3: 1.3689, 1.3641, 1.3609. sp4096 at 3e-3, 4.5e-3, 6e-3, 9e-3
and 1.2e-2: 1.3491, 1.3448, 1.3415, 1.5048 and 1.4018; higher rates trail mid-run (1.565 against
1.556 at step 2,000) and lead at the end, the gain collected in the decay. At 9e-3 validation
jumped from 1.629 to 3.188 between steps 1,500 and 2,000 and never recovered: 6e-3 is the edge of
stability, not of convergence. The diverged model's grown parameters are layers 2-3's LayerNorm
gains and biases, write-rate biases and convolution; which one starts it is unmeasured.

The step, 47.9 to 35.7 ms (benchmarks.md): Muon's Newton-Schulz in bf16; the embedding's
backward as a sorted segment sum (fp64 prefix sums, bit-repeatable) in place of a one-hot fp32
product (69 GFLOP at 4,096); the cross-entropy and its gradient one kernel from the bf16 logits; a
layer's input cast to bf16 once for every product that reads it; the convolution channels-last
(no transposes); the latch's gates one kernel. The curve at equal steps is unchanged (1.565 at
step 2,000 before and after the first four), so the gain is the steps: 1.3415 to 1.3313 at 40.3
ms, 1.3267 at 35.7.

Test-time training (`contiguous`'s ttt, `tasks score`): each chunk of the carried evaluation, once
scored, trains the weights a step on the training optimizers at a constant rate, legal since its
tokens are already graded; 107 s over the set. On the first 8M validation tokens it gains 0.0029-0.0037
anywhere from 3e-5 to 3e-4 (1.3348, 1.3343, 1.3341, 1.3340, 1.3348 at 3e-5, 6e-5, 1e-4, 1.5e-4,
3e-4; 1e-3 costs 0.007), over the set 0.0055 (sp4096) and 0.0069 (sp8192). It is not a few fast
parameters: on sp8192's first 8M, the AdamW group alone gains 0.0032 and Muon's matrices alone
0.0051 (best at 1.2e-4 of 6e-5 to 4.8e-4), both 0.0042; over the whole set both gain 0.0069 and
the matrices alone 0.0058. The AdamW group's share grows with the validation read, as the
embedding and biases follow the corpus slowly; an 8M prefix misranks it.

Rounding weights costs the trained sp1024 Lobe (first 4M validation tokens, paired) nothing at 8
bits, 0.0015 at 6, 0.0065 at 5 and 0.032 at 4: at 6 bits 16 MB holds about 21M parameters. The
hour model, carried: 1.2394 unpacked, 1.2395 at 8 bits (19.5 MB), 1.2399 at 7 (16.9 MB), 1.2421 at
6. By group at 6 bits (the rest exact): the input embedding +0.0001 (+0.0004 at 5), the head
+0.0004, the slow code +0.0012, the latch's maps +0.0009, adding up to the whole; so `pack` drops
the embedding two bits first: 7 bits with it at 5, 1.2403 at 15.98 MB. Each row's clip chosen by
least squared error recovers 0.0001: the cost is the grid, not outliers.

Direct weight edits (the circuit-graft and weight-space-programming write-ups of November 2026),
the hour model, every choice made on a dev set never trained on (training shard 24's first 8M
sp8192 tokens, 9,640 documents) and validation read once a method. 25 scalar edits, each alone at
four sizes: the head's temperature, each memory's, latch's and slow code's read gain, each
convolution's curvature (its 4 taps less their least-squares flat value and ramp, the edge-filter
edit of the Depth Anything write-up), the latch gates', read gates' and write rates' biases. All
but four cost bits both ways (temperature +0.008 to +0.010 at 10%): training left them at their
optimum. The four that help are the memories': read gains at 0.82 and 0.90 (-0.0010 stacked) and
write rates lowered. Carried evaluation reads the memories after millions of tokens of earlier
documents, training after at most 1,024: the diagnosis on dev, carried 1.23145, the memory emptied
each 1,024-token chunk 1.23969, the latch emptied 1.25683, each document from a fresh state
1.22174, better at every position (16-64 tokens 1.2906 against 1.2975, 256-1,024 1.1840 against
1.1960, 1,024-4,096 1.2126 against 1.2223). State within a document is worth keeping; state from
earlier documents costs every position of the next. On validation, 1.2305 against 1.2403 (dev
predicted -0.0097). It is not a weight edit: the memory's delta rule rewrites only the rows it
addresses, with no erase to wire a document's start into, so it is the evaluation's (`documents`,
`score --docs`; FineWeb runs now score so). Test-time training then gains 0.0004 against 0.0032
carried: most of its gain was coping with earlier documents. Read per document, the memory knobs
cost bits both ways too (read gains +0.0002 to +0.0005 at 10%): their gain had been that
workaround. A closed-form least-squares graft on the head (from its input z to onehot(y) - p,
dW = R^T Z (Z^T Z + lambda I)^-1 on dev's first half, its strength on the second): +-0.00001 up to
4 times, +0.0007 at 64: the head's residual holds nothing linear in z. Evolution over these
knobs is not run: every one tried sits at its optimum. The edits removed one obstacle worth 0.0098
and found nothing else, as the weight-space-programming write-up found for a model with no single
failure to switch off. The
baseline's step on 8 H100s is 43.5 ms (13,780 steps, 1.2244 packed): the challenge's budget is
26.6 times this card's 10 minutes. Muon's Newton-Schulz with Polar Express's coefficients (the
challenge's records': singular values 0.86-1.14 against Jordan's 0.74-1.13, so a 9% larger
update) reads 1.3172 against 1.3160 on sp8192. This card's bf16 products run at 90-106 TFLOPS at
the model's shapes, fp8 (e4m3, `torch._scaled_mm`) at 195-219 (the slow code's 2,264 must become a
multiple of 16). Untried: fp8 products, a vocabulary past 8,192, stabilizing past 6e-3,
quantization-aware training, a larger model in longer runs.

**Trials.** Section 1's table holds the current layer's. On the earlier two-code layer at 2e-3
(1.901 carried), choices the current layer keeps: no phase rings 1.829 (rings 4 of 16: 1.846);
the convolution essential (width 2: 2.037, none: 2.205, 8 with no rings: 1.823); 8 active fast
units, not 16 (1.832 with no rings); values as wide as d (32: 1.887, 64: 1.893, with rings).
Learning rates, carried for the earlier no-rings layer, reset for the transformer:

| | 1e-3 | 2e-3 | 4e-3 | 8e-3 | 1.2e-2 | 1.6e-2 | 2.4e-2 | 3.2e-2 |
|---|---|---|---|---|---|---|---|---|
| earlier Lobe | 1.920 | 1.832 | 1.787 | 1.768 | 1.768 | 1.779 | 1.802 | 1.826 |
| transformer | 2.067 | 1.980 | 1.927 | 1.903 | 1.895 | 1.895 | 1.894 | 1.914 |

The current layer runs at 1.2e-2 (unnormalized and uniform at 8e-3: 1.721, at 1.2e-2: 1.713).
Seed 0 of the dense squared layer, 1.778 reset and 1.617 carried at 1.2e-2: 1.779 and 1.617 at
1.6e-2; the convolution 8 wide, 1.782 and 1.620. The fast code 512 wide, 1.774 and 1.603 (893k
parameters), 1,024 wide 1.770 and 1.593 (1,025k): capacity pays carried. At equal parameters, the
slow code narrowed to pay for W_f, 1.784 and 1.613 (512, slow 384) and 1.811 and 1.631 (1,024,
slow 256): W_f's parameters cost the slow code what the capacity gains; product keys widen it
without them (below, under Muon). Untried: weight decay, warmup and
batch for either model; a fast compartment in more layers of a deeper stack.

**Learning after training.** A validation passage, 4 others (1,024 bytes), the passage again, 64
times, five-seed means: sparse first reading 1.739, repeat carried 1.572, passages between
reset 1.791 and carried 1.883. Dense squared reads 1.724, 1.570, 1.777 and 1.870 respectively.
The repeat improvement is mixed across seeds. The context-switch penalty stays near 0.093 bits.
The memory relearns a passage from one reading, with no gradient, across 1,024 intervening
bytes; spliced unrelated passages cost it about 0.093 bits against its own reset, a context switch
training never shows (streams that jump elsewhere at a chunk with p 0.25 cut the cost to 0.059
and cost contiguous text 0.02). Resetting the latch and convolution at the splices while keeping
F (the passages' boundaries given) halves the cost and improves the repeat (outside reviews, two
checkpoints): what survives a switch is part knowledge, part stale dynamics. This shows memory, not structure (section 8). A model trained
with its memory reset degrades when read with it carried: learning after training has to be
trained.

**Images: MNIST** as 49 patches, 3 epochs. Three paired seeds for the causal Lobe paths.

| model | parameters | test accuracy |
|---|---|---|
| transformer, bidirectional, mean of steps | 202k | 0.9805-0.9813 |
| Lobe, sparse rectified, causal, last step | 203k | 0.9851-0.9876 |
| Lobe, dense squared, causal, last step | 203k | 0.9862-0.9884 |
| Lobe, odd layers backward, mean of steps | 203k | 0.9844-0.9868 |
| earlier Lobe, causal, last step | 281k | 0.963 |
| Lobe, four product-keyed memories of 256 x 8 (equal state), causal | 203k | 0.9866-0.9883 |

The Lobe is the text layer at d 64 (fast code 128, slow code 192, no rings, the fast compartment
in every layer). The unnormalized slow code is most of the gain over the earlier layer: images
are read through magnitudes. A snake scan (odd rows reversed, every step to a neighbour) reads
worse than raster order: 0.9789-0.9803 against 0.9826-0.9856 bidirectional.

**Agents.** Actor-critic, 256 environments. CartPole hides the velocities, so they must be
inferred over time; 200 iterations. In the water maze on a 7x7 grid the goal is hidden and
moves every episode; reaching it pays 1 and drops the agent on a random cell; 100 steps,
300 iterations.

| agent | parameters | CartPole, steps survived of 200 | water maze, goals an episode |
|---|---|---|---|
| Lobe, sparse rectified | 101-102k | 180.53-182.46 | 8.45-11.61 |
| Lobe, dense squared | 101-102k | 178.48-184.18 | 8.20-10.48 |
| LSTM | 67-69k | 180.5-183.4 | 5.37-5.63 |
| transformer | 101k | 180 | 4.99 |
| earlier Lobe | 140k | 181 | 4.75 (5.43 with recall's readout at full scale) |

The text layer's fast memory carries over at equal parameters and state: four product-keyed
memories of 256 units x 8 values in place of one of 128 x 64 read 0.9866-0.9883 on MNIST (mean
0.9874 against 0.9860, better on each seed) and 9.40-14.50 goals in the maze (mean 11.57 against
10.08, better on two seeds of three); at twice the values, 0.9851-0.9885 and 10.06-10.52. Both
domains prefer the equal state: the structure carries over, not the size.
Three paired seeds give sparse and dense squared means of 181.60 and 180.71 in CartPole,
and 10.08 and 9.63 in the maze. Dense squared is not adopted for agents. `tasks.Actor` captures
the recurrent step in a CUDA graph, retaining input strides so TF32 reads match eager execution.
The first step initializes each episode eagerly. Captured kernels read updated weights between
episodes. Full-batch logits match exactly in both fp32 and TF32, including after weight changes.

Three seeds for the LSTM. The Lobe is the MNIST layer at 2 layers, predict only: the
latch holds where the goal was. Without its own output map and the fast read's gate the maze read
7.88-8.94; without the latch's read gate 9.80 (one seed) and 177.7-182.8 at CartPole; a read gate
starting open does not help (7.18). The Lobe acts a step at a time on its carried state, which
matches its read of the whole prefix (7e-7 in fp32).

**State tracking** is measured with the structure tests (section 8).

## 6. Training time

Training time is bytes to the quality, times multiply-adds a byte, times wall per multiply-add.

**Multiply-adds a byte.** Sections 1 and 2: constant in context, where attention grows with it;
the bit front end divides the deep stack's share by the chunk length. Computation by token, tried
and not kept: the slow compartment (72% of a layer's linear multiply-adds a token) run only on
the tokens a learned router keeps, a fixed share of a batch's (Mixture-of-Depths' routing, the
kept outputs scaled by the router's sigmoid; the convolution, latch and memory active at every
token), costs 0.003/0.004 with a tenth skipped, 0.011/0.010 with a quarter and 0.028/0.027 with
half (one seed, reset/carried against 1.723/1.531), where the slow code narrowed by the same
compute costs 0.026/0.023 (376 wide) and 0.054/0.048 (252): a trained policy beats width two to
one. It skips spaces, markup and newlines (78-100% of them) and keeps letters (94-96%): the
compartment completes words and is idle at their starts, where the byte is unpredictable anyway
(2.6 bits against 1.3). The untrained candidate tolerates none of it: zeroing the compartment at a
tenth of tokens chosen by the smallest slow output costs 0.02, by a first-order oracle |dL/ds . s|
0.38, as at random. The time saved is small, since the compartment's share of a step is far below
its share of multiply-adds: 7.99 ms a step against 7.47 at d 128 (the gather costs more than it
saves), 48.4 against 51.0 at d 512 (16 x 1,024, 11.8M parameters, 1.569/1.388 against 1.558/1.378
at 6e-3) and 158 / 140 against 169 at d 1,024 (46M) for a quarter / half. Five percent of the step
for 0.011 bits is dearer than depth (19% for 0.004-0.008, section 5) or more steps (5% buy about
0.004 on the curve), so the slow compartment runs at every token.

Nor on a clock of its own (a third outside review's: computed at events and its output held until
the next, every other part at every byte; one seed). At d 128, every 4th or 7th byte reads
1.906/1.688 and 1.905/1.689; separators (25% of bytes) 1.866/1.661 and word starts (15%)
1.865/1.674. Content events beat periodic ones by 0.040 reset at either rate, as shift-equivariance
predicts, but any clock costs 0.15 against every byte (1.714/1.518), and at d 512 word starts cost
0.122/0.118 (1.667/1.482 against 1.545/1.364). The compartment is 25% of the graphed step at d 128
and 49% at d 512 (benchmarks.md), so events at 15% of bytes could at best take the step to 0.79 and
0.58 of itself, worth about 0.016 and 0.046 bits on the 10,000-step curves. 74% of the loss is at a
word's later letters (+0.19 bits each, where every byte reads 1.21): the compartment completes
words, as the router found, and needs each new letter.

**Bytes to the quality.** Three mechanisms.

- *Circuits at step 0.* Induction (predict), integration (the latch), counting (rings) and
  retrieval (recall) are in the layer before training. Carried, the Lobe leads at step 100
  (2.572 against 3.151, both tuned).
- *Memory carried through training.* 2.3 times fewer bytes than the transformer given the Lobe's
  convolution (section 5). Reset, that transformer is within 0.026 bits of the Lobe: the
  convolution, not the layer, is most of the reset lead, and the carried sparse memory the rest.
  Whether the memory makes the slow weights specialize in general structure is untested.
- *The slow compartment written, not descended.* W -= beta (sum_t g_t c_t^T) S^-1, with g_t
  backprop's error at the layer's output and S the forgetting covariance of its codes:
  covariance-preconditioned descent, K-FAC's input-side factor (Martens and Grosse 2015), the
  fast compartments' write at the batch scale. On Shakespeare at N 4d, window 16 batches: the
  head written, 3.54 bits at step 50 against Adam's 3.74 and 2.65 against 2.62 at step 300; the
  slow compartments written at beta 1/4, 2.62 against 2.62; both at beta 1, 2.73 (writers on one
  residual stream overshoot by their count). Faster off the start, equal after: no advantage kept
  in these runs. At large N only budgeted approximations of S will be tested (section 2).
- *Credit without chaining.* Each layer reads a detached stream and learns from the top stream's
  error alone (the identity path of qlabs' Noise, where forward-only credit beats Adam
  on its 37.7M transformer at under one token a parameter): a broadcast teacher, as the dopamine
  neurons are. At 4 layers it costs 0.2 bits on both models: the Lobe 2.002 reset and 1.880
  carried against 1.778 and 1.617, the conv transformer 1.998 against 1.802; the carried memory
  still gains 0.12. Why: a lower layer's true credit runs mostly through the layers above it.
  On the trained text Lobe, the cosine between the top stream's error and the true error at
  layers 0-2's outputs averages 0.16, 0.25 and 0.44 a byte (Muon; 0.19, 0.28, 0.45 AdamW), so
  the broadcast points mostly elsewhere, worst at the bottom. A teacher that learns the missing
  transformation does not exist at small size: fitted by least squares on 49k tokens of the
  candidate to the true credit from the top error and the local stream (linear, 16k parameters a
  layer; gated by the stream, 49k; a 256-wide MLP, 98k; or given every stream above), it reaches
  a per-token cosine of 0.18, 0.28 and 0.44 at layers 0-2 against the identity's 0.15, 0.24 and
  0.41 on a held-out batch, residual energy 0.95, 0.86 and 0.62, and the parameter gradient it
  yields has cosine 0.20, 0.40 and 0.66 with the true one (0.15, 0.23, 0.55 through Muon): the
  transformation is the upper layers' per-token Jacobian, which no map of activations recovers.
  Cheap steps on a teacher's credit with randomized exact corrections (G_hat = C + z/p (G - C),
  unbiased, its variance (1 - p)/p ||G - C||^2) cannot pay either way: with the credit supplied at
  the stream each layer's own backward remains (the backward is 4.44 of 6.50 ms of a step's
  kernel time), so a cheap step costs what a full one does and the audits only add; a teacher
  that predicted parameter gradients outright would carry the memory's adjoint, a state as large
  as the memory.
- *A suffix trained alone.* On some steps only layers k-3 and the head train: the prefix runs
  forward without autograd and its weights and optimizer state hold (an outside review's selective
  block updating; each kind of step one CUDA graph, both writing the same gradients). At k 2 the
  suffix step is 5.8 ms against 7.7, the lower layers' backward. At equal wall time no schedule
  pays, against 1.718/1.524: alternating from the start diverges at k 1 and 2 (2.58-3.24 bits,
  eager as graphed), alternating only the top layer (k 3) reads 1.764/1.568, alternating from step
  1,250 1.724/1.529, and the prefix frozen from 1,250 1.745/1.547: the prefix is not settled by
  mid-training. Held prefixes make the suffix's weights grow (layer 3's W_e norm 49.7 against 34.9
  by step 375 at equal updates; its consecutive updates' cosine 0.86 against 0.76). Hypothesis: on
  a frozen input Muon's fixed-size steps add coherently; the check is the alternation with the
  suffix's rate halved on its own steps.
- *Dynamics from moments.* A recurrent state identified by linear algebra, no temporal backprop
  (Hsu, Kakade and Zhang's observable operators from one symbol of past and future, an outside
  review's): on a 4-state hidden Markov source it recovers the model at the true rank from a
  million symbols (2.2353 bits against the source's 2.2349) and fails off it (rank 2: 2.33, worse
  than the unigram's 2.32; rank 6: 2.52, inverting poorly observed directions). On enwik8's 90M
  bytes it reads 4.46-5.43 bits a byte at ranks 8 to 256, worse than its own bigram's 3.85 and
  worse as the rank grows, with 5-22% of steps predicting a non-positive probability and reset;
  its state, given to a linear correction of the trained Lobe's logits, worsens held-out windows
  (1.58-1.97 against 1.52). Text's predictive rank outgrows what the moments condition. Bases
  longer than one symbol are untried.
- *Consolidation.* Every stream's F starts from a shared F_0, learned by backprop and moved each
  step toward the batch's mean final F (Reptile with the delta rule as its inner loop: the fast
  compartments' short-term memory consolidated, forward-only). With F_0's 65k parameters added,
  1.780 and 1.617 against 1.778 and 1.617; at equal parameters (slow code 384), 1.792-1.793 and
  1.627-1.632 for backprop alone and time constants of 10 and 100 steps, no gap growing along the
  curve. On the candidate, by backprop: 1.722/1.530 against 1.723/1.532 at 131k more parameters.
  Zeroing its trained F_0 costs 0.003 reset and 0.0002 carried, front-loaded (0.0065 in a window's
  first 16 bytes, 0.0026 past 64). Its read is a tenth of the slow output's size and only 13-22%
  predictable from it (held-out R^2, layers 2 and 3). So the slow weights do not already hold
  what F_0 holds, as had been supposed; it holds too little, and only until a stream's own writes
  replace it.

**Constraints on larger updates.** The text candidate, unchanged parameters and state, Muon,
2,500 steps. Seed 0 unless stated. Raw runs and reference checkpoints are in
`data/research-constraints/`. Each constraint was tested against fresh training windows as well
as the windows it protected. The 16 x 1,024 baseline reproduces 1.7177 reset and 1.5243 carried.

| training rule | reset | carried |
|---|---|---|
| ordinary updates, rate 0.012 | 1.7177 | 1.5243 |
| ordinary updates, rate 0.024 | 1.7160 | 1.5215 |
| ordinary updates, rate 0.048 | 1.9426 | 1.8043 |
| step size minimizing remembered-window loss | 1.7952 | 1.5974 |
| largest tested step not increasing remembered-window loss | 1.7499 | 1.5544 |
| input-covariance protection, strengths 0.1, 1, 10 | 1.7186-1.7268 | 1.5255-1.5314 |
| covariance strength 1, rate 0.024 | 1.7206 | 1.5243 |
| 20 fresh windows a step | 1.7026 | 1.5108 |
| 16 fresh windows and 4 replayed | 1.7347 | 1.5437 |
| replay with loss-regression penalty 1 | 1.8204 | 1.6328 |
| replay with loss-regression penalty 4 | 2.0559 | 1.8651 |

The step selectors test multipliers 0, 0.25, 0.5, 1, 2, 4 and 8 every 16 steps. Their guard
batch combines windows from 4, 16, 32 and 64 steps ago. At step 500, multiplying an ordinary
update by four lowers its own batch's loss from 1.9394 to 1.8068, but raises independent
training losses from 1.7575/1.9129 to 1.8736/2.0275. The minimum-loss selector responds with
rates near a quarter of the baseline early in training. It protects immediate performance
but learns less by the budget's end. This rejects that one-step criterion, not every line search.

Covariance protection stores running 32 x 32 blocks of the inputs to `W_e` and `slow`, using
one token in 64. Every 16 steps it forms P = inverse(I + lambda C / mean(diag(C))). Each
Muon update is multiplied by P on the right and restored to its original Frobenius norm.
It costs little time, but stronger protection loses more quality. Hypothesis: protecting each
map's outputs separately restricts useful joint changes. The reference-checkpoint transplants
below support this concern, but do not establish the cause of this optimizer's loss.

Replay stores a reservoir of 256 training windows and their lowest observed mean loss.
Four windows are replayed beside sixteen fresh ones. A hinge penalty applies when a replay's
loss exceeds its stored value by 0.02 nats. More protection worsens generalization even while
sampled replay violations reach zero. Fresh windows beat replay at the same 20-window shape.
At the baseline's training time, batch 8 for 4,200 steps reads 1.7286-1.7335/1.5308-1.5375
over rates 0.006-0.024. Batch 32 for 1,200 steps reads 1.7315/1.5368 at 0.024 and worse at
0.048. The 16-window recipe stays.

Directly solving the output head also exposes the sample limit. On frozen features from 65k
training bytes, L-BFGS lowers fitting loss at every checkpoint but worsens independent text.
At 262k bytes it improves validation by 0.054 bits at step 100 and 0.012 at step 500, but
worsens it by 0.019 at step 2,500. A KL penalty toward old predictions reduces the late harm
to zero, without a gain. The final head needs 114 of its 128 input covariance directions for
99% of the energy. Exact preservation of a linear map requires DeltaW X = 0. If the remembered
inputs span its input space, no nonzero update remains. This rules out unlimited exact
preservation in fixed linear state. It does not rule out approximate performance constraints.

**Past weights instead of fixed loss bounds.** Optional `+lookahead` implements
[Lookahead](https://arxiv.org/abs/1907.08610), keeping one slow weight copy.
After five ordinary optimizer steps, it replaces both copies with their midpoint. A final
partial group is averaged too. Optimizer moments remain those of the fast steps. At rate
0.048 it reads 1.7137-1.7180/1.5171-1.5216 on seeds 0-2, against rate 0.024's
1.7160-1.7192/1.5196-1.5233. Paired mean gains are 0.00209 reset and 0.00200 carried.
Five-step and ten-step periods were screened at rates 0.024 and 0.048. Five at 0.048 stays.
The checked effect is stability at the larger fast-step rate, which fails without averaging.
Variance reduction is a hypothesis, not a measured attribution of the small quality gain.

Confirmation through `tasks text`, seeds 3-5, evaluated on the final million enwik8 bytes
(99M-100M), excluded from selection (validation is 90M-91M): 1.66448 reset and 1.46529
carried against 1.66714 and 1.46735. Every pair improves. The paired 95% t intervals for the
reductions are 0.00036-0.00496 reset and -0.00128-0.00541 carried. These intervals describe
seed variation on this fixed corpus. On the usual validation span, the same seeds read
1.71499/1.51911 against 1.71797/1.52173. Raw confirmation: `confirmation.jsonl` (held-out)
and `confirmation-full.jsonl` (validation).
At 12.9M, one seed, rate 0.012 with averaging reads 1.5507/1.3703 against the baseline's
1.5534/1.3728 at 0.006. Training time is unchanged within measurement noise. Model parameters
and serving state are unchanged. Extra training storage and timing are in benchmarks.md.
At 0.1M, one seed, rate 0.096 with averaging reads 2.0455/1.8300 against 2.0452/1.8267
at 0.048, no gain. With a shorter 1,000-step schedule, three paired seeds at d 128 read
1.8061/1.6057 against 1.8098/1.6078. The larger lead midway through a 2,500-step schedule
does not establish a large speedup when the baseline gets its own shorter decay schedule.
Use section 1's command with `+lookahead` and `--lr 0.048`. This is a small training option,
not a replacement for the default or a resolution of the shrinking scaling lead.

**Reference checkpoints.** The same initialization and architecture provide aligned parameter
coordinates at steps 100, 500, 1,250 and 2,500. On 64 fixed 1,024-byte validation windows,
joint interpolation from step 500 to step 2,500 lowers loss monotonically from 1.937 to 1.672.
Replacing any one layer with its later weights raises loss instead. Extrapolating the preceding
100-to-500 displacement by 25% raises it to 2.054. A later layer's weights therefore cannot be
treated as that layer's independent target. The current gradient has cosine 0.014 with the
future displacement, and the Muon update 0.079. With the stored momentum held fixed, averaging
32 fresh batch gradients raises the latter to 0.088 and still does not make a fourfold step
helpful on independent text. Parameter distance is a diagnostic, not an optimality criterion.

**Wall per multiply-add.** At the candidate's shape (16 x 1,024 bytes) a training step replayed
as one CUDA graph is 7.78 ms against the conv transformer's 9.07 at its 64 x 256 (benchmarks.md),
14% shorter, and reads 1.718-1.723 reset against 1.747: the Lobe leads in quality and in time a
step. At 12.9M the steps are 51.3 and 54.8 ms. In bf16 (`--amp`; codes, solve, scans and turns
kept fp32; the dense squared slow code one fused kernel each way, `kernels.squared`) the 12.9M
sequential candidate reads 1.545/1.364, fp32's at every evaluation, at 39.3 ms a step against 51.3,
and the conv transformer 1.568, also fp32's, at 35.3 ms against 54.8 (benchmarks.md). At equal
precision the transformer gains more from bf16 (36% against 25%): its step is all bf16 products and
attention, where the Lobe's memories, scans and codes stay fp32, so in bf16 the Lobe's step is 11%
longer; the reset lead at equal time is unmeasured (0.023 at equal steps). Runs from d 512 use
`--amp`. Eager, the Lobe's step is bound by launching its
smaller kernels (13.13 ms against 10.34). Sparse slow reads may reduce backward work at larger N. The
hidden matrices' weight-gradient GEMMs are 0.96 ms of the step (24.7 GFLOP). Of their gradients
sum_i delta_i x_i^T, the exact token-mean term n mean(delta) mean(x)^T holds 22% of the energy
trained (66% at initialization; cosine 0.3-0.9 with the gradient by matrix, highest at W_u):
keeping it exact and sampling the centered residual by importance (p_i proportional to ||delta_i -
mean|| ||x_i - mean||) needs 54% of the tokens for a variance of 1% of ||G||^2 against 53% without
centering (uniform sampling 98%; at initialization 34% and 40%), and Muon's update from the
sampled gradient has cosine 0.72-0.87 with the exact one (3 draws). The mean is not the lever,
importance sampling is, and the share it can keep rises with training rather than falls, so its
ceiling here is the GEMMs' 13% of the step. At 12.9M (d 512) importance sampling of 54% of tokens
is slower and worse (not kept; the code is in git history). The step lengthens (the Lobe's 52.2 to 55.8 ms, the conv
transformer's 54.6 to 57.5): the GEMMs it thins fall from 7.27 to 2.98 ms, but the tokens' norms
and gathers are full passes over the activations (4.1 ms). A GEMM costs in x out multiply-adds a
token and a pass (in + out) values, so only a GEMM that gathers its own rows from norms computed
upstream could pay, and only at larger widths. The loss is 0.059/0.055 worse for the Lobe
(1.612/1.428) and 0.054 for the conv transformer (1.622), more than a fifth of the steps would
cost. Hypothesis: Muon's orthogonalization promotes the sampling noise in the gradient's small
singular directions to full-size steps (its update from a sampled gradient has cosine 0.72-0.87
with the exact one at 0.9M); the check is the same sampling under AdamW. Not kept.

The hypothesis, stated so it can lose: the layer on the bit front end keeps its data efficiency
on bytes and, with the kernel, reaches every target of section 7 in less wall time than the
transformer at every size of its range. It fails if the transformer reaches a
target first at any size. The fly-derived parts (sparse codes, rings, the sparse slow code) earn
their place only by also beating Gated DeltaNet and RWKV-7.

## 7. The success condition

Budgeted scaling experiments: 0.1M, 1M and 10M parameters, each run under 15 minutes on the
development machine, and one 100M run with its projection stated before it starts. Three or four
sizes are evidence across the range, not proof at every size between.

- **Tasks and targets.** enwik8 as bits, in bits per byte, the target the transformer's loss at
  its own budget; the water maze, in return; MNIST from bits, in accuracy.
- **Baselines**, each tuned independently at an equal trial count (learning rate, warmup): a
  byte-level transformer with the Lobe's convolution (`transformer-c4`), the immediate control;
  Gated DeltaNet (`gdn`) and RWKV-7, the nearest relatives; a tokenized transformer before any claim about practical language training. Each
  result states which comparison it supports.
- **Reported separately:** time to quality, bytes to quality, peak memory. Repeated seeds for the
  comparisons that decide the claim.

## 8. Lookup or structure

A lookup table has one key an entry, no learned similarity and no composition. In the Lobe a
value written at one context is read by every context that shares its units, in proportion to
the overlap; W_e learns which inputs share units; the slow compartment is the feed-forward's role
(keys and values, Geva 2021) on a sparse key; depth composes, since a value in layer l is a cue
in layer l+1; rings count by rule. `lobe/structure.py` tests whether the trained model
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
  and a held-out tenth. Search says what the demonstrations determine: the commonest whole output
  among the behaviours consistent with both, 0.87 / 0.88 at 8 / 32 bits and 0.83 / 0.76 for the
  held-out rules (scored per bit, as it was, 0.73 for those at 32).

| exact on the unseen split | Lobe | earlier Lobe | transformer 107k / 164k | nearest | associative |
|---|---|---|---|---|---|
| combine, held-out pairs | 0.85-0.86 | 0.64 | 0.42 / 0.63 | 0.00 | 0.00 |
| rename, one hop, renamed | 0.98-0.99 | 0.99 | 1.00 / 1.00 | 1.00 | 0.95 |
| rename, two hops, renamed (trained symbols) | 0.62-0.63 (0.65) | 0.62-0.63 (0.66) | 0.20 (0.20) / 0.20 (0.21) | 0.17 | 0.16 (0.17) |
| increment, 8 / 32 bits | 0.45-0.55 / 0.35-0.43 | 0.44-0.51 / 0.27-0.38 | 0.44 / 0.27 | 0.31 / 0.10 | 0.04 / 0.01 |
| held-out rules, 8 / 32 bits | 0.57-0.60 / 0.33-0.38 | 0.59-0.61 / 0.30-0.41 | 0.59 / 0.13 | 0.43 / 0.18 | 0.41 / 0.20 |

The Lobe is section 1's layer with both compartments, 16 phase rings and the use counts
forgotten at 1% a step, the slow code 192 and the fast 128 wide (141k parameters); the earlier
Lobe has 140-146k; the transformer column gives d 64 / d 80 where they differ. The earlier Lobe's
ranges are 3 seeds, measured beside the Lobe's. With 5 operators every learner memorizes combine;
with bytes given as bits a Hamming nearest-neighbour vote answers held-out pairs of bit-local
maps (0.88): neither is a test. Each part, 3 seeds: without the forgotten counts two hops read
0.57-0.60; counts never forgotten (the earlier key) 0.59-0.62 with increment 0.38-0.50 / 0.22-0.38;
dividing by each unit's key energy rather than its count collapses (0.08: a unit with a tiny
value gets a huge share of the write, the whitening recursive least squares needs a prior
against); the latch without its own map and the fast read without a gate, increment 0.42-0.51 /
0.28-0.43; signed keys two hops
0.54-0.56; Boolean registers (16) held-out rules 0.63-0.70 / 0.38-0.42 with increment at 32 bits
0.23-0.28. The registers trained on their state's exact marginal (the operations' softmax without
the straight-through argmax: for one F_2 register the soft recurrence is the forward algorithm, so
backprop through it is the posterior's gradient, latent-state inference in place of
straight-through temporal credit) read increment 0.45-0.53 / 0.35-0.39 / 0.30-0.35 at 8 / 16 / 32
bits and held-out rules 0.59-0.68 / 0.40-0.44 against straight-through's 0.46-0.55 / 0.36-0.48 /
0.29-0.45 and 0.62-0.68 / 0.40-0.45 in the same run (3 seeds; without registers 0.44-0.55 /
0.33-0.51 / 0.28-0.44 and 0.58-0.63 / 0.34-0.41). Neither controller resolves into operations: the
operation softmax peaks at 0.64-0.84 and the register's marginal sits 0.24-0.31 from binary (0.25
is uniform), so both run the registers as analog mixers, and the soft-trained model collapses when
executed hard (0.375 to 0.070 at 32 bits) where the hard-trained one gains when executed soft. The
limit on increment is identifying the program from two demonstrations (search answers 0.88), not
the register's temporal credit, so the training method is not the lever; the code was not kept.
Where the learner fails (`lobe2`, seed 0, 2,048 queries a split): the demonstrations determine the
whole answer on 84% of increment queries, and there it is right on 0.58 at 8 bits and 0.46 at 32.
Its errors sit in the first three bits (0.76-0.83 right, later bits 0.94-0.95), and a bit is right
given the earlier ones on 0.99-1.00 from the twelfth on: execution does not drift, the rule is
misidentified at the start, and the fall from 8 to 32 bits is the tail's 1% a bit. The band is not
the convolution reaching into the second demonstration: at widths 2, 4 and 8 bits 0-3 read
0.82-0.84 / 0.74-0.77 / 0.79-0.85 / 0.88-0.91 alike (2 seeds each), and held-out rules show no band. 37-47% of its
whole outputs are no rule's that fits both demonstrations. One program inferred from the
demonstrations and executed (an outside review's proposal, with a learned proposer over a bounded
library) would remove those, but its candidates would be this task's family of rules, the
benchmark-specific primitive the design rules exclude; not built.

The likelihood, made exact (a third outside review's correction: that marginal was the register's
state, read through a nonlinear network, and p(y | E[s]) is not E[p(y | s)]). A 2-state chain on
the output of `lobe2`, started from the first query step's stream: beta_{t+1} = beta_t T(z_t),
state s emitting each bit with sigma(e_s(z_t)). Every variant has the same branch and parameters
(lab, 6 seeds, whole queries):

| the branch read as | 8 bits | 32 bits | held-out rules, 32 |
|---|---|---|---|
| nothing (the head alone) | 0.488 | 0.293 (0.24-0.33) | 0.357 |
| its mean state, sigma(sum_s beta_s e_s) | 0.481 | 0.371 (0.25-0.46) | 0.371 |
| the mixture, sum_s beta_s sigma(e_s) | 0.557 | 0.485 (0.35-0.56) | 0.423 |
| the mixture, each step's weights its own (no chain) | 0.47 | 0.33 (0.25-0.42) | 0.37 |
| the state hard, straight-through | 0.48 | 0.40 (0.31-0.48) | 0.41 |
| the joint, conditioned on the outputs (its own at test) | 0.43 | 0.33 (0.16-0.57) | 0.38 |

Both the chain and the exact mixture are needed: the chain read at its mean gains less than half as much, the
mixture without the chain nothing. Whole outputs consistent with both demonstrations rise from
0.39-0.47 to 0.50-0.72. On one seed of three the chain's state follows the rule's latent bit
(correlation 0.48); on the others it does not (-0.02, 0.02), so what it holds there is open. That
chain starts where the task's query starts. Without that (`chain2b`, `layer.Chain`): the chain runs
from the sequence's first step and restarts, with a learned chance, at a state the stream names.
Through `structure`, 6 seeds, increment at 8 / 16 / 32 bits reads 0.48-0.58 / 0.40-0.53 /
0.34-0.51 (means 0.533 / 0.461 / 0.447) against `lobe2`'s 0.46-0.50 / 0.34-0.44 / 0.23-0.42 (0.476 /
0.392 / 0.348), better at 32 bits on 5 seeds of 6, and held-out rules at 32 bits 0.401 against
0.359; a run takes 84 s against 67. Its gain is mostly the query's tail: a bit right given every
earlier one, from the twelfth on, 0.982-0.997 against 0.968-0.990 (lab), the first three bits
0.59-0.68 against 0.64. Rename's two hops gain too (0.634-0.645 against 0.612-0.630 on the same 6
seeds, every seed; one hop 0.975-0.982 against 0.978-0.983). Kept for rules (`lobe2+chain2b`). On
text the categorical mixture of two softmaxes (the head twice as wide, paid from the slow code at
468) reads 1.7175/1.5208, with the chain 1.7193/1.5241 and at its mean state 1.7189/1.5237, against
1.7137/1.5181: the mixture beats the mean state (0.0014/0.003) but not the parameters it takes, so
text keeps one head.

**Recall** (the text layer with forgotten counts, both layers with a fast compartment; one seed,
3,000 steps at 3e-3; without the counts, N_f 256 reads 0.97-0.98 / 0.90-0.91 / 0.55-0.56, and
signed keys 1.00 / 0.92 / 0.57):

| pairs | 16 | 64 | 256 | 512 (trained at 256) | 1,024 (trained at 256) |
|---|---|---|---|---|---|
| transformer, best rate (1e-3) | 1.000 | 0.001 | 0.001 | | |
| earlier Lobe, N_f 256 (16k state values a layer) | 1.000 | 1.000 | 0.996 | 0.902 | 0.537 |
| Lobe, N_f 256 | | | 1.000 | 0.902 | 0.520 |
| earlier Lobe, N_f 1,024 (65k) | 1.000 | 1.000 | 1.000 | 1.000 | 0.962 |
| Lobe, N_f 1,024 | | | 1.000 | 0.999 | 0.989 |

The fixed state holds about one to two pairs per fast unit: at 1,024 pairs the wide Lobe recalls
0.99 with a sixth of the 393k values a layer the transformer's cache would hold, and a decoded
token still touches only k columns, so capacity costs state, not per-token work. The transformer
learns recall at 16 pairs (1e-3; 3e-3 and 1e-2 do not) and at 64 at none of 3e-4, 1e-3 and
3e-3 within these steps: an optimization limit, not a capacity one, where the Lobe's predict
compartment is recall from step 0.

**Tracking**: the running parity, sum mod 5 and product in S3 (non-abelian), each step
predicted, trained at length 64; 3 seeds.

| model | parity 256 | 1,024 | mod 5, 256 | 1,024 | S3, 64 | 256 | 1,024 |
|---|---|---|---|---|---|---|---|
| transformer | 0.51 | 0.50 | 0.36-0.39 | 0.24-0.25 | 0.22 | 0.18-0.19 | 0.17 |
| Lobe, 16 phase rings | 0.59-0.62 | 0.51-0.53 | 1.00 | 1.00 | 0.40-0.42 | 0.23-0.26 | 0.20 |
| Lobe, 16 quaternion rings in 2I | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Lobe, 8 phase and 8 quaternion rings | 1.00 | 0.90-1.00 | 1.00 | 0.87-1.00 | 1.00 | 0.97-1.00 | 0.73-0.99 |
| the same, the quaternions in 2I | 0.49-1.00 | 0.51-1.00 | 0.65-1.00 | 0.45-1.00 | 1.00 | 1.00 | 1.00 |
| earlier Lobe | 0.55-1.00 | 0.53-0.77 | 0.90-1.00 | 0.37-1.00 | 0.38-1.00 | 0.19-0.67 | 0.18-0.24 |
| earlier Lobe, 8 phase and 8 quaternion rings | 1.00 | 0.94-1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.62-1.00 |

What this shows. The trained Lobe is not a lookup: it answers held-out combinations as a
transformer with more parameters does, where lookups answer none. It composes a map written in
context with itself, on symbols it never saw, at three times the transformer's rate at either
size, which answers two hops like lookup, but only as the pairs arrive: two hops are right on
0.95-0.97 of queries when b = g(a)'s own pair precedes a's and on 0.13-0.16 when it follows (chance
0.17), fixed points 0.98, every seed of 3 (1/6 + 5/6 x 0.55 = 0.62). With layer 0's predict read
zeroed at the pairs alone, two hops read 0.04 in both orders: when (a, b) arrives, layer 0 reads
b -> g(b) and layer 1 binds a -> g(g(a)), the composite written, never chained at the query. Not
opened by a separate write-key projection in layer 1 (0.606-0.608), a read code also addressed by
layer 0's read (0.605-0.610) or 32 of 128 active units (0.607-0.611); the late-pair queries stay at
0.11-0.13 in each, and at three times the steps base reads 0.633-0.640 (late pairs 0.16-0.18).
What opens it is a gradient toward an address the code did not select. Layer 1's code
straight-through (`st`, `lobe2+st01`: forward its top 8, backward as the code over all 128 units,
relu(a) / |relu(a)|, solved densely) composes at the query on 5 seeds of 6 at 9,000 steps: two hops
0.959-0.966, late pairs 0.952-0.962, early 0.963-0.971, one hop 0.986-0.994; the sixth keeps the
write-time solution (0.630). Each of the five reads 0.02-0.07 with layer 0's read zeroed at the
queries and is unchanged with it zeroed at the pairs: layer 1 reads by what layer 0 retrieved at the
query, the order of the pairs no longer matters. At 3,000 steps one seed has composed (0.921) and
four are on the way (0.20-0.30, already lost at 0.03-0.09 with layer 0's read zeroed at the
queries, answering one hop). A dense key in layer 1 (all 128 units in the forward too) composes at
the query on 1 seed of 6 (0.973), keeps the write-time solution on 4 and collapses on 1; the
straight-through code in both layers keeps it on 3 of 3 (0.608-0.612). The surrogate's gradient
must reach the stream: given to W_f and W_q only, 0.613-0.639 at 9,000 steps (3 seeds), so layer 0's
read is shaped to serve as an address. On the other tests (3 seeds) it moves nothing past the seeds'
spread: combine 0.80-0.83 against 0.79-0.90, increment at 32 bits 0.32-0.44 against 0.23-0.41,
held-out rules 0.30-0.36 against 0.31-0.41, parity, mod 5 and S3 both ways. A run takes 88 s against
75. On text it fails: the product-keyed code straight-through over each memory's grid diverges
(2.892/2.842, 118.7 ms a step against 7.7), and with its gradient into W_f alone reads 1.853/1.691.
There the surrogate's gradient into W_f is 277 against the whole network's true gradient of 0.136
and at cosine -0.07 with W_f's own: every row of a text memory holds stored content, so a read's
gradient through the units it did not select is unrelated content against the error, where rename
writes 6 pairs into 128 rows. Kept for in-context composition (`st01`), off for text. From two
demonstrations it runs increment at 32 bits on
0.35-0.43 of queries, against 0.27 for the transformer and 0.10 for lookup, and half of what the
demonstrations determine. Rename and in-capacity recall want writes steered onto less-used units
(the forgotten counts); text does not mind them. Rings snapped to the binary icosahedral group count and permute
exactly at 16 times the training length on every seed: each step is a group element, so every
product is one, and the readout sees one of finitely many states. A free phase ring beside them
lets a seed learn its count there, where it drifts; phase rings rounded to whole steps of 2 pi / q
do not learn (parity 0.58-0.67 at 64). So counting domains run on 2I rings alone; text runs
without rings, which cost it 0.07-0.1 bits.

Counts modulo a prime 2I lacks, by affine registers over F_p (`aregs`, section 1). Each step
chooses one of the p^2 maps s -> a s + b, a and b each by an exact straight-through argmax of its
own softmax over p (2p logits, the softmaxes' outer product the soft map's weights). Maps compose as
pairs, (a2, b2) o (a1, b1) = (a2 a1, a2 b1 + b2), so the scan carries two integers a register, and
the backward is a gather: the gradient at a state goes back through the chosen map as lam_{t-1}(j)
+= lam_t(a j + b), and an operation's is lam_t(a s_{t-1} + b) (`Affine`, from an outside review):
exact at any length, as 2I is. Trained at 64 as above, `lobe2-norings`, 3 seeds (6 for the three
primes' rows):

| model | parity 1,024 | mod 5, 1,024 | S3, 1,024 | mod 7, 64 | 256 | 1,024 |
|---|---|---|---|---|---|---|
| 16 quaternion rings in 2I (`lobe2-icos`) | 1.00 | 0.93-1.00 | 1.00 | 0.33-0.37 | 0.18-0.21 | 0.16 |
| 16 registers over F_7 (`+aff7`), read from the start | 1.00 | 0.21-0.33 | 0.34-0.35 | 1.00 | 1.00 | 1.00 |
| 8 each over F_3, F_5 and F_7, read from the start | 1.00 | 1.00 | 0.99-1.00 | 0.19-1.00 | 0.16-1.00 | 0.15-1.00 |
| the same, started nearly unread (`+aff357`) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

2I has no element of order 7. F_7's affine group AGL(1, 7) has none of order 5, and its quotient by
the translations is abelian, so S3 does not embed in it; AGL(1, 3) is S3. Each failure is a group
that cannot hold the count. Read from the start, three primes' registers find mod 7 on 4 seeds of
6, where 8 registers over F_7 alone find it on 6 of 6, as do 16 and 24: not a lottery over the
registers that can count. In each success one F_7 register counts (a = 1 and b = c x on every step)
and zeroing the other banks' reads costs nothing; in the failures none does (the best register's
state names the count on 0.15-0.17 of steps, chance 0.15). One failed seed reads 0.93 at 64 and
0.20 at 1,024 from a joint code over layer 0's three banks, at chance with any one zeroed; the
other stalls at 0.19, one F_7 register adding c x on 71% of steps. Registers that cannot hold the
count, read at full weight from the first step, give the network an inexact fit to the training
length. Started nearly unread, as rings and recall are (reads times 0.01, `quiet`), the bank finds
mod 7 on 6 seeds of 6 and holds parity, mod 5 and S3 on 6 of 6 (16 over F_7: mod 7 on 6 of 6). The
counting bank's read weights grow to 4.4-9.7 while the others' stay at 0.6-2.7, where read from
the start every bank's end near 4: the reads route the count to the registers that hold it. One
softmax over the p^2 maps, each map's p x p 0/1 matrix multiplied in the scan, read the same on
every row (`+aff7` mod 5 0.20-0.23; `+aff357` read from the start, mod 7 on one seed of three) at
236-251k parameters against 178-181k, and as
pairs its forward and backward are identical to 1e-15 in float64: 5.7 times faster forward and
backward at the tests' shape, 21 times forward at length 1,024. A mod 7 run takes 48 s against
2I's 37 (three workers; as matrix products 2.8 times 2I's time).

Composite moduli on the same bank (`+aff357`, 2 seeds): mod 6 and mod 15 exact at 64, 256 and 1,024
on both, a count read through two primes' registers, as an argmax over additive one-hot scores
decodes (the class agreeing with both residues scores twice any other). mod 35 fails on both, not
fitting even length 64 (0.22, 0.13), and three times the steps does not help (0.24, 0.12). Each
register's state against the count: at 1,500 steps one F_7 register in layer 1 names the count
mod 7 on every step on one seed (read weight 10.9, the bank's largest), so that seed sits at 1/5;
no F_5 register names it mod 5 in any run (at most 0.21, chance 0.2), and at 4,500 steps none
counts on either seed. The controller is not the limit: over the same 35 symbols, mod 5 alone is
exact on 2 seeds of 2 (one F_5 register, 1.00) and mod 7 alone on 1 of 2. Hypothesis: the joint
count is a search the 35-way target does not guide, a register holding one residue paying only once
the readout decodes it against the other; the check is mod 35 with each residue an auxiliary target.

One group for every count (a third outside review's): registers in PSL(2, F_29), whose 12,180
elements have orders 2, 3, 5, 7, 14, 15 and 29 and include S3. Each step's element is U(a) L(b)
U(c) L(d), four shears each the argmax of its own softmax over F_29 (the four reach every element),
composed as integer matrices by doubling and read as the images of the projective points 0, 1 and
infinity; the backward is `Affine`'s gather, a shear's gradient taken with the others at their
argmax (equal to a sequential adjoint to 1e-14). One register (160k parameters) or four (240k) on
`lobe2-norings`, 3 seeds: parity 0.51-0.52, mod 5 0.21-0.24, S3 0.17 and mod 7 0.15-0.16 at length
1,024, chance on every count. The controller never settles: a symbol's commonest element takes
1-14% of its steps, and elements of the order the count needs come at the group's own rate (parity
0-4%; mod 5 12-22% against 13% of the group). A shear moved by one is an unrelated element, so the
gradient has no path toward an order, where 2I's continuous turn and F_p's (a, b) each give one.
Not kept.

Relatives. Linear attention is the fast compartment's dense corner: one compartment, dense
keys, every token written without correction, the state dropped at the window's edge (Schlag
2021); softmax attention approximates a sparse distributed memory (Bricken and Pehlevan 2021).
DeltaNet and Gated DeltaNet correct each write with a dense key and a scalar rate; RWKV-7 adds a
vector-valued rate, of which the usage-divided key is one choice, where the sparse key here gives
disjoint contexts disjoint rows. Sparse Delta Memory (Cabannes 2026) is the nearest: Gated
DeltaNet with sparse reads and writes to a large explicit memory, its state scaled at equal FLOPs
and parameters. Memory layers and PEER retrieve from
millions of product-key slots learned offline (Berges 2024; He 2024); test-time training and Titans take a gradient step
a token or chunk, where a write here is closed-form. Linear recurrences with only positive
eigenvalues cannot count parity (Grazzi 2024); rings rotate, and beta extended to 2 gives the
fast compartments negative eigenvalues (stage 1). The latch is a diagonal gated recurrence, the
family of Mamba, GLA and HGRN, here beside a sparse-keyed delta-rule memory. Retrieval precision at 100k tokens is
unmeasured; recall's capacity follows N_f (section 8); the field's fallback is a few attention
layers in the stack.

## 9. Build order

Each stage says what it should show. A miss is a diagnosis: find what falls short and what
works in its place. This section is the one home of what is done and what is next; the evidence
stays in the section each item names.

**Next, in order.**

1. The head start at more steps, partly measured (section 5): at four times the steps the
   parallel block's reset lead closes at 12.9M (1.437 against the conv transformer's 1.436) and
   the sequential block's holds 0.009. Open: RWKV-7 at 12.9M, whose plain-torch solver takes 229
   ms a step there (38 minutes for 10,000 steps), so its chunked solve as a kernel comes first;
   and whether the lead narrows on past four times.
2. The 100M point, in bf16, its projection stated before it starts (deferred).
3. Sparse Delta Memory on the sparse kernel, decay on the written slots added to `sparse_delta`:
   its dense solve costs 383 ms a step at 0.9M and cannot run at 12.9M (section 5).

**Stages.**

1. **Structure**, done (section 8): not a lookup; depth composes in context, at the query when
   the upper code is trained straight-through; beta stays in [0, 1]; in-context binding wants
   writes onto less-used units.
2. **Two codes**, done (section 2): 1.901 at half the private state, 1.871 at equal state.
3. **Speed**, done (benchmarks.md): the sparse delta rule solves 16 steps at a time, the
   sequential walk over chunks gathering and scattering only the rows the codes select, F updated
   in place (int8 rows too, at no cost in time); the product-keyed code and the squared rectifier
   fused; training steps replayed as one CUDA graph. The candidate's step is 7.78 ms against the
   conv transformer's 9.07, and 51.3 against 54.8 at d 512. Event-based counts remove O(B T N_f) scratch, and captured actor steps are 12.5
   times faster at the measured batch. Product keys make the slow code 26% faster than the
   transformer at d 1,024 and cost 0.05 bits at d 128 and 512, so the dense code stays. Muon's
   step is one CUDA graph, and runs repeat to the bit. In bf16 from d 512, the dense squared slow
   code fused (39.3 ms against fp32's 51.3 at 12.9M, the same loss); the conv transformer gains
   more from bf16 (35.3 ms), so there the Lobe's step is 11% longer.
4. **Bits**, not started: section 3's front end in bits per byte, with the unit swap.
5. **Scaling**, partial (three points, section 5): the lead over the conv transformer is 0.118,
   0.031 and 0.023 reset at 0.1M, 0.9M and 12.9M, over RWKV-7 0.282, 0.186 and 0.105 carried, a
   head start that training narrows (12.9M at four times the steps: 0.009). The sequential block
   is the first change whose gain grows with size and steps. Open: 100M, RWKV-7 at more steps.
6. **Images**, partial: MNIST as patches (section 5). Open: two rings per scan, one turned by a
   column step and one by a row step; CIFAR-10; classes added after training, written by the
   compartments alone, with old classes measured.
7. **Agents**, partial: CartPole and the water maze (section 5). Open: harder memory tasks; a
   real-time strategy environment, BroodWarBot's game.
8. **Exact rings**, done (section 8): quaternion rings snapped to 2I count and permute exactly at
   any length, and affine registers over F_p count mod p (mod 7 exact, where 2I fails); one bank
   over F_3, F_5 and F_7, its reads started nearly unread, holds parity, mod 5, S3 and mod 7 on
   every seed; the same bank counts mod 6 and mod 15 exactly through two primes. Open: mod 35 (the
   controller maps its 35 symbols to either residue alone; the joint count is not found), and
   nesting.
9. **Teachers in place of backprop after training**, not started: the slow compartment keeps
   learning online from a local error (synthetic gradients, the dopamine neurons' role). The
   identity path, measured as a trainer from scratch (section 6), is its candidate error.

## 10. Open problems

Research questions not yet in section 9's queue.

- Context switches: spliced unrelated text costs the carried memory 0.087 bits against its own
  reset, and resetting the latch and convolution at known boundaries halves it while keeping F;
  a detector that finds the boundaries (the fast compartment's surprise, already in the kernel's
  registers) is the test, rejected if it resets contiguous text.
- One configuration: forgotten counts serve rename and recall and are neutral on text, signed keys
  serve only recall, Boolean registers held-out rules but not increment; which parts each domain
  needs, and a learned choice between them.
- Counts by any group: affine registers over F_p count mod p exactly, and a bank over several
  primes finds each prime's count once its reads start nearly unread, the reads routing the count
  to the registers that hold it (section 8). Composite moduli through several primes: mod 6 and 15
  exact, mod 35 not learned though its controller maps the symbols to either residue alone (section
  8); a multiplier of that order (Z_9 inside F_19's) is untested. One group holding every count, PSL(2, F_29) chosen
  by four shears, learns none: its controller gets no gradient toward an element's order (section
  8).
- Recall at scale: capacity follows N_f (section 8); 100k tokens of distinct facts need N_f in the
  tens of thousands, which the sparse kernel affords: a step touches k rows, F updated in place.
- Rules from examples: increment from two demonstrations at 0.35-0.43 of 32-bit queries, half of
  what they determine, its errors mostly a rule misidentified in the first bits (section 8); neither
  in-layer registers trained on their state's marginal (section 8) nor a protected write (null on
  text, where the harm sits hundreds of bytes back, section 5) move it, and values tied to the
  keys' latent do not make a read an address (section 5). An output chain read as an exact mixture
  (`chain2b`) lifts 32-bit queries from 0.35 to 0.45, nearly all in the tail, and to 0.49 started
  at the query (section 8): what its state holds, and the first bits, are open.
- Composition at the query: a straight-through code composes two hops at the query where the
  memory holds a few writes (rename, section 8), and on text, every row written, its gradient
  through unselected units is noise 2,000 times the true gradient. A surrogate that sees only the
  rows written in context (a key's past co-occurrence, a recency window) is untested.
- Persistent memory forgets only by overwrite and by the counts' 1% a step: whether that holds a
  long stream's knowledge, or a decay gate is needed (Gated DeltaNet's mechanism, judged against
  it).
- More compartments: the fly's compartments share the Kenyon cells' axons and differ in their
  teacher and output neuron, so more compartments are more value maps and rates over the one
  code, as predict and recall are; not partitions of the code, which divide its capacity.
- Growth chosen by the task: splitting units at serving time trades what neighbouring contexts
  share against retention (section 5). On text a code is always full, so OWM's fill signal cannot
  pick the moment. A split learned in training, in place of random planes, and the budget set by a
  stream's measured repeat horizon, are untested.

Not taken: a phase-locking term (sin K phi) on the rings, which makes them nonlinear in their own
state and no longer a parallel sum; ring phases inside the code, which give one context
different addresses at different positions and break induction; the code split into
compartments of 32 with 4 active each, which cuts the fast memory's capacity eightfold; a
homeostatic threshold that holds each fast unit near k/N of steps (it forbids the latch the
trained code builds, 0.024 bits, and with a latch adds nothing); a snake scan for images;
addresses as an error-correcting code with bounded overlap, which removes the graded sharing and
keeps the collisions (section 5); the Boolean registers on their marginal (section 8); teachers
for lower layers' credit, which is the upper layers' Jacobian (section 6); the slow compartment
routed to a share of tokens, which saves little time for its loss (section 6); a stack for
nesting, whose closers' type costs the Lobe 0.0001-0.0002 bits a byte, and exact predictors
mixed after the network, lookups whose worth shrinks with size (a corpus n-gram 0.031 and a match
model 0.009 at 12.9M; the match model as an input starves the slow weights; section 5); the
trials of section 1's list.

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
enwik8, mattmahoney.net/dc/textdata. Cabannes et al. 2026, Sparse Delta Memory, arXiv:2607.07386.
Siems et al. 2025, DeltaProduct, arXiv:2502.10297. Lufkin et al. 2026, hierarchical sparse
attention, arXiv:2610.42112.
So et al. 2021, Primer, [arXiv:2109.08668](https://arxiv.org/abs/2109.08668). Gated DeltaNet-2,
arXiv:2605.22791. Gülbahar et al. 2026, Noise,
github.com/qlabs-eng/noise.
