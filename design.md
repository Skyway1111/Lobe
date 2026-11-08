# Lobe: one learning unit from raw bits

The general learner after Learn2Fly-Connectome's `learn2fly/learning/general.py`. The bar: a unit
built from the fly's circuits that reads raw bits; serves an image classifier, a
reinforcement-learned game agent and a text generator; scales; generalizes by structure rather than
by lookup; keeps learning after training; and reaches a given quality in less training time than a
typical transformer at every size of a declared range (section 7). At 827k parameters on bytes, a
dense squared slow code learns enwik8 to 1.620 bits a byte with memory carried and 1.779 in
independent 256-byte windows, averaged over five seeds. The sparse rectified slow code at the same
size reads 1.633 and 1.795. The tuned 859k transformer reads 1.895 in those windows and 1.802-1.809
given the Lobe's width-4 causal convolution, which is most of the windowed lead. Tuned Gated
DeltaNet reads 1.928 and 1.865 carried (the carried lead, by hypothesis, is the Lobe's
sparse-keyed fast memory). At 12.6M parameters, d 512, one seed, the dense squared layer reads
1.605 reset and 1.445 carried against the conv transformer's 1.642 and Gated DeltaNet's 1.728 and
1.605. These are AdamW numbers; with Muon on every model (section 5) the Lobe reads 1.751 and
1.589 at 827k, the conv transformer 1.748, Gated DeltaNet 1.905 and 1.836. Bits are untested. This document holds the measured layer and what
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

    c_t = relu(top-k(W_e x_t))                      slow code: N units, k = N/16, unnormalized
    s_t = W_s c_t                                   slow compartment, learned by backprop
    f_t = normalize(top-k(W_f x_t))                 fast code: N_f units, 8 active
    F_t = F_{t-1} + delta_t f_{t-1}^T               the fast compartment, written in context
      delta_t = beta_t (u_t - F_{t-1} f_{t-1}),  u_t = W_u x_t,  beta_t = sigmoid(w_b . x_t)
      r_t = F_t f_t                                 predict: what followed contexts like this one
    l_t = (1 - g_t) l_{t-1} + g_t u_t               the latch, g_t = sigmoid(W_g x_t), a gate a value
    Q_t = Q_{t-1} snap(exp(W_w x_t))                quaternion rings in 2I (counting domains)
    h <- h + s_t + W_m (o_t r_t) + W_l (o'_t l_t) + W_r rot(Q_t),  (o_t, o'_t) = sigmoid(W_o x_t)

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
  at twice the values, about half today's bytes in int8 (section 5).
- **Latch.** What training built for itself out of the fast compartment (below), given its own
  gate a value dimension, its own output map and a read gate, as the fast read has; a parallel
  linear scan (`kernels.lscan`). Its time constants start log-uniform over 1 to 256 steps.
- **Slow compartment.** Unnormalized, so its output carries the code's magnitude: normalized, it
  read 512 directions of one length, a lookup.
- **Rings.** Quaternion rings turn by the input, Q_t = Q_{t-1} exp(W_w x_t), a prefix product
  (`kernels.scan`), read through the rotation they apply. Snapped (straight-through) to the
  nearest of the binary icosahedral group's 120 elements, every product stays in the group, so a
  count or permutation is exact at any length. The read sees the rotation, so the states are 2I
  modulo sign, the icosahedral group A5: rotations of order 2, 3 and 5, and the triangle's group
  S3, which 2I itself (one element of order 2) does not contain. The carried quaternion is snapped back to its element at each chunk's
  end, so float drift (6e-5 after a million steps) never accumulates past a chunk. Boolean
  registers (`bregs`) are the same idea for maps that forget: each step one of keep, flip, clear
  and set, an exact affine scan. Phase rings (one angle a ring, a cumulative sum) remain an option; they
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
`python -m lobe.tasks text lobe-predict+f1024+pk32+fdv64+fh4+pkr16+fk8+r0+raw+uniform+latch+h2+b16+n500+square+kall+carry --data enwik8 --lr 0.012 --T 1024 --batch 16 --chunks 1`.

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
mean, under AdamW, costs 0.05-0.08 (Lobe 1.857 and 1.674, transformer 1.848). Hypothesis: AdamW
gives the dominant direction the minor directions' share of each step; the check is AdamW's and
Muon's cumulative updates projected on the input's principal directions. Under Muon the fast code's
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
code's reads either way. The Lobe's rate under Muon is flat from 1.2e-2 to 2.4e-2.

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
  256, under either span, and layer 0's is worth 0.22-0.30 bits.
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
  at 16,384. Retention is capacity-limited; enwik8's text rarely repeats past about 2k bytes.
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
  evaluation keeps its gain. 512 x 32 trades the two (1.716/1.541). Six and eight layers at equal
  parameters (memories in the top two) read 1.719/1.523 and 1.721/1.524 (one seed) at 19% and 36%
  longer graphed steps (22% and 52% eager), not kept; six layers' graphed step (8.98 ms) is still
  shorter than the conv transformer's (9.54). Eight memories of 2,048 x 16 (eight times the values)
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
most of the reset lead. Carried it leads the best recurrent baseline, Gated DeltaNet, by 0.245
bits at a third of the Lobe's state and by 0.283 at equal state. Gated DeltaNet gains 0.063
carrying its state; the Lobe 0.159, and the Lobe's latch alone read 1.860 (section 1).
Hypothesis: the sparse-keyed fast compartment is the carried lead; the check is the Lobe's fast
key made dense, or Gated DeltaNet's sparse, at equal state. The sparse-path curve passes the conv
transformer's final loss at about step 1,100, 2.3 times fewer bytes (the plain transformer's at
730). The dense path's crossing step is unmeasured. Within a window the transformer gains nothing past 64 bytes (positions 128-256: 1.859);
the earlier Lobe read 1.769 at every position of a window, carried, so its memory lead was not
the window's start. Transformer-XL trained on consecutive chunks does worse than the transformer
on random windows. Recall costs text 0.1 bits (the earlier layer, at 2e-3, N 320).

**Two sizes.** At d 512, 12,613,384 parameters and a slow width of 2,048, the paired comparison
at 3e-3 gives sparse reset 1.6237 and carried 1.4602, dense squared 1.6048 and 1.4445. This is
one seed at 2,500 steps. The 12.9M transformer reads 1.698 at its best measured rate, 2e-3.
Its other rates give 1.774 at 1e-3, 1.755 at 3e-3, and 2.046 at 6e-3. Given the convolution it
reads 1.642 at 2e-3; Gated DeltaNet, 4 heads and 12.9M, 1.728 reset and 1.605 carried at 3e-3,
one rate each. The dense squared Lobe leads the conv transformer by 0.037 reset and Gated
DeltaNet by 0.160 carried (0.245 at 827k). These are two sizes,
not a scaling law or an independent learning-rate search for the dense squared path.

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
- *Consolidation.* Every stream's F starts from a shared F_0, learned by backprop and moved each
  step toward the batch's mean final F (Reptile with the delta rule as its inner loop: the fast
  compartments' short-term memory consolidated, forward-only). With F_0's 65k parameters added,
  1.780 and 1.617 against 1.778 and 1.617; at equal parameters (slow code 384), 1.792-1.793 and
  1.627-1.632 for backprop alone and time constants of 10 and 100 steps, no gap growing along the
  curve. Hypothesis: what streams hold in common, the slow weights already learn; the check is
  zeroing the trained F_0 (little loss change) and regressing F_0's read on the slow
  compartment's output (high R^2).

**Wall per multiply-add.** At the candidate's shape (16 x 1,024 bytes) a training step replayed
as one CUDA graph is 7.55 ms against the conv transformer's 9.54 at its 64 x 256 (benchmarks.md),
21% shorter, and reads 1.723 reset against 1.747: the Lobe leads in quality and in time a step.
Eager, the Lobe's step is bound by launching its smaller kernels (12.29 ms against 11.04); its
GPU work is 7.40 ms against 9.12. Sparse slow reads may reduce backward work at larger N. The
hidden matrices' weight-gradient GEMMs are 0.96 ms of the step (24.7 GFLOP). Of their gradients
sum_i delta_i x_i^T, the exact token-mean term n mean(delta) mean(x)^T holds 22% of the energy
trained (66% at initialization; cosine 0.3-0.9 with the gradient by matrix, highest at W_u):
keeping it exact and sampling the centered residual by importance (p_i proportional to ||delta_i -
mean|| ||x_i - mean||) needs 54% of the tokens for a variance of 1% of ||G||^2 against 53% without
centering (uniform sampling 98%; at initialization 34% and 40%), and Muon's update from the
sampled gradient has cosine 0.72-0.87 with the exact one (3 draws). The mean is not the lever,
importance sampling is, and the share it can keep rises with training rather than falls, so its
ceiling here is the GEMMs' 13% of the step; it stays for the scaling points (section 9).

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
size, which answers two hops like lookup: each layer's predict compartment binds a to g(a), and
the second reads with the first's answer. From two demonstrations it runs increment at 32 bits on
0.35-0.43 of queries, against 0.27 for the transformer and 0.10 for lookup, and half of what the
demonstrations determine. Rename and in-capacity recall want writes steered onto less-used units
(the forgotten counts); text does not mind them. Rings snapped to the binary icosahedral group count and permute
exactly at 16 times the training length on every seed: each step is a group element, so every
product is one, and the readout sees one of finitely many states. A free phase ring beside them
lets a seed learn its count there, where it drifts; phase rings rounded to whole steps of 2 pi / q
do not learn (parity 0.58-0.67 at 64). So counting domains run on 2I rings alone; text runs
without rings, which cost it 0.07-0.1 bits.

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

1. Depth at graphed cost: six layers read 0.004 reset and 0.008 carried better (one seed) for a
   19% longer graphed step, still shorter than the conv transformer's; seeds, and the two at
   equal training time, decide it (section 5).
2. The sparse kernel at many sequences and its determinism: it ties the step kernel at 256
   (streams x memories), the backward's atomic adds and the post kernel's registers (216 at one
   warp) the levers, before runs at batch 64 with several memories; and the atomic adds make
   repeats of a seed differ (the candidate's carried by 0.003, as its seeds do; an agent by a
   goal), where paired comparisons want them equal: written rows summed once a chunk, as the
   int8 forward does (benchmarks.md).
3. The open hypotheses' checks: the sparse key as the carried lead and Muon's minor-direction
   share (section 5); consolidation's null (section 6).
4. Affine registers over F_p, s -> a s + b mod p: over F_2 the Boolean registers, over F_3
   (a nonzero) S3, with a = 1 a count mod p; the test for counts mod 7 (section 10). Their
   training is not the limit on increment (section 8): what is missing is the program's inference
   from two demonstrations, which a more expressive transition does not supply by itself.
5. Growth when a code fills (section 10's last item).
6. Stage 5's scaling points, every model on its own best recipe, with importance sampling of
   weight-gradient terms at d 512 and up (at d 128 it could keep 54% of tokens at 1% variance,
   34% at initialization; the exact mean term is not the lever, section 6).

**Stages.**

1. **Structure**, done (section 8): not a lookup; depth composes in context; beta stays in
   [0, 1]; in-context binding wants writes onto less-used units.
2. **Two codes**, done (section 2): 1.901 at half the private state, 1.871 at equal state.
3. **Speed**, done (benchmarks.md): the sparse delta rule solves 16 steps at a time, the
   sequential walk over chunks gathering and scattering only the rows the codes select, F updated
   in place (int8 rows too, at no cost in time); the product-keyed code and the squared rectifier
   fused; training steps replayed as one CUDA graph. The candidate's step is 7.55 ms against the
   conv transformer's 9.54. Eager steps remain 7-12% slower at d 512 and 1,024 (unmeasured
   graphed). Event-based counts remove O(B T N_f) scratch, and captured actor steps are 12.5
   times faster at the measured batch. Product keys make the slow code 26% faster than the
   transformer at d 1,024 and cost 0.05 bits at d 128 and 512, so the dense code stays. Muon's
   step is one CUDA graph.
4. **Bits**, not started: section 3's front end in bits per byte, with the unit swap.
5. **Scaling**, partial (two points, section 5, AdamW): the dense squared lead over the conv
   transformer is 0.026 reset at 827k and 0.037 at 12.6M; over Gated DeltaNet carried, 0.245 and
   0.160. With Muon at 827k the windowed lead is gone and the carried one holds (0.246). Open:
   0.1M and 100M, with RWKV-7 and Sparse Delta Memory beside them, each tuned at an equal trial
   count.
6. **Images**, partial: MNIST as patches (section 5). Open: two rings per scan, one turned by a
   column step and one by a row step; CIFAR-10; classes added after training, written by the
   compartments alone, with old classes measured.
7. **Agents**, partial: CartPole and the water maze (section 5). Open: harder memory tasks; a
   real-time strategy environment, BroodWarBot's game.
8. **Exact rings**, done (section 8): quaternion rings snapped to 2I count and permute exactly at
   any length. Open: counts mod q outside 2I's orders (2, 3, 5), and nesting.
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
- Counts mod q for q outside {2, 3, 5}: phase rings drift, and rounded ones do not learn. A ring
  snapped to the cyclic group of order q, by the same straight-through snap as 2I, is the test.
- Recall at scale: capacity follows N_f (section 8); 100k tokens of distinct facts need N_f in the
  tens of thousands, which the sparse kernel affords: a step touches k rows, F updated in place.
- Rules from examples: increment from two demonstrations at 0.35-0.43 of 32-bit queries, half of
  what they determine; neither registers trained by exact inference (section 8) nor a protected
  write (null on text, where the harm sits hundreds of bytes back, section 5) move it; a
  value-to-address consistency for two hops is untried.
- Persistent memory forgets only by overwrite and by the counts' 1% a step: whether that holds a
  long stream's knowledge, or a decay gate is needed (Gated DeltaNet's mechanism, judged against
  it).
- More compartments: the fly's compartments share the Kenyon cells' axons and differ in their
  teacher and output neuron, so more compartments are more value maps and rates over the one
  code, as predict and recall are; not partitions of the code, which divide its capacity.
- When a code is full: OWM's protected-edit cost ||r||^2 / ||q||^2 as the signal to grow N.

Not taken: a phase-locking term (sin K phi) on the rings, which makes them nonlinear in their own
state and no longer a parallel sum; ring phases inside the code, which give one context
different addresses at different positions and break induction; the code split into
compartments of 32 with 4 active each, which cuts the fast memory's capacity eightfold; a
homeostatic threshold that holds each fast unit near k/N of steps (it forbids the latch the
trained code builds, 0.024 bits, and with a latch adds nothing); a snake scan for images;
addresses as an error-correcting code with bounded overlap, which removes the graded sharing and
keeps the collisions (section 5); the Boolean registers on their marginal (section 8); teachers
for lower layers' credit, which is the upper layers' Jacobian (section 6); the slow compartment
routed to a share of tokens, which saves little time for its loss (section 6); the trials of
section 1's list.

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
Siems et al. 2025, DeltaProduct, arXiv:2502.10297.
So et al. 2021, Primer, [arXiv:2109.08668](https://arxiv.org/abs/2109.08668). Gated DeltaNet-2,
arXiv:2605.22791. Gülbahar et al. 2026, Noise,
github.com/qlabs-eng/noise.
