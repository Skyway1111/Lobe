# Proposals, from a tiny Lobe taken apart

2026-11-09. A list of what to test next, with what was measured to get there. Not design.md
material yet: every number below is from a d 64 model on a CPU and has to be re-measured on the
candidate before it is kept.

**Scope.** Four CPU cores, no GPU. One model throughout, the sequential candidate shrunk to d 64:
`lobe-predict+f256+pk16+fdv32+fh4+pkr16+fk8+r0+raw+uniform+latch+h2+b16+n252+square+kall+agree+seq`
(230,414 parameters; four product-keyed memories of 256 x 8 in layers 2-3), 16 x 256 bytes a step,
Muon at 0.024, the repository's clip, decay and schedule, fp32 on the dense path. The conv
transformer (`transformer-c4`, 234,368) beside it where stated. Validation is 96 x 256 bytes from
the start of the validation million. One seed each; one seed through a different order of
arithmetic differs by 0.005, so a difference under 0.01 is not a result. The probe scripts are
outside the repository.

| reference run | bits a byte |
|---|---|
| Lobe, 600 steps, seeds 0 / 1 | 2.161 / 2.168 |
| Lobe, 2,400 steps | 1.941 |
| conv transformer, 600 steps | 2.319 |

## 1. The regime a step runs in

**A batch gradient is mostly noise, and more so as training goes.** The share of a batch
gradient's energy that repeats on an independent batch at the same weights (mean cross-batch
inner product over mean squared norm, 12 batches):

| step of 900 | 100 | 300 | 900 |
|---|---|---|---|
| Lobe | 0.58 | 0.36 | 0.04 |
| conv transformer | 0.61 | 0.39 | 0.06 |

At the end of the 2,400-step run one 256-byte window's gradient has 987 times the signal's energy
in noise (320 windows, each its own backward pass): a 16-window batch is 1.6% signal. design.md's
"89% noise" at 0.9M is the same regime.

**What repeats is mostly the correction of the last steps' noise.** Training with the batch split
in two halves by window gives two independent momentum buffers, M_a and M_b. The coherence of
M_a's singular directions on M_b (u_i^T M_b v_i / s_i, the directions from one twin and the test
on the other, so pure noise reads 0 and pure signal 1):

| matrix | step 100: top quarter / all, clipped at 0 | step 300 | step 900 |
|---|---|---|---|
| W_e | -0.22 / 0.04 | -0.14 / 0.02 | 0.03 / 0.06 |
| slow | -0.18 / 0.08 | -0.13 / 0.03 | 0.03 / 0.07 |
| latch maps (W_g, W_l, W_u) | -0.03-0.11 / 0.20-0.24 | -0.12 to -0.04 / 0.11-0.14 | 0.01-0.03 / 0.14-0.17 |
| key maps (W_f) | -0.05-0.04 / 0.07-0.13 | 0.04-0.10 / 0.07-0.08 | -0.06-0.01 / 0.05-0.09 |
| transformer qkv, mlp.0, mlp.2 | -0.14 to -0.08 / 0.11-0.18 | -0.22 to -0.14 / 0.03-0.06 | -0.03-0.00 / 0.05-0.09 |

The twins are anti-correlated mid-training (the difference of the twins holds 1.2-1.5 times the
energy of their mean), and at most 9% of a buffer's singular values exceed the largest singular
value of the twins' difference. Why negative: at its noise floor a direction's summed gradient is
near zero, so the true gradient a half sees is the response to both halves' past noise, M_a is
then about (n_a - n_b)/2 and M_b its negative. So the 36-58% of a gradient that repeats early is
largely a restoring force, not progress, and a Muon update is 2-24% reproducible on every matrix
of both models.

**The weights' path is a random walk's.** Over 600 steps the hidden matrices' net displacement is
0.234 of their path length. Their updates' autocorrelation is 0.74, 0.62, 0.49, 0.32, 0.13, 0.03
at lags 2 to 64 steps and 0.005 at 128 (momentum, nothing longer), and a driftless walk with that
correlation and the cosine schedule's step sizes gives 0.22-0.27. The drift that is the learning
is not visible in the displacement. design.md's cosine of 0.079 between a Muon update and the
displacement 2,000 steps on is this.

**The noise is label noise, at the token.** Of a window's gradient variance, 9% is shared by the
window's tokens and 91% is token-level (two interleaved halves of the same window share the
first and not the second). Against a better model's soft targets (section 3) the noise energy at
the same weights falls 4.4 times: about 77% of the gradient's noise is which byte happened to
follow, and the rest is which contexts were drawn. By the same split at step 900 the
window-shared part is 13% of the Lobe's noise and 32% of the conv transformer's: the Lobe's slow
weights are pulled less by the document, which its memory absorbs (one seed, hypothesis; the
check is the Lobe with its reads zeroed in training).

## 2. What that closes

Each was a way to get more from a step without more data. Each is null here, with its reason.

| idea | result | why |
|---|---|---|
| The largest step that does not break a guard set; remembered solutions as constraints | not run: decided by section 1 | a step's direction is 2-24% reproducible, so a guard set of any affordable size measures its own noise (design.md: four times the update lowers its own batch 0.13 and raises fresh text 0.11). The step is already at what the signal supports |
| Each singular direction of Muon's buffer gated by its twin's agreement | 2.165 against 2.166 | in the buffer's own basis the gate stays at 0.92-0.95 (a noise matrix's leading directions look large to their own projection), and cross-validated no direction stands out: the signal is spread under the noise in every direction, below the threshold at which a spectral filter can find it |
| Muon's buffer whitened by long-run second moments (L^-1/4 M R^-1/4, 0.99, scaled to Muon's norm) instead of its own spectrum | 2.160 against 2.166, curves within 0.02 | the same: whitening by a better covariance changes the shape of a step that is noise in either shape |
| Tokens weighted by a label-free class (sextiles of the model's own predictive entropy), weights fit on half the batches | held-out gain in cos^2 with the true gradient x0.88-1.10, both models, three checkpoints | the signal share is alike across the classes (0.07-0.28 at step 300) |
| Windows drawn by strata (position in the corpus, byte-histogram clusters, the model's own mean stream, its own loss) | a batch x1.00-1.04 | only 9% of the variance is the window's, and the best strata explain a fifth of that |
| The gradient taken at an averaged point (schedule-free wrapper, 0.9) | 2.359 against 2.161 | the average lags while the loss still falls fast; says nothing about long runs |
| The model's own weight average as a teacher (half the target) | 2.177 against 2.168 | the average holds nothing the student lacks; the weight average does read 0.06 and 0.02 better than the iterate at steps 300 and 450, and 0.006 worse at the end, where the schedule has already removed the jitter |
| Two half-size Lobes teaching each other, served as their mixture (equal parameters and multiply-adds) | 2.336 against 2.168 | each half reads 2.357; at this size halving costs far more than a peer's target and the mixture return |
| The context-rich pass teaching the cold pass on the same bytes (8 x 512, then their second halves from reset with the first pass's prediction as half the target) | 2.182, against 2.192 for that layout on labels and 2.116 for 24 fresh windows at equal compute | the tower property makes the warm prediction a lower-noise target and it gains 0.010, but repeating bytes costs 0.076 against fresh ones; the warm pass is only 0.054 better here |
| Slow maps of lower rank (their stable rank is 25-30 of 64) | W_e cut to rank 48 without retraining: +0.62 bits; slow: +0.16 | stable rank is not rank: the maps use all of it |
| The square's tail bounded (a^2 below tau = 2.0, the 90th percentile of active pre-activations, 2 tau a - tau^2 above; the same products) | 2.164 at 600 steps and 1.9407 at 2,400, against the square's 2.161 and 1.9408 and the dense rectifier's 2.174 and 1.948 | a squared unit's weight gradient is carried by fewer tokens than a rectified unit's (effective share of its active tokens 0.19-0.26 against 0.34-0.43 for W_e; of all tokens 0.039-0.060 against 0.074-0.107 for the slow output map), which looked like twice the noise a unit. Bounded, 7-21% of active pre-activations sit above tau and carry 47-71% of the code, yet the shares barely move (0.23-0.27; 0.045-0.065): the concentration is in the quadratic range, not the tail, and the loss does not care. The square's lead over the rectifier, 0.013 at 600 steps and 0.007 at 2,400, is inside one seed's noise; the open cell is the two at 12.9M and 10,000 steps |
| A counter of bytes since an event (the Lobe reads its position in a word at 0.83-0.99 for 0-3 bytes, 0.3 at 7, 0.1 at 10-11, by a 256-wide probe; so does the transformer) | the exact counts since the last spacelike byte and newline given as inputs: 2.161 against 2.161 | the position is not known and not worth knowing here. Four affine registers over F_17 a layer do not find it either: they move on 94% of steps, uniform over their 17 states, are read at norm 5-17 despite the quiet start, and cost 0.016 |

Twenty-four fresh windows in place of 16 read 2.116 against 2.168: bytes are what a step lacks.

## 3. The oracle, in function space

Weights are the wrong object to compare: the path to them is a random walk (section 1), and
design.md's transplants of one later layer already fail. A better model's predictions are the
right one, and they are worth a great deal. A fresh student (seed 1) trained 600 steps against the
2,400-step model (1.941):

| target | 150 | 300 | 450 | 600 steps |
|---|---|---|---|---|
| labels | 2.722 | 2.389 | 2.248 | 2.168 |
| half labels, half the oracle's distribution | 2.585 | 2.280 | 2.156 | 2.101 |
| the oracle's distribution | 2.518 | 2.241 | 2.137 | 2.093 |

0.075 better at the end and 0.11-0.20 on the way, from a teacher only 0.23 ahead of where the
label-trained student ends. At the label-trained student's final weights the batch gradient
toward the oracle has 2.7 times the signal energy and 0.23 of the noise energy of the gradient
toward the labels: twelve times the signal to noise (0.41 against 0.034). So the answer to "how
far could knowing the destination push a step" is: a lot, if the destination is a distribution
at every token, and not at all if it is a set of weights.

What it is not: a way to the frontier. The teacher has to be a better causal model of the same
bytes, and the free substitutes are all null in section 2 (the model's own average, a peer, the
model's own context). A teacher that sees more than the student (the future, a longer context)
is unbiased by the tower property but its target moves toward the label as it learns more, so
the noise it removes is only what its extra knowledge leaves unexplained.

## 4. Proposals, in order

1. **The 12.9M, 10,000-step Lobe as the lab's oracle.** Three uses, one forward pass of it a
   step (or its logits cached on a fixed stream). (a) The excess-loss map: per token,
   KL(oracle || model) for the 0.9M Lobe and the 0.9M conv transformer, split by position in
   word, byte class, and the order at which the corpus n-gram becomes confident. That is where
   each loses what is learnable, which a loss alone cannot say, and it is the direct test of
   where the "0.012 at every position past 8" goes. (b) Whether 0.9M is limited by steps or by
   size: the 0.9M Lobe on the oracle's distribution for 2,500 steps against its own 10,000 on
   labels (1.621). If it passes, the small model's shortfall is label noise and no architecture
   change at that size will show more than seeds. (c) A served small model. Expectation from
   section 3: 0.05-0.1 at equal steps. It fails if the gain is under 0.02. Both architectures
   must get the same teacher, and a ranking under a teacher has to be confirmed on labels.

2. **Memories that scale in count.** At 12.9M design.md tried four times the addresses (+0.008),
   four times the values (worse) and rank-64 keys (worse), not more memories, though at 0.9M
   independent memories were worth ten times what addresses were, and at 12.9M their key maps no
   longer cost slow width. Each memory is one hash of the context; a collision in one is shared
   by another a fifth of the time, so the read's error from collisions falls with the count as a
   count sketch's does. Test: 16 memories of 1,024 x 16 a layer at 12.9M, keys through the shared
   rank-16 projection, and the same with the reads combined by a trimmed mean across memories in
   place of `agree`'s soft gate. Expectation 0.005-0.01 carried. It fails if 16 read as 4.

3. **The first write larger than the later ones.** Run as a delta rule with unit keys, the
   memory is a relaxed Kaczmarz iteration, and its innovations e_t = u_t - F k_t have a known
   signature: for a noisy stationary target, successive visits of one key correlate at
   -beta/2; an optimal gain leaves them uncorrelated. Here they correlate at +0.38 to +0.45
   (keys overlapping 0.75 or more, any lag from 8 to 255 bytes, both layers; regression 0.23 to
   0.34; 0.06-0.17 at overlap 0.5-0.75 and about 0 below), with mean rates of 0.30 and 0.12. So
   40-45% of the error at a revisited key is the same error again, which the last write left.
   The rates are at a flat optimum as a whole (every rate times 0.75 or 1.25 without retraining:
   +0.003), so what is left is their order: the gain of recursive least squares,
   beta_t k^T P k / (lambda + k^T P k) with P the diagonal of forgotten counts, large on an
   address's first write and falling as it settles. This is not the tried `forget` (which keeps
   the rate and moves the write among the addresses). Expectation: 0.005 or less on text, more on
   rename and recall, where the first write is the only one. First the probe on the candidate's
   kernel outputs; it fails there if the correlation is under 0.1.

4. **Two clocks, with the memories on the fast one.** Layers run only at SpaceByte's boundaries
   (a spacelike byte not after another, 15.4% of enwik8's bytes), their output held to the next
   boundary, between layers at every byte; the same four layers and parameters. With the memory
   layers on the slow clock: 2.211 at 1,040 steps against the flat stack's 2.161 at 600 (equal
   multiply-adds, 0.58 of a flat step). With the memories at every byte and the two latch-and-
   slow-code layers on the slow clock: 2.172 at 1,040, against 2.181 for the flat stack in that
   order and 2.161 in the candidate's. A tie at equal multiply-adds at d 64, and a rule: the
   memory binds bytes and must see every one. The gain, if any, is where the slow code is half
   the step (d 512) and the clocked part can be wide; SpaceByte reports 1.009 against 1.089 for
   a byte-level transformer at equal compute on PG-19, with fixed patches losing (1.112). Test:
   d 512, memories every byte, two of four slow layers clocked, equal time. It fails if it does
   not lead the flat stack at equal time; design.md's earlier clock (every slow compartment
   held, no layer at every byte) is not this test.

5. **The twin statistic printed, then closing the loop on it.** The cosine between the two
   half-batch gradients costs a second backward launch on half the batch and says how much of a
   step is signal (0.58 to 0.04 over a run here). Printed beside the loss it would have shown the
   TinyStories instability at 6e-3 as it formed. As a schedule (the rate times the smoothed
   share to a power, in place of the cosine) the expected gain is small; what it could remove is
   the rate grid at each size and the dependence on a declared number of steps. It fails if it
   does not match the tuned cosine at 2,500 and 10,000 steps without retuning.

6. **A scaling row where state is the task.** The regime of section 1 is the transformer's too,
   so nothing found here makes the Lobe's steps worth less than its rival's as size grows; what
   shrinks is the worth of circuits a larger model learns for itself on 256-byte windows. The
   Lobe's lead that survives scale is carried (0.105 over RWKV-7 at 12.9M). The scaling table
   has no row where that is what is measured at length: 8k-byte and longer streams, and code.
   This is a measurement to add, not a change to the layer.

## 5. Long shots

- **A stack as a prefix product.** For stage 8's open nesting item. The matrices [[1,2],[0,1]]
  and [[1,0],[2,1]] generate a free group in SL(2, Z) (Sanov), so opening a bracket of type a
  multiplies by g_a and closing it by its inverse: the running product is the whole stack, back
  at the enclosing state after any nested span, exact to a depth of about 20 in int64, and the
  top of the stack is which entry is largest (the ping-pong lemma). The controller picks among
  2k + 1 fixed elements, the size of choice Boolean registers already learn, not one of 12,180
  as PSL(2, F_29) asked. On enwik8 nesting is worth 0.0001 bits a byte, so this is for a task
  that nests, and section 2's registers on text say a controller will spin it where it does not
  pay.
- **Compartments that learn without a backward pass, for stage 9.** A gated linear network
  (Veness 2017) is a sparse code selecting which weights mix a set of predictions in the logit
  domain, each unit trained on the target by its own convex loss, with a regret bound; it is
  PAQ's mixer and the mushroom body's wiring. As the after-training learner it needs no teacher
  network and no stored activations. It would add head start, not asymptote.

## 6. What this could not do

Nothing ran at 0.9M or above, on the GPU kernels, with carried evaluation, or on more than one
seed. The memory here has 256 addresses a memory against the candidate's 1,024, so its rates and
collisions are harsher. The twin, oracle and innovation probes are each a few lines on the
candidate and should be run there first.
