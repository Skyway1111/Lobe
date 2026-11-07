# Lobe: a one-shot, continual learner on raw bits

The general learner after `learning/general.py`: what to build, why, and in what order. It
synthesizes two proposals, a "Plastic Circuit Transformer" (PCT) review and the Lobe design with
its `lobe_sketch.py`, after checking their claims. Prototype numbers come from scratch scripts
outside the repository (`../l2f-scratch/lobe-review/`, 2026-11-06); nothing below is in
`learn2fly/` yet. Stage 1 (section 4)
turns the prototype into `learning/lobe.py`.

## 1. The two proposals, checked

**Kept from the PCT review.**
- At a fixed state `general.Learner.value` is one linear readout of the normalized code,
  u = sum_m v_m (w_m - 1); the 21 modules differ only in how they learn. The Lobe has the same
  collapse, y = sum_k A_k W_k^T c. Neither design composes computations at read time.
- Restoration (`reset`) couples every write to forgetting; findings.md traces the fly's 0.67 of
  block 1 after block 2 to it. Correction, a different mapping in another context, consolidation and eviction need
  four different triggers.
- Evidence is not compute: one presentation's 200 integration steps are one observation.
- The protected edit: the minimum-norm write that fits the new outcome, and its cost as the
  signal to edit or to grow.
- The linear unit's failure in `bits.py` is not 24 dimensions. Every P=32 block (seeds 0-2) is
  linearly separable by linear programming; the squared-error optimum Adam approaches classifies
  0.97, 1.00 and 0.91 of them.
- The decisive test: one demonstration of an unseen composition, evicted from context, then
  tested on new arguments after unrelated learning.

**Dropped from the PCT.** The operator bank with a router, fast matrices on every edge and
end-to-end gradient credit is a pretrained mixture of experts with fast weights. It needs a
trained sequence model before its one idea can be tested, and backprop credit gives up the local
write that is the fly's contribution. Its utility for choosing a change needs a trained
controller; section 3.6 replaces it with a description-length comparison.

**Kept from the Lobe.** Exact zeros in the code, so a write touches only the rows it reads (the
share law); signed values around 0; vector values; a read is not a write; no restoration;
promotion by recurrence, as a goal; retrieval chaining with caching; rewiring units that never
fire.

**What the Lobe's evidence shows instead.** The sketch reproduces its own table within 0.01. On
one shared stream per seed, with pattern 0 all zeros (no top-k code exists for it, which caps
those rows' P=32 at 0.97), 5 seeds:

| learner | P=32 | reversed | unreversed | block 2 | block 1 after | noisy | all-zero |
|---|---|---|---|---|---|---|---|
| sketch, 16,000 units (as published) | 0.94 | 0.91 | 0.97 | 1.00 | 0.93 | 0.94 | 0.00 |
| same code, normalized delta rule only | 0.97 | 0.94 | 1.00 | 1.00 | 0.96 | 0.94 | 0.00 |
| sketch, 2,000 units, 6%, 7 claws | 0.92 | 0.90 | 0.89 | 0.97 | 0.73 | 0.86 | 0.00 |
| same code, normalized delta rule only | 0.97 | 0.89 | 0.99 | 0.99 | 0.90 | 0.86 | 0.00 |
| nearest stored input by Hamming distance | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 | 1.00 |
| this design (section 3) | 1.00 | 1.00 | 0.99 | 1.00 | 0.99 | 0.92 | 1.00 |

1. The table measures a normalized delta rule (NLMS) on a large sparse code. Removing
   everything else (compartments, gate, clock, availability, release, headroom, online
   homeostasis) matches or beats the sketch on every column. At the fly's size it keeps 0.90 of
   block 1 where the sketch keeps 0.73. The ladder never engages here: each pattern is seen at
   most twice, under the admission threshold.
2. A nearest-neighbour memory saturates the task. It shows that one-shot memory exists and cannot
   rank learners.
3. The flood's control is leaky by construction. Eight patterns seen six times among 240
   one-offs, then 400 more one-offs, 3 seeds:

   | learner | recurring | first 240 | last 40 |
   |---|---|---|---|
   | sketch ladder, admission at 0/2/4 | 0.96 | 0.65 | 1.00 |
   | sketch fast store alone, retention 0.95 (the published control) | 0.42 | 0.51 | 0.98 |
   | sketch fast store alone, retention 1.0 | 1.00 | 0.94 | 1.00 |
   | this design | 1.00 | 1.00 | 1.00 |

   The ladder repairs damage its own retention causes. None of these streams reaches capacity.
4. The information clock does not do what it claims. Compartments not yet admitted always see the
   full error, so their gates stay open: re-presenting a pattern the fast store already predicts
   advances tau 0.18-0.32 nats per event. Retention multiplies every row still eligible on every
   event, whatever tau does, so another pattern's fast read falls 1.00 to 0.41 to 0.20 over 50
   predicted events. Conceptually, a clock run by the learner's own error ages every memory when
   outcomes are noise. When everything is predicted, the trace decays by lambda^0 = 1 per event,
   so stale addresses keep collecting credit.
5. Smaller defects. The relief term is 1/k of the paired write, a no-op at k = 320; when it acts,
   it opposes the current write because s is updated before use. The outcome-free branch distills
   the slow compartment into the fast ones on the same input; it is not TD between successive
   inputs. Headroom damps writes toward 0 as well as away from it. Online homeostasis drifts the
   codes of stored patterns. The all-zero input has an empty code (inherited from
   `general.Encoder`; with NLMS it is a 0/0 that poisons every row). Meta-training the expansion
   at deployment would re-address every stored row.
6. Novelty is overstated. A sparse address code with a delta write on active cells is CMAC
   (Albus 1975) and tile coding. One-shot writes and the share law are their known properties.
   What remains open is the write policy, and section 3 puts the effort there.

## 2. The idea

The fly writes only the synapses its code activates, in one shot. ROME's edit protects the key
directions a memory uses most. Combined in closed form on a sparse code, the two give a store
that keeps rules, exceptions and contexts apart with no clocks, compartments or gradients.
Composition comes from re-addressing reads, and route search binds a new composition in one
shot.

```mermaid
flowchart LR
    X["event: bits, optional outcome"] --> A["one cell per group"]
    A --> R["read: mean of active cells"]
    R -->|"error within tolerance"| C["usage += 1"]
    R -->|"error beyond tolerance"| W["usage-weighted exact write"]
    R -->|"surprise in a new context"| S["route search over known operators"]
    S --> B["bind shortest consistent route"]
```

## 3. Design

### 3.1 Events
An event is input bits x (any length, with a validity mask) and an optional outcome r
(d signed bits or reals). There is no time: one event, at most one write. Elapsed time is an
input field only where the world makes it matter. A missing outcome writes nothing. Omission is
an observed outcome: the expected one had its chance and did not come. Scoring is prequential:
each prediction is scored before its event's write. That puts one-shot learning, retention and
generalization on one stream, and on bytes it is a code length.

### 3.2 Addresses: conjunction cells
Group g reads a fixed subset S_g of f_g input bits, and the input activates the one cell indexed
by their values (an n-tuple address, Bledsoe and Browning 1959). Every input activates exactly G
cells, one per group. There is no competition, no homeostasis and no dead unit, and the all-zero
input addresses like any other. Groups mix resolutions (prototype, 24 bits: 24 groups of 1 bit,
32 each of 2, 4 and 8, 16 of 12; 74,000 cells). Coarse cells are shared by many inputs and carry
rules. Fine cells are shared by few and carry exceptions and episodes. Two inputs' overlap falls
with Hamming distance at a rate the resolution mix sets. Long inputs hash a group's bits into a
fixed table, and collisions act as sharing. A context field (recent inputs, a task tag) is more
bits. Groups that read it are context-specific; groups that do not generalize across contexts.

This is the Kenyon cell as a coincidence detector on a few claws, with exact match on the bits in
place of APL's top-k. Top-k normalizes odour intensity, and bits have none. A read costs
sum f_g to index and G d to sum.

### 3.3 Store
Per cell: a value V_i in R^d and a usage count n_i, the observations that addressed it. The read
is y = mean of the G active cells. Familiarity is the active cells' mean usage, which gives the
novelty compartment for free.

### 3.4 The write
On outcome r: n_i += 1 on the active cells, and delta = r - y. If |delta| <= theta, the read is
confirmed and nothing else changes. Otherwise the write minimizes sum_i n_i |dV_i|^2 subject to
the read becoming exactly r:

  dV_i = G delta (1 / n_i) / sum_j (1 / n_j),   cost = G^2 |delta|^2 / sum_j (1 / n_j)

- Writes are one-shot and exact, and only active cells change.
- A cell's share falls as 1/n. A fresh fine cell takes a write whole, while a coarse cell seen by
  400 inputs moves like a running mean, the count-adapted rate of PAQ's context models.
- This is ROME's closed-form edit, dW = delta (C^-1 k)^T / (k^T C^-1 k), keeping the diagonal of
  the key covariance C. For one-cell-per-group keys that diagonal is the usage count.
- The cost is high when every active cell is heavily used, meaning no free capacity for x. It
  triggers growth (section 3.7).
- A usage cap n_max sets a floor rate 1/n_max. A cell ages only through observations that address
  it, which is the PCT's "relevant interference" with nothing global.

One rule, three behaviours (5 seeds; the first two rows share the same addresses):

| learner | rule | after 20 one-shot exceptions | exceptions | exceptions after 400 more | rule after noise flood | exceptions after it |
|---|---|---|---|---|---|---|
| uniform write (NLMS), same cells | 0.98 | 0.72 | 0.98 | 0.48 | 0.84 | 0.53 |
| usage-weighted (this design) | 0.95 | 0.92 | 1.00 | 1.00 | 0.96 | 1.00 |
| top-k code, NLMS | 0.89 | 0.82 | 1.00 | 0.95 | 0.88 | 0.93 |
| two-layer 256, Adam, 10 steps an event | 0.81 | 0.33 | 0.87 | 0.13 | 0.51 | 0.48 |
| nearest neighbour | 0.71 | 0.69 | 1.00 | 1.00 | 0.72 | 1.00 |

The rule is the majority of bits 0-2, scored on 1,000 unseen inputs after 400 examples seen
once. The exceptions are fresh inputs with the flipped outcome, seen once. The noise flood is 20
inputs seen 10 times each with coin-flip outcomes. Exceptions land in fine cells, and the rule
stays in coarse ones. Noise averages out in the noisy inputs' own cells.

| learner (bit 23 is the context) | reversed in B | A recovers | A's mean signed read | reversed in A itself |
|---|---|---|---|---|
| uniform write, same cells | 0.95 | 0.24 | -0.25 | 0.94 |
| usage-weighted | 1.00 | 1.00 | 0.50 | 1.00 |
| top-k code, NLMS | 1.00 | 0.96 | 0.22 | 1.00 |
| two-layer 256, Adam x10 | 0.71 | 0.23 | -0.57 | 0.82 |

Each of 16 patterns is seen 6 times in context A and then once reversed in context B. The
reversal lands in B's fresh context cells, and A's memory returns when A returns. That is
Felsenberg 2018's parallel opposing memory and Bouton's renewal, both from the one rule. A
reversal in A itself overwrites, because one observable history cannot hold both answers.
Recovery should grow with prior usage, since a context-free cell's share of the B write falls as
1/n; only 6 presentations were measured. Lookup passes these columns at 1.00 but fails the rule. Each comparator
fails at least one table; the usage-weighted store fails none. A variant whose stiffness counted
confirmed predictions, with one removed per contradiction, scored 0.79, 0.73 and 0.87 on the
flood. Usage is the right count.

### 3.5 Sequences and credit
The eligibility trace runs per event, e <- lambda e + c. Lambda is 0 for independent events, as
the sketch found. A delayed outcome is credited by TD: the target for the previous event's cells
is r_t + gamma y(x_t), so a later read teaches an earlier address. That is Yamada 2023's
second-order conditioning as a bootstrapped target. In next-symbol mode, r is the next byte's
bits and groups read bits of the last 1, 2, 4 and 8 bytes. That is the architecture of a
context-mixing compressor (PAQ): hashed contexts with count-adapted rates. A Lobe on bytes is
measured against one.

### 3.6 Routes: composition from one demonstration
An operator is a store read under a known context, meaning a context value with used cells. Its
output bits can be addressed again. A route is a sequence of operators, executed by reading and
re-addressing. This is the Lobe's chaining, and it is the read-time depth the linear read lacks.
On a surprising outcome in a new context c, the learner enumerates routes of depth up to D over
known operators, runs them on x, and keeps those that reproduce r. If the survivors disagree on
self-generated probe inputs, it waits for one more demonstration. It then binds the shortest
survivor to c. The direct write competes on description length. A route costs log2(routes) bits
and covers every input, while a write costs cells and covers x's neighbourhood. One demonstration
with b output bits identifies one of R routes only when R 2^-b << 1. The probes measure this
rather than assume it. A bound route that keeps confirming becomes an operator itself, so depth
compounds.

In the prototype, NOT, rotate, reverse and nibble swap on 8 bits are each learned from 128 of
the 256 inputs, seen once. Results over 16 depth-2 targets and 5 seeds:

| operators | operators on held-out inputs | route, all 256 inputs | demonstrations used | direct one-shot write |
|---|---|---|---|---|
| four bit-local | 1.000 | 1.000 | 1.36 (max 4) | 0.004 |
| plus increment (carry) | increment 0.71 | 0.88; no consistent route in 6% | 1.30 (max 3) | 0.004 |

Composition is bounded by what the address code lets an operator generalize. A carry chain is a
recurrence, and stage 5 needs bit-serial operators that carry state. In the fly, second-order
conditioning is a depth-1 route cached as a row, and MBON-to-DAN feedback is a read used as a
teacher. Route search has no counterpart in the mushroom body. It is the step beyond it.

### 3.7 Growth and eviction
- **Growth.** When the edit cost passes a bound, add a group on the bits where x differs from the
  inputs sharing its most-used cells. The budget is a few groups per event.
- **Rewiring.** A group whose address entropy stays low, because it reads constant bits, takes new
  bits from the most surprising recent ones. This is Dohare 2024's utility reset with a criterion.
- **Eviction.** It happens only under a hard memory budget. The lowest-usage cells go first,
  never on a clock.

### 3.8 Dropped
| Mechanism | Becomes | Why |
|---|---|---|
| Seconds, the 10 s presentation, information clock | events; per-cell usage | section 1, item 4; a cell ages by its own traffic |
| Compartment ladder, admission, release, retention | usage-weighted write | the flood table |
| Restoration, retention alpha < 1 | nothing | forgetting is overwrite on shared cells |
| Random claws, top-k, homeostasis, availability | one cell per group, gate | zero input, drift, dead units |
| Learned teacher heads, meta-trained expansion | closed-form delta, fixed groups plus growth | no outer loop until a measured need |
| Relief/after term | TD on sequences | inert in the sketch; sequences subsume it |
| Scalar valences, sign-asymmetric rates | vector values | the fly's output space, not the rule's |

## 4. Build order
Each stage states what it should show and runs in minutes on this machine. A miss is a
diagnosis: find the mechanism that falls short and what works in its place.

0. **`bits.py` shares one stream per learner (done).** Still to do: an all-zero pattern, a
   nearest-neighbour row to show the ceiling, and calibration data separate from the stream.
1. **`learning/lobe.py`:** sections 3.2-3.4 in batched torch, a scatter-add over G cells. The
   streams above become rows in one runner. At 5 fresh seeds the usage-weighted store should
   keep rule, exceptions and renewal at 0.95 or above where NLMS on the same cells does not.
2. **Battery:** the Lobe on the fly's odour codes, binarized. It should match the distilled fly's
   6/8, with extinction from context cells rather than MVP2's shunt. Without time, massed and
   spaced trials are alike, so the rows that hinge on spacing (extinction's massed control,
   latent inhibition) need intervening events or a time field. Whether they pass is the test.
3. **Sequences:** TD and a chain of A to r, then B to A, then C to B with no outcome. B and C
   should take A's sign at reduced strength.
4. **Bytes:** prequential bits per byte on text, and on code, then prose, then code. The
   comparators are an order-k count model with 1/n rates, a PAQ-style mixer, and an online
   transformer of matched state. Where the Lobe trails the plain count model, the gap shows
   what it lacks beyond n-grams.
5. **Routes:** section 3.6 on operators learned from a stream, then the PCT's test: the
   demonstration evicted, unrelated learning interleaved, a retest. Bit-serial operators with a
   carry come next.
6. **Growth and eviction under a hard budget:** a stream of 10^6 events, with retention against
   load.

Report every stage beside its no-learning baseline. Also report writes per event, read and write
cost per event, and total state (cells times d + 1).

## 5. What the store is, and what it is not
The store is a distributed, count-weighted lookup table. Each cell is an entry keyed by a few
bits, a read sums entries, and its knowledge is answers for regions of input space. No
transformer is attached, and it learns no representation at all.
- **Compute scales.** An event costs G reads and writes whatever the stream's length.
- **Representation does not.** A group lands on a relevant conjunction with a chance that falls as
  (relevant bits / B)^f, so wide inputs need combinatorially many groups, and routes grow as
  operators^D.
- **Generalization is local.** It reaches by Hamming proximity: no invariance, no magnitude, no
  carry.

Storing transformations instead, on the operators of section 3.6 (`structure.py` beside the
other scratch scripts; 50 draws for the maps, 20 for the rules):

| knowledge | examples | reach |
|---|---|---|
| conjunction store, bit-local operators | 128 | held-out 8-bit inputs 1.000 |
| one affine map on the +-1 bits, bit-local operators | 12 | all 256 exact; 16 composites with no demonstration 1.000 |
| conjunction store, increment | 128 | held-out 0.71; no other width |
| affine map, increment | all 256 | 0.25 |
| bit-serial rule with one latent bit, increment | 2 | exact at 8, 16 and 32 bits |
| affine map, addition | all 65,536 | 0.006 |
| bit-serial rule with one latent bit, addition | 8 | 0.98 at 8 bits, 0.95 at 32; misses are cases no example witnessed |

A map learns from as many examples as the representation has dimensions, not as the input space
has points, and maps compose by product. A rule over a latent state runs at any width.

The fly has the same split. The mushroom body is close to this store, with a random sparse code
and a plastic readout (Dasgupta 2018 reads it as a Bloom filter), which is why distilling it gave
a lookup. The central complex computes. Heading is a bump's phase on the EPG ring, and PEN
neurons rotate it by angular velocity (Green 2017). PFN and hDelta neurons add vectors as
sinusoids (Lyu 2022; Lu 2022). Ring-neuron plasticity binds arbitrary scenes to ring phases
(Fisher 2019; Kim 2019). Content is bound to a structured state whose operators apply
everywhere; Whittington 2020 makes the same split for hippocampus and entorhinal cortex.

The next layer follows that split. The store becomes the binding memory, and the learner's core
is a latent state with operators:
1. Fit an operator when one explains the transitions, in closed form when it is linear.
2. Allocate latent state when none does. Section 3.7 grows cells; this layer grows state.
3. Consolidate by replaying stored entries into operators, then release the entries.

Finding the latent structure without enumeration is the open problem. `structure.py` enumerates
131,072 rules for one bit of state. Trained linear RNNs whose transitions can rotate and reflect
track such states (Grazzi 2024). Networks that generalize modular addition move from memorized
entries to Fourier phase codes (Nanda 2023), the central complex's code.

## 6. Open questions
- Should theta be a fixed tolerance or each cell's residual variance? The noise flood passed
  without the variance.
- The mean read weighs reliable and unreliable groups alike. A learned weight per group is where
  an outer loop could pay first.
- After a global rule reversal, coarse cells need about n_max events to follow. This needs a test.
- Which bits should a grown group read?
- Routes grow as operators^D. Indexing operators by which output bits they change prunes them.

## Sources
Albus 1975, CMAC (J. Dyn. Sys. Meas. Control 97:220). Bledsoe and Browning 1959, n-tuple pattern
recognition (IRE-AIEE-ACM Eastern Joint Computer Conference). Meng et al. 2022, ROME,
arXiv:2202.05262. Mahoney 2005, PAQ context mixing (Florida Tech CS-2005-16). Bouton 2004,
Context and behavioral processes in extinction, Learn. Mem. 11:485. Felsenberg et al. 2018,
Cell 175:709. Yamada et al. 2023, eLife 12:e79042. Dohare et al. 2024, Nature 632:768. Kanerva
1988, Sparse Distributed Memory. Sutton and Barto 2018, ch. 9.5 (tile coding) and ch. 12 (TD
traces). Dasgupta et al. 2018, PNAS 115:13093. Green et al. 2017, Nature 546:101. Lyu, Abbott
and Maimon 2022, Nature 601:92. Lu et al. 2022, Nature 601:98. Fisher et al. 2019, Nature
576:121. Kim et al. 2019, Nature 576:126. Whittington et al. 2020, Tolman-Eichenbaum Machine,
Cell 183:1249. Grazzi et al. 2024, arXiv:2411.12537. Nanda et al. 2023, arXiv:2301.05217.
