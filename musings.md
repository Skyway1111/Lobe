# Musings

What the results so far say about where loss comes from, and the levers that follow. Measurements
live in design.md (section 5); its section 9 orders what is next. This holds the reasoning.

## The pattern

Every large gain came from a statistic of a trained model that showed training fighting a
bottleneck, removed at equal parameters and compute. None came from capacity: a slow code 64 units
wider is worth about 0.005. Changes started from "this should help" with no measured pathology
behind them were flat (write gates, NorMuon, consolidation, Gated DeltaNet-2's gates).

| change, carried enwik8 | gain | the statistic that showed the bottleneck |
|---|---|---|
| slow code unnormalized, use counts off | 0.055 | a normalized code read directions of one length |
| an explicit latch | 0.04 | one fast unit carried 96% of the code's energy, a latch built from the memory |
| Muon | 0.028 | AdamW left the expansions at stable rank 6-10 along the token-shared mean |
| 2,048 product-keyed units x 16 values | 0.027 | 72% of the keys' overlap with past reads was harmful |
| the slow code after the memories (sequential block) | 0.006 at 0.9M, 0.009 at 12.9M | the lead eroded in context with size and steps, and the top memory's read reached the logits linearly |

So the next levers are the degenerate statistics visible now.

## Surprises

1. Half the writes do net harm, in both memories (0.44-0.54 of single writes, over the next ~1k
   bytes).
2. 91% of a layer-2 write's benefit arrives after its own 256-byte chunk, past the gradient: the
   write policy (W_f, W_uf, beta) is credited with about a tenth of its effect. Likely the cause of 1.
3. The memory is a window of the last 1-2k bytes: its gain is set within two chunks and flat to
   the end of 62.5k-byte streams.
4. Attention gains nothing past 256 bytes at this scale (2,048 bytes of context: 1.797 against
   1.802) while the memory gains 0.17-0.19 from the same bytes: the long-range value is reachable
   only by writing.
5. The fast memory needed addresses, not width or precision: 128 value channels to 16 and int8,
   even int4, cost nothing measurable; 8x the addresses gained 0.027.
6. The width-4 convolution is the largest single part (0.38 bits without it; 0.093 for the
   transformer), and only its width has been tried.
7. Muon helped the transformer twice as much as the Lobe: the windowed lead was partly inductive
   bias standing in for optimization, and only the memory's lead survives better optimization.
8. With a sharp layer-2 memory, layer 3's is nearly idle (0.046 against 0.211), yet moving its
   state to layer 2 does nothing: idle is not misallocated.
9. Gated DeltaNet gets worse with more state at equal parameters: one write rate over a large state
   costs more than the state gives. Independent write decisions over slices of state are worth more
   than size; the Lobe's per-channel write gate helps only when it depends on the input.
10. The latch, built as a gated integrator, trains into a local mixer: median time constant 4
    steps in every layer. With the convolution, the two strongest parts mix the last few bytes.
    Under the sequential block the top layer's is also a long integrator: 42 of its 128 channels
    hold past 64 steps, its largest outputs, worth 0.083 bits (log 51).
11. Longer gradient spans help (0.011 carried) but not as predicted: writes do not learn to last,
    and the harmful half of writes stays. The two layers' memories instead learn to cover for each
    other. Surprise 2 is not what keeps writes harmful.
12. A collision's compatibility follows how many addresses the pair shares: 6% at one (chance
    4%), 31% at four, 85% at eight. Pairs sharing one or two addresses are 40% of a write's
    overlap mass and nearly all of its harm, and that harm sits hundreds of bytes back (86% past
    64). The code's useful similarity and its noise are the two ends of one statistic, so a bound
    on the maximum overlap (field codes) removes the wrong end, and sparing recent queries
    (protected writes) reaches none of it.
13. A lower layer's true credit is not a function of the top error and the activations: teachers
    fitted to it gain 0.03 of cosine over the identity, even given every stream above. The
    missing transformation is the upper layers' per-token Jacobian.
14. A router trained to drop the slow compartment at a quarter of tokens drops it at spaces,
    markup and newlines and keeps it inside words: the compartment completes words and is idle at
    their starts, where the byte is unpredictable anyway. The untrained model cannot spare a tenth
    of tokens (0.02 bits by the kindest choice), so a compute policy has to be trained, not found.
15. A dense key trains sparse. Given all 1,024 addresses, the trained keys concentrate (median
    participation 21 and 6), and the memory is worth what the sparse one is. Top-k imposes what
    training builds anyway; besides the kernel's cost, it keeps the key's gradient off the stream.
    The dense key's is 59% of the stream gradient entering layer 2 and noise at the layers below
    (batch-to-batch cosine 0.007), and costs 0.032 outside the memory (log 49).
16. A memory grown at serving time keeps its reads at the split (1e-6) and holds a passage 15
    times longer at 64k bytes with 16 times the rows, untrained. On text the same growth helps a
    little at 16 times and hurts at 64: addresses trade retention against what neighbouring
    contexts share.
17. The lead is a head start. Against RWKV-7 it is 0.36-0.53 bits early in training at every size
    and narrows through it, fastest at the largest size (log 29).
18. The increment learner misidentifies, it does not drift: its errors sit in the first three bits,
    and given those right a later bit is right 99-100% of the time (log 33).
19. Neither a write's nor a read's own statistics say whether it will harm: rate, error, overlap and
    surprise rank harmful writes at AUC 0.49-0.53, corroboration and size harmful reads at
    0.51-0.55. Both help on average and harm half the time (logs 35, 37).
20. Fixed-width parts of the layer take half or twice the relative update at d 512 that they took at
    d 128, and the loss does not notice (log 30).
21. The layer was a parallel block: its slow code never saw what its own memory retrieved, and the
    top memory reached the logits through a linear head. Run in sequence, the gain grows with size
    and with steps, the first change that does (log 42).
22. An exact helper fed in starves the slow weights. Trained with a match model's prediction as
    input, the network reads 0.045 worse without it while its memory is worth the same (log 48).
23. Two hops compose at write time, not at the query. Rename's 0.62 is 0.96 on queries whose second
    pair came first and 0.14 (chance) on the rest: the upper layer stores a -> g(g(a)) when the
    lower one already holds g(b). No read path tried learns the query-time chain (log 51) until the
    code is trained straight-through (24).
24. The missing capability was a gradient, not a read path. The upper code's forward unchanged,
    its backward through every unit, rename composes at the query on 5 seeds of 6 (0.96, either
    order), reading by what layer 0 retrieved at the query, and only if that gradient reaches the
    stream. On text the same gradient is 2,000 times the true one and uncorrelated with it: a
    memory with every row written answers "what if I had read there" with unrelated content
    (log 52).

## A training step

A step reads 16,384 bytes. The fast memories make about 32k closed-form writes, discarded every 8
steps; the slow weights take one gradient step. A shared starting F learned for every stream holds
little the slow weights lack, and what it holds matters only in a stream's first bytes
(consolidation, log 25). The write policy is graded on 256 bytes of outcome while the memory's value lives
at 256-2,000 bytes, where overwriting caps it. The step's largest inefficiency is not the slow
path: the learner that does most of the learning in the forward pass is trained on the wrong
horizon and writes half the time to no purpose.

## Levers, by how directly an observation drives them

Worked through (the log below has each result and what it changed):

1. The credit horizon: 1,024-byte spans adopted; then streams of one chunk, carried training
   dropped (reset 0.011 better).
2. The write rate seeing the memory's error: two-pass version null; it learns the predicted sign,
   weakly. The in-kernel version is not worth building on this evidence.
3. Addresses: saturated on enwik8 at 2,048 a memory, yet retention is capacity-limited; they pay
   where a task asks to remember (learning after training, recall, an episode).
4. Several memories: four of 1,024 x 16 with shared rank-16 keys, the largest gain of the round.
5. The front end: the width-4 convolution stays essential; key, gated and write-back variants do
   not add.
6. More active units: 16 for one memory, 8 within several; no stacking.
7. Memories lower in the stack: worse at this budget. Depth to 6 helps a little, less than the
   same time spent on steps (log 21).

What the round points to next:

- Speed, closed: the step was bound by launches eagerly and by a 1,024-step sequential kernel;
  graphed, with the kernel in chunks of 16, it is 14% shorter than the conv transformer's
  (benchmarks.md), so the reset lead now holds at equal time. Deterministic since log 22.
- Values keep paying about 0.005 a doubling: in int8, eight times today's values is 2.3 times
  today's bytes. A choice of budget, not a lever.
- Reset trades against carried through window count and length (512 x 32: 1.710/1.532; 1,024 x
  16: 1.714/1.518, the sequential block). The reset side is stream starts a step (a window's first
  64 bytes), so a staggered carry, 16 starts a step continued with state, keeps the long windows'
  reset and loses carried past 1,024 bytes to its 512-byte credit (log 52).
- The collision noise (surprise 12): pairs sharing one or two addresses hold 40% of a write's
  overlap mass at chance compatibility. The read gated across the four memories, whose random
  collisions are mostly unshared (another memory shares one 20-25% of the time, 3.6-3.8 times
  chance, log 43) where their true similarity is shared, takes 0.003 of it (log 28). A gate within
  a memory by its addresses' corroboration would take none (log 35): low corroboration marks a
  neutral read, not a harmful one. Organizing the collisions does not pay either: a pair code
  raises the compatible share and reads worse (log 44).
- Retention is a serving budget (log 27): splitting the units at serving time multiplies how long
  a passage holds, untrained, at a small cost to ordinary text past 16 times the rows.
- Compute by token (log 20): a learned router beats narrowing the slow code two to one, but the
  slow compartment's share of a step is far below its share of multiply-adds, so it saves 5-17% of
  the step at d 512-1,024 for 0.011-0.028 bits, dearer than depth or more steps. Closed unless a
  part that dominates the step's time (the memory kernels at many sequences) becomes routable.

## Unlikely, with no reason found that they must fail

All tried (log 28); one kept.

- Null: Muon on the byte embedding and head (1.745/1.552 against 1.744/1.552).
- Null: one bank shared by layers 2 and 3 (1.724/1.530). Its layers' writes collide: read with
  each layer's writes kept to itself, the trained model gains 0.003.
- Null: int4 at twice the addresses ties int8 at today's (1.5320 against 1.5316) in 11% more
  bytes. The rounding costs what the addresses gain.
- Null: the next byte's embedding as the value (1.723/1.532). The byte already explains 69% and
  50% of the stored values.
- Refuted: the slow path's error written instead of u (1.747/1.535).
- Kept: a read gated across the memories (`agree`), 0.001 reset and 0.003 carried at equal
  training time, all from the per-token gate.
- Not built: an adaptive count of addresses (top-p of the code's energy). The trained code's
  energy is near-flat over its 8, so there is nothing to cut (design.md section 5).

## Log: results and priors, in order

Seed 0 against the candidate (2,048 x 16 product keys, Muon, 1,024-byte spans): 1.744-1.746 reset,
1.552-1.556 carried on three seeds. Numbers are reset / carried.

1. Retrospection on decided values. Learning rate flat from 1.2e-2 (1.744/1.552) to 2.4e-2
   (1.745/1.551), 6e-3 worse (1.753/1.562). Weight decay 0 worse (1.751/1.561), 0.1 the same as
   0.05 (1.744/1.551): decay earns its place; 0.2 next. Spans past 1,024 keep carried
   (2,048 x 8: 1.551, 4,096 x 4: 1.553) but cost reset (1.760, 1.763): below 16 sequences a batch
   the slow weights see too little variety, so 1,024 is the optimum, not a step on the way. The
   convolution 8 wide is still no better (1.747/1.557). beta up to 2: 1.742/1.550, inside the
   noise. Prior: the training recipe is near its optimum; the remaining gains are architectural.
2. Lever 6 first read: 16 active units of 2,048 read 1.745/1.548, against 4 hurting at 256 and
   1,024. With low overlap, graded similarity is cheap to buy; 32 next.
3. Lever 5, the front end: the fast key through its own convolution (1.748/1.556), a convolution on
   the write-back (1.743/1.553) are null; the convolution gated by the input, at equal parameters
   (1.741/1.548), a small gain that does not stack with fast heads. Prior: the width-4 convolution
   and the latch already supply what local mixing gives; the front end is not where loss is.
4. Lever 2, approximated in two passes (the error from a first pass): null (1.745/1.554). The
   learned weight on log |u - F k| is positive in both layers (0.11, 0.16), so the memory writes
   harder when surprised, as dopamine would, but weakly. Hypothesis: the input already predicts
   most of what the error would tell the rate; the check is how much of log |u - F k| a linear map
   of x explains. Prior on the exact in-kernel version: low.
5. Lever 3, addresses: 4,096, 8,192 and 16,384 units (2, 4 and 8 times the state) read 1.741 and
   1.550-1.554: saturated at 2,048 on enwik8. Retrospection: this looked like "the 2k window is not
   a capacity limit", and a direct test says otherwise. A passage repeated after 1k, 4k and 16k
   bytes of other text is helped by 0.499, 0.221 and -0.058 bits at 2,048 units and by 0.736,
   0.500 and 0.176 at 16,384. Retention is capacity-limited; enwik8's text rarely repeats past
   about 2k bytes, so its loss does not ask for more. Addresses pay where retention is the task
   (learning after training, recall, an agent's episode), not on this metric.
6. Lever 6 pushed: 32 active units of 2,048 (1.748/1.551) no better than 16; 16 does not stack
   with fast heads (1.750/1.548). The optimum is near 16 for one memory and 8 within heads.
7. Lever 4, fast heads: two memories of 1,024 x 16 at equal state read 1.745-1.748 and
   1.544-1.546 on three seeds, 0.009 better carried. Four of 512 x 16 are too few addresses each
   (1.758/1.554). Given twice the state, four memories of 1,024 x 16 read 1.743/1.529 and two of
   2,048 x 16 1.740/1.535, where one memory of 4,096 x 16 read 1.741/1.550: at equal state,
   splitting it into memories with their own keys and rates gains ten times what more addresses
   do. Half the state costs 0.013-0.024 (1,024 x 16: 1.565; 2,048 x 8: 1.576; 2 x 512 x 16: 1.567).
   Retrospection: the cost that matters is bytes, and int8 is free, so today's 131 KB a layer in
   fp32 holds about 3.5 times today's value count; four memories at twice the count use 0.56 of it.
8. Lever 4 pushed: four memories of 1,024 x 16 confirmed on three seeds (1.743-1.745 and
   1.529-1.533, 0.023 better carried), the new candidate. Four of 2,048 x 16 (four times the values)
   add 0.003 carried; eight of 1,024 x 16 the same carried and 0.012 worse reset, their key
   projections paid for out of the slow code; four of 1,024 x 8 at equal values match two of
   1,024 x 16. Saturation sits near four memories at twice today's values. Prior: the next gains
   in the memory are cheaper keys per memory (a shared projection), not more memories.
9. Retrospection under four memories: memories lower in the stack (layers 1-3) read worse
   (1.753/1.537), lever 7 refuted at this budget; four active units a memory, the write gate and a
   latch 64 wide change nothing that seeds would not; 32 wide is too narrow. Writing what the slow
   compartment's last output did not predict reads worse (1.747/1.535): the unlikely idea refuted.
10. Eight memories lost reset because each paid for its own key projections out of the slow code.
   Keys through one shared projection: rank 16 is enough (8 and 4 lose 0.016 and 0.049) and frees
   slow width, 0.008 better reset on three seeds; the new candidate. With keys cheap, memories
   saturate at about four at twice the values. Prior: parameters freed anywhere become reset
   through the slow code, so the next questions are what else can be freed (the latch's width, the
   untied head) and whether the slow code's width keeps paying.
11. Retrospection on generality: the new memory at d 64, four product-keyed memories of 256 x 8
   at equal state, reads better on MNIST on every seed (mean 0.9874 against 0.9860) and better in
   the maze on average (11.57 against 10.08 goals, noisy); twice the values helps neither. Freeing
   parameters for the slow code: the 0.008 reset gain of rank-16 keys is the slow code's width
   (rank-16 keys at the old width read 1.744/1.539), yet a latch 64 wide paying for 96 more slow
   units is even (1.735/1.531): at equal parameters the parts now trade near balance. Tying the
   head to the byte embedding costs 0.030 (1.765/1.560), refuted.
12. Retrospection on carried training, a pillar since the start: with 1,024-byte spans, streams of
   one chunk (fresh windows every step, no state carried across steps) read 1.723/1.531 against
   1.735/1.529 with two, and four read 1.746/1.530. Carrying streams halves the independent
   windows a step sees, and reset depends on that variety (as it did on batches below 16); the
   memory learns to use state within each window, so carried evaluation keeps its full gain.
   Without the convolution, even with the latch, 1.794/1.581: still essential. Six layers at equal
   parameters (memories in the top two, slow code 268) 1.732/1.524: depth helps a little. Eight
   memories of 2,048 x 16 (eight times the values) 1.737/1.518: values keep paying, 0.007 then
   0.005 a doubling. The baselines at 1,024-byte spans read worse (the conv transformer 1.805,
   Gated DeltaNet 1.926/1.850), so each keeps its own best recipe, 256 x 64.

Entries 13-20 are against the candidate at streams of one chunk, 1.723/1.531 (seed 0; three seeds
1.723-1.728 and 1.530-1.534), and work through an outside review's seven proposals in its order of
priority, each probed on the trained model before it was built.

13. The probe the proposals rest on (eight 1,024-byte validation windows): a write's squared
   overlap with the window's past reads is 1.85 and 2.88 a write in layers 2 and 3, two thirds of
   it with reads whose next byte differs from the one written. By shared addresses, the compatible
   fraction is 0.06 at one (chance 0.04), 0.31 at four, 0.85 at eight, and one- and two-address
   pairs hold 40% of the mass; by lag, 86% of the incompatible mass is past 64 bytes and 53% past
   256. The chain of writes through shared addresses is 143 and 197 deep over 1,024 steps. Prior
   set by this: a proposal that acts on recent queries or on the maximum overlap acts on the wrong
   part of the statistic.
14. Proposal 1, sparse execution by dependencies and touched-row state: the state handling was
   already in (F updated in place, int8 rows too, no whole-bank copies), and the dependency chain
   is 2-3 times longer than the kernel's 64 chunks of 16, so scheduling by dependencies cannot
   beat chunking. Chunks of 32 halve the chain but read the same loss at 7.95 ms a step against
   7.47: the solve grows as the chunk squared. Closed; the kernel's levers are the queue's item 2.
15. Proposal 2, protected writes (v with v . k = 1 sparing a sketch of recent queries): a sketch of
   4 or 16 reads would cover 0.9% or 3.6% of the harm. For the harmful pairs, which share one
   address, the protection is diagonal, which is the forgotten counts' write vector: null at every
   horizon (0.99: 1.722/1.532; 0.995: 1.723/1.534; 0.998: 1.725/1.535). The off-diagonal terms
   would spare only multi-address pairs, the compatible ones. Refuted.
16. Proposal 3, addresses as a Reed-Solomon code (eight bands of 127, distinct codes sharing at
   most one address; fixed weights, each side's argmax straight-through from its softmax):
   1.751/1.575 on all four memories, 1.727/1.536 on one, at equal parameters. Its trained codes
   share one address (29% of the overlap mass, 5% compatible) or all eight (71%, 43% compatible):
   the bound removed the graded range (52-85% compatible in the candidate) and kept the
   collisions, and its memories are worth 0.148 against 0.174. Refuted: the harm is in the minimum
   overlap, which an upper bound does not touch. Code removed.
17. Proposal 4, the exact token-mean term of weight gradients with the residual sampled: the mean
   holds 22% of the hidden matrices' gradient energy trained and 66% at initialization;
   importance sampling of the residual needs 54% of tokens for 1% variance against 53%
   uncentered (uniform 98%), and Muon's update from the sampled gradient has cosine 0.72-0.87
   with the exact one. The weight-gradient GEMMs are 0.96 ms of the 7.4 ms step. Null: the mean is
   not the lever, and the predictable share falls with training rather than rises. Importance
   sampling itself stays queued for the scaling points.
18. Proposal 5, learned credit with randomized exact corrections: teachers fitted to the true
   credit (linear 16k parameters a layer, gated by the stream 49k, an MLP 98k, or given every
   stream above) reach cosine 0.18/0.28/0.44 per token at layers 0-2 against the identity's
   0.15/0.24/0.41, residual energy 0.95/0.86/0.62, parameter-gradient cosine 0.20/0.40/0.66
   (0.15/0.23/0.55 through Muon). And with credit supplied at the stream each layer's own
   backward remains (4.44 of 6.50 ms of kernel time), so a cheap step costs a full one and audits
   only add. Refuted on the teacher and on the cost; the inequality holds only for a teacher that
   predicts parameter gradients, which is the memory's adjoint.
19. Proposal 6, registers trained on their state's exact marginal (for one F_2 register the soft
   recurrence is the forward algorithm, so backprop through it is the posterior's gradient):
   increment 0.30-0.35 at 32 bits against straight-through's 0.29-0.45 on 3 seeds, held-out rules
   alike. Neither controller resolves into operations (softmax peak 0.64-0.84, the marginal
   0.24-0.31 from binary where uniform is 0.25): both run the registers as analog mixers, and the
   soft-trained model collapses under hard execution (0.375 to 0.070). The limit is identifying
   the program from two demonstrations (search 0.88), not temporal credit. Null; code removed.
20. Proposal 7, computation routed by a learned gate: the slow compartment (72% of a layer's
   multiply-adds) run only on the tokens a router keeps, a fixed share of a batch's, costs
   0.003/0.004 at a tenth skipped, 0.011/0.010 at a quarter and 0.028/0.027 at half, where
   narrowing the slow code by the same compute costs 0.026/0.023 and 0.054/0.048: routing beats
   width two to one. The router skips spaces, markup and newlines (78-100%) and keeps letters
   (94-96%): the compartment completes words and is idle at their starts, where the byte is
   unpredictable anyway (2.6 bits against 1.3) and the convolution, latch and memory carry what
   there is. The untrained candidate tolerates none of it (a tenth zeroed by the smallest slow
   output 0.02; by a first-order oracle 0.38, as random): a compute policy has to be trained. The
   time it buys is small because the compartment's share of a step is far below its share of
   multiply-adds: at d 128 the gather costs more than it saves (7.99 against 7.47 ms), at d 512 a
   quarter saves 5% (48.4 against 51.0, 1.569/1.388 against 1.558/1.378), at d 1,024 a quarter
   6% and half 17%. Five percent of the step for 0.011 bits is dearer than depth (19% for
   0.004-0.008) or more steps (5% buy about 0.004). Not kept; code removed. Prior: of the seven,
   only this one found a lever at all, and it is the architecture's own compute-quality curve, not
   a free part of it.

Entries 21-29 work through design.md section 9's six items and the unlikely levers. Runs are now
deterministic (log 22), so a seed repeats to the bit and a paired difference is the change alone.

21. Depth at equal time: six layers at equal parameters read 1.719-1.721/1.522-1.525 on three
   seeds against 1.723-1.728/1.530-1.535, for an 18.5% longer graphed step (8.77 ms against
   7.40). Four layers given that time, 2,963 steps, read 1.709-1.714/1.516-1.520: steps beat depth
   by 0.010 reset and 0.006 carried. The curve still falls 0.018 over its last 500 steps with the
   rate decayed, so the candidate is step-limited, not capacity-limited. Six layers at full width
   (1.19M parameters) read 1.682/1.491. Not kept. Prior: price every cost in steps, since 5% of
   the step buys about 0.004.
22. Determinism: repeats of a seed differed (carried by 0.003, as seeds do), from three sources.
   (1) The sparse kernel's fp32 atomic adds: now issued in rank rounds, so each row takes at most
   one add a round, in step order. (2) CUDA's embedding backward, also atomic: now a one-hot GEMM.
   (3) Muon's compiled Newton-Schulz, whose kernels depended on which shapes had compiled before:
   now static. Parameters after 300 steps are bit-identical. The sparse kernels are 14-18%
   slower alone, but the step is unchanged (7.38 ms). The post kernel is fastest at one warp
   (0.109 ms at 64 sequences against 0.162 at two and 0.247 at four): its tiles fit one warp, and
   more warps only add synchronization. At 256 sequences the kernels are throughput-bound (2.08
   ms). Prior: determinism is free at the candidate's shape.
23. The carried lead (item 3), with the fast key made dense over its 1,024 addresses: 1.755/1.570
   against 1.723/1.532. Its memory is worth the same (reads zeroed: 0.133/0.280 against
   0.134/0.288), and its trained keys concentrate (participation median 21 and 6 of 1,024; the
   top 8 units hold 0.48 and 0.75 of key energy). The hypothesis that the sparse key is the
   carried lead is refuted. The lead is the memory's addresses, which training makes sparse
   either way; top-k makes them cheap. The 0.032 the dense model loses lies outside the memory
   (not TF32: 1.7549 with it off). Hypothesis: the dense key's gradient reaches the stream from
   every address, and noisier lower layers cost the rest. The check is the stream gradient's norm
   and its cosine with the slow path's, dense against sparse.
24. Muon's minor directions: W_e's cumulative update projected on its input's principal
   directions. AdamW puts 0.07-0.08 of it on PC1 (the token-shared mean, |cos| 0.94-1.00) and
   0.58-0.66 on PCs 33-128, at stable rank 9-10. Muon puts 0.013-0.021 on PC1 and 0.78-0.82 on the
   minor PCs, at stable rank 38-53. Confirmed: AdamW pays the mean direction from the minor ones'
   share. W_f's update avoids PC1 under both (0.001-0.002, stable rank 10-12): only the
   expansions' AdamW updates were drawn to the mean.
25. Consolidation's null, checked: F_0 on the candidate reads 1.722/1.530 against 1.723/1.532 at
   131k more parameters. Zeroing the trained F_0 costs 0.003 reset and 0.0002 carried, front-loaded
   (0.0065 in a window's first 16 bytes, 0.0026 past 64). Its read is a tenth of the slow output's
   size and only 13-22% predictable from it. The hypothesis that the slow weights already hold it
   is refuted: F_0 holds something else, but too little, and only until a stream's own writes
   replace it.
26. Affine registers over F_p (item 4): a one-hot state, each step one of the p^2 maps
   s -> a s + b chosen by an exact straight-through argmax, run as a prefix product of 0/1
   matrices. Sixteen over F_7 learn counts mod 7 exactly at lengths 64-1,024 on three seeds, where
   2I reads 0.16 (it has no element of order 7). They fail mod 5 and S3 (0.20-0.35), which
   AGL(1, 7) cannot hold: it has no element of order 5, and its quotient by translations is
   abelian, so S3 does not embed. Eight each over F_3, F_5 and F_7 learn parity, mod 5 and S3 on
   every seed (AGL(1, 3) is S3) but mod 7 on one of three. Hypothesis: the controller has to find
   the 8 registers of 24 that can count mod 7. The check is the failed seeds' F_7 states against
   the count. Exact at any length, as 2I is, for the primes 2I lacks; 2.8 times 2I's step time.
27. Growth (item 5), every fast unit split by a fixed random plane on the shared rank-16 key
   projection, children inheriting the parent's row: reads are unchanged at the split (1e-6), and
   no training is needed. OWM's protected-edit cost as a fill signal (sum_a k_a^2 / n_a against a
   threshold) fires at every 1,024-byte call until the cap: on text a code is always full.
   Splitting at once beats splitting call by call. Holding a passage 1k/4k/16k/64k bytes on, it
   gains 0.441/0.256/0.050/0.009 bits ungrown; split at once to 4x rows, 0.624/0.500/0.199/0.041;
   16x, 0.727/0.676/0.387/0.140; 64x, 0.783/0.778/0.534/0.281. On enwik8 carried, 16x reads 1.5278
   against 1.5316 and 64x 1.5341: the gain is early in a stream, the loss late. A context's
   neighbours fall on other sides of the planes, so what similar contexts shared is split among
   children. Growth is a serving-time budget, chosen by the task's horizon, not a trigger.
28. The unlikely levers. (1) One bank shared by layers 2 and 3 (memories of 2,048 x 16 in place of
   each layer's 1,024 x 16, equal state): 1.724/1.530, null. Read with each layer's writes kept to itself it reads 1.5275 against
   1.5303: the layers collide in it. (2) int4 at twice the addresses: the fp32-trained 2,048-address
   model reads 1.5265 in fp32 and int8 and 1.5320 in int4, against today's int8 1.5316, at 82 KB
   a layer against 74. The rounding costs what the addresses gain; training through the rounding
   could recover at most 0.0055. (3) The next byte's embedding as the value, no value map:
   1.723/1.532, null. Each byte's mean value explains 69% and 50% of the stored values (layers 2
   and 3), so the map already writes the byte and the rest is context. (4) A read gated across the
   memories (`agree`): each memory's read times 2 sigmoid(w cos + b), with cos taken between its
   output and the others' summed. At equal training time (2,618 steps against its 2,500) it reads
   1.718-1.723/1.523-1.529 against 1.719-1.724/1.526-1.530 on three seeds, 0.001 and 0.003 better,
   for 4.7% of the step (0.35 ms, from 1.26 ms as einsums by one GEMM with W^T W and compilation).
   Each gate fixed at its mean reads 1.738/1.555: the gain is the per-token agreement, as surprise
   12 predicted (a one-address collision in one memory is independent of the others). Layer 2's
   gates spread wide (mean 0.58-0.63, sd 0.33-0.38) and layer 3's amplify (1.27-1.50, sd
   0.15-0.23). Kept.
29. The scaling points (item 6), each model on its own recipe and the same learning rates, one
   seed. The Lobe leads at 0.1M, 0.9M and 12.9M: reset over the conv transformer by 0.118, 0.027
   and 0.015, carried over RWKV-7 (the strongest baseline from 0.9M) by 0.282, 0.180 and 0.096.
   The shrinking lead is a head start. Along the curves the carried lead over RWKV-7 is 0.36-0.53
   at steps 100-250 at every size and shrinks through training, faster the larger the model (12.9M:
   0.531 at step 100, 0.096 at 2,500). The Lobe's fixed sizes are not why: at 12.9M four times the
   addresses gain 0.008, four times the values lose 0.019, and rank-64 keys lose 0.005 carried;
   the memory is worth 0.117/0.248 there against 0.137/0.293 at 0.9M. Importance sampling at 54%
   of tokens is slower at d 512 (its norms and gathers are full passes over the activations) and
   costs 0.054-0.059. Prior: the Lobe's parts are worth most where data per parameter is scarce,
   so section 7's bar (time to a quality) is met at these sizes, and the asymptote is the open
   question. The next measurement is the 12.9M pair trained four times longer.

Entries 30-37 work through a second outside review's six proposals, each probed on the trained model
before it was built, against the candidate (1.718/1.524, seed 0; at d 512 1.553/1.373).

30. Muon's rate by part (proposal 1). Muon's update has spectral norm 0.2 sqrt(max(m, n)) times the
   rate, so halving the rate at four times the width keeps the growing matrices' relative output
   change (1.00-1.05 of d 128's at step 100) and mis-scales the fixed-width ones: product-key maps
   0.53, the fast output map 0.64, the shared key projection 1.17. The spectral condition anchored at
   d 128 restores them (0.84-0.97) and reads 1.554/1.373; the inverse 1.555/1.374. The AdamW-trained
   rates and read gates move 1.3-2.5 times as much at d 512; halving theirs and the head's: 1.552/1.372.
   Null: the loss is flat in each part's rate within a factor of two, and the shrinking lead is not a
   parametrization mismatch. Prior: the scaling question is training horizon, the 4x-longer pair.
31. Affine registers composed as pairs (proposal 2, stage 1): (a2, b2) o (a1, b1) = (a2 a1, a2 b1 +
   b2) in the scan, the straight-through backward a gather, lam_{t-1}(j) += lam_t(a j + b) and
   dL/dpi(a, b) = lam_t(a s + b). Outputs identical and gradients equal to 1e-15 in float64; 5.7
   times faster forward and backward at the tests' shape, 21 times forward at length 1,024, a
   structure run 30 s against 67; with no table to copy, an agent's registers now run in the
   captured step. Kept.
32. The controller choosing a and b apart (stage 2): each its own softmax over p, the outer product
   weighting the soft map (2p logits for p^2). Equal on every row, 3 seeds (parity, mod 5 and S3
   exact on the three primes' bank, mod 7 exact on 16 registers over F_7 and found by the bank on
   one seed of three either way) at 178-181k parameters against 236-251k. Kept as the only form.
33. One program inferred from the demonstrations (proposal 3), its diagnostic first: the
   demonstrations determine 84% of increment queries, the learner gets 0.58 of those at 8 bits; its
   errors sit in bits 0-2 (0.76-0.83 right) and a bit given the earlier ones is right 0.99-1.00 from
   the twelfth on. 37-47% of its outputs are no consistent rule's. The gap is identification at the
   start, as search said; a proposer over this task's rule family is the benchmark-specific primitive
   the design rules exclude. Not built.
34. Dynamics from moments (proposal 4): Hsu-Kakade-Zhang observable operators, one symbol of past
   and future. A 4-state source is recovered at its true rank (2.2353 bits against 2.2349) and lost
   off it (rank 2 2.33, rank 6 2.52). On enwik8, 4.46-5.43 bits a byte at ranks 8-256, worse than its
   bigram's 3.85 and worse with rank, 5-22% of steps needing a reset from a non-positive prediction;
   its state worsens the Lobe's held-out logits under a fitted linear correction. Refuted by the
   review's own test: text's useful rank outgrows what the moments condition.
35. A gate within a memory by corroboration (proposal 5, the queue's item 5), probed with each
   memory's read zeroed at one token in 16: reads in the top tenth of c carry 0.031 bits, the bottom
   half 0.001-0.005, but low-c reads harm only half the time (chance), and c ranks harmful reads at
   AUC 0.51-0.54, no better than size or `agree`, adding no held-out R^2. Null before building.
36. A suffix trained alone (proposal 6): the k 2 suffix step is 5.8 ms against 7.7. At equal wall
   time every schedule loses: alternating from the start diverges at k 1-2 (2.58-3.24), k 3
   alternating 1.764/1.568, alternating from step 1,250 1.724/1.529, frozen from 1,250
   1.745/1.547. The prefix is not settled by mid-training; the held-prefix runs grow the suffix's
   weights (layer 3's W_e norm 49.7 against 34.9 at equal updates). Refuted.
37. The review's open checks. Write utility at write time (issue 3): 5,120 writes a layer, AUC
   0.49-0.53 by any feature, 0.53 by a fitted score, which would save 0.005 bits a write of an
   oracle's 0.043; so "half the writes harm" names noise, not a removable policy. Text decoding
   through `tasks.Actor`'s captured step: 0.27 ms a byte at batch 16 against 4.2 eager, logits
   identical. Kept (no code beyond the existing capture).

38. Constraints on slow-weight updates, worked through in design.md section 6. A larger update
   can improve its own batch while worsening fresh text. Choosing its size from past windows
   becomes too conservative early. Protecting each map's input covariance is cheap but loses
   quality. Protecting the best observed losses of replayed windows loses more as protection
   strengthens. The guard must represent population performance, not each sample's best score.
39. A direct head solve separates optimization from estimation. More fitting data changes an
   early solve from harmful to useful, but a late solve still overfits. Keeping old predictions
   removes that harm without a gain. Exact linear-output preservation exhausts the update space
   when the protected inputs span it. A small lossless summary is not supported by the head's
   covariance spectrum. Approximate constraints remain an open class.
40. A soft memory of weights works modestly. Lookahead takes five fast updates and averages
   their endpoint halfway toward the starting weights. It stabilizes a rate that fails alone,
   improves the paired text runs, and adds only a training weight copy. Its gain survives the
   larger model and new seeds on the held-out evaluation split, but not the smallest model. It
   does not establish faster asymptotic learning or explain why the scaling lead shrinks.
41. A later checkpoint is useful as a reference, not as independently correct weights for each
   part. Joint interpolation improves the earlier model. Transplanting one later layer makes it
   worse, and extrapolating previous motion fails. The reference exposes joint adaptation that
   per-map constraints could prevent. Identifying the useful joint direction remains open.
42. The head start at more steps, and a block that fights it. At four times the steps the Lobe gains
   least of the three (0.9M reset: 0.090 against the conv transformer's 0.102 and RWKV-7's 0.129),
   and at 12.9M the parallel block's reset lead closes (1.437 against 1.436). The erosion is about
   0.012 at every position past a window's eighth byte, alike with size and with steps. The slow
   code run after the memories, latch and rings (`seq`) gains 0.005/0.006 at 0.9M on every seed,
   0.007/0.006 there at 10,000 steps, 0.008/0.009 at 12.9M and 0.010/0.009 at 12.9M and 10,000
   steps (0.002 worse at 0.1M; neutral on MNIST and worse on two maze seeds of three at d 64). Its
   layer-3 memory is worth 25% more and the gain lies past the window's first bytes, so it is the
   in-context part. Kept for text from 0.9M. Prior: the parts compose too little; in-layer
   composition is worth more as the model grows.
43. A third outside review's seven proposals, each probed on the sequential candidate (design.md
   sections 5, 6 and 8). Its two measurements reproduce: a linear bridge from the true values to
   their own addresses recovers 30-32% and 44-46% of the eight (layers 2, 3), and collisions are
   correlated across memories (squared overlaps 0.141 and 0.177 on incompatible pairs past 64, a
   collision in one making one in another 3.8 and 3.6 times as likely), so "independent" was
   wrong, though another memory shares one only 20-25% of the time.
44. Composition inside the layer, null or worse on three seeds each. The latch before the memories
   moves 36-42% of their addresses and changes neither their worth nor the compatible share. Values
   tied to the keys' latent cost 0.002-0.006/0.005-0.009: a read sums eight stored latents and the
   sum names 6-9% of the next addresses, so there was no second read to build. Addresses as pairs
   of 4 of 45 primitives raise the compatible share (0.282 against 0.257) and read 0.005-0.007
   worse with the memories worth the same and ten rows no better than six: organizing the
   collisions is not the memory's value. Prior: the memory's interface is not its limit at this
   size.
45. Operations on memory and state that the controller cannot hold still or find. Frames turning
   the stored values (exact, lazy) spin: 202 rad over 256 bytes in layer 3, whose memory then
   reads nothing, and 2.8 rad at 1/64 the rate; text has no frame to track. A PSL(2, F_29)
   register chosen by four shears reads chance on every count, its choices at the group's own
   rates. Both fail where the gradient has no direction: a turn's cost lies in every later read,
   and a shear moved by one is an unrelated element.
46. The slow compartment at events, held between them: content beats periodic by 0.040 at equal
   rates, but any clock costs 0.15 (d 128) and 0.12 (d 512), against a ceiling of 0.016 and 0.046
   from the step it could save (25% and 49% of it). The loss sits in the later letters of words,
   where the router kept the compartment.
47. The likelihood exact, the one kept. The earlier soft registers fed their state's marginal
   through a nonlinear network, which is not the marginal of the output. A 2-state chain on the
   output read as a mixture of its states' outputs lifts increment at 32 bits from 0.29 to 0.49
   started at the query, against 0.37 read at its mean and 0.33 as a mixture without the chain;
   as a generic head (`chain2b`, restarted where the stream names) 0.35 to 0.45 through
   `structure`, on 5 seeds of 6, the gain in the query's tail. On text a mixture of two softmaxes
   beats its mean state but not the slow code it costs. Prior: exact likelihoods over small
   discrete states pay where the output is a function of a latent the stream drifts on.
48. Symbolic parts, after Taelin's λ-calculus model, whose knowledge is top-level definitions
   (bit-string pattern matches and literals: a compressed context trie). Measured as the exact
   predictors such a program holds, mixed after the trained Lobe, at 0.9M then 12.9M with 4x
   steps: a stack 0.0003 then 0.0001, the corpus n-gram 0.142 then 0.031, the match model 0.019
   then 0.009, two thirds from repeats past the memory's window. As an input the match model gains
   what the mixture does carried and costs 0.031 reset (design.md section 5). Prior: a symbolic
   part pays where the state cannot hold the information (a repeat past the window), not where
   weights can (n-grams) or recent bytes decide (nesting); an exact helper is mixed after the
   network, never fed to it.
49. The dense key's 0.032 outside the memory (section 9's item 3), traced to its gradient. Trained,
   the dense key sends the stream 12 times the sparse key's gradient, as large as the slow path's
   and orthogonal to it: 59% of what enters layer 2, half the lower layers' weight gradient, and
   there noise (batch-to-batch cosine 0.007, the rest 0.066). Reading the stream without gradient,
   the dense model scores the sparse model's 1.857/1.820 with its reads zeroed (from 1.888/1.850),
   1.732/1.549 in all, and its memory loses 0.006/0.014 of its worth. The sparse key's stream
   gradient is 5% of the stream's and worth 0.003 (design.md section 5). Prior: a part's gradient
   into the shared stream is a cost charged to every layer below, paid only when it carries
   signal; a sparse key carries it from 8 addresses, a dense one from every address.
50. Routing a count to the registers that can hold it (section 9's item 5). Not a lottery: 8
   registers over F_7 alone find mod 7 on 6 seeds of 6 (16 and 24 too), the three primes' bank on
   4 of 6. In each success one register counts exactly and the other banks' reads can be zeroed
   free; in the failures none counts, and one seed fits length 64 at 0.93 with a joint code over
   F_3, F_5 and F_7 that collapses with any bank zeroed. Reads started at 0.01, as rings' and
   recall's are: mod 7 on 6 of 6, parity, mod 5 and S3 unchanged; only the counting bank's read
   weights grow (4.4-9.7 against 0.6-2.7). Kept as the default (design.md section 8). Prior: a part
   that cannot help, read at full weight from the start, lends its random state to an inexact fit;
   started unread, it is read only once its state pays, and reading does the routing.
51. Two outside reviews' mechanisms probed before building (design.md sections 5, 6 and 8). Rename's
   two hops split by the order of the pairs: 0.95-0.97 when b's own pair came first, 0.13-0.16
   when it came after, and 0.04 in both with layer 0's read zeroed at the pairs, so the composite is
   written as the data arrives; a separate write key, a read addressed by the lower read and wider
   codes all leave the late-pair queries at chance. Refuted on the trained models: increment's
   early-bit band as the convolution's lag (the same at widths 2, 4, 8); a linear readout unable to
   decode composite moduli (mod 6 and 15 exact on the three primes' bank; mod 35 not learned); the
   latch's slow channels starved by the gate's scale (layer 3's 42 past 64 steps are its largest,
   worth 0.083); layer 2's read invalidating layer 3's keys (it moves 8% of them, 0.014 bits on an
   exact repeat). No part's stream gradient is noise as the dense key's was. bf16 at d 512 reads as
   fp32 (1.545/1.364) at a 3-11% shorter step. Prior: in-context composition in this layer is a
   write-time act; reading by a retrieved value is the capability it lacks, and the top-k code's
   missing gradient toward unselected addresses is the suspect.
52. A third review's ranked list (design.md sections 5, 6, 8). Kept: the structure tests' upper
   code straight-through (`st01`), which composes rename's two hops at the query on 5 seeds of 6 at
   9,000 steps (0.959-0.966 against base's 0.633-0.640), needing its gradient through the stream;
   on text it diverges, its gradient through unselected units unrelated stored content 2,000 times
   the true gradient. The dense squared slow code in bf16 as one fused kernel each way (39.3 ms a
   d 512 step against fp32's 51.3, the same loss), and the conv transformer in bf16 (35.3 ms, the
   same loss): at equal precision the Lobe's step is 11% longer. Captured agents with quaternion
   and Boolean registers. Null, each with its mechanism: Muon's momentum (the loss orders by the
   weight on the step's own gradient, and 0.98 is unstable at 10,000 steps), the latch moved from
   layer 0 to layer 3 (long integration moves between layers), its bias held at its start (more
   long channels, no more worth), a staggered carry (the reset gain is stream starts), mod 35 at
   more steps (no F_5 register counts; the controller maps 35 symbols to either residue alone).
   Prior: a gradient that guesses at unselected addresses pays only where the memory's rows are
   mostly empty; where every row is written, it is noise as large as the memory.
