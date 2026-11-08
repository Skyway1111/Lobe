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
11. Longer gradient spans help (0.011 carried) but not as predicted: writes do not learn to last,
    and the harmful half of writes stays. The two layers' memories instead learn to cover for each
    other. Surprise 2 is not what keeps writes harmful.

## A training step

A step reads 16,384 bytes. The fast memories make about 32k closed-form writes, discarded every 8
steps; the slow weights take one gradient step and already hold what streams share (consolidation
gains nothing). The write policy is graded on 256 bytes of outcome while the memory's value lives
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
7. Memories lower in the stack: worse at this budget. Depth to 6 helps a little, at 19% time
   graphed.

What the round points to next:

- Speed, closed: the step was bound by launches eagerly and by a 1,024-step sequential kernel;
  graphed, with the kernel in chunks of 16, it is 21% shorter than the conv transformer's
  (benchmarks.md), so the reset lead now holds at equal time.
- Values keep paying about 0.005 a doubling: in int8, eight times today's values is 2.3 times
  today's bytes. A choice of budget, not a lever.
- Reset trades against carried through window count and length (512 x 32: 1.716/1.541; 1,024 x
  16: 1.723/1.531): a way to have both, more windows without shorter ones, is untried.

## Unlikely, with no reason found that they must fail

- Tried, null: Muon on the byte embedding and head (1.745/1.552 against 1.744/1.552).
- One memory bank shared by layers 2 and 3: layer 3's read at a step needs layer 2's read at the
  same step, so a shared bank means interleaving both layers inside the kernel's step loop; not
  tried, its cost is the reason.
- int4 state trained for, its bytes spent on twice the addresses int8 allows (int4 cost 0.006
  untrained).
- The next byte's embedding written as the value, no value map: untried; the value map already
  sees the byte through the stream.
- Tried, refuted: the slow path's error written instead of u (1.747/1.535).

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
