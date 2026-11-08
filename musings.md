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

1. Tried: 1,024-byte spans, adopted (0.011 carried, design.md section 5); the mechanism was not
   the one predicted (surprise 11).
2. The write rate given the memory's own surprise, |u - F k|, already in the kernel's registers in
   predict mode: write on prediction error, as dopamine neurons teach. Fewer needless writes let
   associations outlive the 2k window. Surprises 1, 3, 11: with the horizon ruled out, the write
   rate's blindness to the memory's state is the leading explanation of the harmful half. Needs
   the kernel: beta becomes a function of the state.
3. int8's saved bytes spent on addresses: 8,192 x 16 in int8 is today's 264 KiB a stream. Surprises
   5, 3. Returns are diminishing (1,024 to 2,048 gave 0.006).
4. Several narrow memories a layer, each with its own key and rate (2 of 1,024 x 16 at equal
   state): a harmful write in one leaves the other's associations alone. Surprises 9, 1.
5. The front end: a convolution on the fast key's path, a gated local mix, one on the write-back.
   Surprises 6, 10.
6. More active units where addresses are many (16 of 2,048): 4 hurt at 256 and 1,024, so graded
   similarity matters, and at 2,048 the overlap is low. Surprise 5.
7. The memory lower in the stack (layers 1-2 or 1-3): layer 2's is the valuable one and feeds the
   rest. Surprise 8.

## Unlikely, with no reason found that they must fail

- Muon on the byte embedding and head: the reason to keep them on Adam, sparse rows of a large
  vocabulary, does not hold for 256 bytes that all occur constantly.
- One memory bank shared by layers 2 and 3: pooled addresses, layer 3 reading what layer 2 wrote.
- int4 state trained for, its bytes spent on twice the addresses int8 allows (int4 cost 0.006
  untrained).
- The next byte's embedding written as the value, no value map: 16-wide values may mostly store
  which byte follows.
- The slow path's error written instead of u: the memory never stores what the weights already
  know.
