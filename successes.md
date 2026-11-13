# Successes

What was tried and kept, or measured and found true: the result, then why, with the measurement that
checks the reason. How the layer works now: [architecture.md](architecture.md). Its standing against
other architectures: [benchmarks.md](benchmarks.md). What did not work: [failures.md](failures.md).
What is next: [to-do.md](to-do.md).

Text is enwik8 in bits a byte, written reset / carried: independent 256-byte validation windows /
the state carried through the validation set. 2,500 steps and one seed unless stated; seeds differ
by about 0.002. Results are against the layer of their day, so compare each number with the
baseline beside it, not across entries.

## The pattern

Every large gain came from a statistic of a trained model that showed training fighting a
bottleneck, removed at equal parameters and compute. None came from capacity: a slow code 64 units
wider is worth about 0.005.

| change, carried enwik8 | gain | the statistic that showed the bottleneck |
|---|---|---|
| slow code unnormalized, use counts off | 0.055 | a normalized code read directions of one length |
| an explicit latch | 0.04 | one fast unit carried 96% of the code's energy, a latch built from the memory |
| Muon | 0.028 | AdamW left the expansions at stable rank 6-10 along the token-shared mean |
| 2,048 product-keyed units x 16 values | 0.027 | 72% of the keys' overlap with past reads was harmful |
| four independent memories | 0.023 | Gated DeltaNet read worse with more state under one write rate |
| the slow code after the memories | 0.006 at 0.9M, 0.009 at 12.9M | the top memory's read reached the logits linearly |

So the next levers are the degenerate statistics visible now, and a proposal is probed on the
trained model before it is built.

## The layer

- **Two codes** (the fly's gamma and alpha-beta Kenyon cells). One code shared by the slow and fast
  compartments ties private state to model width: N d values a compartment a stream. A fast code of
  fixed width with its own top k, and a slow code that grows with the model, read 2.052/1.901 at
  half the private state of the one-code layer (2.068/1.902) and 2.030/1.871 at equal state.
  Widening the slow code then adds parameters, not per-stream state.
- **The latch, found by taking the trained layer apart.** The earlier layer's fast code was led in
  every layer by units active on every step (one unit held 96% of layer 0's code energy): a column
  of F read and written every step is a gated integrator, so training had built a latch of d values
  and the hashed memory was a few percent of the read. Given one outright (l_t = (1 - g_t) l_{t-1} +
  g_t u_t, a gate a value, its own output map, time constants log-uniform over 1 to 256 steps) the
  layer reads 1.801/1.636 against 1.854/1.713, and the fast code stops building one (no unit active
  every step; participation 2.6-5.5), its memory then worth 0.2 bits (the latch alone: 1.860).
- **The slow code unnormalized.** Normalized it read 512 directions of one length, a lookup, and was
  limited by the rectifier, not the top k (half its 32 selected units were zero). Unnormalized, with
  the usage-divided key (inert for a one-hot key) off: 1.854/1.713 against 1.919/1.768.
- **Memories in the upper two layers only**, the slow code widened to equal parameters: 1.808/1.643
  against 1.834/1.666 in every layer. Layer 3 alone: 1.810/1.658.
- **A read gate on the fast read**: 1.796/1.632-1.633 against 1.801/1.636 (2 seeds).
- **Dense squared slow code** (`square`, `kall`; Primer's squared rectifier): relu(W_e x)^2 over every
  unit in place of a top-k rectifier. Five paired seeds on the held-out final million bytes:
  1.7294/1.5652 against 1.7442/1.5771, every seed better, the paired 95% interval 0.0099-0.0140
  carried. Each feature is quadratic in x at no extra parameters, and the dense products already
  visited every slow weight, so dropping the top k only saves the selection. Text only: on the
  structure tests it lifts held-out composition (0.920-0.943 from 0.859-0.909) and MNIST on every
  seed, but one modulo-5 seed fails at length 1,024 where the sparse rectifier is exact, so counting
  and rules keep the sparse rectifier.
- **Carried state is exact and small.** One call over 512 bytes matches two of 256 to 1e-6 (fp32,
  TF32 off). The text model carries 67,616 values a stream, a quarter of Transformer-XL's 262,144 at
  cache 256, and F stored in 8 bits a value reads as fp32 does (1.900 against 1.901).

## Training

- **Muon on the hidden matrices** (2-D, both sides 16 or more; AdamW on the rest, at one rate, Muon's
  update scaled to AdamW's RMS). The Lobe 1.751-1.753/1.589-1.590 against AdamW's 1.778/1.617, the
  conv transformer 1.747 against 1.802, Gated DeltaNet 1.905/1.836 against 1.928/1.865. Why: under
  AdamW one direction dominates each matrix (the expansions' stable rank 6-10, the top direction the
  input's token-shared mean, |cos| 0.91-0.95); under Muon stable rank is 24-61 and the slow code is
  active on 0.15-0.23 of tokens, not 0.10-0.14. Of W_e's cumulative update AdamW puts 0.07-0.08 on
  the mean direction and 0.58-0.66 on principal directions 33-128; Muon 0.013-0.021 and 0.78-0.82.
  The Lobe's rate is flat from 1.2e-2 to 2.4e-2. Nesterov momentum 0.95.
- **Gradient spans of 1,024 bytes** (16 x 1,024 in place of 64 x 256, equal bytes and wall time):
  carried 1.552-1.556 on three seeds against 1.563-1.567, reset unchanged. Not because writes learn
  to last (a write's benefit arrives sooner, and the share of helpful writes is unchanged at
  0.51-0.55): the two memory layers together are worth more (0.309 against 0.295) and cover for each
  other twice as much.

## The memory

A write's disturbance to another key's read scales with the keys' overlap, so a write gate scales
the useful change and the disturbance together: only the code moves their ratio.

- **Product keys at 1,024 addresses** (`pk`, Lample 2019: unit (i, j) of a 32 x 32 grid scored a_i +
  b_j, 2md weights in place of m^2 d). Units are nearly free, so equal parameters buy four times the
  addresses: 1.749-1.750/1.569-1.570 against 1.751-1.758/1.589-1.594. Why: a key's overlap with the
  last 255 reads halves (0.67 and 0.74 from 1.29 and 1.52 in layers 2 and 3), and with half the
  interference the memory writes harder (erase rate 0.52 and 0.38 from 0.36).
- **More addresses, narrower values** (`fast_dv`: F's values from their own map). At equal state
  2,048 x 16 reads 1.742-1.747/1.563-1.567 against 256 x 128's 1.751-1.758/1.589-1.594; carried
  follows the keys' overlap, not the value width. Values narrow freely because a fixed projection
  commutes with the write, P (F + beta (v - F k) k^T) = P F + beta (P v - P F k) k^T: a narrow memory
  is a closed recurrence and training picks its directions. The gain is in what no longer gets
  overwritten: the incompatible share of a write's overlap falls fourfold, and 91% of a layer-2
  write's benefit arrives after its own chunk against 32%.
- **Four independent memories a layer** (`fast_heads`: each its own product key, values and rate).
  4 x 1,024 x 16 reads 1.743-1.745/1.529-1.533 against one 2,048 x 16's 1.744-1.746/1.552-1.556:
  given twice the values, four memories gain 0.023 carried where one memory with twice the addresses
  gains 0.002. Independent keys and rates are worth more than size.
- **The state in 8 bits.** Each written row rounded after every write (int8, a 16-bit scale a row)
  reads as fp32 to four places; int4 costs 0.006. The kernel updates int8 rows in place: the
  candidate decodes at 152.8 KiB a stream against 520.8, a byte no slower (3.62 against 3.67 ms).
  Hypothesis: each write measures its error from the rounded F, so it corrects the last rounding;
  the check is the read's error against fp32 staying flat along a stream.
- **Addresses added at serving time** (`grown`: every unit splits in two by a fixed random plane on
  the shared key projection, children inheriting the parent's row, so the next read is unchanged).
  A passage repeated 1k/4k/16k/64k bytes on is helped by 0.441/0.256/0.050/0.009 bits ungrown and
  0.727/0.676/0.387/0.140 at 16 times the rows. On enwik8 carried 16 times reads 1.5278 against
  1.5316. Retention is capacity-limited: more trained addresses (4,096 to 16,384) leave enwik8 flat
  and hold a passage far longer.
- **What the memory is, measured.** Its gain over the same model reset is set within two chunks and
  flat to the end of 62.5k-byte streams: a window of the last 1-2k bytes. About half of all writes do
  net harm (0.44-0.54), and nothing known at write time says which (rate, error, overlap, surprise
  and key rank each rank harmful writes at AUC 0.49-0.53, all together 0.53). The latch is a local
  mixer (median time constant 4 steps in every layer), except the top layer's, whose 42 channels of
  128 past 64 steps carry 42% of its read energy and are worth 0.083 bits.
- **Attending further back does not buy what the carried memory does**: the conv transformer given
  2,048 bytes of context at equal bytes a step reads 1.797 in 2,048-byte windows.
- **Keys through one shared rank-16 projection** (`pk_rank`: each memory scores its two grid sides
  from 16 shared numbers; the freed parameters widen the slow code to 500): 1.735-1.737/1.529-1.532
  on three seeds against 1.743-1.745/1.529-1.533. The addresses need a 16-dimensional view of the
  input (rank 8: 1.743/1.545; rank 4: 1.755/1.578; rank 32: 1.737/1.526) and the parameters do more
  as slow code.
- **A read gated across the memories** (`agree`: each memory's read times 2 sigmoid(w cos + b), cos
  between its output and the others' summed). At equal training time 0.001 reset and 0.003 carried
  better on every one of three seeds. Why: a sparse collision in one memory is mostly absent from
  the others (shared 20-25% of the time, though 3.6-3.8 times chance), while a shared context lights
  all four. Each gate fixed at its mean reads 1.738/1.555, so the gain is the per-token agreement.
- **What a collision is.** A write's squared overlap with the window's past reads is two thirds with
  reads whose next byte differs. By the addresses a pair shares, the compatible fraction climbs from
  0.06 at one (chance 0.04) to 0.85 at eight, and pairs sharing one or two addresses hold 40% of the
  mass: concentrated overlap is the graded similarity the memory uses, sparse collisions are its
  noise. 86% of the incompatible mass is past 64 bytes.
- **The sparse key is cheap, not the cause.** The candidate's key made dense over its 1,024 addresses
  reads 1.755/1.570 against 1.723/1.532, yet its memory is worth the same (0.133/0.280 against
  0.134/0.288 with every read zeroed) and its trained keys concentrate on their own (participation
  21 and 6 of 1,024). The 0.032 it loses outside the memory is its key's gradient into the stream,
  which is noise (batch-to-batch cosine 0.007 against 0.066 for the rest): with the key reading the
  stream without gradient the gap outside the memory closes. Top k confines the key's gradient, as
  its work, to the addresses it reads.

## Training recipe

- **Fresh windows every step** (`--chunks 1`, no state carried across optimizer steps):
  1.723-1.728/1.530-1.534 on three seeds against 1.735-1.737/1.529-1.532 with two chunks. Carrying
  streams halves the independent windows a step sees, and reset depends on that variety; the memory
  learns to use its state within each 1,024-byte window, so carried evaluation keeps its gain.
- **Steps beat depth.** Six layers at equal parameters read 1.719-1.721/1.522-1.525 at an 18.5% longer
  step; four layers given that time read 1.709-1.714/1.516-1.520. The curve still falls 0.018 over
  its last 500 steps with the rate decayed: the candidate is step-limited.
- **The Lobe reaches a loss in fewer bytes.** Its sparse-path curve passes the conv transformer's
  final loss at about step 1,100 of 2,500 (2.3 times fewer bytes), the plain transformer's at 730.
  Reset, the convolution is most of the lead (the transformer given it is within 0.026); carried, the
  memory is the rest.

## The block

- **The sequential block** (`seq`): the slow code runs last, reading LN'(h + what the memories, latch
  and rings wrote) plus the convolution's term. The layer had been the one parallel block among its
  comparators, so its nonlinearity never acted on what its own memory retrieved, and layer 3's read
  reached the logits through a LayerNorm and a linear head only. 2d parameters a layer, 2.5-2.8% of
  the step.

  | | parallel | sequential |
  |---|---|---|
  | 0.9M, seeds 0-2 | 1.718/1.524, 1.718/1.523, 1.723/1.529 | 1.714/1.518, 1.714/1.519, 1.716/1.520 |
  | 0.9M, 10,000 steps | 1.628 / 1.438 | 1.621 / 1.432 |
  | 12.9M | 1.553 / 1.373 | 1.545 / 1.364 |
  | 12.9M, 10,000 steps | 1.437 / 1.262 | 1.427 / 1.253 |

  The first change whose gain grows with size and steps, where the head start erodes. Checked at
  12.9M: layer 3's memory is worth more (every read zeroed: 0.029/0.058 against 0.023/0.047) and
  the gain lies past a window's first 8 bytes. Text from 0.9M only: at 0.1M and on the d 64 domains
  it is neutral or worse (MNIST 0.9860-0.9881 against 0.9865-0.9879; the maze worse on two seeds of
  three), too small for what the block adds.

## Scaling

- **The Lobe leads at 0.1M, 0.9M and 12.9M, and the lead is a head start** (benchmarks.md). Reset over
  the conv transformer 0.118, 0.031 and 0.023; carried over RWKV-7 0.282, 0.186 and 0.105. Along the
  curves the carried lead over RWKV-7 is 0.36-0.53 at steps 100-250 at every size and shrinks through
  training, faster the larger the model. At four times the steps the sequential block still leads by
  0.009 at 12.9M. The Lobe gains least from extra steps (0.9M: 0.090 against the conv transformer's
  0.102 and RWKV-7's 0.129).
- **Where the lead is.** By position in a 256-byte window the conv transformer leads in the first 8
  bytes (mostly the training windows': 1,024-byte windows put 0.8% of the Lobe's tokens there, 256
  put 3.1%) and the Lobe after, by more the later; size and steps erode it alike, about 0.012 at
  every position past 8.
- **Where the loss is**, against the 12.9M Lobe at 10,000 steps as an oracle (1.427). The 0.9M Lobe's
  KL from it is 0.349 bits a byte at 2,500 steps and 0.257 at 10,000 (the conv transformer 0.389 and
  0.295). Half the bytes follow a context no corpus n-gram decides (no order to 24 seen twice in
  training with one next byte on 0.9 of its occurrences) and hold 63% of the excess; the 21% an
  order of 4 or less decides hold 7.5%. Within a word the excess is 0.33 at the first two letters and
  0.39-0.41 at letters 5-7. The Lobe's lead over the transformer grows with the order that decides a
  byte (0.003 at orders 1-2, 0.045-0.073 at 8-16). The lead's erosion with steps is in the loss (0.036
  to 0.024), not in the KL (0.039 to 0.037), since an oracle that is a Lobe credits agreement with
  its errors; 42% of the erosion is markup, where the transformer's loss reaches the Lobe's. The 0.9M
  model is short of size, not steps: 2,500 steps on the oracle's distribution leave it at 1.672,
  0.051 above its own 10,000 on labels.

## Other text

- **Code: the lead is largest where state is the task** (`--data code`, each validation file read
  whole; an outside review's row). At 0.9M the Lobe reads 0.887 against the conv transformer's 1.013,
  RWKV-7's 1.160 and Gated DeltaNet's 1.268; at 12.9M 0.774 against 0.855. The lead over the
  transformer grows through a file, 0.05 at 256-1k bytes and 0.13-0.14 past 8k: the transformer is
  flat from 1k on, the Lobe falls to 8k-16k. It is the memories binding a file's names. Emptied
  every 1,024 bytes they cost 0.156, the latch 0.012. Identifiers last seen 512 to 16k bytes back are
  16.5% of bytes and hold 60% of the lead (last seen 1k-4k back: 1.09 bits a byte against 1.67). The
  Lobe leads on every one of the 288 files of 8k or more, median 0.112. Carried state alone does not
  give it: RWKV-7 and Gated DeltaNet trail the windowed transformer.
- **On code the memory's horizon is its capacity.** A recurring name's bytes read 0.60, 0.85, 1.09,
  1.46 and 1.77 when last seen within 512, 1k, 4k and 16k bytes and beyond (a new name: 1.83). Four
  times the addresses (`f4096+pk64`, 1% more parameters) read 0.864 from 0.887, the gain on names
  last seen 1k-16k back (0.10-0.11 a byte) and growing through the file (0.031 past 32k); the same
  rows split at serving time without training (`grown`) give 0.874. At 12.9M, where the memories
  emptied cost 0.130, the latch 0.016, and names 512 to 16k back hold 72% of the lead (within 512 the
  transformer ties), four times the addresses read 0.755 and sixteen memories 0.753 from 0.774. On
  enwik8 both are flat or lose at equal time: addresses pay where a document reuses its own names.
- **TinyStories** (12.9M, equal time): the Lobe 0.588 (0.554 carried) against the conv transformer's
  0.609. The lead is the memories': without them the Lobe reads 0.612. Their worth grows with
  context (trained without them costs 0.003 in a window's first 16 bytes and 0.031 at 512-1,024),
  while the lead over the transformer is flat because two slopes cancel: without memories the Lobe
  predicts 0.02 better from a few bytes, and past 512 bytes attention's recall puts it 0.010 behind,
  which the memories more than return.
- **Learning after training.** A validation passage read again after 1,024 bytes of other passages
  reads 1.570 against 1.724 the first time, no gradient. Learning after training has to be trained:
  a model trained with its memory reset degrades when read with it carried.
- **What test-time training learns is the text it reads, kept.** Score-first steps on the 10,000-step
  models, carried, 16 streams, each part at its best of four rates. On the validation megabyte they
  gain 0.0067 at 0.9M and 0.0078 at 12.9M, by quarter of a stream 0.0034, 0.0071, 0.0090 and 0.0105
  (12.9M); on the 8M bytes after it 0.0122 and 0.0149, 0.018-0.021 in the last quarter. Weights
  frozen halfway keep 0.011-0.0125 over the 250k bytes that follow (0.0139 in the eighth before),
  where the fast memory is a window of 1-2k bytes; the same steps on training text gain nothing
  (+0.0011), so it is knowledge of the text read, not more training. It is one thing reachable
  through many parts, and it sits below the top: on the megabyte at 12.9M the latch's maps alone
  (16% of the values) gain 0.0069, layers 0-1 alone 0.0068, the slow output maps 0.0060, the
  embedding 0.0031, while parts that need no backward below the top layer gain a third (the top slow
  output map 0.0022 at both sizes, the head 0.0013, the whole top layer 0.0037). With the memories'
  maps frozen it gains as much (0.0077); they alone gain 0.0011.
- **Parameter golf** (FineWeb, 16 MB artifact, 10 minutes on the 5080; benchmarks.md), each step of
  the climb from 1.4201 on bytes to 1.3091:
  - *Tokens, not bytes.* Per byte read the inputs learn alike (sp4096 at 81.6M bytes 1.592, sp1024 at
    79.8M 1.593), so a vocabulary's gain is the bytes a step reads: sp1024 1.3641, sp4096 1.3491,
    sp8192 1.3160, the last more than its read rate gives (hypothesis: a window's 1,024 tokens span
    3.8 KB, not 3.4, or the embedding holds what the slow code would; the check is sp8192 at
    920-token windows). `vocabulary` builds any size lossless on the decoded bytes.
  - *Rate.* 6e-3 is the edge of stability, not of convergence (1.3415 against 3e-3's 1.3491; 9e-3
    diverges at step 1,500-2,000). Decayed linearly to 0 in place of a cosine to 2%: 1.3236 from
    1.3267.
  - *The step, 47.9 to 35.7 ms* (below, Speed): the curve at equal steps is unchanged, so the gain is
    the steps, 1.3415 to 1.3267.
  - *Score-first test-time training*: each chunk, once scored, trains the weights a step. 0.0055-0.0069
    over the set, flat in its rate from 3e-5 to 3e-4. Not a few fast parameters: Muon's matrices alone
    gain more than both groups on an 8M prefix and less over the set.
  - *Each document from a fresh state* (`documents`): 1.2305 against 1.2403 carried on the hour model,
    better at every position. State within a document is worth keeping; state from earlier documents
    costs every position of the next, and the delta rule has no erase to wire a document's start
    into, so it is the evaluation's. Found by direct weight edits: the only knobs not at their
    optimum were the memories' read gains.
  - *Packing.* Rounding costs nothing at 8 bits, 0.0015 at 6, 0.0065 at 5; by group the input
    embedding's rounding costs least (0.0001 at 6 bits against the slow code's 0.0012), so `pack`
    drops it two bits first.
  - *What the parts hold there*: every memory read zeroed costs 0.122 carried, every latch read 0.700.

## Other domains

- **MNIST** as 49 patches (benchmarks.md): the causal Lobe reads 0.9851-0.9884 against a
  bidirectional transformer's 0.9805-0.9813. The unnormalized slow code is most of the gain over the
  earlier layer (0.963): images are read through magnitudes.
- **Agents**: the water maze's hidden goal, 8.2-11.6 goals an episode against an LSTM's 5.4-5.6 and a
  transformer's 5.0. The latch holds where the goal was; without its own output map and the fast
  read's gate 7.88-8.94.
- **The text memory's structure carries over, not its size.** Four product-keyed memories of 256 x 8
  in place of one of 128 x 64 (equal state): MNIST 0.9866-0.9883 (better on each seed), the maze
  9.40-14.50 (better on two of three). Twice the values gain nothing in either.

## Training time

- **Circuits at step 0.** Induction (predict), integration (the latch), counting (rings) and
  retrieval (recall) are in the layer before training: carried, the Lobe leads at step 100 (2.572
  against the transformer's 3.151, both tuned).
- **The step is shorter than the transformer's in fp32**: replayed as one CUDA graph, 7.78 ms against
  the conv transformer's 9.07 at 0.9M and 51.3 against 54.8 at 12.9M. In bf16 (`--amp`, from d 512;
  codes, solve, scans and turns kept fp32) the Lobe reads fp32's loss at every evaluation at 39.3 ms,
  but the transformer gains more (35.3 ms): its step is all bf16 products and attention.
- **Weight averaging permits a larger rate** (`+lookahead`, Lookahead: one slow copy, both replaced
  by their midpoint every five steps, rate 0.048). Paired mean gains 0.0021 reset and 0.0020
  carried on seeds 0-2; on held-out bytes, seeds 3-5, every pair improves (1.6645/1.4653 against
  1.6671/1.4674); 12.9M 1.5507/1.3703 against 1.5534/1.3728; nothing at 0.1M. The checked effect is
  stability at the larger rate, which diverges without averaging. An option, not the default.
- **What the slow compartment does**: it completes words. A learned router that skips it on a share
  of tokens skips spaces, markup and newlines (78-100% of them) and keeps letters (94-96%); 74% of the
  loss from running it only at word starts is at a word's later letters.

## Structure

`lobe/structure.py`: exact answers on what training never showed, d 64, 2 layers, against a
transformer, a nearest-neighbour memory and an associative memory given the same examples. Tables:
benchmarks.md.

- **The trained Lobe is not a lookup.** Held-out (operator, symbol) pairs: 0.85-0.86 against the
  transformer's 0.42 (0.63 with more parameters) and both lookups' 0.00.
- **It composes a map written in context with itself**, on symbols it never saw: rename's two hops
  0.62-0.63 against the transformer's 0.20 and lookup's 0.17. At write time: two hops are right on
  0.95-0.97 of queries when g(a)'s own pair precedes a's and at chance when it follows. When (a, b)
  arrives layer 0 reads b -> g(b) and layer 1 binds a -> g(g(a)); with layer 0's read zeroed at the
  pairs two hops read 0.04.
- **Composition at the query, by a straight-through code** (`st01`: layer 1's code forward its top 8,
  backward the code over every unit). Two hops 0.959-0.966 on 5 seeds of 6, the order of the pairs no
  longer mattering; each reads 0.02-0.07 with layer 0's read zeroed at the queries. What opens it is
  a gradient toward an address the code did not select, and it must reach the stream. For in-context
  composition only (failures.md: on text it diverges).
- **Writes steered onto less-used units** (`forget`: the write vector divides the key by each unit's
  use count, forgotten at 1% a step): two hops 0.62-0.63 against 0.57-0.60 without, and in-capacity
  recall. Neutral on text.
- **Recall follows the address count.** The fixed state holds one to two pairs a fast unit: at 1,024
  pairs (trained at 256) N_f 1,024 recalls 0.989 with a sixth of the values a transformer's cache
  would hold. The transformer learns recall at 16 pairs and at 64 at no rate tried: an optimization
  limit, where the Lobe's predict compartment is recall from step 0.
- **Rings snapped to a finite group count exactly at any length** (quaternion rings in the binary
  icosahedral group 2I, straight-through): parity, mod 5 and S3 at 1.00 at 16 times the training
  length on every seed, where the transformer is at chance. Each step is a group element, so every
  product is one, and the readout sees finitely many states.
- **Affine registers over F_p count modulo any prime** (`aregs`: each step one of the p^2 maps s -> a s
  + b, composed as integer pairs, the backward a gather): mod 7 exact at 1,024, which 2I cannot hold
  (no element of order 7). One bank over F_3, F_5 and F_7 holds parity, mod 5, S3 and mod 7 on 6
  seeds of 6 once its reads start at 0.01 (`aff357`): read from the start, registers that cannot hold
  the count give the network an inexact fit to the training length (mod 7 on 4 seeds of 6); started
  quiet, the counting bank's read weights grow to 4.4-9.7 while the others stay at 0.6-2.7. As pairs
  it is 5.7 times faster than as matrices and identical to 1e-15. Composite moduli through two
  primes: mod 6 and mod 15 exact.
- **The output as an exact mixture over a chain** (`chain2b`: a 2-state chain on the output, p(y) =
  sum_s beta_s p(y | s), restarted by the stream). Increment at 32 bits 0.447 against 0.348 (6 seeds,
  better on 5), held-out rules 0.401 against 0.359, rename's two hops better on every seed. Both the
  chain and the exact mixture are needed: read at its mean state it gains less than half, the
  mixture without the chain nothing. Its gain is the query's tail. For rules only.
- **Boolean registers** (`bregs`: keep, flip, clear or set a step) lift held-out rules to 0.63-0.70 /
  0.38-0.42 at 8 / 32 bits from 0.57-0.60 / 0.33-0.38, and cost increment (0.23-0.28 at 32 bits).

## Speed

Step times against the other architectures: benchmarks.md. What made the step what it is:

- **The training step replayed as one CUDA graph** (`tasks.Graphed`): 13.13 ms eager to 7.78. Eager,
  the Lobe's step is bound by launching its many small kernels (4.4 ms to enqueue the forward and
  7.0 the backward against 7.4 of GPU work), the transformer's by the GPU. The same capture serves a
  recurrent step (`tasks.Actor`): an agent's step 0.188 ms against 2.36, text decoded a byte a call
  0.27 ms against 4.2, bit for bit.
- **The sparse delta rule 16 steps at a time** (`kernels.sparse_delta`). Within a chunk, (I +
  diag(beta) A) delta = diag(beta) (u - K F) with A_tj = k_t . h_j from the codes' index matches;
  between chunks a gather and a scatter of the rows the chunk selects. The step kernel it replaced
  took one dependent L2 round trip a step: latency, not arithmetic. 1.55 ms to 0.73 for the two
  memory layers, agreeing with a float64 recurrence to 1e-5. Its cost is independent of the address
  count, and F is updated in place, int8 rows too.
- **Fused kernels**: the product-keyed code (each side's top 8, the top 8 of their 64 sums; 0.09 ms
  where three `torch.topk` sorts took 0.65), the squared rectifier, top k for any N (0.122 ms
  against `torch.topk`'s 0.456), the sequential block's add and LayerNorm (`mixed`: 6.9% of the step
  to 2.8%), the quaternion prefix product (0.36 ms against 13.65 as doubling steps), affine registers
  as integer pairs (2.58 ms against 14.79 as matrices). GPU time 11.06 ms to 7.40.
- **bf16 from d 512**: the dense squared slow code as one GEMM-with-epilogue each way
  (`kernels.squared`), 33.55 ms forward and backward against 45.70 in fp32, the same loss at every
  evaluation. Then on FineWeb 47.9 ms to 35.7: Muon's Newton-Schulz in bf16, the embedding's backward
  a sorted segment sum, the cross-entropy one kernel from bf16 logits, a layer's input cast once,
  the convolution channels-last, the latch's gates one kernel.
- **Runs repeat to the bit.** The kernel's atomic adds go in rank rounds (each row takes its adds in
  step order), the embedding's backward is deterministic, Muon's Newton-Schulz compiles static. The
  rounds cost the kernels 14-18% and the step nothing. Before, repeats of a seed differed as much as
  seeds do.
- **Use counts by events**: decay applied only when a unit is touched, O(B N_f + B T k) scratch in
  place of O(B T N_f): 0.159 ms against 6.00 and 5 MiB against 1,152 at 128 x 768 x 1,024.
- **Muon's step one CUDA graph** on same-shape batches: 0.61 ms against 1.96.
