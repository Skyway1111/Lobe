# To do

Upcoming experiments and changes. A result moves to [successes.md](successes.md) or
[failures.md](failures.md) with its mechanism, a comparison against other architectures to
[benchmarks.md](benchmarks.md), and the item leaves this file.

## Next, in order

1. **What the rule costs: the 0.9M candidate three ways**, enwik8, 2,500 steps of 16 x 1,024 bytes
   at rate 1.2e-2, one draw order and one initialization:

       python -m lobe.tasks text --data enwik8 --chunks 1 --batch 16 --T 1024 --lr 0.012 lobe-predict+f1024+pk32+fdv64+fh4+pkr16+fk8+r0+raw+uniform+latch+h2+b16+n500+square+kall+carry+agree+seq lobe-predict+f1024+pk32+fdv64+fh4+pkr16+fk8+r0+raw+uniform+latch+h2+b16+n500+square+kall+carry+agree+seq+identity lobe-predict+f1024+pk32+fdv64+fh4+pkr16+fk8+r0+raw+uniform+latch+h2+b16+n500+square+kall+carry+agree+seq+layerwise

   About a minute each: graphed with its optimizers, a rule's step timed at 0.72 (identity) and 0.81
   (layerwise) of backprop's on this model; the run prints its own at step 100, and each rule the
   probe at every evaluation. Backprop reads 1.714-1.716 / 1.518-1.520 (benchmarks.md). Hypotheses,
   stated before the run:
   - identity costs more than the 0.2 bits measured with exact credit inside each layer (failures.md,
     Without a backward pass): it adds the paths dropped inside the layer and the fixed keys and
     write rates. The check: its stream cosines falling from 0.75, 0.82, 0.88 and 0.94 at layers 0-3
     at initialization (the upper layers start near the identity) toward that run's 0.16, 0.25 and
     0.44, with the loss gap growing as they fall.
   - layerwise's own-depth error is nearer the true error at the lower layers than the top's. The
     check: its stream cosines above identity's at layers 0-1 at the same step; if not, a lower
     layer's true credit is what the layers above read from it, which no readout supplies.
   - A part's cosine far below its block's stream cosine is its own rule's error, not the stream's.
2. **The rule on the conv transformer.** Attention's values exact by the memory's trick (attention
   over the inputs, the read's credit against it), its scores a softmax step, its MLP the
   rectifier's: the two layers under one rule, whether the Lobe fits learning without a backward
   pass better.
3. **Credit through depth.** identity's loss is the upper layers' per-token Jacobian (failures.md).
   Measured by forward replays: a block's output moved along k directions a token, the layers above
   rerun, the loss change less identity's prediction (a control variate): Noise's roots. Priced at
   equal time against identity, k from 4 up.
4. **The keys and the write rates.** Keys by a local rule, each winning unit's rows moved toward the
   input that selected it (competitive learning: the code spread over the inputs), against fixed;
   the write rates by measured credit (4 values a token a layer, the cheapest site to perturb).
5. **Learning after training by the same rule**: `score`'s test-time training by the learner's rule
   on the validation megabyte, carried, against score-first test-time training by backprop (0.0067
   at 0.9M) and the logit compartment (0.0053-0.0068, failures.md). Two thirds of backprop's gain sits
   below the top layer (successes.md, What test-time training learns), so the rule's error has to
   reach the latch and layers 0-1. Then the online form: X carried beside F, so W_uf's credit reaches
   past writes, and the scan's transpose kept forward as a trace. The logit compartment's owed check
   with it: its gain with the model's own memory reads zeroed.
6. **Images and agents by the rule**: the head's error from each task's loss (the last step's class;
   the policy gradient's and the value's), rules.py unchanged below the head. Rings and registers
   then need rules of their own; their snaps and argmaxes take no gradient, which a rule with no
   backward pass does not miss.

## Untried with the rules

- Both errors at once (top plus own depth) a block.
- The memory values' credit at each position (the delta rule's transpose over the chunk, a linear
  map), so the convolution and LN see the memory's share.
- Each rule's own rate; the first run carries backprop's.
- The credit in bf16 at 12.9M.

## Stages not finished

- **Bits** (not started). Signed bits in, one a step, through an affine map: no vocabulary table, no
  assumed frame. A narrow causal layer reads every bit and predicts the next; boundaries learned
  under a compute budget close chunks, and the deep stack steps once a chunk, its output reaching
  every later bit (H-Net's routing, BLT's entropy patches). Cost a bit is C_local + C_deep / E[chunk
  length], so the saving is measured, not guaranteed. Scored as total bits per byte, two ways: the
  whole system against a byte-level transformer, and the Lobe swapped for a transformer block inside
  the same front end.
- **Scaling**: the rule at 12.9M, then 100M.
- **Images**: MNIST from bits; two rings a scan, one turned by a column step and one by a row step;
  CIFAR-10; classes added after training, written by the memories alone, with old classes measured.
- **Agents**: harder memory tasks; a real-time strategy environment (BroodWarBot's game), a frame as
  a set of entity tokens.
- **Exact computation**: mod 35 on the three primes' bank (each residue as an auxiliary target); a
  multiplier of composite order (Z_9 inside F_19's). Nesting (`nest`): an LSTM leads the Lobe (0.98
  against 0.88 at length 1,024), two thirds of the gap at closers that empty the stack. First the
  check that the gap is a missing depth count (depth as an auxiliary target for the affine
  registers). A stack register is exact with its controller set by hand and is not learned, its
  read paying only once every pop is right (failures.md): the open part is a controller whose
  gradient sees a push and its pop together.

## Open problems

- **Context switches.** Spliced unrelated text costs the carried memory 0.087 bits against its own
  reset; resetting the latch and convolution at known boundaries halves it while keeping F. A
  detector that finds the boundaries (the memory's surprise, already in the kernel's registers) is
  the test, rejected if it resets contiguous text.
- **Forgetting.** Persistent memory forgets only by overwrite and the counts' 1% a step: whether that
  holds a long stream's knowledge, or a decay gate is needed (Gated DeltaNet's mechanism).
- **One configuration.** Forgotten counts serve rename and recall and are neutral on text, signed
  keys serve only recall, Boolean registers held-out rules but not increment: which parts each
  domain needs, and a learned choice between them.
- **Recall at scale.** Capacity follows the address count; 100k tokens of distinct facts need
  addresses in the tens of thousands, which the sparse kernel affords. Retrieval precision at 100k
  tokens is unmeasured.
- **Rules from examples.** Increment from two demonstrations reaches half of what they determine,
  its errors a rule misidentified in the first bits. What the output chain's state holds, and the
  first bits, are open.
- **Composition at the query on text.** A straight-through code composes where the memory holds a
  few writes; on text its gradient through unselected rows is noise. A surrogate that sees only the
  rows written in context (a key's past co-occurrence, a recency window) is untried.
- **More compartments** as more value maps and rates over the one code (as predict and recall are),
  not partitions of the code, which divide its capacity.
- **Growth chosen by the task**: a split learned in training in place of random planes, and the
  budget set by a stream's measured repeat horizon.
- **Why the lead narrows.** Not fixed sizes, rates by part or a teacher (failures.md). The asymptote
  is the open question.

## Paused: the backprop reference

Items for the layer trained by backprop, kept for when the reference needs them.

### Next

1. **The head start at more steps.** At four times the steps the sequential block's reset lead holds
   0.009 at 12.9M. Open: RWKV-7 at 12.9M, whose plain-torch solver takes 229 ms a step (38 minutes
   for 10,000 steps), so its chunked solve as a kernel comes first; and whether the lead narrows on
   past four times.
2. **The 100M point**, in bf16, its projection stated before it starts.
3. **Sparse Delta Memory on the sparse kernel** (decay on the written slots added to `sparse_delta`):
   its dense solve costs 383 ms a step at 0.9M and cannot run at 12.9M.

4. **The code row filled in.** RWKV-7 at 12.9M (9.5 minutes of training at 229 ms a step); each
   model's rate tuned on code rather than carried over from enwik8; sixteen memories and four times
   the addresses at equal time; the row at 8k-byte training windows.

### Untried

- Parameter golf: fp8 products (this card runs them at 195-219 TFLOPS against bf16's 90-106),
  a vocabulary past 8,192, stabilizing past rate 6e-3 (at 0.9M on enwik8 the slow code's rate sets
  the edge; there it is unmeasured), quantization-aware training, a larger model in longer runs.
- The slow code's covariance-preconditioned update at scale: only a budgeted approximation
  (diagonal, bounded blocks) fits, and it stays only by beating Adam on the same memory.
- A teacher's distributions stored once for a fixed set of windows, which would make distillation
  free a step.
- Dynamics from moments with bases longer than one symbol.
- A dihedral ring with smaller periods or a learned subgroup.
- A GEMM that gathers its own rows from norms computed upstream, the only form in which
  importance-sampled weight gradients could pay, and only at larger widths.
- Sparse slow reads to cut backward work at large N.

### Checks owed

Each settles a hypothesis stated in failures.md or successes.md:

- int8 state: the read's error against fp32 staying flat along a stream.
- The pair-code addresses over the product key's own two sides.
- The cascade with the convolution's term taken off the memories' input.
- A suffix trained alone with its rate halved on its own steps.
- Importance-sampled gradients under AdamW (is Muon promoting the sampling noise?).
- How much of log |u - F k| a linear map of x explains.
- sp8192 at 920-token windows (is its gain the bytes a window spans?).
- Parameter golf carried over 4 chunks at 4 times the streams.
- Loss by distance in a long carried stream, for 1,024- and 2,048-token training windows.
- The first-write gain on rename and recall with the counts' write vector off.
