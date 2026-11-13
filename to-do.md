# To do

Upcoming experiments and changes. A result moves to [successes.md](successes.md) or
[failures.md](failures.md) with its mechanism, a comparison against other architectures to
[benchmarks.md](benchmarks.md), and the item leaves this file.

## Next, in order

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

## Stages not finished

- **Bits** (not started). Signed bits in, one a step, through an affine map: no vocabulary table, no
  assumed frame. A narrow causal layer reads every bit and predicts the next; boundaries learned
  under a compute budget close chunks, and the deep stack steps once a chunk, its output reaching
  every later bit (H-Net's routing, BLT's entropy patches). Cost a bit is C_local + C_deep / E[chunk
  length], so the saving is measured, not guaranteed. Scored as total bits per byte, two ways: the
  whole system against a byte-level transformer, and the Lobe swapped for a transformer block inside
  the same front end.
- **Scaling**: the 100M point; RWKV-7 at more steps.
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
- **Teachers in place of backprop after training**: the slow compartment keeps learning online from
  a local error. The identity path, measured as a trainer from scratch, is its candidate error. A
  logit-domain compartment keyed by the memories' codes is measured (failures.md): it matches
  test-time training at 0.9M and gives a third of it at 12.9M. Two thirds of test-time training's
  gain needs a backward below the top layer (successes.md), so a local error has to reach the latch
  and layers 0-1 to match it.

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

## Untried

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

## Checks owed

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
- The backward-free compartment's gain with the model's own memory reads zeroed.
