# Architecture

How the Lobe works now. Its numbers against other architectures: [benchmarks.md](benchmarks.md).
Why each part is here: [successes.md](successes.md). What was tried instead:
[failures.md](failures.md). What is next: [to-do.md](to-do.md).

## The bar

One learning unit built from the fly's circuits that reads raw bits; serves a text generator, an
image classifier and a reinforcement-learned game agent; scales; generalizes by structure rather
than by lookup; keeps learning after training; and reaches a given quality in less training time
than a transformer at every size of a declared range (0.1M, 1M, 10M and one 100M run). Baselines are
tuned independently at an equal trial count: a byte-level transformer given the Lobe's convolution
(`transformer-c4`), the immediate control, and Gated DeltaNet and RWKV-7, the nearest relatives.
Time to quality, bytes to quality and peak memory are reported separately. The claim fails if the
transformer reaches a target first at any size.

## The layer

The fly has two learning systems. The mushroom body binds what it senses to outcomes: a sparse
Kenyon-cell code addresses output synapses that dopamine writes in one shot. The central complex
computes: heading is a bump's phase on a ring that angular velocity rotates. A Lobe layer is both,
around two learned codes. On the residual stream h (B, T, d), with x = LN(h) plus a causal width-4
depthwise convolution:

    f_t = normalize(top-8(product key of W_f x_t))  fast code: 1,024 addresses, 8 active, a memory
    F_t = F_{t-1} + delta_t f_{t-1}^T               a fast memory, written in context
      delta_t = beta_t (u_t - F_{t-1} f_{t-1}),  u_t = W_u x_t,  beta_t = sigmoid(w_b . x_t)
      r_t = F_t f_t                                 its read: what followed contexts like this one
    l_t = (1 - g_t) l_{t-1} + g_t u_t               the latch, g_t = sigmoid(W_g x_t), a gate a value
    m_t = W_m (o_t agree(r_t)) + W_l (o'_t l_t),    (o_t, o'_t) = sigmoid(W_o x_t)
    x'_t = LN'(h_t + m_t) + (x_t - LN(h_t))         the slow code reads what the layer retrieved
    s_t = W_s relu(W_e x'_t)^2                      slow compartment, learned by backprop
    h <- h + m_t + s_t

- **Fast memories** (the mushroom body's compartments). A delta-rule write at beta 1 makes the read
  exact for its key. Each memory layer holds four independent memories of 1,024 addresses x 16
  values, each with its own key, values and write rate. A key is product-keyed: unit (i, j) of a 32 x
  32 grid scores a_i + b_j, both sides scored from one shared rank-16 projection of x, and the top 8
  are found without forming the grid. Each memory's read is gated by its agreement with the others
  (`agree`: times 2 sigmoid(w cos + b)). Memories sit in the upper two layers of four.
- **Latch**: a gated integrator a value dimension with its own output map and read gate, in every
  layer; what training built for itself out of the first memory. Time constants start log-uniform
  over 1 to 256 steps.
- **Slow compartment**: the layer's learned function, a dense squared code (relu(W_e x)^2,
  unnormalized) that runs last and reads the stream with the memories' and latch's outputs added
  (the sequential block, `seq`).
- **Rings and registers**, for domains that count (text runs without them): quaternion rings turned
  by the input and snapped to the binary icosahedral group, Q_t = Q_{t-1} snap(exp(W_w x_t)); Boolean
  registers (keep, flip, clear, set); affine registers over F_p, each step one of the maps s -> a s +
  b composed as integer pairs. All are exact at any length, and their reads start at 0.01.
- **Carried state**: F, the last code, the latch and the convolution's last three inputs carry
  across calls, documents and episodes; one call over 512 bytes equals two of 256. F can be carried
  in int8, and its addresses can be multiplied at serving time (`grown`: every unit splits in two,
  children inheriting the parent's row).
- **Cost** a token: about 8 d^2 for the slow compartment, 2 d N_f for the fast code, 4 d^2 for
  projections and gates and 3 k d for the fast state, constant in context; a transformer block costs
  12 d^2 + 2 T d. Decoding, a memory reads and writes only the 8 rows its key selects.

| Part | In the fly | What it is for |
|---|---|---|
| Top-k code | Kenyon cells, APL | addresses: a write touches k of N rows |
| Fast and slow codes | gamma and alpha-beta Kenyon cells | private short-term memory, shared long-term memory |
| Slow compartment | synapses learned over a lifetime | the layer's learned function |
| Fast memories | compartments dopamine writes in one shot | learning in context and after training |
| beta, u | the dopamine neuron's teaching signal | when and what to write |
| Rings | EPG ring, PEN rotation | counts, positions, frames |
| Latch | none claimed | what training built from an always-active unit |

## Models

A learner is named by its flags (`tasks.FLAGS`). The text candidate, four layers:

    lobe-predict+f1024+pk32+fdv64+fh4+pkr16+fk8+r0+raw+uniform+latch+h2+b16+n500+square+kall+carry+agree+seq

| flags | meaning |
|---|---|
| `predict` | one fast compartment, keyed by the last code |
| `f1024+pk32+fk8` | 1,024 addresses a memory as a 32 x 32 product key, 8 active |
| `fh4+fdv64+pkr16` | four memories, 64 value dimensions between them, keys through a shared rank-16 projection |
| `h2` | memories from layer 2 up; the lower layers are latch and slow code alone |
| `n500+square+kall+raw` | the slow code 500 wide, dense, squared, unnormalized |
| `latch`, `agree`, `seq` | the latch, the read gate across memories, the sequential block |
| `r0+uniform+b16` | no rings, no use counts, 16-bit selection |
| `carry` | also evaluated with its state carried |

| size | d | changes | rate | step |
|---|---|---|---|---|
| 0.1M | 40 | the parallel block | 4.8e-2 | 16 x 1,024 bytes |
| 0.9M | 128 | as above | 1.2e-2 | 16 x 1,024 |
| 12.9M | 512 | `n2264` | 6e-3 on enwik8, 3e-3 on TinyStories | 16 x 1,024, bf16 (`--amp`) |

Addresses are a budget set by how far back a document reuses what it said: 1,024 a memory on
enwik8, where more is flat; four times that (`f4096+pk64`) on code, or the trained rows split at
serving time (`grown`).

Other domains run the same layer at d 64 with the parallel block: MNIST as 49 patches through 4
layers, memories in every layer (best with four product-keyed memories of 256 x 8); agents through 2
layers with the sparse rectified slow code, one step a call on the carried state. The structure
tests' `lobe2` is 2 layers with predict and recall compartments, a slow code of 192 and a fast code
of 128, 16 phase rings and use counts forgotten at 1% a step (`forget`), trained by AdamW; its
variants are `lobe2-norings`, `lobe2-icos` (16 quaternion rings in 2I), `+aff357` (affine registers
over F_3, F_5 and F_7), `+breg16` (Boolean registers), `+chain2b` (the output an exact mixture over a
2-state chain) and `+st01` (layer 1's code straight-through). The Brood War agent is BroodWarBot's
`rl/lobe`: per race four modules, each two Lobe layers over a match's ticks.

## Training and evaluation

- **Optimizers**: Muon (Nesterov 0.95, five Newton-Schulz steps in bf16, its update scaled to
  AdamW's RMS) on the hidden matrices, fused AdamW on the rest, one rate, weight decay 0.05, 100
  steps of warmup then a cosine (or `--decay linear`). `+lookahead` averages five fast steps with
  their starting weights and permits rate 0.048.
- **A step** is fresh random windows with no state carried between steps (`--chunks 1`), replayed as
  one CUDA graph (`Graphed`). Runs repeat to the bit.
- **Evaluation**: reset (independent 256-byte windows), carried (`contiguous`: the state kept
  through the validation set) or each document from a fresh state (`documents`; a learner with no
  state slides half a window at a time); `ttt` trains the
  weights a step on each chunk once it is scored. `pack` rounds a model into a byte budget.
- **Serving**: a byte a call on the carried state, the step one captured graph (`Actor`, `tell`,
  `serve`); `--cpu` without a GPU.

## Code

| File | Holds |
|---|---|
| `lobe/layer.py` | The Lobe layer and its options (`agree`, `seq` with its fused add and LayerNorm `mixed`, `st`, `split` for serving-time growth, `aregs` through `Affine`, `groups`: G independent layers as one, their weights stacked); `Net`, options given a layer each as lists; the output chain (`Chain`); the comparators on the same residual interface: transformer (`c4`: with the Lobe's convolution), Transformer-XL (`xl256`), Gated DeltaNet (`gdn`), RWKV-7 (`rwkv7`) and Sparse Delta Memory (`sdm`) on the chunked solver `dplr`, LSTM |
| `lobe/kernels.py` | The GPU kernels: top k, the product-keyed code, the squared rectifier, the fused bf16 slow compartment (`squared`), event-based use counts, the chunked sparse delta rule (in place, int8 rows too, deterministic), the linear scan, the quaternion prefix product, the cross-entropy. Each falls back to plain torch off the GPU or in float64 |
| `lobe/tasks.py` | Flags; Muon and AdamW; the text, persistence, image and agent runs; graphed steps (`Graphed`, `GraphedCarry`) and captured recurrent steps (`Actor`); FineWeb as bytes or SentencePiece tokens (`fineweb`, `vocabulary`) and Python sources (`code`), scoring (`per_byte`, `documents`, `contiguous`, `score`) and packing (`pack`); checkpoints named by a run's arguments; stories (`tell`, `write`, `serve` with `lobe/story.html`) |
| `lobe/structure.py` | The structure tests: combine, rename, recall, increment, tracking (`parity`, `mod5`, `s3`, `mod7`), nesting (`nest`) |

`layer.py` imports `kernels.py`; `tasks.py` and `structure.py` import `layer.py`. Data and
checkpoints are in `data/` (CLAUDE.md).

## Relatives

Linear attention is a fast memory's dense corner: dense keys, every token written without
correction, the state dropped at the window's edge (Schlag 2021); softmax attention approximates a
sparse distributed memory (Bricken and Pehlevan 2021). DeltaNet and Gated DeltaNet correct each
write with a dense key and a scalar rate; RWKV-7 adds a vector-valued rate. Sparse Delta Memory
(Cabannes 2026) is the nearest: Gated DeltaNet with sparse reads and writes to a large explicit
memory. Memory layers and PEER retrieve from millions of product-key slots learned offline (Berges
2024; He 2024); test-time training and Titans take a gradient step a token or chunk, where a write
here is closed-form. Linear recurrences with only positive eigenvalues cannot count parity (Grazzi
2024); the rings and registers rotate. The latch is a diagonal gated recurrence, the family of
Mamba, GLA and HGRN.

## Sources

Green et al. 2017, Nature 546:101. Lyu, Abbott and Maimon 2022, Nature 601:92. Lu et al. 2022,
Nature 601:98. Zars et al. 2000, Science 288:672. Isabel, Pascual and Preat 2004, Science
304:1024. Aso et al. 2014, eLife 3:e04577. Nagel and Wilson 2011, Nat. Neurosci. 14:208. Schlag,
Irie and Schmidhuber 2021, arXiv:2102.11174. Bricken and Pehlevan 2021, arXiv:2111.05498. Yang
et al. 2024, DeltaNet, arXiv:2406.06484. Yang, Kautz and Hatamizadeh 2025, Gated DeltaNet,
arXiv:2412.06464. Gated DeltaNet-2, arXiv:2605.22791. Peng et al. 2025, RWKV-7, arXiv:2503.14456.
Flash-linear-attention, github.com/fla-org/flash-linear-attention. Lample et al. 2019, product
keys, arXiv:1907.05242. Berges et al. 2024, memory layers at scale, arXiv:2412.09764. He 2024,
PEER, arXiv:2407.04153. Sun et al. 2024, TTT, arXiv:2407.04620. Behrouz et al. 2025, Titans,
arXiv:2501.00663. Grazzi et al. 2024, arXiv:2411.12537. Dai et al. 2019, Transformer-XL,
arXiv:1901.02860. Martens and Grosse 2015, K-FAC, arXiv:1503.05671. Pagnoni et al. 2024, BLT,
arXiv:2412.09871. Hwang, Wang and Gu 2025, H-Net, arXiv:2507.07955. Geva et al. 2021,
arXiv:2012.14913. Jaderberg et al. 2017, synthetic gradients, arXiv:1608.05343. Zeng et al. 2019,
OWM, Nat. Mach. Intell. 1:364. Mahoney, enwik8, mattmahoney.net/dc/textdata. Cabannes et al. 2026,
Sparse Delta Memory, arXiv:2607.07386. Siems et al. 2025, DeltaProduct, arXiv:2502.10297. Lufkin
et al. 2026, hierarchical sparse attention, arXiv:2610.42112. So et al. 2021, Primer,
arXiv:2109.08668. Zhang et al. 2019, Lookahead, arXiv:1907.08610. Jordan et al. 2024, Muon,
github.com/KellerJordan/Muon. Gülbahar et al. 2026, Noise, github.com/qlabs-eng/noise.
