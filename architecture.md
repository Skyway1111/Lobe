# Architecture

The layer's equations: [design.md](design.md) section 1.

| To change | Edit |
|---|---|
| The Lobe layer (its memories' read gate `agree`, serving-time growth `split`, affine registers over F_p `aregs`, run as integer pairs with a gather backward, `Affine`; the sequential block `seq`, its residual add and LayerNorm one compiled kernel each way, `mixed`; the fast code straight-through, `st`; options given a layer each as lists, `Net`; constant tables cached on the device for capture, `on`) and its comparators: transformer (`c4`: with the Lobe's convolution), Transformer-XL (`xl256`), Gated DeltaNet (`gdn`), RWKV-7 (`rwkv7`) and Sparse Delta Memory (`sdm`) on the chunked diagonal-plus-low-rank solver `dplr`, LSTM; the byte embedding's deterministic backward; the output as an exact mixture over a 2-state chain the stream moves (`Chain`, `Net`'s `chain`) | `lobe/layer.py` |
| The GPU kernels: top k and the k-th value, the product-keyed code, the squared rectifier (fp32 or bf16), the dense squared slow compartment in bf16 as one GEMM-with-epilogue each way (`squared`), event-based use counts, the chunked sparse delta rule (in place, int8 rows too; deterministic, its adds in rank rounds), the linear scan, the quaternion prefix product | `lobe/kernels.py` |
| A learner's flags (`FLAGS`); the optimizers (Muon on the hidden matrices, its step one CUDA graph; fused AdamW on the rest; optional text `lookahead`, a slow weight copy averaged every five steps); the text, persistence, image and agent runs, including graphed training steps (`Graphed`; `GraphedCarry` with state carried between them) and captured recurrent steps (`Actor`: an agent's, or text decoded a byte a call); parameter golf's FineWeb as bytes or SentencePiece tokens (`fineweb`; the challenge's sp1024, or any size built lossless on its bytes, `vocabulary`), scored in the bytes its metric counts (`weights`, `per_byte`), its artifact rounded to fit the cap (`pack`); equal-time runs (`--minutes`); a run's checkpoint by its arguments (`checkpoint`, `load`); stories decoded from a prompt (`tell`) to the terminal (`write`) or a local page (`serve`, its page `lobe/story.html`), `--cpu` for a machine without a GPU | `lobe/tasks.py` |
| The structure tests (design.md section 8) | `lobe/structure.py` |

`layer.py` imports `kernels.py`; `tasks.py` and `structure.py` import `layer.py`. Each kernel falls
back to plain torch off the GPU or in float64 (the delta rule to `layer.chunked`). Data and checkpoints are in `data/` (README.md).
