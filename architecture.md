# Architecture

The layer's equations: [design.md](design.md) section 1.

| To change | Edit |
|---|---|
| The Lobe layer and its comparators: transformer (`c4`: with the Lobe's convolution), Transformer-XL (`xl256`), Gated DeltaNet (`gdn`), LSTM | `lobe/layer.py` |
| The GPU kernels: top k and the k-th value, event-based use counts, the sparse delta rule, the linear scan, the quaternion prefix product | `lobe/kernels.py` |
| A learner's flags (`FLAGS`); the optimizers (Muon on the hidden matrices, its step one CUDA graph; fused AdamW on the rest); the text, persistence, image and agent runs, including captured recurrent actor steps | `lobe/tasks.py` |
| The structure tests (design.md section 8) | `lobe/structure.py` |

`layer.py` imports `kernels.py`; `tasks.py` and `structure.py` import `layer.py`. Each kernel falls
back to plain torch off the GPU or in float64. Data and checkpoints are in `data/` (README.md).
