# Lobe

One learning unit from raw bits: a layer built from the fly's mushroom body and central complex
that serves a text generator, an image classifier and a game agent, measured against a transformer
at matched size and training time. It succeeds the raw-bits learner of
[Learn2Fly-Connectome](https://github.com/Skyway1111/Learn2Fly-Connectome) (`learning/general.py`).

The bar, where the layer stands and the build order: [design.md](design.md). The code:
[architecture.md](architecture.md). Speed: [benchmarks.md](benchmarks.md).

## Run

```
python -m lobe.tasks text --data enwik8 lobe-predict+carry transformer
python -m lobe.tasks persist --data enwik8 lobe-predict+carry
python -m lobe.tasks mnist lobe transformer
python -m lobe.tasks maze lobe lstm transformer
python -m lobe.structure [test ...] [--learners ...] [--seeds 3]
```

Run from the repository root. Text and agent runs print their projected minutes after a few steps.

## Data

`data/` is untracked. Text: `enwik8` (Hutter Prize, unzipped) and `shakespeare.txt`. Images:
MNIST's four `*-idx*-ubyte.gz` files. Text runs save `<data>-<learner>.pt` checkpoints there,
which `persist` loads; `data/research-nov7/` holds design.md's raw runs.
