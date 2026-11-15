# Lobe
One learning unit from raw bits that learns with no backward pass: built from the fly's mushroom body and central
complex, whose synapses learn from local signals, by one rule in training, in context and after training; generic (can
serve a text generator, an image classifier and a game agent, etc); measured against backprop, the same layer and a
transformer trained by it, at matched size and training time.

How the layer works and learns now, the rule, the bar and the code: [architecture.md](architecture.md).
Its numbers against other architectures: [benchmarks.md](benchmarks.md).
What was tried and kept, and why: [successes.md](successes.md).
What was tried and not kept, and why: [failures.md](failures.md).
Upcoming experiments and changes: [to-do.md](to-do.md).

## Working rules

- Commit straight to `main`, the only branch; no `master`.

- A measurement goes in successes.md or failures.md, replacing what it supersedes; a comparison
  against another architecture also updates benchmarks.md's tables, a change to how the layer works
  architecture.md, and the item it settles leaves to-do.md. History lives in git.
- Every part, width and number is on trial for size and speed: before a choice is kept, ask why
  it cannot be smaller or faster (a width halved, a precision lowered, a part removed, a step
  fused) and run the cheapest test that answers. A choice not yet tried stays listed as untried
  in to-do.md.
- Every result, null or positive, carries its mechanism: why it fails or works, checked by a
  measurement that would have come out otherwise if the reason were wrong (a probe of the trained
  model, an ablation, a statistic of its codes or updates), not a loss alone. A reason not yet
  checked is written as a hypothesis, with the check that would decide it.
- Ad hoc scripts go outside the repository.
- All runs should have a timeout and have an estimated time of 10 minutes or less (unless otherwise specified why it should be longer)
- All runs should have streaming/unbuffered output

## Design rules
- Learning takes no backward pass (architecture.md, The rule): every update comes from the forward pass, the
  readout's error carried by the stream's identity and at most one nonlinear step into each part. Backprop runs only
  as the reference and as the probe (`rules.probe`), never as a learner. A part no error reaches learns by a local
  rule of its own or stays fixed, and architecture.md says which.
- Any solution or additions can NOT degenerate into being a 'lookup table', this approach does NOT scale to large volumes of information.
- All designs must be generic enough to be used in any of the contexts mentioned above in # Lobe.
- Designs must be built around functionality and practicality, if your design improves performance for 2x the cost of serving/training that is NOT a successful design.

## Run

```
python -m lobe.tasks text --data enwik8 lobe-predict+carry transformer
python -m lobe.tasks text --data enwik8 <learner> <learner>+identity <learner>+layerwise   # no backward pass (rules.py)
python -m lobe.tasks text --data fineweb-sp1024 <learner> ...   # parameter golf: whole-set bits a byte, packed artifact
python -m lobe.tasks text --data code <learner> ...             # Python sources: bits a byte, each validation file whole
python -m lobe.tasks persist --data enwik8 lobe-predict+carry
python -m lobe.tasks score --data enwik8 <learner>+identity <its run's arguments> --ttt 0 1e-4   # learning after training, same rule
python -m lobe.tasks mnist lobe transformer
python -m lobe.tasks maze lobe lstm transformer
python -m lobe.tasks serve --data tinystories <learner> <its run's arguments>   # the story page; write: the terminal
python -m lobe.structure [test ...] [--learners ...] [--seeds 3]
```

Run from the repository root. Text and agent runs print their projected minutes after a few steps.

## Data

`data/` is untracked. Text: `enwik8` (Hutter Prize, unzipped), `shakespeare.txt` and TinyStories V2 (`tinystories/train.txt`, `valid.txt`, from huggingface.co/datasets/roneneldan/TinyStories). Parameter golf's FineWeb in `fineweb/`: its sp1024 shards `fineweb_{train,val}_*.bin` and `fineweb_1024_bpe.vocab` (huggingface.co/datasets/willdepueoai/parameter-golf, `datasets/`); `fineweb` decodes them to bytes once; `--data fineweb-sp<V>` builds an sp<V> vocabulary from those bytes on first use (`vocabulary`, needs `sentencepiece`). `code/` is built on first use from this interpreter's Python sources (its standard library and the installed packages in `tasks.PACKAGES`). Images:
MNIST's four `*-idx*-ubyte.gz` files. Text runs save `<data>-<learner>.pt` checkpoints there,
which `persist`, `write` and `serve` load; `data/research-nov7/` and `data/research-constraints/` hold earlier raw runs.


## Environment

Windows, 16 cores, 32 GB RAM, RTX 5080 16 GB. Python 3.14 at
`C:/Users/skywa/AppData/Local/Python/pythoncore-3.14-64/python.exe`; torch 2.11 cu128, Triton
3.6. `data/` is ignored by Git.
