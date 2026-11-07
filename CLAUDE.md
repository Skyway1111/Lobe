# Lobe

Goal and runs: [README.md](README.md). The bar, the layer, its measurements and build order:
[design.md](design.md). Where code lives: [architecture.md](architecture.md). Speed:
[benchmarks.md](benchmarks.md).

## Working rules

- A measurement goes in design.md (speed in benchmarks.md), replacing what it supersedes. History
  lives in git.
- Every part, width and number is on trial for size and speed: before a choice is kept, ask why
  it cannot be smaller or faster (a width halved, a precision lowered, a part removed, a step
  fused) and run the cheapest test that answers. A choice not yet tried stays listed as untried
  in design.md's trials.
- Ad hoc scripts go outside the repository.

## Environment

Windows, 16 cores, 32 GB RAM, RTX 5080 16 GB. Python 3.14 at
`C:/Users/skywa/AppData/Local/Python/pythoncore-3.14-64/python.exe`; torch 2.11 cu128, Triton
3.6. `data/` is ignored by Git.
