"""The Lobe against its comparators on text, images and game agents (benchmarks.md).

    python -m lobe.tasks text --data enwik8 lobe-predict+carry transformer
    python -m lobe.tasks text --data fineweb-sp1024 lobe-...   # parameter golf
    python -m lobe.tasks text --data code lobe-...             # Python sources, scored a file at a time
    python -m lobe.tasks persist --data enwik8 lobe-predict+carry
    python -m lobe.tasks mnist lobe transformer
    python -m lobe.tasks maze lobe lstm transformer

A learner is a kind and flags, `lobe-predict+carry`: FLAGS name the layer's options, `carry`
trains on consecutive chunks with every state kept, `xl256` is Transformer-XL with that cache,
`identity` and `layerwise` learn with no backward pass (rules.py; without either, backprop).
"""

# ruff: noqa: T201 - the printed lines are the report

from __future__ import annotations

import argparse
import codecs
import gzip
import http.server
import io
import itertools
import lzma
import math
import sysconfig
import time
import urllib.parse
import zlib
from pathlib import Path

import numpy as np
import torch
import torch._inductor.config
import torch.nn.functional as F
from torch.utils._pytree import tree_flatten, tree_map

from lobe import rules
from lobe.kernels import ce
from lobe.layer import Net, cosine, params

DEV = "cuda"
DATA = Path("data")
PACKAGES = ("torch", "sympy", "scipy", "pandas", "sklearn", "numpy", "matplotlib", "networkx", "sqlalchemy", "xarray",
            "numba")  # `code`'s, beside the standard library
AMP = False  # bf16 autocast: projections and products in bf16; codes, solve and turns in fp32


def amp():
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP)


torch.backends.cuda.matmul.allow_tf32 = True
torch._inductor.config.deterministic = True  # one config a compiled reduction, not the fastest timed: runs repeat
torch._dynamo.config.recompile_limit = 64  # a static Newton-Schulz graph a shape, for every model a run trains
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.85)  # past the card, Windows spills into system RAM rather than failing
FLAGS = {
    "nofast": {"modes": ()},
    "predict": {"modes": ("predict",)},
    "norings": {"rings": 0},
    "uniform": {"usage": False},
    "loud": {"quiet": False},
    "beta2": {"beta_max": 2.0},
    "quat": {"rings": 8, "quats": 8},
    "q8": {"quats": 8},
    "r8": {"rings": 8},
    "raw": {"raw": True},
    "square": {"square": True},
    "latch": {"latch": True},
    "bidir": {"bidir": True},
    "nohash": {"hash": False},
    "kall": {"k": 1 << 20},
    "b16": {"bits": 16},
    "h2": {"hash_from": 2},
    "h3": {"hash_from": 3},
    "h1": {"hash_from": 1},
    "h4": {"hash_from": 4},
    "h6": {"hash_from": 6},
    "mean": {"mean": True},
    "forget": {"usage": True, "forget": 0.99},
    "breg16": {"bregs": 16},
    "aff7": {"aregs": {7: 16}},  # affine registers over F_7
    "aff357": {"aregs": {3: 8, 5: 8, 7: 8}},
    "wgate": {"write": True},  # the fast compartment's write rate apart from its erase rate
    "pk16": {"pk": 16},  # the fast code addressed by product keys (with f256)
    "pk32": {"pk": 32},  # (with f1024)
    "pk16x32": {"pk": (16, 32)},  # (with f512)
    "pk32x64": {"pk": (32, 64)},  # (with f2048)
    "pk64": {"pk": 64},  # (with f4096)
    "pk64x128": {"pk": (64, 128)},  # (with f8192)
    "pk128": {"pk": 128},  # (with f16384)
    "int8": {"state_bits": 8},  # F carried in int8 (serving; train in fp32)
    "adamw": {"opt": "adamw"},
    "identity": {"rule": "identity"},  # no backward pass (rules.py): every block the top readout's error
    "layerwise": {"rule": "layerwise"},  # no backward pass: every block its own depth's readout's error
    "lookahead": {"lookahead": True},  # text: average five fast steps with their starting weights
    "agree": {"agree": True},
    "seq": {"seq": True},  # the slow code after the memories and latch: a sequential block
    "chain2b": {"chain": 2, "chain_bits": True},  # output: a 2-state chain's mixture
    "st": {"st": True},  # the fast code straight-through (backward as the code over every unit)
    "st01": {"st": [False, True]},  # straight-through in layer 1 of 2 (the structure tests)
}
FLAGS |= {
    f"n{n}": {"N": n} for n in range(64, 8193, 4)
}  # the slow code's width
FLAGS |= {
    f"f{n}": {"fast_N": n} for n in (128, 256, 512, 1024, 2048, 4096, 8192, 16384)
}  # the compartments' own code (two codes)
FLAGS |= {f"dv{n}": {"dv": n} for n in (16, 32, 64)}  # the width of the stored values
FLAGS |= {f"k{n}": {"k": n} for n in (8, 16)} | {f"fk{n}": {"fast_k": n} for n in (2, 4, 8, 16, 32)}
FLAGS |= {f"heads{n}": {"heads": n} for n in (1, 2, 4, 8)}  # gdn, transformer and sdm heads
FLAGS |= {f"fh{n}": {"fast_heads": n} for n in (2, 4, 8, 16, 32)}  # independent fast memories a layer
FLAGS |= {f"fdv{n}": {"fast_dv": n} for n in (8, 16, 24, 32, 48, 64, 96, 128, 256)}  # F's value width
FLAGS |= {f"pkr{n}": {"pk_rank": n} for n in (2, 4, 8, 16, 32, 64)}  # product keys through a shared projection
FLAGS |= {f"r{n}": {"rings": n} for n in (0, 4)} | {f"c{n}": {"conv": n} for n in (0, 2, 4, 8)}
EVAL = (100, 250, 500, 1000, 1500, 2000, 5000, 10000, 20000, 40000, 80000)


def variant(name):
    """'lobe-predict+carry' -> ('lobe', {'modes': ('predict',)}, True); 'xl256' -> a Block."""
    base, _, flags = name.partition("-")
    kw, carry = {}, False
    for f in filter(None, flags.split("+")):
        if f == "carry":
            carry = True
        else:
            kw |= FLAGS[f]
    if base.startswith("xl"):
        return "transformer", {"mem": int(base[2:])}, True
    return base, kw, carry


# ------------------------------------------------------------------ optimizers
@torch.compile(dynamic=False)  # a static graph a shape: the same kernels whatever was compiled before
def orthogonal(G, m, mu: float):
    """Nesterov momentum, then Newton-Schulz to the nearest semi-orthogonal matrix (Jordan's
    quintic, 5 steps, in bf16) for a batch of wide matrices; the RMS scaled to AdamW's (0.2
    sqrt(width))."""
    m.lerp_(G, 1 - mu)
    X = G.lerp(m, mu)
    X = (X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)).bfloat16()
    for _ in range(5):
        A = X @ X.mT
        X = 3.4445 * X + (-4.7750 * A + 2.0315 * A @ A) @ X
    return X.float() * (0.2 * X.shape[-1] ** 0.5)


class Muon(torch.optim.Optimizer):
    """Muon (Jordan 2024) on 2-D weights: matrices of one shape, the tall ones transposed, step as
    one compiled batch, and from the third call the whole step replays as one CUDA graph (gradients
    zeroed in place, so the graph reads them where they are; the rate a device scalar). Decoupled
    weight decay; the learning rate is AdamW's."""

    def __init__(self, params, lr, weight_decay=0.05, momentum=0.95):
        super().__init__(params, {"lr": lr, "weight_decay": weight_decay, "momentum": momentum})
        same = {}
        for p in self.param_groups[0]["params"]:
            same.setdefault((min(p.shape), max(p.shape)), []).append(p)
        self.batches = [(ps, ps[0].new_zeros(len(ps), *k)) for k, ps in same.items()]
        self.rate, self.graph, self.calls = self.batches[0][1].new_zeros(()), None, 0

    def zero_grad(self, set_to_none=False):
        grads = [p.grad for ps, _ in self.batches for p in ps if p.grad is not None]
        if grads:
            torch._foreach_zero_(grads)

    def update(self):
        g = self.param_groups[0]
        for ps, m in self.batches:
            U = orthogonal(torch.stack([p.grad if p.shape[0] <= p.shape[1] else p.grad.T
                                        for p in ps]), m, g["momentum"]) * self.rate  # fmt: skip
            torch._foreach_mul_(ps, 1 - self.rate * g["weight_decay"])
            torch._foreach_sub_(ps, [u if p.shape[0] <= p.shape[1] else u.T
                                     for p, u in zip(ps, U, strict=True)])  # fmt: skip

    @torch.no_grad()
    def step(self):
        self.rate.fill_(self.param_groups[0]["lr"])
        self.calls += 1
        if self.graph is not None:
            self.graph.replay()
        elif self.calls < 3 or not self.rate.is_cuda:
            self.update()
        else:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.update()
            self.graph.replay()


def optimizers(net, lr, optim="muon", wd=0.05):
    """AdamW on everything ("adamw"), or Muon on the hidden matrices (2-D, both sides 16 or more,
    not the byte embedding or head) and AdamW on the rest; parts a rule leaves fixed (`rules.fix`)
    on neither."""
    learned = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    mats = [p for n, p in learned if optim != "adamw" and p.ndim == 2
            and min(p.shape) >= 16 and not n.startswith(("embed", "head"))]  # fmt: skip
    rest = [p for _, p in learned if all(p is not q for q in mats)]
    adam = torch.optim.AdamW(rest, lr, weight_decay=wd, fused=rest[0].is_cuda)
    return [adam] + ([Muon(mats, lr, weight_decay=wd)] if mats else [])


# ------------------------------------------------------------------ text
class Graphed:
    """A training step's forward and backward (or a rule's forward and credit) replayed as one CUDA
    graph, so a step costs its GPU time and no launches: the batch is copied into a fixed buffer and
    the gradients are the graph's (never set to None; each replay writes them afresh)."""

    def __init__(self, net, x, rule="backprop"):
        self.x = x.clone()
        for p in net.parameters():
            p.grad = None
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # kernels compiled and workspaces sized outside the capture
            for _ in range(2):
                step(net, self.x, None, rule)
        torch.cuda.current_stream().wait_stream(side)
        for p in net.parameters():
            p.grad = None
        torch.cuda.empty_cache()  # the warm-up's blocks, or the capture's private pool doubles them
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            step(net, self.x, None, rule)

    def __call__(self, x):
        self.x.copy_(x)
        self.graph.replay()


class GraphedCarry(Graphed):
    """A carried training step as one CUDA graph: the state between steps lives in fixed buffers
    (zeros start a stream, as an empty state does), read by the captured step and overwritten with
    its new state after the backward."""

    def __init__(self, net, x, rule="backprop"):  # noqa: PLW0231 - the capture differs from Graphed's
        self.x, self.rule = x.clone(), rule
        with torch.no_grad(), amp():
            _, st = net(self.x[:, :-1], [()] * len(net.layers))
        self.st = tree_map(lambda t: torch.zeros_like(t) if isinstance(t, torch.Tensor) else t, st)
        for p in net.parameters():
            p.grad = None
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self.run(net)
        torch.cuda.current_stream().wait_stream(side)
        for p in net.parameters():
            p.grad = None
        torch.cuda.empty_cache()  # the warm-up's blocks, or the capture's private pool doubles them
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.run(net)
        self.reset()

    def run(self, net):
        new = step(net, self.x, self.st, self.rule)
        with torch.no_grad():
            for dst, src in zip(tree_flatten(self.st)[0], tree_flatten(new)[0], strict=True):
                if isinstance(dst, torch.Tensor):
                    dst.copy_(src).detach_()  # a state updated in place leaves the step as its output

    def reset(self):
        for t in tree_flatten(self.st)[0]:
            if isinstance(t, torch.Tensor):
                t.zero_()


def step(net, x, states, rule="backprop"):
    """Forward and backward on a batch of byte windows, or a rule's gradients from the forward alone
    (rules.py); returns the new states."""
    with amp():
        if rule != "backprop":
            return rules.step(net, x, states, rule)
        o, new = net(x[:, :-1], states)
        loss = ce(o.flatten(0, 1), x[:, 1:].flatten())
    loss.backward()
    return new


def stories(path):
    """TinyStories' bytes, each story after a 0 byte (the file's separators dropped)."""
    raw = path.read_bytes().split(b"<|endoftext|>")
    return torch.frombuffer(bytearray(b"".join(b"\0" + s.strip() for s in raw if s.strip())), dtype=torch.uint8)


def code(split):
    """Python sources as bytes, each file after a 0 byte, in path order: this interpreter's standard
    library and those of PACKAGES it has installed; validation is the files whose path's crc32 is 0
    mod 16. Built once (`data/code/<split>.bytes`)."""
    d = DATA / "code"
    if not (d / f"{split}.bytes").exists():
        root, parts = Path(sysconfig.get_paths()["stdlib"]), {"train": [], "valid": []}
        for f in sorted(root.rglob("*.py")):
            rel = f.relative_to(root)
            b = f.read_bytes() if rel.parts[0] != "site-packages" or rel.parts[1] in PACKAGES else b""
            if b.strip() and b"\0" not in b:
                parts["valid" if zlib.crc32(rel.as_posix().encode()) % 16 == 0 else "train"].append(b"\0" + b)
        d.mkdir(exist_ok=True)
        for k, bs in parts.items():
            (d / f"{k}.bytes").write_bytes(b"".join(bs))
    return torch.from_numpy(np.fromfile(d / f"{split}.bytes", np.uint8))


def pieces(vocab):
    """A FineWeb SentencePiece vocabulary's pieces as their bytes, the BOS (id 1) as a 0 byte."""
    p = [ln.split("\t")[0] for ln in (DATA / "fineweb" / f"fineweb_{vocab}_bpe.vocab").open(encoding="utf-8")]
    assert p[4] == "<0x00>" and p[259] == "<0xFF>", "byte pieces at 4-259"
    return [b"", b"\0", b"", b""] + [bytes([i]) for i in range(256)] + [x.replace("\u2581", " ").encode() for x in p[260:]]


def fineweb(split, vocab=0):
    """Parameter golf's FineWeb (`data/fineweb`) as bytes (vocab 0) or SentencePiece ids (int16).
    sp1024 is the challenge's, its shards `fineweb_<split>_*.bin`, from which the bytes are decoded
    once (`<split>.bytes`, each document after a 0 byte for its BOS); other vocabularies are built
    from those bytes (`vocabulary`)."""
    d = DATA / "fineweb"
    shards = sorted(d.glob(f"fineweb_{split}_*.bin"))
    if vocab == 1024:
        return torch.from_numpy(np.concatenate([np.fromfile(f, "<i2", offset=1024) for f in shards]))
    if vocab:
        if not (d / f"sp{vocab}-{split}.bin").exists():
            vocabulary(vocab)
        return torch.from_numpy(np.fromfile(d / f"sp{vocab}-{split}.bin", np.int16))
    out = d / f"{split}.bytes"
    if not out.exists():
        tab = pieces(1024)
        ln = np.array([len(b) for b in tab])
        off, flat = np.cumsum(ln) - ln, np.frombuffer(b"".join(tab), np.uint8)
        with out.open("wb") as f:
            for shard in shards:
                t = np.fromfile(shard, "<u2", offset=1024).astype(np.int64)
                n = ln[t]
                f.write(flat[np.repeat(off[t] - np.cumsum(n) + n, n) + np.arange(n.sum())].tobytes())
    return torch.from_numpy(np.fromfile(out, np.uint8))


def weights(seq, vocab):
    """The bytes each position of a FineWeb sequence stands for as a target, as the challenge counts
    them: a piece's bytes, a document's BOS (token 1, or its 0 byte) none."""
    if not vocab:
        return seq != 0
    ln = torch.tensor([len(b) for b in pieces(vocab)], dtype=torch.uint8)
    ln[1] = 0
    return ln[seq.int()]


def vocabulary(V):
    """An sp<V> BPE (`fineweb_<V>_bpe.model`) trained on FineWeb's first 100,000 training documents'
    bytes, lossless on them (identity normalization, whitespace kept, no dummy prefix), and each
    split encoded with it as int16 ids, a BOS (1) before each document (`sp<V>-<split>.bin`)."""
    import sentencepiece as spm  # only to build a vocabulary

    prefix = DATA / "fineweb" / f"fineweb_{V}_bpe"

    def docs(split):
        b = fineweb(split).numpy()
        cut = np.r_[np.flatnonzero(b == 0), len(b)]
        return (b[i + 1 : j].tobytes().decode() for i, j in zip(cut[:-1], cut[1:], strict=True))

    if not prefix.with_suffix(".model").exists():
        spm.SentencePieceTrainer.train(
            sentence_iterator=itertools.islice(docs("train"), 100_000), model_prefix=str(prefix), model_type="bpe",
            vocab_size=V, character_coverage=0.999, byte_fallback=True, split_digits=True,
            normalization_rule_name="identity", remove_extra_whitespaces=False, add_dummy_prefix=False,
            max_sentence_length=1 << 20, pad_id=0, bos_id=1, eos_id=2, unk_id=3, minloglevel=2)  # fmt: skip
    sp = spm.SentencePieceProcessor(model_file=str(prefix.with_suffix(".model")))
    for split in ("val", "train"):
        with (DATA / "fineweb" / f"sp{V}-{split}.bin").open("wb") as f:
            for batch in itertools.batched(docs(split), 20_000):
                ids = sp.encode(list(batch), num_threads=8)
                f.write(np.concatenate([np.r_[1, x] for x in ids]).astype(np.int16).tobytes())


def corpus(name, train=True):
    """(train, validation, vocabulary, the bytes each validation position stands for as a target,
    None for one each): enwik8's raw bytes split at 90M with the next 1M for validation;
    TinyStories V2, its validation file's first 1M; FineWeb's 50,000 validation documents whole,
    as bytes (`fineweb`) or SentencePiece tokens (`fineweb-sp1024`, the challenge's; `-sp<V>`, any
    `vocabulary`); Python sources, every validation file whole (`code`); or Shakespeare's characters
    split 9:1. Training sequences are on the device in their stored width; FineWeb's only if train."""
    if name == "code":
        return code("train").to(DEV), code("valid").to(DEV), 256, None
    if name.startswith("fineweb"):
        vocab = int(name.partition("-sp")[2] or 0)
        va = fineweb("val", vocab)
        tr = fineweb("train", vocab).to(DEV) if train else None
        return tr, va.to(DEV), vocab or 256, weights(va, vocab).to(DEV)
    if name == "enwik8":
        raw = torch.frombuffer(bytearray((DATA / "enwik8").read_bytes()[:91_000_000]), dtype=torch.uint8)
        return raw[:90_000_000].to(DEV), raw[90_000_000:].long().to(DEV), 256, None
    if name == "tinystories":
        tr, va = (stories(DATA / "tinystories" / f"{f}.txt") for f in ("train", "valid"))
        return tr.to(DEV), va[:1_000_000].long().to(DEV), 256, None
    raw = (DATA / "shakespeare.txt").read_bytes()
    vocab = sorted(set(raw))
    ids = torch.tensor([vocab.index(b) for b in raw], dtype=torch.long)
    cut = int(0.9 * len(ids))
    return ids[:cut].to(DEV), ids[cut:].to(DEV), len(vocab), None


def text(
    names,
    data="shakespeare",
    steps=2500,
    T=256,
    batch=64,
    d=128,
    layers=4,
    seed=0,
    lr=2e-3,
    chunks=8,
    jump=0.0,
    window=256,
    wd=0.05,
    minutes=None,
    decay="cosine",
):
    """Each learner on the same draws; a carried one trains on `chunks` consecutive chunks of T a
    stream and is validated as 16 contiguous streams with its state kept. jump: the chance a stream
    moves to a random place at a chunk's start, its state kept, so a context switch is seen in
    training. window: the validation windows and chunks, apart from the training span T. wd: weight
    decay. minutes: the steps set from the step time at step 100, for that much training. decay:
    the rate after warmup, "cosine" to 2% or "linear" to 0. Parameter golf's data: every score is
    the packed artifact's."""
    tr, va, V, w = corpus(data)
    golf = w is not None  # parameter golf's bits per byte, on its whole validation set
    docs = golf or data == "code"  # scored a document at a time
    v, wv = va[:1_000_001], (w[:1_000_001] if golf else None)  # the curve's, and a documents corpus's reset score
    for name in names:
        kind, kw, carry = variant(name)
        optim, rule = kw.pop("opt", "muon"), kw.pop("rule", "backprop")
        lookahead = kw.pop("lookahead", False)
        torch.manual_seed(seed)
        net = Net(kind, V, V, d=d, layers=layers, **kw).to(DEV)
        if rule != "backprop":
            rules.fix(net)
        opts = optimizers(net, lr, optim, wd)
        weights = list(net.parameters())
        slow = [p.detach().clone() for p in weights] if lookahead else None
        g = torch.Generator(device=DEV).manual_seed(seed)
        held = carry and chunks > 1  # a state carried between training steps
        t0, chunk, curve, graph = time.time(), 0, [], None
        s = 0
        while s < steps:
            for opt in opts:
                cosine(opt, s, steps, lr, linear=decay == "linear")
            start = chunk == 0
            if start:
                i = torch.randint(0, len(tr) - chunks * T - 1, (batch,), device=DEV, generator=g)
            elif jump:
                hop = torch.rand(batch, device=DEV, generator=g) < jump
                new = torch.randint(0, len(tr) - chunks * T - 1, (batch,), device=DEV, generator=g)
                i = torch.where(hop, new, i)
            x = tr[(i + chunk * T)[:, None] + torch.arange(T + 1, device=DEV)].long()
            chunk = (chunk + 1) % chunks if held else 0
            graph = graph or (GraphedCarry if held else Graphed)(net, x, rule)
            if held and start:
                graph.reset()
            graph(x)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            for opt in opts:
                opt.step()
            if slow is not None and ((s + 1) % 5 == 0 or s + 1 == steps):
                with torch.no_grad():
                    torch._foreach_lerp_(slow, weights, 0.5)
                    torch._foreach_copy_(weights, slow)
            if s in (50, 99):  # steady state, between compilation and the first evaluation
                torch.cuda.synchronize()
                if s == 50:
                    t50 = time.time()
                else:
                    per = (time.time() - t50) / 49
                    steps = round(minutes * 60 / per) if minutes else steps  # before the cosine reads it
                    print(f"  {name}: {per * 1000:.2f} ms a step, projected {per * steps / 60:.1f} min",
                          flush=True)  # fmt: skip
            if s + 1 in EVAL:
                if rule != "backprop":  # where its credit leaves backprop's, on the batch just learned
                    with amp():
                        print(f"  probe at {s + 1}: {rules.probe(net, x, rule)}", flush=True)
                curve.append((s + 1, contiguous(net, v, window, w=wv) if carry else validate(net, v, window, wv)))
                if s + 1 > 2000:  # a long run's progress, as it goes
                    print(f"  step {s + 1}: {curve[-1][1]:.3f}, {(time.time() - t0) / 60:.1f} min", flush=True)
                net.train()
            s += 1
        del graph
        torch.cuda.empty_cache()  # the graph's private pool, for the evaluations
        wall = time.time() - t0
        torch.save(net.state_dict(), checkpoint(data, name, lr, seed, chunks, jump, d, batch, T, wd, layers, steps))
        line = f"{data} {name:20s} lr {lr:g} seed {seed} d {d} batch {batch} {params(net):8d} params, {steps} steps: "
        if golf:  # the artifact parameter golf counts: the packed weights and the code that reads them
            code = sum(len(f.read_bytes()) for f in Path(__file__).parent.glob("*.py"))
            blob, bits, dq = pack(net, 16_000_000 - code)
            net.load_state_dict(dq)
            line += f"packed at {bits} bits {len(blob):,} + code {code:,} = {len(blob) + code:,} bytes"
            line += " (OVER THE CAP), " if len(blob) + code > 16_000_000 else ", "
        line += f"reset {validate(net, v if docs else va, window, wv):.4f}"
        if docs:  # the score: each document from a fresh state
            line += f", documents {documents(net, va, w, slide=kind == 'transformer' and not carry):.4f}"
        elif carry or kind == "lobe":
            line += f", carried {contiguous(net, va, window):.4f}"
        print(f"{line} bits a byte, {wall / 60:.1f} min; at steps "
              + ", ".join(f"{a} {b:.3f}" for a, b in curve), flush=True)  # fmt: skip


def checkpoint(data, name, lr=2e-3, seed=0, chunks=8, jump=0.0, d=128, batch=64, T=256, wd=0.05, layers=4,
               steps=2500):  # fmt: skip
    """The file `text` saves a learner to, named by the arguments off their defaults."""
    tag = (("" if lr == 2e-3 else f"-lr{lr:g}") + ("" if seed == 0 else f"-seed{seed}")
           + ("" if chunks == 8 else f"-ch{chunks}") + ("" if not jump else f"-jump{jump:g}")
           + ("" if d == 128 else f"-d{d}") + ("" if batch == 64 else f"-b{batch}")
           + ("" if T == 256 else f"-T{T}") + ("" if wd == 0.05 else f"-wd{wd:g}")
           + ("" if layers == 4 else f"-L{layers}") + ("" if steps == 2500 else f"-s{steps}")
           + ("-amp" if AMP else ""))  # fmt: skip
    return DATA / f"{data}-{name}{tag}.pt"


def load(name, data, V, d=128, layers=4, **tag):
    """A learner as `text` saved it, in eval mode."""
    kind, kw, _ = variant(name)
    for k in ("opt", "lookahead", "rule"):
        kw.pop(k, None)
    net = Net(kind, V, V, d=d, layers=layers, **kw).to(DEV)
    net.load_state_dict(torch.load(checkpoint(data, name, d=d, layers=layers, **tag), map_location=DEV))
    return net.eval()


@torch.no_grad()
def tell(actor, prompt, n=1, length=4000, temp=0.8, top=0.95):
    """Each step's bytes (n,) for n stories from `prompt`, decoded a byte a call on `actor`'s carried
    state, sampled at temperature `temp` from the smallest set of bytes holding `top` of the
    probability, until every story has written its 0 byte."""
    actor.reset()
    for c in b"\0" + prompt.encode():  # the prompt a byte a call too: one shape, never recompiled
        o = actor(torch.full((n, 1), c, device=DEV))
    done = torch.zeros(n, dtype=torch.bool, device=DEV)
    for _ in range(length):
        p, i = torch.softmax(o[:, -1].float() / temp, -1).sort(-1, descending=True)
        p[p.cumsum(-1) - p > top] = 0
        b = i.gather(-1, torch.multinomial(p, 1))
        yield b[:, 0]
        done |= b[:, 0] == 0
        if done.all():
            return
        o = actor(b)


def write(name, data, prompt, n=1, temp=0.8, top=0.95, **tag):
    """n stories from `prompt` (`tell`); the first prints as it is written."""
    actor = Actor(load(name, data, 256, **tag), torch.zeros(n, 1, dtype=torch.long, device=DEV))
    utf8, out, live = codecs.getincrementaldecoder("utf-8")("replace"), [], True
    print(prompt, end="", flush=True)
    t0 = time.time()
    for b in tell(actor, prompt, n, temp=temp, top=top):
        out.append(b)
        live &= (c := b[0].item()) != 0
        if live:
            print(utf8.decode(bytes([c])), end="", flush=True)
    wall, out = time.time() - t0, torch.stack(out, 1).tolist()
    print(f"\n\n[{len(out[0])} bytes a stream x {n} in {wall:.2f} s: {n * len(out[0]) / wall:.0f} bytes/s]")
    for s in out[1:]:
        print("\n---\n" + prompt + bytes(s[: s.index(0) if 0 in s else len(s)]).decode("utf-8", "replace"))


def serve(name, data, port=8000, minutes="?", **tag):
    """story.html at localhost:port: a story's opening written on the page, the learner's
    continuation (`tell`) streamed as it is decoded, one story at a time."""
    net = load(name, data, 256, **tag)
    actor = Actor(net, torch.zeros(1, 1, dtype=torch.long, device=DEV))
    page = (Path(__file__).parent / "story.html").read_text("utf-8")
    page = page.replace("{params}", f"{params(net) / 1e6:.1f}").replace("{minutes}", minutes).encode()

    class Page(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            url = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(url.query)
            if url.path not in ("/", "/story"):
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8" if url.path == "/" else "text/plain; charset=utf-8")
            self.end_headers()
            if url.path == "/":
                return self.wfile.write(page)
            temp = min(max(float(q.get("t", ["0.8"])[0]), 0.05), 2.0)
            try:  # bytes as they are decoded; a closed page stops the story
                for b in tell(actor, q.get("p", [""])[0][:2000], temp=temp):
                    if (c := b[0].item()) == 0:
                        break
                    self.wfile.write(bytes([c]))
            except ConnectionError:
                pass

        def log_message(self, *_):
            pass

    print(f"http://localhost:{port}", flush=True)
    http.server.HTTPServer(("127.0.0.1", port), Page).serve_forever()


def per_byte(tot, n, w):
    """Bits a byte from nats summed over targets 1..n; w: the bytes each position stands for."""
    return tot / (n if w is None else w[1 : n + 1].sum().item()) / math.log(2)


@torch.no_grad()
def validate(net, va, T, w=None):
    """Bits a character on validation in independent chunks of T."""
    net.eval()
    n = (len(va) - 1) // T
    xs, ys = va[: n * T].view(n, T), va[1 : n * T + 1].view(n, T)
    with amp():
        tot = sum(F.cross_entropy(net(xs[j : j + 32].long())[0].flatten(0, 1).float(), ys[j : j + 32].flatten().long(),
                                  reduction="sum") for j in range(0, n, 32))  # fmt: skip
    return per_byte(tot.item(), n * T, w)


def contiguous(net, va, T, streams=16, w=None, ttt=0.0, rule="backprop"):
    """Bits a character on validation read as contiguous streams, every state carried; each
    stream's first input is the last target of the one before, so every byte is scored once. ttt:
    each chunk, once scored, trains the weights a step at that constant rate on the training
    optimizers (score-first test-time training), by backprop or a rule's credit from the forward
    that scored it; the weights are restored after."""
    net.eval()
    per = (len(va) - 1) // streams // T
    states, tot, grads = [()] * len(net.layers), 0.0, None
    at = torch.arange(streams, device=DEV)[:, None] * per * T + torch.arange(T + 1, device=DEV)
    if ttt:
        if rule != "backprop":
            rules.fix(net)
        kept, opts = {k: v.clone() for k, v in net.state_dict().items()}, optimizers(net, ttt)
    for j in range(per):
        x = va[at + j * T].long()
        with torch.set_grad_enabled(bool(ttt) and rule == "backprop"), amp():
            if ttt and rule != "backprop":
                loss, grads, states, _ = rules.credit(net, x, states, rule)
            else:
                o, states = net(x[:, :-1], states)
                loss = F.cross_entropy(o.flatten(0, 1).float(), x[:, 1:].flatten(), reduction="sum")
        tot += loss.detach()
        if ttt:  # the chunk is scored: now learn from it
            states = learn(net, loss / x[:, 1:].numel(), opts, states, grads)
    if ttt:
        net.load_state_dict(kept)
    return per_byte(tot.item(), streams * per * T, w)


def learn(net, loss, opts, states, grads=None):
    """A test-time training step on a scored chunk's mean loss, or on a rule's gradients (grads);
    the states carried on, detached."""
    if grads is None:
        loss.backward()
    else:
        rules.assign(grads)
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    for opt in opts:
        opt.step()
        opt.zero_grad()
    return tree_map(lambda t: t.detach() if isinstance(t, torch.Tensor) else t, states)


def documents(net, va, w=None, T=1024, B=32, ttt=0.0, slide=False):
    """Bits a byte on validation with each document read from a fresh state: from its BOS (token 1,
    or the byte 0) through the next document's BOS, its last target, carried across its own chunks
    of T. Carried across documents instead, the earlier documents' state costs every position of
    the next (successes.md, parameter golf). Documents go B at a time by length, a batch padded to a
    multiple of 256 (four shapes to compile); ttt as in `contiguous`, a step a scored chunk. slide: a
    learner with no state to carry reads each chunk after the half chunk before it, scored once."""
    net.eval()
    edges = (va == (0 if va.dtype == torch.uint8 else 1)).nonzero()[:, 0].tolist() + [len(va) - 1]
    order = sorted(range(len(edges) - 1), key=lambda i: edges[i + 1] - edges[i])
    tot = 0.0
    if ttt:
        kept, opts = {k: v.clone() for k, v in net.state_dict().items()}, optimizers(net, ttt)
    for b0 in range(0, len(order), B):
        docs = [va[edges[i] : edges[i + 1] + 1].long() for i in order[b0 : b0 + B]]
        P = -(-(max(map(len, docs)) - 1) // 256) * 256  # inputs a document, padded
        x = torch.zeros(len(docs), P, dtype=torch.long, device=va.device)
        y = torch.full((len(docs), P), -1, dtype=torch.long, device=va.device)  # padding: no target
        for r, d in enumerate(docs):
            x[r, : len(d) - 1], y[r, : len(d) - 1] = d[:-1], d[1:]
        states, step = (None, T // 2) if slide else ([()] * len(net.layers), T)
        for c in range(0, max(P - T + step, 1), step):
            yc = y[:, c : c + T]
            if slide and c:  # its first half was the last chunk's second
                yc = yc.clone()
                yc[:, : T - step] = -1
            with torch.set_grad_enabled(bool(ttt)), amp():
                o, states = net(x[:, c : c + T], states)
                loss = F.cross_entropy(o.flatten(0, 1).float(), yc.flatten(), ignore_index=-1, reduction="sum")
            tot += loss.detach()
            if ttt:
                states = learn(net, loss / (yc >= 0).sum(), opts, states)
    if ttt:
        net.load_state_dict(kept)
    return tot.item() / (len(va) - 1 - edges[0] if w is None else w[edges[0] + 1 :].sum().item()) / math.log(2)


def pack(net, cap):
    """Parameter golf's artifact: tensors of 65,536 or more rounded a row to b bits (the scale the
    row's largest magnitude), the input embedding to b or else b - 2 (rounding it costs least: at 6
    bits 0.0001 against the slow code's 0.0012, each row feeding one position), at the most b, 8
    down to 4, whose lzma'd whole fits `cap` bytes; the rest fp16. Returns (its bytes, the bits as
    "b" or "b/e", the state dict it decodes to)."""
    sd = {k: t.detach().float().cpu() for k, t in net.state_dict().items()}
    for b, e in ((b, e) for b in range(8, 3, -1) for e in (b, b - 2)):
        q = {}
        for k, t in sd.items():
            if t.numel() >= 65536:
                r, m = t.reshape(-1, t.shape[-1]), 2 ** ((e if k.startswith("embed") else b) - 1) - 1
                s = r.abs().amax(1, keepdim=True).clamp_min(1e-12) / m
                q[k] = ((r / s).round().to(torch.int8), s.half())
            else:
                q[k] = t.half()
        buf = io.BytesIO()
        torch.save(q, buf)
        blob = lzma.compress(buf.getvalue(), preset=9 | lzma.PRESET_EXTREME)
        if len(blob) <= cap:
            break
    bits = f"{b}" if e == b else f"{b}/{e}"
    dq = {k: (v[0] * v[1].float() if isinstance(v, tuple) else v).view(sd[k].shape).to(DEV) for k, v in q.items()}
    return blob, bits, dq


def score(name, data, ttt=(0.0,), prefix=None, docs=False, **tag):
    """A saved run on parameter golf's data, packed and carried over its validation set (the first
    `prefix` positions if given), at each test-time training rate in ttt (0: none); docs: each
    document from a fresh state (`documents`)."""
    _, va, V, w = corpus(data, train=False)
    va, w = (va, w) if prefix is None else (va[: prefix + 1], w[: prefix + 1])
    net, rule = load(name, data, V, **tag), variant(name)[1].get("rule", "backprop")
    assert not (docs and rule != "backprop" and any(ttt)), "documents: test-time training by a rule is not wired"
    code = sum(len(f.read_bytes()) for f in Path(__file__).parent.glob("*.py"))
    blob, bits, dq = pack(net, 16_000_000 - code)
    net.load_state_dict(dq)
    for r in ttt:
        t0 = time.time()
        b = documents(net, va, w, ttt=r) if docs else contiguous(net, va, 1024, 32, w, r, rule)
        print(f"{data} {name}: packed at {bits} bits, {len(blob) + code:,} bytes; test-time rate {r:g}: "
              f"{'documents' if docs else 'carried'} {b:.4f} bits a byte ({time.time() - t0:.0f} s)", flush=True)  # fmt: skip


@torch.no_grad()
def persist(
    names, data="shakespeare", gap=4, T=256, pairs=64, seed=0, d=128, layers=4, lr=2e-3, jump=0.0
):
    """Learning after training: a validation passage, `gap` others, the passage again, read with
    every state carried (no gradient), against the same stream reset every chunk. Loads the
    model `text` saved at learning rate `lr`."""
    _, va, V, _ = corpus(data)
    net = load(names[0], data, V, d=d, layers=layers, lr=lr, jump=jump)
    g = torch.Generator().manual_seed(seed)
    n = (len(va) - 1) // (T + 1)
    starts = torch.randperm(n, generator=g)[: pairs * (gap + 1)].view(pairs, gap + 1) * (T + 1)
    seq = torch.stack([torch.stack([va[s0 : s0 + T + 1] for s0 in row[[0, *range(1, gap + 1), 0]]])
                       for row in starts])  # fmt: skip
    out = {}
    for carry in (False, True):
        states, losses = ([()] * layers if carry else None), []
        for j in range(gap + 2):
            o, new = net(seq[:, j, :-1], states)
            states = new if carry else None
            losses.append(
                F.cross_entropy(o.flatten(0, 1), seq[:, j, 1:].flatten()).item() / math.log(2)
            )
        out[carry] = losses
    print(f"persist {names[0]}: first reading {out[False][0]:.3f}; the repeat {gap * T} bytes later, "
          f"reset {out[False][-1]:.3f}, carried {out[True][-1]:.3f}; the passages between, reset "
          f"{np.mean(out[False][1:-1]):.3f}, carried {np.mean(out[True][1:-1]):.3f}")  # fmt: skip


# ------------------------------------------------------------------ images
def mnist(names, epochs=3, d=64, layers=4, seed=0):
    """MNIST as 49 4x4 patches in raster order; the Lobe reads the last step (the mean of steps with
    `mean`), the transformer (bidirectional) the mean of steps."""

    def load(f, off):
        return np.frombuffer(gzip.open(DATA / f).read(), np.uint8, offset=off)

    def patches(f):
        x = torch.tensor(load(f, 16).reshape(-1, 28, 28), dtype=torch.float32) / 255.0
        return x.view(-1, 7, 4, 7, 4).permute(0, 1, 3, 2, 4).reshape(-1, 49, 16).to(DEV)

    ptr, pte = patches("train-images-idx3-ubyte.gz"), patches("t10k-images-idx3-ubyte.gz")
    ytr = torch.tensor(load("train-labels-idx1-ubyte.gz", 8), dtype=torch.long, device=DEV)
    yte = torch.tensor(load("t10k-labels-idx1-ubyte.gz", 8), dtype=torch.long, device=DEV)
    for name in names:
        kind, kw, _ = variant(name)
        mean = kw.pop("mean", False)
        kw |= {"causal": False} if kind == "transformer" else ({} if mean else {"last": True})
        torch.manual_seed(seed)
        net = Net(kind, 16, 10, d=d, layers=layers, tokens=False, **kw).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.05)
        steps, s, t0 = epochs * (len(ptr) // 128), 0, time.time()

        def logits(x):
            o = net(x)[0]
            return o[:, -1] if kind == "lobe" and not mean else o.mean(1)

        for _ in range(epochs):
            for i in torch.randperm(len(ptr), device=DEV).split(128)[:-1]:
                cosine(opt, s, steps, 2e-3)
                loss = F.cross_entropy(logits(ptr[i]), ytr[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
                s += 1
        net.eval()
        with torch.no_grad():
            acc = torch.cat(
                [logits(pte[j : j + 1000]).argmax(-1) for j in range(0, len(pte), 1000)]
            )
        print(f"mnist {name:14s} seed {seed} {params(net):7d} params: test accuracy "
              f"{(acc == yte).float().mean().item():.4f}, {(time.time() - t0) / 60:.1f} min")  # fmt: skip


# ------------------------------------------------------------------ game agents
class CartPole:
    """Gym's CartPole, batched on the device; the agent sees position and angle, not velocities."""

    def __init__(self, n):
        self.n = n
        self.s = (torch.rand(n, 4, device=DEV) - 0.5) * 0.1
        self.alive = torch.ones(n, dtype=torch.bool, device=DEV)

    def obs(self):
        return self.s[:, [0, 2]] * torch.tensor([1.0, 5.0], device=DEV)

    def step(self, a):
        x, xd, th, thd = self.s.unbind(1)
        f = (2.0 * a - 1.0) * 10.0
        ct, st = th.cos(), th.sin()
        tmp = (f + 0.05 * thd**2 * st) / 1.1
        tha = (9.8 * st - ct * tmp) / (0.5 * (4.0 / 3.0 - 0.1 * ct**2 / 1.1))
        xa = tmp - 0.05 * tha * ct / 1.1
        new = torch.stack([x + 0.02 * xd, xd + 0.02 * xa, th + 0.02 * thd, thd + 0.02 * tha], 1)
        self.s = torch.where(self.alive[:, None], new, self.s)
        r = self.alive.float()
        self.alive = self.alive & (self.s[:, 0].abs() < 2.4) & (self.s[:, 2].abs() < 0.2095)
        return r


class Maze:
    """A water maze on a 7 x 7 grid: the goal is hidden and moves every episode; reaching it pays 1
    and puts the agent on a random cell. The agent sees its own cell."""

    S, MOVES = 7, ((0, 1), (0, -1), (1, 0), (-1, 0))

    def __init__(self, n):
        self.n = n
        self.goal = torch.randint(0, self.S, (n, 2), device=DEV)
        self.pos = torch.randint(0, self.S, (n, 2), device=DEV)
        self.alive = torch.ones(n, dtype=torch.bool, device=DEV)

    def obs(self):
        return torch.cat(
            [F.one_hot(self.pos[:, 0], self.S), F.one_hot(self.pos[:, 1], self.S)], 1
        ).float()

    def step(self, a):
        self.pos = (self.pos + torch.tensor(self.MOVES, device=DEV)[a]).clamp(0, self.S - 1)
        hit = (self.pos == self.goal).all(1)
        jump = torch.randint(0, self.S, (self.n, 2), device=DEV)
        self.pos = torch.where(hit[:, None], jump, self.pos)
        return hit.float()


ENVS = {"maze": (Maze, 14, 4, 300, 100, 0.95), "cartpole": (CartPole, 2, 2, 200, 200, 0.99)}


class Actor:
    """Replay a fixed-size Lobe step. The first step initializes each episode eagerly.
    Captured kernels read the same weights the optimizer updates between episodes."""

    @torch.no_grad()
    def __init__(self, net, example):
        self.net = net
        self.graph = None
        self.reset()
        if not example.is_cuda:
            return
        self.input = torch.empty_strided(
            example.shape, example.stride(), device=example.device, dtype=example.dtype
        ).copy_(example)
        _, self.state = net(self.input, [()] * len(net.layers))
        self.buffers = self.tensors(self.state)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                net(self.input, self.state)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output, state = net(self.input, self.state)
            for dest, src in zip(self.buffers, self.tensors(state), strict=True):
                dest.copy_(src)

    @staticmethod
    def tensors(state):
        return [t for t in tree_flatten(state)[0] if isinstance(t, torch.Tensor)]

    def reset(self):
        self.first = True

    @torch.no_grad()
    def __call__(self, x):
        if self.first or self.graph is None:
            output, state = self.net(x, [()] * len(self.net.layers) if self.first else self.state)
            if self.graph is None:
                self.state = state
            else:
                for dest, src in zip(self.buffers, self.tensors(state), strict=True):
                    dest.copy_(src)
            self.first = False
            return output
        self.input.copy_(x)
        self.graph.replay()
        return self.output


def agent(names, env="maze", envs=256, d=64, layers=2, seed=0):
    """Actor-critic; each step reads the observation, last action and last reward."""
    Env, n_obs, n_act, iters, T, gamma = ENVS[env]
    for name in names:
        kind, kw, _ = variant(name)
        torch.manual_seed(seed)
        width = n_obs + n_act + 1
        net = Net(kind, width, n_act + 1, d=d, layers=layers, tokens=False, **kw).to(DEV)
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        actor = (
            Actor(net, torch.zeros(envs, T, width, device=DEV)[:, :1]) if kind == "lobe" else None
        )
        t0, curve = time.time(), []
        for it in range(iters):
            e = Env(envs)
            obs = torch.zeros(envs, T, width, device=DEV)
            acts = torch.zeros(envs, T, dtype=torch.long, device=DEV)
            rew, live = torch.zeros(envs, T, device=DEV), torch.zeros(envs, T, device=DEV)
            prev = torch.zeros(envs, n_act + 1, device=DEV)
            if actor is not None:
                actor.reset()
            with torch.no_grad():
                for t in range(T):
                    obs[:, t] = torch.cat([e.obs(), prev], 1)
                    live[:, t] = e.alive.float()
                    if actor is None:
                        o = net(obs[:, : t + 1])[0]
                    else:
                        o = actor(obs[:, t : t + 1])
                    a = torch.distributions.Categorical(
                        logits=o[:, -1, :n_act], validate_args=False
                    ).sample()
                    acts[:, t], rew[:, t] = a, e.step(a)
                    prev = torch.cat([F.one_hot(a, n_act).float(), rew[:, t, None]], 1)
                    if env == "cartpole" and not e.alive.any():
                        break
            ret, g = torch.zeros_like(rew), torch.zeros(envs, device=DEV)
            for t in reversed(range(T)):
                g = rew[:, t] + gamma * g
                ret[:, t] = g
            out = net(obs)[0]
            dist = torch.distributions.Categorical(logits=out[..., :n_act], validate_args=False)
            v = out[..., n_act]
            adv = (ret - v).detach()
            adv = (adv - adv[live > 0].mean()) / (adv[live > 0].std() + 1e-6)
            loss = (-(dist.log_prob(acts) * adv * live).sum() + 0.5 * (((ret - v) / 20) ** 2 * live).sum()
                    - 0.01 * (dist.entropy() * live).sum()) / live.sum()  # fmt: skip
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            curve.append(rew.sum(1).mean().item())
            if it == 4:
                print(
                    f"  {name}: projected {(time.time() - t0) / 5 * iters / 60:.1f} min", flush=True
                )
        print(f"{env} {name:14s} seed {seed} {params(net):6d} params: return over the last 20 iterations "
              f"{np.mean(curve[-20:]):.2f}, {(time.time() - t0) / 60:.1f} min")  # fmt: skip


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("text", "persist", "write", "serve", "score", "mnist", "maze", "cartpole"))
    p.add_argument("names", nargs="*", default=["lobe", "transformer"])
    p.add_argument("--data", default="shakespeare")
    p.add_argument("--T", type=int, default=256)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--amp", action="store_true", help="bf16 autocast")
    p.add_argument("--cpu", action="store_true", help="write, serve: on the CPU, eager")
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunks", type=int, default=8, help="consecutive chunks a carried stream")
    p.add_argument("--jump", type=float, default=0.0, help="chance a stream jumps at a chunk")
    p.add_argument("--d", type=int, default=128, help="width")
    p.add_argument("--window", type=int, default=256, help="validation windows and chunks")
    p.add_argument("--wd", type=float, default=0.05, help="weight decay")
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--decay", default="cosine", choices=("cosine", "linear"), help="text: the rate after warmup")
    p.add_argument("--ttt", type=float, nargs="*", default=[0.0], help="score: test-time training rates")
    p.add_argument("--prefix", type=int, help="score: the first this many validation positions")
    p.add_argument("--docs", action="store_true", help="score: each document from a fresh state")
    p.add_argument("--prompt", default="Once upon a time", help="write: the story's start")
    p.add_argument("--n", type=int, default=1, help="write: stories at once")
    p.add_argument("--temp", type=float, default=0.8, help="write: sampling temperature")
    p.add_argument("--top", type=float, default=0.95, help="write: nucleus mass")
    p.add_argument("--port", type=int, default=8000, help="serve: the page's port")
    p.add_argument("--minutes", type=float, help="text: train this long (steps from the step time); serve: the page states it")
    a = p.parse_args()
    AMP = a.amp
    if a.cpu:  # compiling for the CPU needs a C++ compiler; eager decodes at 4 ms a byte
        DEV, torch._dynamo.config.disable = "cpu", True
    if a.task == "text":
        text(
            a.names,
            a.data,
            T=a.T,
            batch=a.batch,
            lr=a.lr,
            seed=a.seed,
            chunks=a.chunks,
            jump=a.jump,
            d=a.d,
            window=a.window,
            wd=a.wd,
            layers=a.layers,
            steps=a.steps,
            minutes=a.minutes,
            decay=a.decay,
        )
    elif a.task == "persist":
        persist(a.names, a.data, lr=a.lr, jump=a.jump, d=a.d, layers=a.layers)
    elif a.task == "score":
        score(a.names[0], a.data, a.ttt, a.prefix, a.docs, lr=a.lr, seed=a.seed, chunks=a.chunks, jump=a.jump, d=a.d,
              batch=a.batch, T=a.T, wd=a.wd, layers=a.layers, steps=a.steps)  # fmt: skip
    elif a.task in ("write", "serve"):
        tag = dict(lr=a.lr, seed=a.seed, chunks=a.chunks, jump=a.jump, d=a.d, batch=a.batch, T=a.T, wd=a.wd,
                   layers=a.layers, steps=a.steps)  # fmt: skip
        if a.task == "write":
            write(a.names[0], a.data, a.prompt, a.n, temp=a.temp, top=a.top, **tag)
        else:
            serve(a.names[0], a.data, a.port, f"{a.minutes:g}" if a.minutes else "?", **tag)
    elif a.task == "mnist":
        mnist(a.names, seed=a.seed)
    else:
        agent(a.names, a.task, seed=a.seed)
