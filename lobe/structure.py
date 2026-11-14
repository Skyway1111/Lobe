"""The structure tests (benchmarks.md): does the trained Lobe generalize by structure or by lookup?

Each test trains on one split and scores exact answers on another the training never showed.
Trained learners (d 64, 2 layers, AdamW) against a nearest-neighbour memory and an associative
memory (a fixed random sparse code, the top 16th of 512 units or 4,096 for combine, read through
least squares or written by the delta rule) given the same examples.

- combine: 64 symbols (tokens) each standing for a hidden byte, and 32 operators on bytes (the
  8 bit rotations, each with and without reversal and complement); (operator, symbol) in, the 8
  result bits out. A quarter of the 2,048 pairs held out: a symbol's byte is known only through
  its other operators. (With 5 operators every learner memorizes; with bytes given as bits a
  Hamming nearest-neighbour vote answers held-out bit-local pairs: neither is a test.)
- rename: in context, 6 symbols (8-bit codes) and a permutation g shown as pairs (a, g(a));
  queries ask g(a) (one hop, which lookup answers) or g(g(a)) (two, which it cannot). Trained on
  half of the 256 codes, tested on the other half.
- compose: running parity, sum mod 5 and product in S3 (non-abelian), predicted every step,
  trained at length 64 and tested to 1,024. Any windowed lookup is at chance by construction.
- recall: Zoology's multi-query associative recall, n key-value pairs then every key again;
  trained at n, tested at n, 2n and 4n (`recall256`); a fixed state must hold n pairs.
- increment: in context, two 8-bit demonstrations of a bit-serial rule with one latent bit
  (512 rules), then a query input whose outputs are predicted without feedback. Trained on every
  behaviour but increment's and a held-out tenth; tested on increment at 8, 16 and 32 bits and on
  the held-out rules. `search`, every rule consistent with the demonstrations by majority, says
  what two demonstrations determine.
- nest: brackets of two types, each step an opener or the innermost open one's closer; the type on
  top of the stack after every step. Trained at length 64 and depth 8 or less, scored on the steps
  after a closer at length 1,024 and depth 16.

    python -m lobe.structure [test ...] [--learners ...] [--seeds 3]
"""

# ruff: noqa: T201 - the printed tables are the report

from __future__ import annotations

import argparse
import itertools
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lobe.layer import Net, cosine, params

DEV = "cuda"
D, LAYERS, BATCH, LR = 64, 2, 128, 3e-3
LEARNERS = {
    "lobe": {},
    "lobe-beta2": {"beta_max": 2.0},
    "lobe-nofast": {"modes": ()},
    "lobe-uniform": {"usage": False},
    "lobe-beta2-uniform": {"beta_max": 2.0, "usage": False},
    "lobe-quat": {"rings": 8, "quats": 8},
    "lobe-quat-nofast": {"rings": 8, "quats": 8, "modes": ()},
    "lobe-text": {"modes": ("predict",), "fast_N": 256, "fast_k": 8, "rings": 0},
    "lobe-text-f1024": {"modes": ("predict",), "fast_N": 1024, "fast_k": 8, "rings": 0},
    "lobe2": {"N": 192, "fast_N": 128, "fast_k": 8, "raw": True, "latch": True, "forget": 0.99},
    "lobe2-norings": {"N": 192, "fast_N": 128, "fast_k": 8, "raw": True, "latch": True, "forget": 0.99,
                      "rings": 0},
    "lobe2-icos": {
        "N": 192,
        "fast_N": 128,
        "fast_k": 8,
        "raw": True,
        "latch": True,
        "forget": 0.99,
        "rings": 0,
        "quats": 16,
        "exact": True,
    },
    "lobe2-text": {
        "modes": ("predict",),
        "fast_N": 256,
        "fast_k": 8,
        "rings": 0,
        "raw": True,
        "latch": True,
        "forget": 0.99,
        "bits": 16,
    },
    "lobe2-text-f1024": {
        "modes": ("predict",),
        "fast_N": 1024,
        "fast_k": 8,
        "rings": 0,
        "raw": True,
        "latch": True,
        "forget": 0.99,
        "bits": 16,
    },
    "transformer": None,
    "transformer-d80": None,
    "lstm": None,
}  # d80: more parameters than the Lobe's
STEPS = {"combine": 2000, "rename": 3000, "compose": 1500, "increment": 3000, "recall": 3000, "nest": 3000}


def bits(v, n=8):
    """(..., n) bits of v, least significant first."""
    return (v[..., None] >> torch.arange(n, device=v.device)) & 1


def pm(b):
    return 2.0 * b.float() - 1.0


def make(learner, inp, out, tokens):
    """A learner by name; a Lobe's name may add `tasks.FLAGS` after +, as in lobe2+fgate."""
    from lobe.tasks import FLAGS  # noqa: PLC0415 - tasks imports this module's peers

    base, *flags = learner.split("+")
    kw, d = LEARNERS[base], 80 if base.endswith("d80") else D
    kw = None if kw is None else kw | {k: v for f in flags for k, v in FLAGS[f].items()}
    return Net(base.split("-")[0] if kw is None else "lobe", inp, out, d=d, layers=LAYERS, tokens=tokens,
               **(kw or {})).to(DEV)  # fmt: skip


def fit(net, draw, steps, bce, lr=LR):
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.01)
    for s in range(steps):
        cosine(opt, s, steps, lr)
        x, y, m = draw(BATCH)[:3]
        o = net(x)[0][m]
        loss = F.binary_cross_entropy_with_logits(o, y[m]) if bce else F.cross_entropy(o, y[m])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    return net.eval()


class Code:
    """The associative memory's fixed random sparse code: top 32 of 512 rectified units."""

    def __init__(self, width, seed=0, N=512, k=32):
        g = torch.Generator(device=DEV).manual_seed(seed)
        self.R = torch.randn(width, N, device=DEV, generator=g)
        self.b = torch.randn(N, device=DEV, generator=g)
        self.k = k

    def __call__(self, f):
        a = f @ self.R + self.b
        top = a.topk(self.k, -1)
        c = torch.zeros_like(a).scatter(-1, top.indices, F.relu(top.values))
        return c / (c.norm(dim=-1, keepdim=True) + 1e-6)


def delta_store(ck, v, cq):
    """Write each key code (E, n, N) -> value (E, n, o) in order by the exact delta rule; read the
    queries (E, m, N). Returns (E, m, o)."""
    Fm = ck.new_zeros(ck.shape[0], v.shape[-1], ck.shape[-1])
    for i in range(ck.shape[1]):
        c = ck[:, i]
        err = v[:, i] - (Fm @ c[..., None])[..., 0]
        Fm = Fm + err[..., None] * (c / (c * c).sum(-1, keepdim=True).clamp_min(1e-9))[:, None]
    return cq @ Fm.transpose(1, 2)


def nearest(fk, v, fq):
    """Per query the mean value of the demonstrations at least L1 distance. (E, m, o)."""
    dist = (fq[:, :, None] - fk[:, None]).abs().sum(-1)
    w = (dist == dist.amin(-1, keepdim=True)).float()
    return (w @ v) / w.sum(-1, keepdim=True)


# ------------------------------------------------------------------ combine
class Combine:
    OPS, SYMBOLS = 32, 64

    def __init__(self):
        rng = np.random.default_rng(0)
        v = np.arange(256)
        rev = np.array([int(f"{i:08b}"[::-1], 2) for i in v])
        tab = np.stack([((u << r | u >> (8 - r)) & 255) ^ (255 * c)
                        for u in (v, rev) for r in range(8) for c in (0, 1)])  # fmt: skip
        self.answer = torch.tensor(tab[:, rng.choice(256, self.SYMBOLS, replace=False)], device=DEV)
        held = rng.random((self.OPS, self.SYMBOLS)) < 0.25
        self.pairs = {
            s: torch.tensor(np.argwhere(h), device=DEV)
            for s, h in (("train", ~held), ("held", held))
        }

    def seqs(self, pairs):
        """Tokens: 0 the query mark, then the operators, then the symbols; read at the mark."""
        op, a = pairs[:, 0], pairs[:, 1]
        x = torch.stack([1 + op, 1 + self.OPS + a, torch.zeros_like(op)], 1)
        y = torch.zeros(len(op), 3, 8, device=DEV)
        y[:, 2] = bits(self.answer[op, a]).float()
        m = torch.zeros(len(op), 3, dtype=torch.bool, device=DEV)
        m[:, 2] = True
        return x, y, m

    def draw(self, B):
        tr = self.pairs["train"]
        return self.seqs(tr[torch.randint(len(tr), (B,), device=DEV)])

    def score(self, net=None, pred=None):
        out = {}
        with torch.no_grad():
            for split, pairs in self.pairs.items():
                x, y, _ = self.seqs(pairs)
                p = net(x)[0][:, 2] > 0 if pred is None else pred(pairs)
                hit = p == y[:, 2].bool()
                out[split] = hit.all(1).float().mean().item()
        return out | {"held bits": hit.float().mean().item()}

    def baselines(self):
        def feats(p):
            return torch.cat(
                [F.one_hot(p[:, 0], self.OPS), F.one_hot(p[:, 1], self.SYMBOLS)], 1
            ).float()

        tr = self.pairs["train"]
        ytr = pm(bits(self.answer[tr[:, 0], tr[:, 1]]))
        code = Code(self.OPS + self.SYMBOLS, N=4096, k=256)  # room for the 1,536 pairs
        C = code(feats(tr))
        W = torch.linalg.solve(C.T @ C + 1e-2 * torch.eye(C.shape[1], device=DEV), C.T @ ytr)
        return {"nearest": self.score(pred=lambda p: nearest(feats(tr)[None], ytr[None], feats(p)[None])[0] > 0),
                "associative": self.score(pred=lambda p: code(feats(p)) @ W > 0)}  # fmt: skip


# ------------------------------------------------------------------ rename
class Rename:
    M, Q = 6, 6

    def __init__(self):
        perm = torch.randperm(256, generator=torch.Generator().manual_seed(0)).to(DEV)
        self.codes = {"train": perm[:128], "renamed": perm[128:]}

    def draw(self, B, split="train"):
        codes, M = self.codes[split], self.M
        sym = codes[torch.rand(B, len(codes), device=DEV).argsort(1)[:, :M]]
        g = torch.rand(B, M, device=DEV).argsort(1)
        j = torch.randint(M, (B, self.Q), device=DEV)
        hop = torch.randint(1, 3, (B, self.Q), device=DEV)
        once = g.gather(1, j)
        tgt = sym.gather(1, torch.where(hop == 1, once, g.gather(1, once)))
        seq = torch.cat([torch.stack([sym, sym.gather(1, g)], 2).flatten(1), sym.gather(1, j)], 1)
        T = 2 * M + self.Q
        flag = torch.zeros(B, T, 4, device=DEV)
        flag[:, 0 : 2 * M : 2, 0] = 1
        flag[:, 1 : 2 * M : 2, 1] = 1
        flag[:, 2 * M :, 2] = (hop == 1).float()
        flag[:, 2 * M :, 3] = (hop == 2).float()
        y = torch.zeros(B, T, 8, device=DEV)
        y[:, 2 * M :] = bits(tgt).float()
        m = torch.zeros(B, T, dtype=torch.bool, device=DEV)
        m[:, 2 * M :] = True
        return torch.cat([pm(bits(seq)), flag], -1), y, m, hop

    def score(self, net, pred=None, n=2048):
        out = {}
        torch.manual_seed(1)
        with torch.no_grad():
            for split in self.codes:
                x, y, m, hop = self.draw(n, split)
                p = (net(x)[0] > 0) if pred is None else pred(x)
                ok = (p == y.bool()).all(-1)[:, 2 * self.M :]
                for h in (1, 2):
                    out[f"{split} {h}"] = ok[hop == h].float().mean().item()
        return out

    def baselines(self):
        M, code = self.M, Code(8)

        def run(store):
            def pred(x):
                keys, vals, qs = x[:, 0 : 2 * M : 2, :8], x[:, 1 : 2 * M : 2, :8], x[:, 2 * M :, :8]
                p = torch.zeros(x.shape[0], x.shape[1], 8, dtype=torch.bool, device=DEV)
                p[:, 2 * M :] = store(keys, vals, qs) > 0
                return p

            return pred

        return {"nearest": self.score(None, run(nearest)),
                "associative": self.score(None, run(lambda k, v, q: delta_store(code(k), v, code(q))))}  # fmt: skip


# ------------------------------------------------------------------ compose
class Compose:
    LENGTHS = (64, 256, 1024)

    def __init__(self, name):
        self.name = name
        if name == "s3":
            els = list(itertools.permutations(range(3)))
            mul = [[els.index(tuple(a[b[i]] for i in range(3))) for b in els] for a in els]
            self.mul, self.q = torch.tensor(mul, device=DEV), 6
        else:
            self.q = 2 if name == "parity" else int(name[3:])  # modN

    def draw(self, B, T=64):
        x = torch.randint(self.q, (B, T), device=DEV)
        if self.name != "s3":
            return x, x.cumsum(1) % self.q, torch.ones_like(x, dtype=torch.bool)
        y, s = torch.empty_like(x), torch.zeros(B, dtype=torch.long, device=DEV)
        for t in range(T):
            s = self.mul[s, x[:, t]]
            y[:, t] = s
        return x, y, torch.ones_like(x, dtype=torch.bool)

    def score(self, net):
        torch.manual_seed(1)
        out = {}
        with torch.no_grad():
            for L in self.LENGTHS:
                hits = [(net(x)[0].argmax(-1) == y).float().mean().item()
                        for x, y, _ in (self.draw(16, L) for _ in range(4))]  # fmt: skip
                out[str(L)] = float(np.mean(hits))
        return out


# ------------------------------------------------------------------ nest
class Nest:
    """Brackets of K types: each step an opener, or the closer of the innermost open bracket; the
    target is the type on top of the stack after the step (0: empty)."""

    K, DEPTH = 2, 8
    SPLITS = ((64, 8), (1024, 8), (256, 16), (1024, 16))  # length, depth at most

    def draw(self, B, T=64, D=DEPTH):
        K, r = self.K, torch.arange(B, device=DEV)
        x, y = (torch.zeros(B, T, dtype=torch.long, device=DEV) for _ in range(2))
        close = torch.zeros(B, T, dtype=torch.bool, device=DEV)
        stack, dep = torch.zeros(B, D + 1, dtype=torch.long, device=DEV), torch.zeros(B, dtype=torch.long, device=DEV)
        for t in range(T):
            opn = ((torch.rand(B, device=DEV) < 0.5) | (dep == 0)) & (dep < D)
            typ = torch.randint(K, (B,), device=DEV)
            x[:, t] = torch.where(opn, typ, K + stack[r, (dep - 1).clamp_min(0)])
            stack[r, dep] = torch.where(opn, typ, stack[r, dep])
            dep = dep + torch.where(opn, 1, -1)
            y[:, t] = torch.where(dep > 0, 1 + stack[r, (dep - 1).clamp_min(0)], 0)
            close[:, t] = ~opn
        return x, y, torch.ones_like(close), close

    def score(self, net):
        """Exact on the steps after a closer, where the answer is the bracket reopened, by length/depth."""
        torch.manual_seed(1)
        out = {}
        with torch.no_grad():
            for L, D in self.SPLITS:
                hit = n = 0
                for x, y, _, c in (self.draw(16, L, D) for _ in range(4)):
                    hit, n = hit + (net(x)[0].argmax(-1) == y)[c].sum().item(), n + int(c.sum())
                out[f"{L}/{D}"] = hit / n
        return out


# ------------------------------------------------------------------ increment
class Increment:
    DEMO, W = 8, 4

    def __init__(self):
        tab = np.array(
            list(itertools.product(range(4), repeat=4))
        )  # entry for key 2b + s: 2 out + next
        self.init = torch.tensor(np.repeat([0, 1], 256), device=DEV)
        self.tab = torch.tensor(np.vstack([tab, tab]), device=DEV)
        allx = bits(torch.arange(256, device=DEV))
        sig = self.run(
            torch.arange(512, device=DEV)[:, None].expand(512, 256), allx[None].expand(512, 256, 8)
        )
        _, cls = torch.unique(sig.flatten(1), dim=0, return_inverse=True)
        inc = self.find(1, (0, 2, 2, 1))
        reps = torch.tensor(
            [int((cls == c).nonzero()[0]) for c in range(int(cls.max()) + 1)], device=DEV
        )
        rest = reps[cls[reps] != cls[inc]]
        held = torch.rand(len(rest), generator=torch.Generator().manual_seed(0)).to(DEV) < 0.1
        self.rules = {
            "train": rest[~held],
            "held": rest[held],
            "increment": torch.tensor([inc], device=DEV),
        }
        self.reps = reps  # one rule per behaviour

    def find(self, init, entries):
        hit = (self.init == init) & (self.tab == torch.tensor(entries, device=DEV)).all(1)
        return int(hit.nonzero()[0])

    def run(self, r, x):
        """Outputs of rules r (...) on bits x (..., L), least significant first."""
        s, out = self.init[r], torch.empty_like(x)
        for j in range(x.shape[-1]):
            e = self.tab[r, 2 * x[..., j] + s]
            out[..., j], s = e >> 1, e & 1
        return out

    def draw(self, B, split="train", L=DEMO):
        pool = self.rules[split]
        r = pool[torch.randint(len(pool), (B,), device=DEV)]
        xd = bits(torch.rand(B, 256, device=DEV).argsort(1)[:, :2])  # two distinct bytes (B, 2, 8)
        xq = torch.randint(2, (B, L), device=DEV)
        yd, yq = self.run(r[:, None].expand(B, 2), xd), self.run(r, xq)
        demo = torch.zeros(B, 2, self.DEMO, 5, device=DEV)
        demo[..., 0], demo[..., 1], demo[..., 2] = pm(xd), pm(yd), 1
        demo[:, :, 0, 4] = 1
        q = torch.zeros(B, L, 5, device=DEV)
        q[..., 0], q[..., 3], q[:, 0, 4] = pm(xq), 1, 1
        x = torch.cat([demo.flatten(1, 2), q], 1)
        y = torch.zeros(B, x.shape[1], 1, device=DEV)
        y[:, 2 * self.DEMO :, 0] = yq.float()
        m = torch.zeros(B, x.shape[1], dtype=torch.bool, device=DEV)
        m[:, 2 * self.DEMO :] = True
        return x, y, m, (xd, yd, xq, yq)

    def score(self, net=None, pred=None, n=512):
        torch.manual_seed(1)
        out = {}
        with torch.no_grad():
            for split, L in (
                ("increment", 8),
                ("increment", 16),
                ("increment", 32),
                ("held", 8),
                ("held", 32),
            ):
                x, y, m, raw = self.draw(n, split, L)
                p = (net(x)[0][..., 0] > 0)[:, 2 * self.DEMO :] if pred is None else pred(raw)
                out[f"{split} {L}"] = (p == raw[3].bool()).all(1).float().mean().item()
        return out

    def windows(self, xb):
        """Each position's last W input bits within its segment, 0 before the start. (..., L, W)"""
        v = F.pad(pm(xb), (self.W - 1, 0))
        return v.unfold(-1, self.W, 1)

    def baselines(self):
        code = Code(self.W)

        def lookup(store):
            def pred(raw):
                xd, yd, xq, _ = raw
                fk, v, fq = (
                    self.windows(xd).flatten(1, 2),
                    pm(yd).flatten(1)[..., None],
                    self.windows(xq),
                )
                return store(fk, v, fq)[..., 0] > 0

            return pred

        def search(raw):  # the commonest whole output of the behaviours both demonstrations allow
            xd, yd, xq, _ = raw
            E, R = xd.shape[0], len(self.reps)
            r = self.reps[:, None].expand(R, E)
            ok = (
                (self.run(r[..., None].expand(R, E, 2), xd[None].expand(R, E, 2, 8)) == yd)
                .all(-1)
                .all(-1)
            )
            outs = self.run(r, xq[None].expand(R, *xq.shape))
            seq = (outs << torch.arange(outs.shape[-1], device=DEV)).sum(-1)  # (R, E) as integers
            best = torch.stack([v[c.argmax()] for v, c in
                                (seq[ok[:, e], e].unique(return_counts=True) for e in range(E))])  # fmt: skip
            return bits(best, outs.shape[-1]).bool()

        return {"nearest": self.score(pred=lookup(nearest)),
                "associative": self.score(pred=lookup(lambda k, v, q: delta_store(code(k), v, code(q)))),
                "search": self.score(pred=search)}  # fmt: skip


# ------------------------------------------------------------------ recall
class Recall:
    """Multi-query associative recall (Zoology's MQAR): n key-value pairs, then every key again in a
    new order, each to be answered with its value. Keys and values are tokens from two disjoint
    sets of 1,024. Attention's cache grows with n; a fixed state must hold n pairs."""

    KEYS = 1024

    def __init__(self, n):
        self.n = n

    def draw(self, B):
        n, K = self.n, self.KEYS
        keys = torch.rand(B, K, device=DEV).argsort(1)[:, :n]
        vals = K + torch.randint(K, (B, n), device=DEV)
        order = torch.rand(B, n, device=DEV).argsort(1)
        x = torch.cat([torch.stack([keys, vals], 2).flatten(1), keys.gather(1, order)], 1)
        y = torch.zeros_like(x)
        y[:, 2 * n :] = vals.gather(1, order)
        m = torch.zeros_like(x, dtype=torch.bool)
        m[:, 2 * n :] = True
        return x, y, m

    def score(self, net):
        """Recall at the trained n and at 2n and 4n pairs (keys permitting): what the state holds."""
        torch.manual_seed(1)
        out, n0 = {}, self.n
        with torch.no_grad():
            for n in (n0, 2 * n0, 4 * n0):
                if n > self.KEYS:
                    break
                self.n = n
                hits = [(net(x)[0].argmax(-1) == y)[m].float().mean().item()
                        for x, y, m in (self.draw(32 * n0 // n) for _ in range(4))]  # fmt: skip
                out[f"{n} pairs"] = float(np.mean(hits))
        self.n = n0
        return out


# ------------------------------------------------------------------ runner
def job(args):
    test, learner, seed, lr, steps = args
    kind = "compose" if test in ("parity", "s3") or test.startswith("mod") else test.rstrip("0123456789")
    steps = steps or STEPS[kind]
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(seed)
    t0 = time.time()
    if kind == "compose":
        t = Compose(test)
        net = fit(make(learner, t.q, t.q, True), t.draw, steps, bce=False)
    elif test == "combine":
        t = Combine()
        net = fit(make(learner, 1 + t.OPS + t.SYMBOLS, 8, True), t.draw, steps, bce=True)
    elif kind == "recall":
        t = Recall(int(test[6:]))
        net = fit(
            make(learner, 2 * t.KEYS, 2 * t.KEYS, True), t.draw, steps, bce=False, lr=lr
        )
    elif test == "nest":
        t = Nest()
        net = fit(make(learner, 2 * t.K, t.K + 1, True), t.draw, steps, bce=False)
    elif test == "rename":
        t = Rename()
        net = fit(make(learner, 12, 8, False), t.draw, steps, bce=True)
    else:
        t = Increment()
        net = fit(make(learner, 5, 1, False), t.draw, steps, bce=True)
    return test, learner, seed, params(net), t.score(net), time.time() - t0


def table(test, rows):
    cols = list(next(iter(rows.values()))[0].keys())
    print(f"\n{test}" + "".join(f"{c:>13s}" for c in cols))
    for name, runs in rows.items():
        cells = []
        for c in cols:
            v = [f"{r[c]:.2f}" for r in runs if c in r]
            cells.append("-" if not v else min(v) if min(v) == max(v) else f"{min(v)}-{max(v)}")
        print(f"{name:12s}" + "".join(f"{c:>13s}" for c in cells))


def own_cache(slots):
    """Each worker its own Triton cache: on Windows two processes publishing one kernel collide."""
    os.environ["TRITON_CACHE_DIR"] = str(Path(os.getenv("TRITON_HOME", Path.home())) / ".triton" / f"cache-worker{slots.get()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "tests", nargs="*", default=["combine", "rename", "parity", "mod5", "s3", "increment"]
    )
    p.add_argument("--learners", nargs="*", default=["lobe", "lobe-beta2", "transformer"])
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--lr", type=float, default=LR, help="recall's learning rate")
    p.add_argument("--steps", type=int, help="every test's steps (default STEPS)")
    a = p.parse_args()
    t0 = time.time()
    jobs = [(t, ln, s, a.lr, a.steps) for t in a.tests for ln in a.learners for s in range(a.seeds)]
    results: dict = {t: {} for t in a.tests}
    ctx = mp.get_context("spawn")
    slots = ctx.Queue()
    for w in range(a.workers):
        slots.put(w)
    with ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=own_cache, initargs=(slots,)) as ex:
        for test, learner, seed, n, score, wall in ex.map(job, jobs):
            print(f"  {test} {learner} seed {seed}: {n} params, {wall:.0f} s, "
                  + ", ".join(f"{k} {v:.3f}" for k, v in score.items()), flush=True)  # fmt: skip
            results[test].setdefault(learner, []).append(score)
    for test in a.tests:
        base = {"combine": Combine, "rename": Rename, "increment": Increment}.get(test)
        if base:
            results[test] |= {k: [v] for k, v in base().baselines().items()}
        table(test, results[test])
    print(f"\n{(time.time() - t0) / 60:.1f} min")
