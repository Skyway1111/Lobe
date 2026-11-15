"""The Lobe layer (architecture.md) and its comparators on one residual-stream interface.

Every layer maps (h, state) to (h, state). state None: no carry; (): start a carry; otherwise the
last call's, so consecutive chunks match one call over their concatenation.
"""

from __future__ import annotations

import itertools
import math
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from lobe.kernels import counts, kth, lscan, pk_code, qmul, relu2, scan, sparse_delta, squared, top


def full(t: torch.Tensor) -> torch.Tensor:
    """fp32 for a 16-bit tensor (autocast's output), anything else as it is."""
    return t.float() if t.dtype in (torch.bfloat16, torch.float16) else t


def lowp(t: torch.Tensor) -> torch.Tensor:
    """t in autocast's dtype while it is on: one cast for every product that reads t, not one each."""
    return t.to(torch.get_autocast_dtype("cuda")) if t.is_cuda and torch.is_autocast_enabled("cuda") else t


_ON = {}


def on(table, like):
    """A constant table on like's device and dtype, copied once: a copy from the CPU each call
    cannot be captured in a CUDA graph."""
    key = (id(table), like.device, like.dtype)
    if key not in _ON:
        _ON[key] = table.to(like)
    return _ON[key]


def code(a: torch.Tensor, k: int, norm: bool = True, bits: int = 32):
    """Kenyon cells: the top k of a, rectified, L2-normalized unless not norm, as (indices,
    values), each (..., k). bits: the selection's resolution (`top`)."""
    a = full(a)  # selection and values in fp32 under autocast
    idx = top(a, k, bits)
    v = F.relu(a.gather(-1, idx))
    return idx, v / (v.norm(dim=-1, keepdim=True) + 1e-6) if norm else v


class ProductKey(nn.Module):
    """Scores for m1 x m2 units from an m1- and an m2-wide projection, unit (i, j) scored a_i + b_j
    (product keys, Lample 2019): (m1 + m2) d weights in place of m1 m2 d."""

    def __init__(self, d, m1, m2, heads=1, rank=0):
        super().__init__()
        self.shared = nn.Linear(d, rank, bias=False) if rank else nn.Identity()
        self.a, self.b = nn.Linear(rank or d, heads * m1), nn.Linear(rank or d, heads * m2)
        self.out_features, self.m2, self.heads = m1 * m2, m2, heads  # units a head

    def forward(self, x):
        return (self.a(x)[..., :, None] + self.b(x)[..., None, :]).flatten(-2)

    def code(self, x, k):
        """`code` over the m1 m2 scores without forming them (`pk_code`)."""
        x = self.shared(x)
        i, v = pk_code(full(self.a(x)).unflatten(-1, (self.heads, -1)),
                       full(self.b(x)).unflatten(-1, (self.heads, -1)), k)  # fmt: skip
        return (i, v) if self.heads > 1 else (i[..., 0, :], v[..., 0, :])


@torch.no_grad()
def int8_rows(F_):
    """F's rows in int8, each with a 16-bit scale (absolute maximum / 127); quantizing with the
    rounded scale makes a stored F requantize to itself."""
    scale = (F_.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-7).half()
    return torch.round(F_ / scale.float()).clamp_(-127, 127).to(torch.int8), scale


def dense(idx, v, N):
    return v.new_zeros(*v.shape[:-1], N).scatter_(-1, idx, v)


@torch.compile(dynamic=False)
def agree(R, Wm, w, H: int, with_cos: bool = False):
    """Each of H memories' reads times 2 sigmoid(w0 cos + w1), cos between its output W_h r_h and
    the others' summed, from one product with Q = W^T W and its diagonal blocks: cross_h = r_h .
    (Q r)_h = o_h . y, own_h = |o_h|^2. with_cos: also cos (B, T, H)."""
    Q = Wm.T @ Wm
    Qd = Q * torch.block_diag(*Q.new_ones(H, Q.shape[0] // H, Q.shape[0] // H))
    cross, own = (R.repeat(1, 1, 2) * (R @ torch.cat([Q, Qd], 1))).unflatten(-1, (2, H, -1)).sum(-1).unbind(-2)
    rest = cross.sum(-1, keepdim=True) - 2 * cross + own  # |sum of the others|^2
    cos = (cross - own) / ((own * rest).clamp_min(1e-12).sqrt())
    out = (R.unflatten(-1, (H, -1)) * (2 * torch.sigmoid(w[0] * cos + w[1]))[..., None]).flatten(-2)
    return (out, cos) if with_cos else out


@torch.compile(dynamic=False)
def gated(zg, u):
    """The latch's terms, 1 - g and g u with g = sigmoid(zg), in fp32: one kernel each way."""
    g = torch.sigmoid(zg.float())
    return 1 - g, g * u.float()


def rows(x, *ws):
    """x (G B, T, d) as (G, B, T, d) beside G layers' stacked per-channel weights (G, d, ...), each as
    (G, 1, 1, d, ...): what broadcasts a group's own weights over its part of the batch."""
    return x.unflatten(0, (ws[0].shape[0], -1)), *(w[:, None, None] for w in ws)


@torch.compile(dynamic=False)
def causal(xin, w, b):
    """The depthwise convolution (`nn.Conv1d` with groups = d, weight (d, 1, K)) over (B, T + K - 1, d)
    channels-last, out_t = b + sum_j w_j xin_{t + j}: one kernel each way, no transposes. Weights
    (G, d, 1, K) and (G, d): G layers' (`Lobe`'s groups)."""
    T, K = xin.shape[1] - w.shape[-1] + 1, w.shape[-1]
    if w.dim() == 4:
        xin, w, b = rows(xin, w, b)
        return (b + sum(w[..., 0, j] * xin[:, :, j : j + T] for j in range(K))).flatten(0, 1)
    return b + sum(w[:, 0, j] * xin[:, j : j + T] for j in range(K))


@torch.compile(dynamic=False)
def mixed(h, out, cv, w, b):
    """The sequential block's stream and the slow code's input, h + out and LN2(h + out) + cv, one
    kernel each way."""
    h = h + out
    x = norm(h, w, b)
    return h, x if cv is None else x + cv


def norm(x, w, b):
    """LayerNorm over the last axis; w and b (G, d): G layers', each on its part of the batch."""
    if w.dim() == 1:
        return F.layer_norm(x, x.shape[-1:], w, b)
    x, w, b = rows(F.layer_norm(x, x.shape[-1:]), w, b)
    return (x * w + b).flatten(0, 1)


class Linears(nn.Module):
    """G linear maps as one product: the batch's g-th of G equal parts through map g, x (G B, ..., i)
    to (G B, ..., o); each initialized as `nn.Linear`."""

    def __init__(self, G, i, o, bias=True):
        super().__init__()
        ls = [nn.Linear(i, o, bias=bias) for _ in range(G)]
        self.weight = nn.Parameter(torch.stack([m.weight for m in ls]))
        self.bias = nn.Parameter(torch.stack([m.bias for m in ls])) if bias else None
        self.out_features = o

    def forward(self, x):
        G, o, i = self.weight.shape
        x3, w = x.reshape(G, -1, i), self.weight.mT
        y = torch.bmm(x3, w.to(x3.dtype)) if self.bias is None else torch.baddbmm(self.bias[:, None].to(x3.dtype), x3, w.to(x3.dtype))
        return y.view(*x.shape[:-1], o)


class Norms(nn.Module):
    """G LayerNorms, each on its part of the batch (`norm`)."""

    def __init__(self, G, d):
        super().__init__()
        self.weight, self.bias, self.normalized_shape = nn.Parameter(torch.ones(G, d)), nn.Parameter(torch.zeros(G, d)), (d,)

    def forward(self, x):
        return norm(x, self.weight, self.bias)


class Convs(nn.Module):
    """G depthwise convolutions' weights, each initialized as `nn.Conv1d`'s (`causal` runs them)."""

    def __init__(self, G, d, K):
        super().__init__()
        cs = [nn.Conv1d(d, d, K, groups=d) for _ in range(G)]
        self.weight, self.bias = nn.Parameter(torch.stack([c.weight for c in cs])), nn.Parameter(torch.stack([c.bias for c in cs]))


class Lobe(nn.Module):
    grown = 0  # splits of every fast unit so far (`split`): a serving-time setting
    trace = None  # a dict: the next forward records what rules.py's credit reads
    """architecture.md, The layer. N, k: the code. fast_N, fast_k: the compartments' own code;
    without them the compartments share the slow code. dv: the width of the values the
    compartments store (F is dv x N). conv: the causal convolution's width, 0 for none. beta_max 2
    gives the compartments' transitions negative eigenvalues. raw: the slow code unnormalized (two
    codes). latch: a gated integrator beside the compartments, with read gates on it and on the
    fast read. hash False: no fast compartment (the latch alone). exact: quaternion rings snap to
    2I. bits: the codes' selection resolution. forget: use counts, forgotten at that rate, divide
    the write vector. bregs: Boolean registers. square: square the slow code's activations.
    write: the write rate apart from the erase rate, a ratio a value channel, F += beta (rho * u -
    F k) k^T with rho in (0, 2), 1 at the start. pk: the fast code's units addressed as an m x m
    grid (pk m) or m1 x m2 (pk (m1, m2)), `ProductKey`. fast_dv: the width of the values F stores,
    from their own map, the latch keeping dv. state_bits 8: F carried between calls in int8, a
    16-bit scale a unit's row (`int8_rows`); without gradient on the GPU the kernel updates the
    int8 rows in place, a written row requantized once a chunk. fast_heads: independent fast memories,
    each its own product key, values (fast_dv / heads wide) and rate. pk_rank: the product keys
    read x through a shared projection of that rank. aregs {p: n}: n affine registers over F_p,
    each step one of the p^2 maps s -> a s + b mod p, a and b each its own softmax's argmax
    (straight-through, `Affine`), exact at any length. seq: a sequential block, the slow code
    reading LN2(h + the memories', latch's, rings' and registers' outputs) + the convolution's
    term, so it processes what this layer retrieved (needs the fast code apart: fast_N). st: the
    fast code and recall's query straight-through, forward their top k, backward as the code over
    every unit (relu(a) / |relu(a)|), so a read has a gradient toward an address it did not
    select (solved densely). groups G: G independent layers as one, their weights stacked on a
    leading axis and the batch G equal parts, part g through layer g, so each kernel runs all G
    (an agent's modules, a population); plain codes only."""

    def __init__(self, d, N=None, k=None, fast_N=None, fast_k=None, modes=("predict", "recall"),
                 usage=True, rings=16, quats=0, quiet=True, beta_max=1.0, chunk=256, dv=None,
                 conv=4, raw=False, latch=False, hash=True, exact=False, bits=32, forget=None,
                 bregs=0, square=False, write=0, pk=0, fast_dv=None, state_bits=32, fast_heads=1,
                 pk_rank=0, aregs=None, agree=False, seq=False, st=False, groups=1):  # fmt: skip
        super().__init__()
        assert groups == 1 or not (pk or agree), "groups: plain codes only"
        self.groups = groups
        Linear = nn.Linear if groups == 1 else partial(Linears, groups)
        self.chunk = chunk
        self.N = N or 4 * d
        self.k = k or max(1, self.N // 16)
        self.fast_k = fast_k or (max(1, fast_N // 16) if fast_N else self.k)
        self.modes, self.usage, self.rings, self.beta_max = tuple(modes), usage, rings, beta_max
        if not hash:
            self.modes = self.modes[:1] if latch else ()
        self.quats, self.raw, self.latch, self.hash, self.bits = quats, raw, latch, hash, bits
        self.forget, self.bregs = forget, bregs
        self.square = square
        if bregs:  # Boolean registers: each step one of s, 1 - s, 0, 1 (straight-through)
            self.W_bs = Linear(d, 4 * bregs)
            self.W_br = Linear(bregs, d, bias=False)
        self.aregs = dict(aregs or {})
        self.W_as = nn.ModuleDict({str(p): Linear(d, n * 2 * p) for p, n in self.aregs.items()})
        self.W_ar = nn.ModuleDict({str(p): Linear(n * p, d, bias=False) for p, n in self.aregs.items()})
        self.ln = nn.LayerNorm(d) if groups == 1 else Norms(groups, d)
        self.cw, dv = conv, dv or d
        self.conv = (nn.Conv1d(d, d, conv, groups=d) if groups == 1 else Convs(groups, d, conv)) if conv > 1 else None  # fed the last cw-1 first
        self.fast_heads = fast_heads if hash else 1
        self.W_e = Linear(d, self.N)
        self.slow = Linear(self.N, d, bias=False)
        pk = (pk, pk) if isinstance(pk, int) else pk
        if pk[0]:
            assert pk[0] * pk[1] == fast_N, "pk addresses an m1 x m2 grid of the fast units"
        self.W_f = ((ProductKey(d, *pk, fast_heads, pk_rank) if pk[0] else Linear(d, fast_N))
                    if fast_N and hash else None)  # fmt: skip
        self.fast_dv, self.state_bits = (fast_dv if hash else None), state_bits
        fdv = fast_dv or dv
        if latch:  # s_t = (1 - g_t) s_{t-1} + g_t u_t of the first compartment's values, a gate
            # per value, read through its own map; a scalar read gate on it and on the fast read
            self.W_g, self.W_o = Linear(d, dv), Linear(d, 2 if hash else 1)
            self.W_l = Linear(dv, d, bias=False)
            with torch.no_grad():  # time constants log-uniform over 1 to 256 steps at the start
                gate = torch.logspace(0, -math.log10(256), dv)
                self.W_g.bias.copy_(torch.logit(gate.clamp(1e-4, 1 - 1e-4)))
        self.W_q = Linear(d, fast_N or self.N) if hash and "recall" in self.modes else None
        self.W_u = nn.ModuleDict({m: Linear(d, dv, bias=False) for m in self.modes})
        self.W_b = nn.ModuleDict({m: Linear(d, self.fast_heads) for m in self.modes} if hash else {})

        if self.fast_dv:  # F's own values; W_u then feeds the latch alone
            self.W_uf = nn.ModuleDict({m: Linear(d, fdv, bias=False) for m in self.modes})
        self.W_m = nn.ModuleDict(
            {m: Linear(fdv, d, bias=False) for m in self.modes} if hash else {}
        )
        self.agree = agree
        if agree and hash:  # each memory's read gated by its agreement with the others', 1 at the start
            self.W_ag = nn.Parameter(torch.zeros(2, self.fast_heads))
        self.write = write if hash else 0
        if self.write:  # zero: rho = 2 sigmoid(0) = 1, the coupled rule, at the start
            self.W_w = nn.ModuleDict({m: Linear(d, fdv) for m in self.modes})
            for lin in self.W_w.values():
                nn.init.zeros_(lin.weight), nn.init.zeros_(lin.bias)
        self.exact = exact  # quaternion rings snap to the binary icosahedral group
        if rings:
            self.W_th = Linear(d, rings)
            self.W_p = Linear(2 * rings, d, bias=False)
        if quats:
            self.W_om = Linear(d, 3 * quats)
            self.W_r = Linear(9 * quats, d, bias=False)
        if quiet:  # rings, registers and recall start nearly unread: read only where reading pays
            with torch.no_grad():
                for lin in self.W_ar.values():  # read at once, useless ones fit counts inexactly
                    lin.weight.mul_(0.01)
                if rings:
                    self.W_p.weight.mul_(0.01)
                if quats:
                    self.W_r.weight.mul_(0.01)
                    self.W_om.weight.mul_(0.01)  # turns start near the identity
                    self.W_om.bias.mul_(0.01)
                if hash and "recall" in self.modes:
                    self.W_m["recall"].weight.mul_(0.01)
        self.seq, self.st = seq, st
        assert not (st and pk[0]), "st: a plain fast code"
        if seq:
            assert fast_N or not (hash and self.modes), "seq needs the fast code apart (fast_N)"
            self.ln2 = nn.LayerNorm(d) if groups == 1 else Norms(groups, d)

    def compartment(self, mode, f, q, N, x, st, soft=(None, None)):  # noqa: PLR0913
        """One fast compartment over the sequence: delta_t = beta_t (u_t - F_{t-1} key_t),
        F_t = F_{t-1} + delta_t khat_t^T, read F_t q_t. f, q: the code and recall's query as
        (indices, values), each (B, T, k), over N units. On the GPU with uniform keys or forgotten
        counts the sparse kernel solves 16 steps at a time touching only the k rows of F a step
        selects, F carried updated in place (`sparse_delta`); otherwise each chunk is solved
        densely (`chunked`). st: (F (B, N, dv), use counts (B, N) or None, last code) or () or
        None, as in forward. soft: the code's and the query's straight-through surrogates (B, T, N)
        or None. Returns the reads, u and the new state."""
        u = self.W_u[mode](x)
        if not self.hash:  # the latch alone
            return u.new_zeros(()), u, None if st is None else ()
        (fi, fv), (B, T) = f, f[0].shape[:2]
        H = self.fast_heads
        if H > 1:  # each head its own memory: heads folded into the batch
            fi, fv = (t.transpose(1, 2).reshape(B * H, T, -1) for t in (fi, fv))
            f, B = (fi, fv), B * H
        shift = mode == "predict"  # the key is the last read; the first, the last call's last code
        if shift:
            (ri, rv), (ki, kv) = f, (st[2] if st else (fi.new_zeros(B, 1, fi.shape[-1]),
                                                        fv.new_zeros(B, 1, fv.shape[-1])))  # fmt: skip
        else:
            (ki, kv), (ri, rv) = f, q
        z = full(self.W_b[mode](x))
        uw = full(self.W_uf[mode](x) if self.fast_dv else u)
        if self.write:
            uw = uw * (2 * torch.sigmoid(full(self.W_w[mode](x))))
        if H > 1:
            z = z.transpose(1, 2).reshape(B, T, 1)
            uw = uw.view(B // H, T, H, -1).transpose(1, 2).reshape(B, T, -1)
        beta = self.beta_max * torch.sigmoid(z)
        F0, n0 = (st[0], st[1]) if st else (None, None)
        if isinstance(F0, torch.Tensor) and F0.shape[1] < N:  # grown since the last call
            F0 = F0.repeat_interleave(N // F0.shape[1], 1)
        gpu = ((not self.usage or self.forget) and fv.is_cuda and fv.dtype == torch.float32
               and soft[0] is None)  # fmt: skip
        int8 = gpu and self.state_bits == 8 and st is not None and not torch.is_grad_enabled()
        if isinstance(F0, tuple) and not int8:  # int8 rows and their scales, read in fp32
            F0 = F0[0].float() * F0[1].float()
        if shift and (self.forget or not gpu):  # every step's key
            ki, kv, shift = torch.cat([ki, ri[:, :-1]], 1), torch.cat([kv, rv[:, :-1]], 1), False
        elif shift:
            ki, kv = ki[:, 0], kv[:, 0]
        kh = None
        if self.forget:
            n, n0 = counts(ki, kv, N, self.forget, n0)
            kw = kv / n
            kh = kw / (kv * kw).sum(-1, keepdim=True).clamp_min(1e-12)
        if gpu:
            if F0 is None:
                F0 = fv.new_zeros(B, N, uw.shape[-1], dtype=torch.int8 if int8 else None)
                F0 = (F0, fv.new_zeros(B, N, 1, dtype=torch.float16)) if int8 else F0
            R, Fm = sparse_delta(ki, kv, ri, rv, uw, beta, F0, shift, kh, keep=st is not None)
        else:
            key, read = dense(ki, kv, N), dense(ri, rv, N)
            if soft[0] is not None:  # the forward unchanged, the gradient through every unit
                sk, sr = soft if mode != "predict" else (F.pad(soft[0][:, :-1], (0, 0, 1, 0)), soft[0])
                key, read = key + sk - sk.detach(), read + sr - sr.detach()
            if kh is not None:
                khat = dense(ki, kh, N)
            elif self.usage:  # use counts so far, this step's included, at each active unit
                n0 = key.new_zeros(B, N) if n0 is None else n0
                with torch.no_grad():
                    cum = key.new_zeros(B, T, N).scatter_(-1, ki, (kv > 0).to(key.dtype)).cumsum(1)
                    n = n0.gather(1, ki.flatten(1)).view_as(kv) + 1 + cum.gather(-1, ki)
                kw = kv / n
                khat = dense(
                    ki,
                    kw / (kv * kw).sum(-1, keepdim=True).clamp_min(torch.finfo(kw.dtype).tiny),
                    N,
                )
                n0 = n0 + cum[:, -1]
            else:  # the key is L2-normalized, so khat = key / (key . key) is the key
                khat = key
            R, Fm = chunked(key, khat, read, uw, beta, None if F0 is None else F0.transpose(1, 2),
                            self.chunk, st is not None, shifted=mode == "predict")  # fmt: skip
            Fm = None if Fm is None else Fm.transpose(1, 2)
        if self.trace is not None:

            def reread(v):  # the same memory written with values v from zero (rules.py: the values' credit)
                if gpu:
                    return sparse_delta(ki, kv, ri, rv, v, beta, v.new_zeros(B, N, v.shape[-1]), shift, kh, keep=False)[0]
                return chunked(key, khat, read, v, beta, None, self.chunk, False, shifted=mode == "predict")[0]

            self.trace["reread"] = reread
        if self.state_bits == 8 and st is not None and not int8:
            Fm = int8_rows(Fm)
        new = None if st is None else (Fm, n0, (fi[:, -1:].clone(), fv[:, -1:].clone()))  # views break compile
        if H > 1:
            R = R.view(B // H, H, T, -1).transpose(1, 2).reshape(B // H, T, -1)
        return R, u, new

    def split(self, x, fi, fv):
        """Unit u after g splits is u 2^g + the bits of its g planes, the first split's highest: a
        split doubles F's rows (each child its parent's row), and contexts sharing a unit stay
        together in proportion to the angle between their key projections."""
        z = full(self.W_f.shared(x))  # (B, T, r)
        H, N = self.fast_heads, self.W_f.out_features
        if getattr(self, "_planes", None) is None:  # fixed random planes, up to 8 splits
            g = torch.Generator(device="cpu").manual_seed(1234)
            self._planes = torch.randn(8, H, N, z.shape[-1], generator=g).to(z)
        idx = fi if H > 1 else fi[..., None, :]  # (B, T, H, k)
        child, hh = idx << self.grown, torch.arange(H, device=z.device)[:, None]
        for lvl in range(self.grown):
            bit = (self._planes[lvl][hh, idx] * z[:, :, None, None, :]).sum(-1) > 0
            child = child + (bit.long() << (self.grown - 1 - lvl))
        return (child if H > 1 else child[..., 0, :]), fv

    def forward(self, h, state=None):
        """state: one entry a compartment, then (the convolution's last inputs, ring phases,
        quaternions)."""
        nm = len(self.modes)
        tail, phi0, q0 = state[nm][:3] if state else (None, 0.0, None)
        x0 = self.ln(h)
        B, T, d = h.shape
        lag = max(self.cw - 1, 0)
        xin = torch.cat([x0.new_zeros(B, lag, d) if tail is None else tail, x0], 1)
        cv = None if self.conv is None else causal(xin, self.conv.weight, self.conv.bias)
        x = lowp(x0 if cv is None else x0 + cv)
        if self.trace is not None:
            self.trace.update(h=h, xin=xin, x=x)
        fast_raw = self.W_f is not None or not self.hash  # the slow code stands alone
        if self.seq:  # the slow code runs last, on what this layer's other parts wrote
            out, ci = 0.0, None
        else:
            out, ci = self.slow_out(x, fast_raw)
        f = q = Nf = None
        soft = (None, None)
        if nm and self.hash and self.grown:  # each unit's child by its splits' planes
            f = self.split(x, *self.W_f.code(x, self.fast_k))
            Nf, q = self.W_f.out_features << self.grown, None
        elif nm and self.hash:
            af = None if self.W_f is None or isinstance(self.W_f, ProductKey) else self.W_f(x)
            f = (ci if self.W_f is None else self.W_f.code(x, self.fast_k)
                 if af is None else code(af, self.fast_k, bits=self.bits))
            Nf = self.N if self.W_f is None else self.W_f.out_features
            aq = None if self.W_q is None else self.W_q(x)
            q = None if aq is None else code(aq, self.fast_k)
            if self.st:
                soft = tuple(None if a is None else F.normalize(F.relu(full(a)), dim=-1) for a in (af, aq))
        if self.grown != getattr(self, "_level", 0) and state and getattr(self, "_x_last", None) is not None:
            li, lv = self.split(self._x_last, *self.W_f.code(self._x_last, self.fast_k))  # the last key, regrown
            Bh = li.shape[0] * self.fast_heads
            state = [(state[0][0], state[0][1], (li.transpose(1, 2).reshape(Bh, 1, -1),
                                                 lv.transpose(1, 2).reshape(Bh, 1, -1))), *state[1:]]  # fmt: skip
        if isinstance(self.W_f, ProductKey) and state is not None:  # for a split's regrown first key
            self._x_last, self._level = x[:, -1:].detach(), self.grown
        news, latch = [], None
        for i, mode in enumerate(self.modes):
            R, u, nw = self.compartment(mode, f, q, Nf, x, None if state is None else (state[i] if state else ()),
                                        soft)  # fmt: skip
            if self.trace is not None and R.dim():
                self.trace["R"] = R
            if self.agree and R.dim():
                R = agree(R, self.W_m[mode].weight, self.W_ag, self.fast_heads)
            if self.latch and i == 0:
                zg, l0 = self.W_g(x), state[nm + 1] if state else None
                sl = lscan(*gated(zg, u), l0)
                latch = sl[:, -1]
                o = torch.sigmoid(full(self.W_o(x)))
                if self.trace is not None:
                    self.trace.update(u=u, zg=zg, l0=l0, sl=sl, o=o)
                if self.hash:
                    R = o[..., :1] * R
                out = out + self.W_l(o[..., -1:] * sl)
            if R.dim():  # a latch-only layer has no fast read
                out = out + self.W_m[mode](R)
            news.append(nw)
        if latch is not None:
            news.append(latch)
        phi_last = 0.0
        x0 = full(x0)  # turns in fp32: a bf16 turn's rounding compounds over every step
        if self.rings:  # pure rotations, one phase a ring, selected by this step's own input
            with torch.autocast("cuda", enabled=False):
                phi = torch.cumsum(self.W_th(x0), 1) + phi0
            phi_last = torch.remainder(phi[:, -1:], 2 * math.pi)
            out = out + self.W_p(torch.cat([phi.cos(), phi.sin()], -1))
        q_last = None
        if self.quats:  # quaternion rings: q_t = q_{t-1} exp(w_t), non-commuting turns
            with torch.autocast("cuda", enabled=False):
                w = self.W_om(x0).view(B, T, self.quats, 3)
            a = w.norm(dim=-1, keepdim=True)
            r = torch.cat([a.cos(), w * torch.sinc(a / math.pi)], -1)
            if self.exact:  # the nearest of 2I's 120 (straight-through): products stay in the group
                g = on(_2I, r)
                r = r + (g[(r @ g.T).argmax(-1)] - r).detach()
            q = scan(r)
            if q0 is not None:
                q = qmul(q0, q)
            q_last = q[:, -1:]
            if self.exact:  # the carried state back on its group element: exact at any length
                g = on(_2I, q_last)
                q_last = g[(q_last @ g.T).argmax(-1)]
            out = out + self.W_r(rotation(q).flatten(2))
        b_last = None
        if self.bregs:  # s_t = a_t s_{t-1} + b_t, (a, b) one of (1, 0), (-1, 1), (0, 0), (0, 1)
            p = torch.softmax(full(self.W_bs(x)).view(B, T, self.bregs, 4), -1)
            hard = F.one_hot(p.argmax(-1), 4).to(p.dtype)
            p = p + (hard - p).detach()
            ab = on(_BOOL, p)
            a, b = p @ ab[:, 0], p @ ab[:, 1]
            b0 = state[nm][3] if state and len(state[nm]) > 3 else None
            sreg = lscan(a, b, b0)
            b_last = sreg[:, -1]
            out = out + self.W_br(2 * sreg - 1)
        a_last = {}
        for p, n in self.aregs.items():  # s_t = a_t s_{t-1} + b_t mod p, (a_t, b_t) by the step's argmax
            pa, pb = torch.softmax(full(self.W_as[str(p)](x)).view(B, T, n, 2, p), -1).unbind(-2)
            pi = (pa[..., :, None] * pb[..., None, :]).flatten(-2)  # a and b chosen apart
            a0 = state[nm][4].get(p) if state and len(state[nm]) > 4 else None
            xs = Affine.apply(pi, x.new_zeros(B, n, dtype=torch.long) if a0 is None else a0, p)
            a_last[p] = xs[:, -1].argmax(-1)
            out = out + self.W_ar[str(p)](xs.flatten(2))
        if self.seq:
            h, x2 = mixed(h, out, cv, self.ln2.weight, self.ln2.bias)
            if self.trace is not None:
                self.trace.update(h1=h, x2=x2)
            out = self.slow_out(x2, fast_raw)[0]
        tail_state = (xin[:, xin.shape[1] - lag :], phi_last, q_last, b_last, a_last)
        if state is None:
            return h + out, None
        return h + out, (*news[:nm], tail_state, *news[nm:])

    def slow_out(self, x, fast_raw):
        """The slow compartment's output and the slow code's (indices, values) for a fast
        compartment that shares it; dense and squared under bf16 autocast, one fused kernel each
        way (`squared`)."""
        if (self.groups == 1 and self.raw and fast_raw and self.square and self.k >= self.N and x.is_cuda
                and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16):
            return squared(x, self.W_e.weight, self.W_e.bias, self.slow.weight), None
        c, ci = self.slow_code(x, fast_raw)
        return self.slow(c), ci

    def slow_code(self, x, fast_raw):
        """The slow code of x and, when it is selected by indices, (indices, values) for a fast
        compartment that shares it."""
        if self.raw and fast_raw and self.k >= self.N:  # dense, in the products' dtype (bf16 under autocast)
            a = self.W_e(x)
            return (relu2(a) if self.square else F.relu(a)), None
        if self.raw and fast_raw:  # rectified, its k largest kept in place: no indices needed
            a = full(self.W_e(x))
            c = torch.where(a >= kth(a, self.k, self.bits), F.relu(a), 0.0)
            return (c.square() if self.square else c), None
        ci = code(self.W_e(x), self.k, not (self.raw and fast_raw), bits=self.bits)
        c = dense(*ci, self.N)
        return (c.square() if self.square else c), ci


@torch.autocast("cuda", enabled=False)
def chunked(key, khat, read, u, beta, F0, C, carry, shifted=False):
    """The delta rule over (B, T, .) in chunks of C: within a chunk,
    (I + diag(beta) A) delta = diag(beta) (u - key F^T) with A_tj = key_t . khat_j for j < t, then
    F += delta^T khat. shifted: key_t is read_{t-1}, so A and key F^T are the reads' products a row
    down. Returns each step's read F_t read_t and, if carry, the last F."""
    B, T, N = key.shape
    C = min(C, T)
    n = -(-T // C)
    u, beta = full(u), full(beta)  # the solve and F in fp32 (bf16 projections upstream)
    if n * C != T:  # zero keys and rates write nothing
        key, khat, read, u, beta = (
            F.pad(t, (0, 0, 0, n * C - T)) for t in (key, khat, read, u, beta)
        )
    K, Kh, Q, U, Bt = (t.view(B, n, C, -1) for t in (key, khat, read, u, beta))
    QK = torch.tril(Q @ Kh.transpose(-1, -2))
    A = (
        F.pad(QK[..., :-1, :], (0, 0, 1, 0))
        if shifted
        else torch.tril(K @ Kh.transpose(-1, -2), -1)
    )
    M = torch.eye(C, device=key.device) + Bt * A
    Fm, Rs = F0, []
    for c in range(n):
        if Fm is None:
            uc, R = U[:, c], 0.0
        else:
            R = Q[:, c] @ Fm.transpose(1, 2)
            KF = (
                torch.cat([K[:, c, :1] @ Fm.transpose(1, 2), R[:, :-1]], 1)
                if shifted
                else K[:, c] @ Fm.transpose(1, 2)
            )
            uc = U[:, c] - KF
        delta = torch.linalg.solve_triangular(
            M[:, c], Bt[:, c] * uc, upper=False, unitriangular=True
        )
        Rs.append(QK[:, c] @ delta + R)
        if carry or c < n - 1:
            Fm = (0 if Fm is None else Fm) + delta.transpose(1, 2) @ Kh[:, c]
    return torch.cat(Rs, 1)[:, :T], Fm


_ROT = torch.zeros(4, 4, 9)  # entries of the rotation less the identity, quadratic in (w, x, y, z)
_TERMS = (((2, 2, -1), (3, 3, -1)), ((1, 2, 1), (0, 3, -1)), ((1, 3, 1), (0, 2, 1)),
          ((1, 2, 1), (0, 3, 1)), ((1, 1, -1), (3, 3, -1)), ((2, 3, 1), (0, 1, -1)),
          ((1, 3, 1), (0, 2, -1)), ((2, 3, 1), (0, 1, 1)), ((1, 1, -1), (2, 2, -1)))  # fmt: skip
for _e, _terms in enumerate(_TERMS):
    for _i, _j, _c in _terms:
        _ROT[_i, _j, _e] = _c
_ROT = _ROT.view(16, 9)


_BOOL = torch.tensor([[1.0, 0.0], [-1.0, 1.0], [0.0, 0.0], [0.0, 1.0]])  # keep, flip, clear, set


class Affine(torch.autograd.Function):
    """Affine registers over F_p from the operation softmax pi (B, T, n, p^2), operation o the map
    s -> a s + b, (a, b) = divmod(o, p), and states s0 (B, n): the one-hot states (B, T, n, p).
    Forward, each step's argmax composed as pairs, (a2, b2) o (a1, b1) = (a2 a1, a2 b1 + b2), by
    doubling. Backward, straight-through (the soft map's gradient): lam_t, the gradient at x_t, goes
    back through the chosen map as a gather, lam_{t-1}(j) += lam_t(a_t j + b_t), and dL/dpi_t(a, b) =
    lam_t(a s_{t-1} + b); no p x p matrix is formed."""

    @staticmethod
    def forward(ctx, pi, s0, p):
        o = pi.argmax(-1)
        a, b = o // p, o % p
        A, Bc, T, k = a, b, a.shape[1], 1
        while k < T:  # the prefix of maps, each later one after the earlier
            A, Bc = (torch.cat([A[:, :k], A[:, k:] * A[:, :-k] % p], 1),
                     torch.cat([Bc[:, :k], (A[:, k:] * Bc[:, :-k] + Bc[:, k:]) % p], 1))  # fmt: skip
            k *= 2
        s = (A * s0[:, None] + Bc) % p
        ctx.save_for_backward(a, b, s, s0)
        ctx.p = p
        return F.one_hot(s, p).to(pi.dtype)

    @staticmethod
    def backward(ctx, g):
        a, b, s, s0 = ctx.saved_tensors
        p, T, k = ctx.p, g.shape[1], 1
        j = torch.arange(p, device=g.device)
        al = torch.cat([a[:, 1:], torch.ones_like(a[:, :1])], 1)  # step t's index to step t+k's, k = 1
        be = torch.cat([b[:, 1:], torch.zeros_like(b[:, :1])], 1)
        lam = g
        while k < T:  # suffix doubling: lam_t = g_t + lam_{t+1} at f_{t+1}
            idx = (al[:, :-k, :, None] * j + be[:, :-k, :, None]) % p
            lam = torch.cat([lam[:, :-k] + lam[:, k:].gather(-1, idx), lam[:, -k:]], 1)
            al, be = (torch.cat([al[:, k:] * al[:, :-k] % p, al[:, -k:]], 1),
                      torch.cat([(al[:, k:] * be[:, :-k] + be[:, k:]) % p, be[:, -k:]], 1))  # fmt: skip
            k *= 2
        o = torch.arange(p * p, device=g.device)
        last = torch.cat([s0[:, None], s[:, :-1]], 1)[..., None]  # s_{t-1}
        return lam.gather(-1, (o // p * last + o % p) % p), None, None


def _icosians():
    """The binary icosahedral group 2I: 120 unit quaternions (w, x, y, z)."""
    phi = (1 + 5**0.5) / 2
    els = set()
    for i in range(4):
        for sg in (1, -1):
            v = [0.0] * 4
            v[i] = float(sg)
            els.add(tuple(v))
    for signs in itertools.product((0.5, -0.5), repeat=4):
        els.add(signs)
    base = (0.0, 0.5, 0.5 / phi, 0.5 * phi)
    for perm in itertools.permutations(range(4)):
        inv = sum(perm[a] > perm[b] for a in range(4) for b in range(a + 1, 4))
        if inv % 2:
            continue
        for signs in itertools.product((1, -1), repeat=3):
            v = [0.0] * 4
            v[perm[0]] = 0.0
            for pos, val, sg in zip(perm[1:], base[1:], signs, strict=True):
                v[pos] = val * sg
            els.add(tuple(v))
    return torch.tensor(sorted(els))


_2I = _icosians()


def rotation(q):
    """The rotation a unit quaternion applies, its 9 entries less the identity, halved: the same for
    q and -q, so the read sees the rotation, not the double cover's sign."""
    return (q[..., :, None] * q[..., None, :]).flatten(-2) @ on(_ROT, q)


def rope(x, start=0):
    T, half = x.shape[-2], x.shape[-1] // 2
    freq = 1.0 / (10000 ** (torch.arange(half, device=x.device) / half))
    ang = (start + torch.arange(T, device=x.device))[:, None] * freq
    c, s = ang.cos(), ang.sin()
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * c - b * s, a * s + b * c], -1)


class Square(nn.Module):
    def forward(self, x):
        return relu2(x)


class Block(nn.Module):
    """Pre-norm transformer block, rotary positions, MLP 4d. mem > 0 makes it Transformer-XL: a
    carried state is the last mem keys and values, attended to without gradient. conv, square: the
    Lobe's causal depthwise convolution on the attention's input and squared-rectifier MLP."""

    def __init__(self, d, heads=4, causal=True, mem=0, conv=0, square=False):
        super().__init__()
        self.h, self.causal, self.mem = heads, causal, mem
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, conv, groups=d, padding=conv - 1) if conv > 1 else None
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), Square() if square else nn.GELU(),
                                 nn.Linear(4 * d, d))  # fmt: skip

    def forward(self, h, state=None):
        B, T, d = h.shape
        a = self.ln1(h)
        if self.conv is not None:  # causal: the right padding's outputs dropped
            a = a + self.conv(a.transpose(1, 2))[..., :T].transpose(1, 2)
        q, k, v = self.qkv(a).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        new = None
        if self.mem and state:
            kp, vp = state
            M = kp.shape[2]
            K, V = torch.cat([kp, k], 2), torch.cat([vp, v], 2)
            mask = torch.ones(T, M + T, dtype=torch.bool, device=h.device).tril(M)
            y = F.scaled_dot_product_attention(rope(q, M), rope(K), V, attn_mask=mask)
            new = (K[:, :, -self.mem :].detach(), V[:, :, -self.mem :].detach())
        else:
            y = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=self.causal)
            if self.mem and state is not None:
                new = (k[:, :, -self.mem :].detach(), v[:, :, -self.mem :].detach())
        h = h + self.o(y.transpose(1, 2).reshape(B, T, d))
        return h + self.mlp(self.ln2(h)), new


@torch.autocast("cuda", enabled=False)
def gated_delta(q, k, v, g, kb, S0, C):
    """S_t = (I - k_t kb_t^T) a_t S_{t-1} + k_t v_t^T, read S_t q_t (Gated Delta Rule-2, Gated
    DeltaNet-2's: kb the key weighted by the erase gate, v the value by the write gate; Gated
    DeltaNet's rule is kb = beta k with v scaled by beta). q, k, kb, v (B, H, T, D), g = log a_t
    (B, H, T). In chunks of C with G the decay's cumulative log: (I + A) delta = v - e^G kb S0,
    A_tj = e^(G_t - G_j) kb_t . k_j for j < t. S is (D_k, D_v). Returns the reads and the last S."""
    B, H, T, D = k.shape
    n = -(-T // C)
    if n * C != T:  # zero keys and values write nothing; zero log decay keeps S
        q, k, kb, v = (F.pad(t, (0, 0, 0, n * C - T)) for t in (q, k, kb, v))
        g = F.pad(g, (0, n * C - T))
    q, k, kb, v = (full(t).view(B, H, n, C, -1) for t in (q, k, kb, v))
    G = full(g).view(B, H, n, C).cumsum(-1)
    low = torch.ones(C, C, dtype=torch.bool, device=k.device).tril()
    W = (G[..., :, None] - G[..., None, :]).masked_fill(~low, -math.inf).exp()  # e^(G_t - G_j)
    A = (kb @ k.transpose(-1, -2) * W).tril(-1)
    QK = q @ k.transpose(-1, -2) * W
    M = torch.eye(C, device=k.device) + A
    S, out = (k.new_zeros(B, H, D, v.shape[-1]) if S0 is None else S0), []
    for c in range(n):
        e = G[:, :, c, :, None].exp()
        delta = torch.linalg.solve_triangular(
            M[:, :, c], v[:, :, c] - e * (kb[:, :, c] @ S), upper=False, unitriangular=True)
        out.append(e * (q[:, :, c] @ S) + QK[:, :, c] @ delta)
        last = G[:, :, c, -1:]
        S = last[..., None].exp() * S + ((last - G[:, :, c]).exp()[..., None] * k[:, :, c]).transpose(
            -1, -2) @ delta  # fmt: skip
    return torch.cat(out, 2)[:, :, :T], S


class GatedDeltaNet(nn.Module):
    """Gated DeltaNet (Yang, Kautz and Hatamizadeh 2025) as fla-org builds it: q, k, v through a
    causal convolution and SiLU, q and k unit length, Mamba-2's decay, the read RMS-normed and
    gated, then an MLP 3.5d wide (equal parameters to the transformer block). state: (S, the
    convolution's last inputs)."""

    def __init__(self, d, heads=4, conv=4, square=False, chunk=64):
        super().__init__()
        self.h, self.cw, self.C = heads, conv, chunk
        wide = 7 * d // 2
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.conv = nn.Conv1d(3 * d, 3 * d, conv, groups=3 * d, bias=False)
        self.ab = nn.Linear(d, 2 * heads)  # the decay's step and the write rate, a head each
        self.A_log = nn.Parameter(torch.empty(heads).uniform_(1, 16).log())
        dt = torch.empty(heads).uniform_(math.log(1e-3), math.log(0.1)).exp()
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # softplus^-1(dt)
        self.norm = nn.RMSNorm(d // heads)
        self.gate, self.o = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, wide), Square() if square else nn.GELU(),
                                 nn.Linear(wide, d))  # fmt: skip

    def forward(self, h, state=None):
        B, T, d = h.shape
        H, lag = self.h, self.cw - 1
        x = self.ln1(h)
        z = self.qkv(x)
        zin = torch.cat([state[1] if state else z.new_zeros(B, lag, 3 * d), z], 1)
        z = F.silu(self.conv(zin.transpose(1, 2)).transpose(1, 2))
        q, k, v = z.view(B, T, 3, H, d // H).permute(2, 0, 3, 1, 4)
        a, b = full(self.ab(x)).view(B, T, 2, H).permute(2, 0, 3, 1)
        g = -self.A_log.exp()[:, None] * F.softplus(a + self.dt_bias[:, None])
        k, beta = F.normalize(k, dim=-1), torch.sigmoid(b)[..., None]
        o, S = gated_delta(F.normalize(q, dim=-1), k, beta * v, g, beta * k,
                           state[0] if state else None, self.C)  # fmt: skip
        o = self.norm(o.to(x.dtype)).transpose(1, 2).reshape(B, T, d) * F.silu(self.gate(x))
        h = h + self.o(o)
        h = h + self.mlp(self.ln2(h))
        return h, (None if state is None else (S, zin[:, zin.shape[1] - lag :]))


@torch.autocast("cuda", enabled=False)
def dplr(r, w, p, q, k, v, S0, C=16):
    """S_t = (diag(w_t) + p_t q_t^T) S_{t-1} + k_t v_t^T, y_t = S_t^T r_t: RWKV-7's and Sparse Delta
    Memory's transition, diagonal plus rank one. r, w, p, q, k (B, H, T, K), v (B, H, T, V), S0
    (B, H, K, V) or None. In chunks of C with G the decay's cumulative log in the chunk (each step's
    clamped at -5, so e^-G stays in fp32): u_i = q_i^T S_{i-1} solves (I - A) u = Q' S0 + B v with
    A_ij = q'_i . p'_j, B_ij = q'_i . k'_j (j < i), q' = q e^G_{i-1}, p' = p e^-G_j, k' = k e^-G_j.
    Returns the reads (B, H, T, V) and the last S."""
    B, H, T, K = k.shape
    n = -(-T // C)
    lw = torch.log(full(w)).clamp_min(-5.0)
    r, p, q, k, v = (full(t) for t in (r, p, q, k, v))
    if n * C != T:  # padded steps keep S: no decay, no write
        r, p, q, k, v, lw = (F.pad(t, (0, 0, 0, n * C - T)) for t in (r, p, q, k, v, lw))
    r, p, q, k, v, lw = (t.view(B, H, n, C, -1) for t in (r, p, q, k, v, lw))
    G = lw.cumsum(3)
    qt, rt = q * (G - lw).exp(), r * G.exp()
    pt, kt = p * (-G).exp(), k * (-G).exp()
    low, eye = torch.ones(C, C, dtype=torch.bool, device=k.device).tril(-1), torch.eye(C, device=k.device)
    Aqp, Aqk = (qt @ pt.mT).masked_fill(~low, 0), (qt @ kt.mT).masked_fill(~low, 0)
    Arp, Ark = (rt @ pt.mT).tril(), (rt @ kt.mT).tril()
    M = eye - Aqp
    S = k.new_zeros(B, H, K, v.shape[-1]) if S0 is None else full(S0)
    out = []
    for c in range(n):
        Uc = torch.linalg.solve_triangular(M[:, :, c], qt[:, :, c] @ S + Aqk[:, :, c] @ v[:, :, c],
                                           upper=False, unitriangular=True)  # fmt: skip
        out.append(rt[:, :, c] @ S + Arp[:, :, c] @ Uc + Ark[:, :, c] @ v[:, :, c])
        e = (G[:, :, c, -1:] - G[:, :, c]).exp()  # e^(G_C - G_j)
        S = G[:, :, c, -1, :, None].exp() * S + (p[:, :, c] * e).mT @ Uc + (k[:, :, c] * e).mT @ v[:, :, c]
    return torch.cat(out, 2)[:, :, :T], S


class LoRA(nn.Module):
    def __init__(self, d, r, act=torch.tanh):
        super().__init__()
        self.a, self.b, self.act = nn.Linear(d, r, bias=False), nn.Linear(r, d), act
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.b(self.act(self.a(x)))


class RWKV7(nn.Module):
    """RWKV-7 (Peng et al. 2025, the paper's pseudocode): token shift, decay and in-context rate by
    LoRA, the generalized delta rule over heads of 32 (`dplr`), value residual from layer 0, group
    norm, the bonus r.k v, a gate, then the squared-rectifier channel mix (3d wide for the
    transformer block's parameters). state: (S, the time and channel mixes' last inputs)."""

    def __init__(self, d, head=None, hidden=3, shared=None):
        super().__init__()
        head = head or min(64, d // 4)
        self.H, self.N = d // head, head
        self.shared = shared if shared is not None else {}
        first = self.shared.setdefault("first", self) is self  # layer 0 makes v0 and mixes none in
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mu = nn.Parameter(torch.full((6, d), 0.5))  # r, decay, k, v, iclr, gate
        self.W_r, self.W_k, self.W_v, self.W_o = (nn.Linear(d, d, bias=False) for _ in range(4))
        lo = max(8, d // 4)
        self.decay, self.iclr = LoRA(d, lo), LoRA(d, lo, nn.Identity())
        self.nu = None if first else LoRA(d, max(8, d // 8), nn.Identity())
        self.gate = LoRA(d, max(8, d // 2), torch.sigmoid)
        with torch.no_grad():
            self.decay.b.bias.copy_(torch.linspace(-6, 2, d))  # time constants spread over the channels
            if self.nu:
                self.nu.b.bias.fill_(-1.0)
        self.xi, self.alpha = nn.Parameter(torch.ones(d)), nn.Parameter(torch.zeros(d))
        self.rho = nn.Parameter(torch.zeros(d))
        self.gn = nn.GroupNorm(self.H, d, eps=self.H * 1e-5)
        self.mu_c = nn.Parameter(torch.full((d,), 0.5))
        self.ffn_k, self.ffn_v = nn.Linear(d, hidden * d, bias=False), nn.Linear(hidden * d, d, bias=False)

    def forward(self, h, state=None):
        B, T, d = h.shape
        H, N = self.H, self.N
        x = self.ln1(h)
        prev = state[1] if state else x.new_zeros(B, 1, d)
        xs = torch.cat([prev, x[:, :-1]], 1)
        xr, xd, xk, xv, xa, xg = (torch.lerp(x, xs, m) for m in self.mu)
        r, k, vp = self.W_r(xr), self.W_k(xk), self.W_v(xv)
        if self.nu is None:
            v = self.shared["v0"] = vp
        else:
            v = torch.lerp(vp, self.shared["v0"], torch.sigmoid(self.nu(xv)))
        iclr = torch.sigmoid(self.iclr(xa))
        w = torch.exp(-math.exp(-0.5) * torch.sigmoid(full(self.decay(xd))))
        kk = F.normalize((k * self.xi).view(B, T, H, N), dim=-1).view(B, T, d)
        kr = torch.lerp(k, k * iclr, self.alpha)
        heads = lambda t: t.view(B, T, H, N).transpose(1, 2)  # noqa: E731
        y, S = dplr(heads(r), heads(w), heads(-kk * iclr), heads(kk), heads(kr), heads(v),
                    state[0] if state else None)  # fmt: skip
        y = self.gn(y.transpose(1, 2).reshape(B * T, d)).view(B, T, d)
        y = y + ((r * k * self.rho).view(B, T, H, N).sum(-1, keepdim=True) * v.view(B, T, H, N)).view(B, T, d)
        h = h + self.W_o(y * self.gate(xg))
        x2 = self.ln2(h)
        prev2 = state[2] if state else x2.new_zeros(B, 1, d)
        xc = torch.lerp(x2, torch.cat([prev2, x2[:, :-1]], 1), self.mu_c)
        h = h + self.ffn_v(F.relu(self.ffn_k(xc)).square())
        return h, (None if state is None else (S, x[:, -1:], x2[:, -1:]))


class SDM(nn.Module):
    """Sparse Delta Memory (Cabannes et al. 2026): Gated DeltaNet's mixer with the state an explicit
    table of N = m^2 slots a head, written at the top W of product-keyed scores and read at the top R
    of the query's; the forget gate decays only the written slots, then the delta rule; the read RMS-
    normed and gated, then an MLP 4d wide (Gated DeltaNet's parameters). W = R = 32 (Gated DeltaNet's key
    width here: equal state FLOPs); M_0 zero at equal parameters. Solved densely (`dplr`)."""

    def __init__(self, d, heads=1, top=None, square=False):
        super().__init__()
        self.H, self.top = heads, top or d // 4  # Gated DeltaNet's key width a head here
        self.m = d // 4 // heads  # 2 m = d_qk / H, d_qk = d / 2
        self.dv = d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.W_k, self.W_q = nn.Linear(d, 2 * self.m * heads), nn.Linear(d, 2 * self.m * heads)
        self.W_v, self.gate, self.o = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.ab = nn.Linear(d, 2 * heads)
        self.A_log = nn.Parameter(torch.empty(heads).uniform_(1, 16).log())
        dt = torch.empty(heads).uniform_(math.log(1e-3), math.log(0.1)).exp()
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.norm = nn.RMSNorm(self.dv)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), Square() if square else nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, h, state=None):
        B, T, d = h.shape
        H, m, N = self.H, self.m, self.m * self.m
        x = self.ln1(h)
        sk = full(self.W_k(x)).view(B, T, H, 2, m)
        sq = full(self.W_q(x)).view(B, T, H, 2, m)
        ki, kv = pk_code(sk[..., 0, :], sk[..., 1, :], self.top)  # (B, T, H, top)
        ri, rv = pk_code(sq[..., 0, :], sq[..., 1, :], self.top)
        a, b = full(self.ab(x)).view(B, T, 2, H).unbind(2)
        la = -self.A_log.exp() * F.softplus(a + self.dt_bias)  # log alpha (B, T, H)
        beta = torch.sigmoid(b)
        to = lambda i, val: torch.zeros(B, T, H, N, device=x.device).scatter(-1, i, val).transpose(1, 2)  # noqa: E731
        key, read = to(ki, kv), to(ri, rv)
        w = to(ki, la[..., None].expand_as(kv)).exp()  # alpha on the written slots, 1 elsewhere
        v = self.W_v(x).view(B, T, H, -1).transpose(1, 2)
        bt = beta.transpose(1, 2)[..., None]
        y, S = dplr(read, w, -key * bt * w, key, key * bt, v, state[0] if state else None)
        y = self.norm(y.transpose(1, 2)).reshape(B, T, d) * F.silu(self.gate(x))
        h = h + self.o(y)
        return h + self.mlp(self.ln2(h)), (None if state is None else (S,))


class Recurrent(nn.Module):
    """An LSTM layer on the residual stream, the usual recurrent agent's core."""

    def __init__(self, d):
        super().__init__()
        self.ln, self.rnn = nn.LayerNorm(d), nn.LSTM(d, d, batch_first=True)

    def forward(self, h, state=None):
        return h + self.rnn(self.ln(h))[0], None


KINDS = {"lobe": Lobe, "transformer": Block, "lstm": Recurrent, "gdn": GatedDeltaNet, "rwkv7": RWKV7, "sdm": SDM}


class Lookup(torch.autograd.Function):
    """W[x], its gradient each row's positions summed in order (stably sorted, prefix sums in fp64):
    CUDA's embedding backward adds with atomics, so repeats of a run would differ."""

    @staticmethod
    def forward(ctx, x, W):
        ctx.save_for_backward(x)
        ctx.V = W.shape[0]
        return W[x]

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return None, rows_sum(x, g, ctx.V)


def rows_sum(x, g, V):
    """(V, d): each row v the sum of g's rows at the positions where x is v, added in order."""
    x, g = x.flatten(), g.flatten(0, -2)
    xs, order = x.sort(stable=True)
    c = F.pad(g[order].double().T.cumsum(1), (1, 0))  # c[:, i]: the first i sorted rows' sum
    S = c[:, torch.searchsorted(xs, torch.arange(V, device=x.device), right=True)]  # rows <= v
    return (S - F.pad(S[:, :-1], (1, 0))).T.to(g.dtype)


class Embedding(nn.Embedding):
    def forward(self, x):
        return Lookup.apply(x, self.weight)


class Net(nn.Module):
    """inp: vocabulary size (tokens) or feature width (vectors); out: logits a step. bidir: odd
    layers scan backward; last: the head reads the final step only. chain S: the output a mixture
    over S latent states (`Chain`); chain_bits: each output a Bernoulli (its logit returned), else
    one categorical (log-probabilities returned); its carried state follows the layers'. A layer
    option given as a list is one value a layer."""

    def __init__(self, kind, inp, out, d=128, layers=4, tokens=True, bidir=False, last=False,
                 hash_from=0, chain=0, chain_bits=False, **kw):  # fmt: skip
        super().__init__()
        self.bidir, self.last = bidir, last
        self.embed = Embedding(inp, d) if tokens else nn.Linear(inp, d)
        shared = {}  # RWKV-7's value residual: layer 0's values
        self.layers = nn.ModuleList([KINDS[kind](d, **{k: v[i] if isinstance(v, list) else v for k, v in kw.items()},
                                                 **({"hash": False} if i < hash_from else {}),
                                                 **({"shared": shared} if kind == "rwkv7" else {}))
                                     for i in range(layers)])  # fmt: skip
        self.ln = nn.LayerNorm(d)
        self.head = Chain(d, out, chain, chain_bits) if chain else nn.Linear(d, out)

    def forward(self, x, states=None):
        h = self.embed(x)
        new = []
        for i, layer in enumerate(self.layers):
            flip = self.bidir and i % 2 == 1
            h, s = layer(h.flip(1) if flip else h, None if states is None else states[i])
            h = h.flip(1) if flip else h
            new.append(s)
        if isinstance(self.head, Chain):  # every step moves the chain, so it reads them all
            q0 = states[len(self.layers)] if states and len(states) > len(self.layers) else None
            o, q = self.head(self.ln(h), q0)
            new.append(q)
            return (o[:, -1:] if self.last else o), (new if states is not None else None)
        z = self.ln(h[:, -1:] if self.last else h)
        return self.head(z), (new if states is not None else None)


class Chain(nn.Module):
    """An output head over S latent states: p(y_t) = sum_s beta_t(s) p(y_t | s, z_t), the mixture of
    each state's distribution (the exact marginal over the state, not the distribution at the mean
    state), with beta_t = r_t softmax(W_i z_t) + (1 - r_t) beta_{t-1} T(z_{t-1}): a chain moved by
    the stream, restarted with a learned chance r_t = sigmoid(w_r . z_t - 2) at a state the stream
    names. The recurrence is affine in beta, solved by doubling. Returns (logits, the next step's
    prior beta T)."""

    def __init__(self, d, out, S, bits):
        super().__init__()
        self.S, self.out, self.bits = S, out, bits
        self.emit, self.move = nn.Linear(d, S * out), nn.Linear(d, S * S)
        self.restart, self.at = nn.Linear(d, 1), nn.Linear(d, S)
        self.start = nn.Parameter(torch.zeros(S))
        nn.init.zeros_(self.move.weight), nn.init.zeros_(self.move.bias)  # uniform moves at first

    def forward(self, z, q0=None):
        B, T, S = *z.shape[:2], self.S
        z = full(z)
        r = torch.sigmoid(self.restart(z) - 2)  # (B, T, 1)
        Tm = torch.softmax(self.move(z).view(B, T, S, S), -1)  # from state (row) to the next
        eye = torch.eye(S, device=z.device).expand(B, 1, S, S)
        A = (1 - r[..., None]) * torch.cat([eye, Tm[:, :-1]], 1)  # beta_t = beta_{t-1} A_t + c_t
        c = r * torch.softmax(self.at(z), -1)
        k = 1
        while k < T:  # the prefix of affine maps, each later one after the earlier
            cl = (c[:, :-k, None] @ A[:, k:])[..., 0, :] + c[:, k:]
            A, c = torch.cat([A[:, :k], A[:, :-k] @ A[:, k:]], 1), torch.cat([c[:, :k], cl], 1)
            k *= 2
        q0 = torch.softmax(self.start, -1).expand(B, S) if q0 is None else q0
        beta = (q0[:, None, None] @ A)[..., 0, :] + c  # (B, T, S)
        q = (beta[:, -1:, None] @ Tm[:, -1:])[:, 0, 0]
        e = self.emit(z).view(B, T, S, self.out)
        lb = beta.clamp_min(1e-12).log()[..., None]
        if self.bits:  # log p - log (1 - p), p = sum_s beta_s sigmoid(e_s)
            o = torch.logsumexp(lb + F.logsigmoid(e), 2) - torch.logsumexp(lb + F.logsigmoid(-e), 2)
        else:
            o = torch.logsumexp(lb + F.log_softmax(e, -1), 2)
        return o, q


def params(m):
    return sum(p.numel() for p in m.parameters())


def cosine(opt, step, total, lr, warm=100, linear=False):
    """Linear warmup, then a cosine to 2% of lr (2% the floor throughout), or (linear) a line to 0."""
    t, n = step - warm, max(1, total - warm)
    f = step / warm if step < warm else (1 - t / n if linear else 0.5 * (1 + math.cos(math.pi * t / n)))
    for g in opt.param_groups:
        g["lr"] = lr * (f if linear else max(f, 0.02))
