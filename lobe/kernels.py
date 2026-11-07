"""GPU kernels for the Lobe: the k largest of each code's units, and the quaternion rings' prefix
product with its closed-form gradient. Each falls back to plain torch off the GPU or in float64."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _top(A, IDX, N: tl.constexpr, K: tl.constexpr, R: tl.constexpr, BN: tl.constexpr,
         BITS: tl.constexpr, THRESHOLD: tl.constexpr):  # fmt: skip
    """The k largest of each of R rows a program: the k-th key found by bisecting the top BITS of
    its 32 bits (float order as int order), ties within that resolution to the lower index; lanes
    past N rank below every float. THRESHOLD: store each row's k-th key as the float below which
    nothing is kept, in place of the indices."""
    rows = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    offs = tl.arange(0, BN)
    m = offs[None, :] < N
    bits = tl.load(A + rows[:, None] * N + offs[None, :], mask=m, other=0).to(
        tl.int32, bitcast=True
    )
    key = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF).to(tl.int64) >> (32 - BITS)
    key = tl.where(m, key, -(1 << (BITS - 1)) - 1)
    lo = tl.full((R,), -(1 << (BITS - 1)), tl.int64)
    hi = tl.full((R,), (1 << (BITS - 1)) - 1, tl.int64)
    for _ in range(BITS):  # count(key >= lo) >= K > count(key > hi)
        mid = (lo + hi + 1) >> 1
        ok = tl.sum((key >= mid[:, None]).to(tl.int32), 1) >= K
        lo = tl.where(ok, mid, lo)
        hi = tl.where(ok, hi, mid - 1)
    if THRESHOLD:
        k32 = (lo << (32 - BITS)).to(tl.int32)
        tl.store(IDX + rows, tl.where(k32 >= 0, k32, k32 ^ 0x7FFFFFFF).to(tl.float32, bitcast=True))
        return
    above, eq = key > lo[:, None], key == lo[:, None]
    need = K - tl.sum(above.to(tl.int32), 1)
    keep = above | (eq & (tl.cumsum(eq.to(tl.int32), 1) <= need[:, None]))
    pos = tl.cumsum(keep.to(tl.int32), 1) - 1
    tl.store(IDX + rows[:, None] * K + pos, offs[None, :] + 0 * pos, mask=keep)


def top(a: torch.Tensor, k: int, bits: int = 32) -> torch.Tensor:
    """Indices of the k largest along the last axis, in no order; 4x torch.topk's speed. bits 16
    ranks at bfloat16's resolution, ties to the lower index, in half the passes."""
    N, rows = a.shape[-1], a.numel() // a.shape[-1]
    if not (a.is_cuda and a.dtype == torch.float32 and rows % 4 == 0):
        return a.topk(k, -1).indices
    idx = torch.empty(*a.shape[:-1], k, dtype=torch.int64, device=a.device)
    _top[(rows // 4,)](
        a.detach().contiguous(),
        idx,
        N=N,
        K=k,
        R=4,
        BN=triton.next_power_of_2(N),
        BITS=bits,
        THRESHOLD=False,
    )
    return idx


H = torch.zeros(4, 4, 4)
for k, terms in enumerate(
    (
        ((0, 0, 1), (1, 1, -1), (2, 2, -1), (3, 3, -1)),
        ((0, 1, 1), (1, 0, 1), (2, 3, 1), (3, 2, -1)),
        ((0, 2, 1), (1, 3, -1), (2, 0, 1), (3, 1, 1)),
        ((0, 3, 1), (1, 2, 1), (2, 1, -1), (3, 0, 1)),
    )
):
    for i, j, c in terms:
        H[i, j, k] = c
H = H.view(16, 4)
_H = {}


def qmul(a, b):
    """Hamilton products of quaternions (w, x, y, z) along the last axis."""
    key = (a.device, a.dtype)
    if key not in _H:
        _H[key] = H.to(a.device, a.dtype)
    return (a[..., :, None] * b[..., None, :]).flatten(-2) @ _H[key]


def conj(q):
    return q * q.new_tensor([1.0, -1.0, -1.0, -1.0])


@triton.jit
def _comb(aw, ax, ay, az, bw, bx, by, bz):
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


@triton.jit
def _scan(R, P, T, S, BT: tl.constexpr):
    """One series a program: R and P (B, T, S, 4) contiguous, S series per step."""
    pid = tl.program_id(0)
    b, s = pid // S, pid % S
    t = tl.arange(0, BT)
    m = t < T
    base = (b * T * S + s) * 4 + t * S * 4
    w = tl.load(R + base, mask=m, other=1.0)
    x = tl.load(R + base + 1, mask=m, other=0.0)
    y = tl.load(R + base + 2, mask=m, other=0.0)
    z = tl.load(R + base + 3, mask=m, other=0.0)
    w, x, y, z = tl.associative_scan((w, x, y, z), 0, _comb)
    tl.store(P + base, w, mask=m)
    tl.store(P + base + 1, x, mask=m)
    tl.store(P + base + 2, y, mask=m)
    tl.store(P + base + 3, z, mask=m)


@triton.jit
def _scan_bwd(P, G, D, T, S, BT: tl.constexpr):
    """dL/dr_t = P_{t-1}^* Z_t P_t with Z_t = sum_{s >= t} G_s P_s^*, one series a program."""
    pid = tl.program_id(0)
    b, s = pid // S, pid % S
    t = tl.arange(0, BT)
    m = t < T
    base = (b * T * S + s) * 4 + t * S * 4
    pw = tl.load(P + base, mask=m, other=1.0)
    px = tl.load(P + base + 1, mask=m, other=0.0)
    py = tl.load(P + base + 2, mask=m, other=0.0)
    pz = tl.load(P + base + 3, mask=m, other=0.0)
    gw = tl.load(G + base, mask=m, other=0.0)
    gx = tl.load(G + base + 1, mask=m, other=0.0)
    gy = tl.load(G + base + 2, mask=m, other=0.0)
    gz = tl.load(G + base + 3, mask=m, other=0.0)
    aw, ax, ay, az = _comb(gw, gx, gy, gz, pw, -px, -py, -pz)
    zw = tl.cumsum(aw, 0, reverse=True)
    zx = tl.cumsum(ax, 0, reverse=True)
    zy = tl.cumsum(ay, 0, reverse=True)
    zz = tl.cumsum(az, 0, reverse=True)
    mp = m & (t > 0)
    qw = tl.load(P + base - S * 4, mask=mp, other=1.0)
    qx = tl.load(P + base - S * 4 + 1, mask=mp, other=0.0)
    qy = tl.load(P + base - S * 4 + 2, mask=mp, other=0.0)
    qz = tl.load(P + base - S * 4 + 3, mask=mp, other=0.0)
    bw, bx, by, bz = _comb(qw, -qx, -qy, -qz, zw, zx, zy, zz)
    dw, dx, dy, dz = _comb(bw, bx, by, bz, pw, px, py, pz)
    tl.store(D + base, dw, mask=m)
    tl.store(D + base + 1, dx, mask=m)
    tl.store(D + base + 2, dy, mask=m)
    tl.store(D + base + 3, dz, mask=m)


def _forward(r):
    if not (r.is_cuda and r.dtype == torch.float32):  # log2 T doubling steps
        s = 1
        while s < r.shape[1]:
            r = torch.cat([r[:, :s], qmul(r[:, :-s], r[:, s:])], 1)
            s *= 2
        return r
    B, T = r.shape[:2]
    S = r[0, 0].numel() // 4
    rc = r.contiguous()
    P = torch.empty_like(rc)
    _scan[(B * S,)](rc, P, T, S, BT=triton.next_power_of_2(T))
    return P


class Scan(torch.autograd.Function):
    """P_t = r_1 ... r_t for unit quaternions r (B, T, ..., 4). Backward: with Z_t = sum_{s >= t}
    G_s P_s^*, dL/dr_t = P_{t-1}^* Z_t P_t (the inverse of a unit quaternion is its conjugate)."""

    @staticmethod
    def forward(ctx, r):
        P = _forward(r)
        ctx.save_for_backward(P)
        return P

    @staticmethod
    def backward(ctx, G):
        (P,) = ctx.saved_tensors
        if P.is_cuda and P.dtype == torch.float32:
            B, T = P.shape[:2]
            S = P[0, 0].numel() // 4
            D = torch.empty_like(P)
            _scan_bwd[(B * S,)](P, G.contiguous(), D, T, S, BT=triton.next_power_of_2(T))
            return D
        Z = qmul(G, conj(P)).flip(1).cumsum(1).flip(1)
        one = torch.zeros_like(P[:, :1])
        one[..., 0] = 1
        prev = torch.cat([one, P[:, :-1]], 1)
        return qmul(qmul(conj(prev), Z), P)


def scan(r):
    """Prefix products r_1 r_2 ... r_t over axis 1 of unit quaternions (B, T, ..., 4)."""
    return Scan.apply(r)


@triton.jit
def _lin(a1, b1, a2, b2):
    return a1 * a2, a2 * b1 + b2


@triton.jit
def _lscan(A, Bv, X0, X, T, D, BT: tl.constexpr, DB: tl.constexpr):
    """x_t = a_t x_{t-1} + b_t over a (BT, DB) tile of one sequence, x_{-1} = X0."""
    pb, pd = tl.program_id(0), tl.program_id(1)
    t = tl.arange(0, BT)[:, None]
    dd = pd * DB + tl.arange(0, DB)[None, :]
    m = (t < T) & (dd < D)
    off = pb * T * D + t * D + dd
    a = tl.load(A + off, mask=m, other=1.0)
    b = tl.load(Bv + off, mask=m, other=0.0)
    x0 = tl.load(X0 + pb * D + dd, mask=dd < D, other=0.0)
    b = tl.where(t == 0, b + a * x0, b)
    _, x = tl.associative_scan((a, b), 0, _lin)
    tl.store(X + off, x, mask=m)


@triton.jit
def _lscan_bwd(A, X, X0, G, DA, DBv, DX0, T, D, BT: tl.constexpr, DB: tl.constexpr):
    """g_t = G_t + a_{t+1} g_{t+1} scanned in reversed time; da_t = g_t x_{t-1}, db_t = g_t."""
    pb, pd = tl.program_id(0), tl.program_id(1)
    p = tl.arange(0, BT)[:, None]
    t = T - 1 - p
    dd = pd * DB + tl.arange(0, DB)[None, :]
    m = (p < T) & (dd < D)
    base = pb * T * D + dd
    coef = tl.load(A + base + (t + 1) * D, mask=m & (p >= 1), other=0.0)
    gv = tl.load(G + base + t * D, mask=m, other=0.0)
    _, g = tl.associative_scan((coef, gv), 0, _lin)
    x0 = tl.load(X0 + pb * D + dd, mask=dd < D, other=0.0)
    xp = tl.load(X + base + (t - 1) * D, mask=m & (t >= 1), other=0.0)
    xp = tl.where(t == 0, x0, xp)
    tl.store(DA + base + t * D, g * xp, mask=m)
    tl.store(DBv + base + t * D, g, mask=m)
    a0 = tl.load(A + base, mask=dd < D, other=0.0)
    first = tl.sum(tl.where((t == 0) & m, g, 0.0), 0)[None, :]
    tl.store(DX0 + pb * D + dd, a0 * first, mask=dd < D)


def _lgrid(a):
    B, T, D = a.shape
    DB = max(1, min(32, triton.next_power_of_2(D), 8192 // triton.next_power_of_2(T)))
    return (B, triton.cdiv(D, DB)), dict(BT=triton.next_power_of_2(T), DB=DB)


class LScan(torch.autograd.Function):
    """x_t = a_t x_{t-1} + b_t over axis 1 of (B, T, D), x_{-1} = x0 (B, D)."""

    @staticmethod
    def forward(ctx, a, b, x0):
        a, b, x0 = a.contiguous(), b.contiguous(), x0.contiguous()
        if a.is_cuda and a.dtype == torch.float32:
            X = torch.empty_like(b)
            grid, kw = _lgrid(a)
            _lscan[grid](a, b, x0, X, a.shape[1], a.shape[2], **kw)
        else:
            xs, x = [], x0
            for t in range(a.shape[1]):
                x = a[:, t] * x + b[:, t]
                xs.append(x)
            X = torch.stack(xs, 1)
        ctx.save_for_backward(a, X, x0)
        return X

    @staticmethod
    def backward(ctx, G):
        a, X, x0 = ctx.saved_tensors
        G = G.contiguous()
        if a.is_cuda and a.dtype == torch.float32:
            dA, dB, dX0 = torch.empty_like(a), torch.empty_like(a), torch.empty_like(x0)
            grid, kw = _lgrid(a)
            _lscan_bwd[grid](a, X, x0, G, dA, dB, dX0, a.shape[1], a.shape[2], **kw)
            return dA, dB, dX0
        g, gs = torch.zeros_like(x0), []
        for t in reversed(range(a.shape[1])):
            g = G[:, t] + (a[:, t + 1] * g if t + 1 < a.shape[1] else 0)
            gs.append(g)
        g = torch.stack(gs[::-1], 1)
        xp = torch.cat([x0[:, None], X[:, :-1]], 1)
        return g * xp, g, a[:, 0] * g[:, 0]


def kth(a: torch.Tensor, k: int, bits: int = 32) -> torch.Tensor:
    """Each row's k-th largest along the last axis (..., 1), at `bits` of resolution: a >= kth
    keeps the k largest, and their ties at that resolution."""
    N, rows = a.shape[-1], a.numel() // a.shape[-1]
    if not (a.is_cuda and a.dtype == torch.float32 and rows % 4 == 0):
        return a.topk(k, -1).values[..., -1:]
    thr = torch.empty(*a.shape[:-1], 1, dtype=torch.float32, device=a.device)
    _top[(rows // 4,)](
        a.detach().contiguous(),
        thr,
        N=N,
        K=k,
        R=4,
        BN=triton.next_power_of_2(N),
        BITS=bits,
        THRESHOLD=True,
    )
    return thr


def lscan(a, b, x0=None):
    """The linear recurrence x_t = a_t x_{t-1} + b_t over axis 1 of (B, T, D)."""
    return LScan.apply(a, b, b.new_zeros(b.shape[0], b.shape[2]) if x0 is None else x0)


@triton.jit
def _counts(
    KI, KV, COUNTS, LAST, OUT, T, N, K: tl.constexpr, DECAY: tl.constexpr, BK: tl.constexpr
):
    b = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, BK)
    for t in range(T):
        off = (b * T + t) * K + j
        idx = tl.load(KI + off, j < K, other=0)
        val = tl.load(KV + off, j < K, other=0.0)
        active = (j < K) & (val != 0)
        count = tl.load(COUNTS + b * N + idx, j < K, other=0.0)
        last = tl.load(LAST + b * N + idx, j < K, other=0)
        count = count * tl.exp2((t + 1 - last) * tl.log2(DECAY)) + (val != 0).to(tl.float32)
        tl.store(COUNTS + b * N + idx, count, active)
        tl.store(LAST + b * N + idx, t + 1, active)
        tl.store(OUT + off, tl.maximum(count, 1.0), j < K)
        tl.debug_barrier()


@torch.no_grad()
def counts(ki, kv, N, decay, initial=None):
    """n_t = decay n_{t-1} + 1[key_t != 0], read only at key_t's indices.

    The GPU skips idle steps with decay**gap. Scratch is O(B N + B T K), not O(B T N).
    Active indices must be distinct within a step. Returns selected counts floored at 1 and final n.
    """
    B, T, K = ki.shape
    n = (
        kv.new_zeros(B, N)
        if initial is None
        else initial.clone(memory_format=torch.contiguous_format)
    )
    if kv.is_cuda and kv.dtype == torch.float32:
        last = torch.zeros((B, N), device=ki.device, dtype=torch.int32)
        out = torch.empty_like(kv)
        _counts[(B,)](
            ki.contiguous(),
            kv.contiguous(),
            n,
            last,
            out,
            T,
            N,
            K,
            decay,
            triton.next_power_of_2(K),
            num_warps=1,
        )
        n.mul_(decay ** (T - last))
    else:
        selected = []
        for t in range(T):
            n = n * decay
            n.scatter_add_(1, ki[:, t], (kv[:, t] != 0).to(kv.dtype))
            selected.append(n.gather(1, ki[:, t]))
        out = torch.stack(selected, 1).clamp_min(1.0)
    return out, n


@triton.jit
def _delta_fwd(KI, KV, KH, RI, RV, U, BETA, FM, R, E, T, N, K, D,
               BK: tl.constexpr, BD: tl.constexpr, ND):  # fmt: skip
    """The delta rule with sparse keys, one sequence a program, step by step: F (N, D) in global
    memory; a step gathers and scatters only the K columns its key and read select. The
    prediction reads the key KV, the write adds along KH."""
    b, pd = tl.program_id(0).to(tl.int64), tl.program_id(1)
    j = tl.arange(0, BK)
    e = pd * BD + tl.arange(0, BD)
    mj, me = j < K, e < D
    m2 = mj[:, None] & me[None, :]
    Fb = FM + b * N * D
    for t in range(T):
        row = (b * T + t) * K
        ki = tl.load(KI + row + j, mask=mj, other=0).to(tl.int64)
        kv = tl.load(KV + row + j, mask=mj, other=0.0)
        kh = tl.load(KH + row + j, mask=mj, other=0.0)
        ri = tl.load(RI + row + j, mask=mj, other=0).to(tl.int64)
        rv = tl.load(RV + row + j, mask=mj, other=0.0)
        u = tl.load(U + (b * T + t) * D + e, mask=me, other=0.0)
        beta = tl.load(BETA + b * T + t)
        fk = tl.load(Fb + ki[:, None] * D + e[None, :], mask=m2, other=0.0)
        err = u - tl.sum(kv[:, None] * fk, 0)
        tl.store(
            Fb + ki[:, None] * D + e[None, :], fk + kh[:, None] * (beta * err)[None, :], mask=m2
        )
        tl.debug_barrier()
        fr = tl.load(Fb + ri[:, None] * D + e[None, :], mask=m2, other=0.0)
        tl.store(R + (b * T + t) * D + e, tl.sum(rv[:, None] * fr, 0), mask=me)
        tl.store(E + (b * T + t) * D + e, err, mask=me)
        tl.debug_barrier()


@triton.jit
def _delta_read(RI, RV, DR, FM, G, DRV, b, t, pd, T, N, K, D, B_T_K, j, e, mj, me, m2):
    """The read's share of the reverse step: dL/dq from F as it was read, and G += q dR^T."""
    row = (b * T + t) * K
    ri = tl.load(RI + row + j, mask=mj, other=0).to(tl.int64)
    rv = tl.load(RV + row + j, mask=mj, other=0.0)
    dr = tl.load(DR + (b * T + t) * D + e, mask=me, other=0.0)
    Fb, Gb = FM + b * N * D, G + b * N * D
    fr = tl.load(Fb + ri[:, None] * D + e[None, :], mask=m2, other=0.0)
    tl.store(DRV + pd * B_T_K + row + j, tl.sum(fr * dr[None, :], 1), mask=mj)
    gr = tl.load(Gb + ri[:, None] * D + e[None, :], mask=m2, other=0.0)
    tl.store(Gb + ri[:, None] * D + e[None, :], gr + rv[:, None] * dr[None, :], mask=m2)
    tl.debug_barrier()


@triton.jit
def _delta_bwd(KI, KV, KH, RI, RV, BETA, E, DR, FM, G, DKV, DKH, DRV, DU, DBETA, T, N, K, D,
               BK: tl.constexpr, BD: tl.constexpr, ND):  # fmt: skip
    """Reverse of _delta_fwd: FM holds F_T and is walked back by undoing each write; G is dL/dF.
    A step's read of F_t is taken back before its write is undone."""
    b, pd = tl.program_id(0).to(tl.int64), tl.program_id(1)
    j = tl.arange(0, BK)
    e = pd * BD + tl.arange(0, BD)
    mj, me = j < K, e < D
    m2 = mj[:, None] & me[None, :]
    Fb, Gb = FM + b * N * D, G + b * N * D
    B_T = ND * T
    B_T_K = B_T * K
    for s in range(T):
        t = T - 1 - s
        row = (b * T + t) * K
        _delta_read(RI, RV, DR, FM, G, DRV, b, t, pd, T, N, K, D, B_T_K, j, e, mj, me, m2)
        ki = tl.load(KI + row + j, mask=mj, other=0).to(tl.int64)
        kv = tl.load(KV + row + j, mask=mj, other=0.0)
        kh = tl.load(KH + row + j, mask=mj, other=0.0)
        err = tl.load(E + (b * T + t) * D + e, mask=me, other=0.0)
        beta = tl.load(BETA + b * T + t)
        gk = tl.load(Gb + ki[:, None] * D + e[None, :], mask=m2, other=0.0)
        fk = tl.load(Fb + ki[:, None] * D + e[None, :], mask=m2, other=0.0)
        delta = beta * err
        dd = tl.sum(kh[:, None] * gk, 0)
        dpred = -beta * dd
        fk = fk - kh[:, None] * delta[None, :]
        tl.store(DKH + pd * B_T_K + row + j, tl.sum(gk * delta[None, :], 1), mask=mj)
        tl.store(DKV + pd * B_T_K + row + j, tl.sum(fk * dpred[None, :], 1), mask=mj)
        tl.store(DU + (b * T + t) * D + e, beta * dd, mask=me)
        tl.store(DBETA + pd * B_T + b * T + t, tl.sum(dd * err, 0))
        tl.store(Gb + ki[:, None] * D + e[None, :], gk + kv[:, None] * dpred[None, :], mask=m2)
        tl.store(Fb + ki[:, None] * D + e[None, :], fk, mask=m2)
        tl.debug_barrier()


@triton.jit
def _shift_fwd(KI, KV, KH, RI, RV, U, BETA, FM, R, E, T, N, K, D,
               BK: tl.constexpr, BD: tl.constexpr, ND, SAME: tl.constexpr):  # fmt: skip
    """_delta_fwd when each key is the last read (k_t = q_{t-1}): the write's columns are the last
    read's, kept in registers, and its prediction is the last read; the next step's loads are
    issued before the barrier."""
    b, pd = tl.program_id(0).to(tl.int64), tl.program_id(1)
    j = tl.arange(0, BK)
    e = pd * BD + tl.arange(0, BD)
    mj, me = j < K, e < D
    m2 = mj[:, None] & me[None, :]
    Fb = FM + b * N * D
    kc = tl.load(KI + b * T * K + j, mask=mj, other=0).to(tl.int64)
    kvc = tl.load(KV + b * T * K + j, mask=mj, other=0.0)
    fk = tl.load(Fb + kc[:, None] * D + e[None, :], mask=m2, other=0.0)
    rp = tl.sum(kvc[:, None] * fk, 0)
    ri = tl.load(RI + b * T * K + j, mask=mj, other=0).to(tl.int64)
    rv = tl.load(RV + b * T * K + j, mask=mj, other=0.0)
    u = tl.load(U + b * T * D + e, mask=me, other=0.0)
    beta = tl.load(BETA + b * T)
    for t in range(T):
        err = u - rp
        kh = kvc if SAME else tl.load(KH + (b * T + t) * K + j, mask=mj, other=0.0)
        tl.store(Fb + kc[:, None] * D + e[None, :], fk + kh[:, None] * (beta * err)[None, :],
                 mask=m2)  # fmt: skip
        tn = tl.minimum(t + 1, T - 1)
        ri_n = tl.load(RI + (b * T + tn) * K + j, mask=mj, other=0).to(tl.int64)
        rv_n = tl.load(RV + (b * T + tn) * K + j, mask=mj, other=0.0)
        u_n = tl.load(U + (b * T + tn) * D + e, mask=me, other=0.0)
        beta_n = tl.load(BETA + b * T + tn)
        tl.debug_barrier()
        fk = tl.load(Fb + ri[:, None] * D + e[None, :], mask=m2, other=0.0)
        rp = tl.sum(rv[:, None] * fk, 0)
        tl.store(R + (b * T + t) * D + e, rp, mask=me)
        tl.store(E + (b * T + t) * D + e, err, mask=me)
        kc, kvc = ri, rv
        ri, rv, u, beta = ri_n, rv_n, u_n, beta_n


@triton.jit
def _shift_bwd(KI, KV, KH, RI, RV, BETA, E, DR, FM, G, DKV, DKH, DRV, DU, DBETA, T, N, K, D,
               BK: tl.constexpr, BD: tl.constexpr, ND, SAME: tl.constexpr):  # fmt: skip
    """Reverse of _shift_fwd: the columns a write undoes are the previous read's, so they carry in
    registers into that read's step; the next step's loads are issued before the barrier."""
    b, pd = tl.program_id(0).to(tl.int64), tl.program_id(1)
    j = tl.arange(0, BK)
    e = pd * BD + tl.arange(0, BD)
    mj, me = j < K, e < D
    m2 = mj[:, None] & me[None, :]
    Fb, Gb = FM + b * N * D, G + b * N * D
    B_T = ND * T
    B_T_K = B_T * K
    t = T - 1
    row = (b * T + t) * K
    ri = tl.load(RI + row + j, mask=mj, other=0).to(tl.int64)
    fr = tl.load(Fb + ri[:, None] * D + e[None, :], mask=m2, other=0.0)
    gr = tl.load(Gb + ri[:, None] * D + e[None, :], mask=m2, other=0.0)
    rv = tl.load(RV + row + j, mask=mj, other=0.0)
    ki = tl.load(KI + row + j, mask=mj, other=0).to(tl.int64)
    kv = tl.load(KV + row + j, mask=mj, other=0.0)
    dr = tl.load(DR + (b * T + t) * D + e, mask=me, other=0.0)
    err = tl.load(E + (b * T + t) * D + e, mask=me, other=0.0)
    beta = tl.load(BETA + b * T + t)
    for s in range(T):
        t = T - 1 - s
        row = (b * T + t) * K
        tl.store(DRV + pd * B_T_K + row + j, tl.sum(fr * dr[None, :], 1), mask=mj)
        tl.store(Gb + ri[:, None] * D + e[None, :], gr + rv[:, None] * dr[None, :], mask=m2)
        tn = tl.maximum(t - 1, 0)
        rown = (b * T + tn) * K
        rv_n = tl.load(RV + rown + j, mask=mj, other=0.0)
        ki_n = tl.load(KI + rown + j, mask=mj, other=0).to(tl.int64)
        kv_n = tl.load(KV + rown + j, mask=mj, other=0.0)
        dr_n = tl.load(DR + (b * T + tn) * D + e, mask=me, other=0.0)
        err_n = tl.load(E + (b * T + tn) * D + e, mask=me, other=0.0)
        beta_n = tl.load(BETA + b * T + tn)
        tl.debug_barrier()
        gk = tl.load(Gb + ki[:, None] * D + e[None, :], mask=m2, other=0.0)
        fk = tl.load(Fb + ki[:, None] * D + e[None, :], mask=m2, other=0.0)
        kh = tl.load(KH + row + j, mask=mj, other=0.0)
        delta = beta * err
        dd = tl.sum(kh[:, None] * gk, 0)
        dpred = -beta * dd
        fk = fk - kh[:, None] * delta[None, :]
        dkv, dkh = tl.sum(fk * dpred[None, :], 1), tl.sum(gk * delta[None, :], 1)
        if SAME:
            dkv += dkh
        else:
            tl.store(DKH + pd * B_T_K + row + j, dkh, mask=mj)
        tl.store(DKV + pd * B_T_K + row + j, dkv, mask=mj)
        tl.store(DU + (b * T + t) * D + e, beta * dd, mask=me)
        tl.store(DBETA + pd * B_T + b * T + t, tl.sum(dd * err, 0))
        gk = gk + kv[:, None] * dpred[None, :]
        tl.store(Gb + ki[:, None] * D + e[None, :], gk, mask=m2)
        tl.store(Fb + ki[:, None] * D + e[None, :], fk, mask=m2)
        ri, fr, gr = ki, fk, gk
        rv, ki, kv, dr, err, beta = rv_n, ki_n, kv_n, dr_n, err_n, beta_n


WARPS, DBLOCK = 1, 32


class SparseDelta(torch.autograd.Function):
    """F_t = F_{t-1} + beta_t (u_t - F_{t-1} k_t) h_t^T, r_t = F_t q_t,
    with the key k_t, write vector h_t (k_t when None) and read q_t given as K indices and values
    a step; F is (B, N, D). Gradients reach the key, write and read values, u, beta and F0 (the
    adjoint left when the reverse walk reaches t = 0); the indices are constants."""

    @staticmethod
    def forward(ctx, ki, kv, ri, rv, u, beta, F0, shift, kh):
        B, T, K = ki.shape
        ctx.shift = shift
        ctx.same = kh is None
        N, D = F0.shape[1], u.shape[-1]
        Fm = F0.clone()
        R, E = torch.empty_like(u), torch.empty_like(u)
        ki, kv, ri, rv, u, beta = (t.contiguous() for t in (ki, kv, ri, rv, u, beta))
        kh = kv if kh is None else kh.contiguous()
        BD = min(DBLOCK, triton.next_power_of_2(D))
        grid, kw = (B, triton.cdiv(D, BD)), dict(BK=triton.next_power_of_2(K), BD=BD, ND=B)
        if shift:
            _shift_fwd[grid](
                ki,
                kv,
                kh,
                ri,
                rv,
                u,
                beta,
                Fm,
                R,
                E,
                T,
                N,
                K,
                D,
                SAME=ctx.same,
                **kw,
                num_warps=WARPS,
            )
        else:
            _delta_fwd[grid](ki, kv, kh, ri, rv, u, beta, Fm, R, E, T, N, K, D, **kw,
                             num_warps=WARPS)  # fmt: skip
        ctx.save_for_backward(ki, kv, kh, ri, rv, beta, E, Fm)
        return R, Fm

    @staticmethod
    def backward(ctx, dR, dF):
        ki, kv, kh, ri, rv, beta, E, Fm = ctx.saved_tensors
        B, T, K = ki.shape
        N, D = Fm.shape[1], E.shape[-1]
        G = torch.zeros_like(Fm) if dF is None else dF.contiguous().clone()
        Fw = Fm.clone()
        BD = min(DBLOCK, triton.next_power_of_2(D))
        nb = triton.cdiv(D, BD)
        grid, kw = (B, nb), dict(BK=triton.next_power_of_2(K), BD=BD, ND=B, num_warps=WARPS)
        dkv, drv = kv.new_empty(nb, *kv.shape), rv.new_empty(nb, *rv.shape)
        du, dbeta = torch.empty_like(E), beta.new_empty(nb, *beta.shape)
        dR = dR.contiguous()
        if ctx.shift:
            dkh = None if ctx.same else kv.new_empty(nb, *kv.shape)
            _shift_bwd[grid](ki, kv, kh, ri, rv, beta, E, dR, Fw, G, dkv, dkh, drv, du, dbeta,
                             T, N, K, D, SAME=ctx.same, **kw)  # fmt: skip
            if dkh is not None:
                dkh = dkh.sum(0)
        else:
            dkh = kv.new_empty(nb, *kv.shape)
            _delta_bwd[grid](ki, kv, kh, ri, rv, beta, E, dR, Fw, G, dkv, dkh, drv, du, dbeta, T,
                             N, K, D, **kw)  # fmt: skip
            dkh = dkh.sum(0)
        dkv, drv, dbeta = dkv.sum(0), drv.sum(0), dbeta.sum(0)
        if ctx.same and dkh is not None:
            dkv, dkh = dkv + dkh, None
        return None, dkv, None, drv, du, dbeta, G, None, dkh


def sparse_delta(ki, kv, ri, rv, u, beta, F0, shift=False, kh=None):
    """The delta rule over (B, T) with K-sparse keys (ki, kv) and reads (ri, rv); F0 (B, N, D).
    shift: each key is the last read, (ki, kv)[:, t] = (ri, rv)[:, t - 1], in the same order.
    kh: the write vector's values at ki (the key's when None). Returns each step's read (B, T, D)
    and the last F."""
    return SparseDelta.apply(ki, kv, ri, rv, u, beta.reshape(u.shape[:2]), F0, shift, kh)
