"""GPU kernels for the Lobe: the k largest of each code's units, and the quaternion rings' prefix
product with its closed-form gradient. Each falls back to plain torch off the GPU or in float64."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _top(A, IDX, N: tl.constexpr, K: tl.constexpr, R: tl.constexpr):
    """The k largest of each of R rows a program: the k-th key found by bisecting its 32 bits
    (float order as int order), ties to the lower index."""
    rows = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    offs = tl.arange(0, N)
    bits = tl.load(A + rows[:, None] * N + offs[None, :]).to(tl.int32, bitcast=True)
    key = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF).to(tl.int64)
    lo = tl.full((R,), -2147483648, tl.int64)
    hi = tl.full((R,), 2147483647, tl.int64)
    for _ in range(32):  # count(key >= lo) >= K > count(key > hi)
        mid = (lo + hi + 1) >> 1
        ok = tl.sum((key >= mid[:, None]).to(tl.int32), 1) >= K
        lo = tl.where(ok, mid, lo)
        hi = tl.where(ok, hi, mid - 1)
    above, eq = key > lo[:, None], key == lo[:, None]
    need = K - tl.sum(above.to(tl.int32), 1)
    keep = above | (eq & (tl.cumsum(eq.to(tl.int32), 1) <= need[:, None]))
    pos = tl.cumsum(keep.to(tl.int32), 1) - 1
    tl.store(IDX + rows[:, None] * K + pos, offs[None, :] + 0 * pos, mask=keep)


def top(a: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the k largest along the last axis, in no order; 4x torch.topk's speed."""
    N, rows = a.shape[-1], a.numel() // a.shape[-1]
    if not (a.is_cuda and a.dtype == torch.float32 and N & (N - 1) == 0 and rows % 4 == 0):
        return a.topk(k, -1).indices
    idx = torch.empty(*a.shape[:-1], k, dtype=torch.int64, device=a.device)
    _top[(rows // 4,)](a.detach().contiguous(), idx, N=N, K=k, R=4)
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
