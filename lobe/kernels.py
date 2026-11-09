"""GPU kernels for the Lobe: the k largest of each code's units, the product-keyed code, the squared
rectifier, the linear and quaternion scans, forgotten use counts and the chunked sparse delta rule.
Each falls back to plain torch off the GPU or in float64 (the delta rule's is `layer.chunked`)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice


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


@triton.jit
def _relu2(A, G, Y, n, BACK: tl.constexpr, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = off < n
    r = tl.maximum(tl.load(A + off, mask=m, other=0.0).to(tl.float32), 0.0)
    if BACK:  # G holds dL/dy, Y gets dL/da
        y = 2 * r * tl.load(G + off, mask=m, other=0.0).to(tl.float32)
    else:
        y = r * r
    tl.store(Y + off, y.to(Y.dtype.element_ty), mask=m)


class Relu2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a):
        a = a.contiguous()
        ctx.save_for_backward(a)
        y = torch.empty_like(a)
        _relu2[(triton.cdiv(a.numel(), 1024),)](a, a, y, a.numel(), BACK=False, BLOCK=1024)
        return y

    @staticmethod
    def backward(ctx, g):
        (a,) = ctx.saved_tensors
        da = torch.empty_like(a)
        _relu2[(triton.cdiv(a.numel(), 1024),)](a, g.contiguous(), da, a.numel(), BACK=True, BLOCK=1024)
        return da


@triton.jit
def _ce(Z, T, L, DZ, V, stride, scale, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    z_row, d_row = Z + row * stride, DZ + row * stride
    m, s = -float("inf"), 0.0
    for j in range(0, V, BLOCK):  # the log-sum-exp with a running maximum
        off = j + tl.arange(0, BLOCK)
        z = tl.load(z_row + off, mask=off < V, other=-float("inf")).to(tl.float32)
        mn = tl.maximum(m, tl.max(z, 0))
        s = s * tl.exp(m - mn) + tl.sum(tl.exp(z - mn), 0)
        m = mn
    lse = m + tl.log(s)
    t = tl.load(T + row)
    tl.store(L + row, lse - tl.load(z_row + t).to(tl.float32))
    for j in range(0, V, BLOCK):  # the gradient, (softmax - one-hot) scale
        off = j + tl.arange(0, BLOCK)
        z = tl.load(z_row + off, mask=off < V, other=0.0).to(tl.float32)
        g = (tl.exp(z - lse) - (off == t).to(tl.float32)) * scale
        tl.store(d_row + off, g.to(DZ.dtype.element_ty), mask=off < V)


class CE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, t):
        z = z if z.stride(-1) == 1 else z.contiguous()
        n, V = z.shape
        loss, dz = torch.empty(n, device=z.device), torch.empty_like(z)
        _ce[(n,)](z, t, loss, dz, V, z.stride(0), 1.0 / n, BLOCK=min(1024, triton.next_power_of_2(V)))
        ctx.save_for_backward(dz)
        return loss.mean()

    @staticmethod
    def backward(ctx, g):
        (dz,) = ctx.saved_tensors
        return dz.mul_(g), None


def ce(z, t):
    """The mean cross-entropy of logits z (n, V) at targets t (n,), read in fp32 whatever z's dtype,
    and its gradient in z's dtype, one kernel (a row a program, so runs repeat) in place of a copy
    to fp32, the log-softmax and their backwards."""
    if not z.is_cuda:
        return F.cross_entropy(z.float(), t)
    return CE.apply(z, t)


def relu2(a):
    """relu(a)^2, one kernel each way, in fp32 or bf16."""
    if not (a.is_cuda and a.dtype in (torch.float32, torch.bfloat16)):
        return F.relu(a).square()
    return Relu2.apply(a)


@triton.jit
def _sq_mm(A, Bm, C, BIAS, AUX, M, N, K, sam, sak, sbk, sbn, BACK: tl.constexpr,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr):  # fmt: skip
    """C = relu(A B + bias)^2, or with BACK C = 2 sqrt(AUX) (A B): a GEMM, fp32 accumulate, the
    squared rectifier or its derivative the epilogue (relu(a) = sqrt(c))."""
    pid = tl.program_id(0)
    nm, nn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    first = pid // (GROUP * nn) * GROUP  # GROUP row tiles walk the columns together: B stays in L2
    size = min(nm - first, GROUP)
    pm = first + (pid % (GROUP * nn)) % size
    pn = (pid % (GROUP * nn)) // size
    rm, rn, rk = pm * BM + tl.arange(0, BM), pn * BN + tl.arange(0, BN), tl.arange(0, BK)
    ap = A + rm[:, None].to(tl.int64) * sam + rk[None, :] * sak
    bp = Bm + rk[:, None] * sbk + rn[None, :] * sbn
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(0, K, BK):
        a = tl.load(ap, mask=(rm[:, None] < M) & (rk[None, :] + k < K), other=0.0)
        acc = tl.dot(a, tl.load(bp, mask=(rk[:, None] + k < K) & (rn[None, :] < N), other=0.0), acc)
        ap += BK * sak
        bp += BK * sbk
    m = (rm[:, None] < M) & (rn[None, :] < N)
    off = rm[:, None].to(tl.int64) * N + rn[None, :]
    if BACK:
        acc = 2 * tl.sqrt(tl.load(AUX + off, mask=m, other=0.0).to(tl.float32)) * acc
    else:
        acc = tl.maximum(acc + tl.load(BIAS + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :], 0.0)
        acc = acc * acc
    tl.store(C + off, acc.to(C.dtype.element_ty), mask=m)


def _sq(a, b, bias=None, aux=None):
    """`_sq_mm` on (M, K) a and (K, N) b; tiles timed at d 512 (the forward reads W_e^T column-major,
    the backward W_s row-major), fixed so runs repeat."""
    (M, K), N = a.shape, b.shape[1]
    BM, BN, BK, W, S = (64, 128, 64, 4, 4) if aux is not None else (128, 128, 32, 8, 3)
    c = torch.empty(M, N, device=a.device, dtype=a.dtype)
    _sq_mm[(triton.cdiv(M, BM) * triton.cdiv(N, BN),)](
        a, b, c, a if bias is None else bias, a if aux is None else aux, M, N, K, a.stride(0), a.stride(1),
        b.stride(0), b.stride(1), BACK=aux is not None, BM=BM, BN=BN, BK=BK, GROUP=8, num_warps=W, num_stages=S)  # fmt: skip
    return c


class Squared(torch.autograd.Function):
    """W_s relu(W_e x + b)^2 in bf16, the code c saved for the backward (relu(a) = sqrt(c))."""

    @staticmethod
    def forward(ctx, x, We, be, Ws):
        c = _sq(x, We.T, be)
        ctx.save_for_backward(x, We, Ws, c)
        return c @ Ws.T

    @staticmethod
    def backward(ctx, g):
        x, We, Ws, c = ctx.saved_tensors
        g = g.contiguous()
        da = _sq(g, Ws, aux=c)
        return da @ We, da.T @ x, da.sum(0), g.T @ c


def squared(x, We, be, Ws):
    """The dense squared slow compartment, W_s relu(W_e x + b)^2, in bf16: relu^2 as the forward
    GEMM's epilogue and its derivative as the backward's (`Squared`)."""
    bf = torch.bfloat16
    s = Squared.apply(x.reshape(-1, x.shape[-1]).to(bf), We.to(bf), be.to(bf), Ws.to(bf))
    return s.view(*x.shape[:-1], -1)


@triton.jit
def _pk_fwd(A, Bs, IDX, V, W, rows, M1: tl.constexpr, M2: tl.constexpr, K: tl.constexpr,
            BM1: tl.constexpr, BM2: tl.constexpr, BK: tl.constexpr, R: tl.constexpr):  # fmt: skip
    """R rows a program: each side's top K by K rounds of max, then the top K of their K x K sums;
    ties to the lower index. W: the selected sums rectified, V: W normalized."""
    r = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    mr = r < rows
    i, j, s, p = tl.arange(0, BM1), tl.arange(0, BM2), tl.arange(0, BK), tl.arange(0, BK * BK)
    ninf = float("-inf")
    a = tl.load(A + r[:, None] * M1 + i[None, :], mask=mr[:, None] & (i[None, :] < M1), other=ninf)
    b = tl.load(Bs + r[:, None] * M2 + j[None, :], mask=mr[:, None] & (j[None, :] < M2), other=ninf)
    ta, tb = tl.full((R, BK), ninf, tl.float32), tl.full((R, BK), ninf, tl.float32)
    ia, ib = tl.zeros((R, BK), tl.int32), tl.zeros((R, BK), tl.int32)
    for n in tl.static_range(K):
        ma, mb = tl.max(a, 1), tl.max(b, 1)
        xa = tl.minimum(tl.min(tl.where(a == ma[:, None], i[None, :], BM1), 1), M1 - 1)  # NaN: in range
        xb = tl.minimum(tl.min(tl.where(b == mb[:, None], j[None, :], BM2), 1), M2 - 1)
        ta, ia = tl.where(s[None, :] == n, ma[:, None], ta), tl.where(s[None, :] == n, xa[:, None], ia)
        tb, ib = tl.where(s[None, :] == n, mb[:, None], tb), tl.where(s[None, :] == n, xb[:, None], ib)
        a, b = tl.where(i[None, :] == xa[:, None], ninf, a), tl.where(j[None, :] == xb[:, None], ninf, b)
    sums = tl.reshape(ta[:, :, None] + tb[:, None, :], (R, BK * BK))
    units = tl.reshape(ia[:, :, None] * M2 + ib[:, None, :], (R, BK * BK))
    w, u = tl.zeros((R, BK), tl.float32), tl.zeros((R, BK), tl.int32)
    for n in tl.static_range(K):
        m = tl.max(sums, 1)
        x = tl.minimum(tl.min(tl.where(sums == m[:, None], p[None, :], BK * BK), 1), BK * BK - 1)
        un = tl.sum(tl.where(p[None, :] == x[:, None], units, 0), 1)
        w, u = tl.where(s[None, :] == n, tl.maximum(m, 0.0)[:, None], w), tl.where(s[None, :] == n, un[:, None], u)
        sums = tl.where(p[None, :] == x[:, None], ninf, sums)
    out = r[:, None] * K + s[None, :]
    mo = mr[:, None] & (s[None, :] < K)
    tl.store(IDX + out, u.to(tl.int64), mask=mo)
    tl.store(W + out, w, mask=mo)
    tl.store(V + out, w / (tl.sqrt(tl.sum(w * w, 1)) + 1e-6)[:, None], mask=mo)


@triton.jit
def _pk_bwd(IDX, W, DV, DA, DB, rows, M1: tl.constexpr, M2: tl.constexpr, K: tl.constexpr,
            BM1: tl.constexpr, BM2: tl.constexpr, BK: tl.constexpr, R: tl.constexpr):  # fmt: skip
    """dL/da and dL/db through the norm and rectifier, each selected sum's gradient added to its
    two sides' entries."""
    r = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    mr = r < rows
    i, j, s = tl.arange(0, BM1), tl.arange(0, BM2), tl.arange(0, BK)
    mo = mr[:, None] & (s[None, :] < K)
    u = tl.load(IDX + r[:, None] * K + s[None, :], mask=mo, other=-1).to(tl.int32)
    w = tl.load(W + r[:, None] * K + s[None, :], mask=mo, other=0.0)
    dv = tl.load(DV + r[:, None] * K + s[None, :], mask=mo, other=0.0)
    n = tl.sqrt(tl.sum(w * w, 1))
    e = n + 1e-6
    dw = dv / e[:, None] - w * (tl.sum(w * dv, 1) / tl.where(n > 0, n * e * e, 1.0))[:, None]
    ds = tl.where(w > 0, dw, 0.0)
    ia, ib = tl.where(u >= 0, u // M2, -1), tl.where(u >= 0, u % M2, -1)
    da = tl.sum(tl.where(ia[:, :, None] == i[None, None, :], ds[:, :, None], 0.0), 1)
    db = tl.sum(tl.where(ib[:, :, None] == j[None, None, :], ds[:, :, None], 0.0), 1)
    tl.store(DA + r[:, None] * M1 + i[None, :], da, mask=mr[:, None] & (i[None, :] < M1))
    tl.store(DB + r[:, None] * M2 + j[None, :], db, mask=mr[:, None] & (j[None, :] < M2))


class PKCode(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, k):
        M1, M2 = a.shape[-1], b.shape[-1]
        rows = a.numel() // M1
        idx = torch.empty(*a.shape[:-1], k, dtype=torch.int64, device=a.device)
        v, w = torch.empty(idx.shape, device=a.device), torch.empty(idx.shape, device=a.device)
        ctx.kw = dict(M1=M1, M2=M2, K=k, BM1=triton.next_power_of_2(M1),
                      BM2=triton.next_power_of_2(M2), BK=triton.next_power_of_2(k), R=8, num_warps=1)  # fmt: skip
        _pk_fwd[(triton.cdiv(rows, 8),)](a.contiguous(), b.contiguous(), idx, v, w, rows, **ctx.kw)
        ctx.save_for_backward(idx, w)
        ctx.mark_non_differentiable(idx)
        ctx.shapes = a.shape, b.shape
        return idx, v

    @staticmethod
    def backward(ctx, _, dv):
        idx, w = ctx.saved_tensors
        da, db = w.new_empty(ctx.shapes[0]), w.new_empty(ctx.shapes[1])
        rows = idx.numel() // ctx.kw["K"]
        _pk_bwd[(triton.cdiv(rows, 8),)](idx, w, dv.contiguous(), da, db, rows, **ctx.kw)
        return da, db, None


def pk_code(a, b, k):
    """The product-keyed code over the a.shape[-1] x b.shape[-1] grid, unit (i, j) = i m2 + j
    scored a_i + b_j, without forming the grid: the top k sums lie among the k x k sums of each
    side's top k (a unit outside its side's top k is beaten by k others). Returns (indices,
    values), the values rectified and L2-normalized, as `code` does."""
    if a.is_cuda and a.dtype == torch.float32 and b.dtype == torch.float32:
        return PKCode.apply(a, b, k)
    ta, tb = a.topk(k), b.topk(k)
    top = (ta.values[..., :, None] + tb.values[..., None, :]).flatten(-2).topk(k)
    i = ta.indices.gather(-1, top.indices // k) * b.shape[-1] + tb.indices.gather(-1, top.indices % k)
    v = F.relu(top.values)
    return i, v / (v.norm(dim=-1, keepdim=True) + 1e-6)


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


CHUNK = 16  # steps solved at once; the sequential kernels walk T / CHUNK chunks
WARPS = (4, 4)  # the forward and backward walks


@triton.jit
def _keys(KI, KV, KH, RI, RV, b, c, T, K: tl.constexpr, C: tl.constexpr, BK: tl.constexpr,
          SHIFT: tl.constexpr, SAME: tl.constexpr):  # fmt: skip
    """Chunk c's keys (indices, values), write values and reads, (C, BK) each, and their mask.
    SHIFT: the key at t is the read at t - 1; at t = 0 the one in KI, KV (B, K)."""
    t = c * C + tl.arange(0, C)[:, None]
    sl = tl.arange(0, BK)[None, :]
    m = (t < T) & (sl < K)
    row = (b * T + t) * K + sl
    ri = tl.load(RI + row, mask=m, other=0).to(tl.int64)
    rv = tl.load(RV + row, mask=m, other=0.0)
    if SHIFT:
        f, p = m & (t == 0), m & (t > 0)
        ki = (tl.load(KI + b * K + sl + 0 * t, mask=f, other=0)
              + tl.load(RI + row - K, mask=p, other=0)).to(tl.int64)  # fmt: skip
        kv = tl.load(KV + b * K + sl + 0 * t, mask=f, other=0.0) + tl.load(RV + row - K, mask=p, other=0.0)
    else:
        ki = tl.load(KI + row, mask=m, other=0).to(tl.int64)
        kv = tl.load(KV + row, mask=m, other=0.0)
    kh = kv if SAME else tl.load(KH + row, mask=m, other=0.0)
    return ki, kv, kh, ri, rv, m


@triton.jit
def _slot(KI, KV, KH, RI, RV, b, t, mt, a, T, K: tl.constexpr, SHIFT: tl.constexpr,
          SAME: tl.constexpr):  # fmt: skip
    """Slot a of each step t's key (indices, values), write values and read, (C,) each."""
    row = (b * T + t) * K + a
    ri = tl.load(RI + row, mask=mt, other=0).to(tl.int64)
    rv = tl.load(RV + row, mask=mt, other=0.0)
    if SHIFT:
        f, p = mt & (t == 0), mt & (t > 0)
        ki = (tl.load(KI + b * K + a + 0 * t, mask=f, other=0)
              + tl.load(RI + row - K, mask=p, other=0)).to(tl.int64)  # fmt: skip
        kv = tl.load(KV + b * K + a + 0 * t, mask=f, other=0.0) + tl.load(RV + row - K, mask=p, other=0.0)
    else:
        ki = tl.load(KI + row, mask=mt, other=0).to(tl.int64)
        kv = tl.load(KV + row, mask=mt, other=0.0)
    kh = kv if SAME else tl.load(KH + row, mask=mt, other=0.0)
    return ki, kv, kh, ri, rv


@triton.jit
def _chunk_in(U, BETA, MINV, P, b, c, n, T, D, e, C: tl.constexpr):
    """Chunk c's values (C, BD), rates, M^-1 and P."""
    tt = tl.arange(0, C)
    t = c * C + tt
    mt = t < T
    u = tl.load(U + (b * T + t)[:, None] * D + e[None, :], mask=mt[:, None] & (e[None, :] < D), other=0.0)
    off = ((b * n + c) * C + tt[:, None]) * C + tt[None, :]
    return u, tl.load(BETA + b * T + t, mask=mt, other=0.0), tl.load(MINV + off), tl.load(P + off)


@triton.jit
def _ranks(RANK, b, c, T, K: tl.constexpr, C: tl.constexpr, BK: tl.constexpr):
    """Chunk c's slot ranks (C, BK), -1 where masked (never a round)."""
    t = c * C + tl.arange(0, C)[:, None]
    sl = tl.arange(0, BK)[None, :]
    return tl.load(RANK + (b * T + t) * K + sl, mask=(t < T) & (sl < K), other=-1)


@triton.jit
def _chunk_prep(KI, KV, KH, RI, RV, BETA, MINV, P, KRANK, RRANK, ROUNDS, T, n, K: tl.constexpr,
                C: tl.constexpr, BK: tl.constexpr, SHIFT: tl.constexpr, SAME: tl.constexpr):  # fmt: skip
    """One chunk a program: A_tj = k_t . h_j (j < t) and P_tj = q_t . h_j (j <= t) from the
    slots' index matches, and M^-1 = (I + diag(beta) A)^-1 by forward substitution. KRANK, RRANK:
    each key and read slot's count of earlier steps in its chunk on the same unit with a nonzero
    value, from the same matches (a unit is in a code at most once; with SHIFT step j's key is read
    j - 1's, and a read's count includes the first key); ROUNDS (B, n, 2) the chunk's largest of
    each plus one. The walks add a chunk's writes
    in that many rounds, each row at most once a round with a nonzero share and in step order, so
    repeats of a call match bit for bit."""
    b, c = tl.program_id(0).to(tl.int64), tl.program_id(1)
    tt = tl.arange(0, C)
    t = c * C + tt
    mt = t < T
    lower = tt[None, :] < tt[:, None]
    A, Pm = tl.zeros((C, C), tl.float32), tl.zeros((C, C), tl.float32)
    sl = tl.arange(0, BK)[None, :]
    rk, rr = tl.zeros((C, BK), tl.int32), tl.zeros((C, BK), tl.int32)
    for a in range(K):
        ki, kv, _, ri, rv = _slot(KI, KV, KH, RI, RV, b, t, mt, a, T, K, SHIFT, SAME)
        tk, tr = tl.zeros((C, C), tl.float32), tl.zeros((C, C), tl.float32)
        cr = tl.zeros((C, C), tl.float32)
        for s in tl.static_range(K):  # h_j at slot a's key and read units
            kj, _, hj, rj, rvj = _slot(KI, KV, KH, RI, RV, b, t, mt, s, T, K, SHIFT, SAME)
            tk += tl.where(ki[:, None] == kj[None, :], hj[None, :], 0.0)
            tr += tl.where(ri[:, None] == kj[None, :], hj[None, :], 0.0)
            if not SHIFT:
                cr += tl.where(ri[:, None] == rj[None, :], rvj[None, :], 0.0)
        A += kv[:, None] * tk
        Pm += rv[:, None] * tr
        nk = tl.sum((lower & (tk != 0)).to(tl.int32), 1)
        if SHIFT:  # read j - 1 is key j; key 0 counts as a read before the chunk's first
            nr = tl.sum(((tt[None, :] <= tt[:, None]) & (tr != 0)).to(tl.int32), 1)
        else:
            nr = tl.sum((lower & (cr != 0)).to(tl.int32), 1)
        rk, rr = tl.where(sl == a, nk[:, None], rk), tl.where(sl == a, nr[:, None], rr)
    out, mo = (b * T + t[:, None]) * K + sl, mt[:, None] & (sl < K)
    tl.store(KRANK + out, rk, mask=mo)
    tl.store(RRANK + out, rr, mask=mo)
    tl.store(ROUNDS + (b * n + c) * 2, tl.max(tl.max(tl.where(mo, rk, 0), 1), 0) + 1)
    tl.store(ROUNDS + (b * n + c) * 2 + 1, tl.max(tl.max(tl.where(mo, rr, 0), 1), 0) + 1)
    L = tl.where(tt[None, :] < tt[:, None], tl.load(BETA + b * T + t, mask=mt, other=0.0)[:, None] * A, 0.0)
    Mi = (tt[:, None] == tt[None, :]).to(tl.float32)
    for s in tl.static_range(1, C):
        ls = tl.sum(tl.where(tt[:, None] == s, L, 0.0), 0)
        Mi = tl.where(tt[:, None] == s, Mi - tl.sum(ls[:, None] * Mi, 0)[None, :], Mi)
    off = ((b * n + c) * C + tt[:, None]) * C + tt[None, :]
    tl.store(MINV + off, Mi)
    tl.store(P + off, tl.where(tt[None, :] <= tt[:, None], Pm, 0.0))


@triton.jit
def _chunk_fwd(KI, KV, KH, RI, RV, U, BETA, MINV, P, KRANK, ROUNDS, S, SC, R, DELTA, T, N, D, n,
               K: tl.constexpr, C: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr,
               SHIFT: tl.constexpr, SAME: tl.constexpr, INT8: tl.constexpr):  # fmt: skip
    """One sequence's chunks in order, F (S, (B, N, D)) updated in place: a chunk gathers the rows
    its keys and reads select as they were at its start, solves its C steps at once
    (delta = M^-1 diag(beta) (u - K F)), reads Y + P delta, then adds each step's write in its
    rank's round (`_chunk_prep`); the next chunk's inputs load meanwhile. INT8: S int8 rows and SC their 16-bit scales, each written row
    requantized once with every step's share (a row repeated in a chunk is computed alike)."""
    b, pd = tl.program_id(0).to(tl.int64), tl.program_id(1)
    e = pd * BD + tl.arange(0, BD)
    me = e < D
    tt = tl.arange(0, C)
    ki, kv, kh, ri, rv, m = _keys(KI, KV, KH, RI, RV, b, 0, T, K, C, BK, SHIFT, SAME)
    u, beta, Mi, Pm = _chunk_in(U, BETA, MINV, P, b, 0, n, T, D, e, C)
    rank = _ranks(KRANK, b, 0, T, K, C, BK)
    for c in range(n):  # (a round count carried from the step before miscompiles as a loop bound)
        rounds = tl.load(ROUNDS + (b * n + c) * 2)
        t = c * C + tt
        m2 = (t < T)[:, None] & me[None, :]
        m3 = m[:, :, None] & me[None, None, :]
        pk = (b * N + ki[:, :, None]) * D + e[None, None, :]
        sk = tl.load(S + pk, mask=m3, other=0, cache_modifier=".cg")
        sr = tl.load(S + (b * N + ri[:, :, None]) * D + e[None, None, :], mask=m3, other=0, cache_modifier=".cg")
        cn = tl.minimum(c + 1, n - 1)
        ki_n, kv_n, kh_n, ri_n, rv_n, m_n = _keys(KI, KV, KH, RI, RV, b, cn, T, K, C, BK, SHIFT, SAME)
        u_n, beta_n, Mi_n, Pm_n = _chunk_in(U, BETA, MINV, P, b, cn, n, T, D, e, C)
        rank_n = _ranks(KRANK, b, cn, T, K, C, BK)
        if INT8:
            sk = sk.to(tl.float32) * tl.load(SC + b * N + ki, mask=m, other=0).to(tl.float32)[:, :, None]
            sr = sr.to(tl.float32) * tl.load(SC + b * N + ri, mask=m, other=0).to(tl.float32)[:, :, None]
        trow = (b * T + t)[:, None] * D + e[None, :]
        delta = tl.dot(Mi, beta[:, None] * (u - tl.sum(kv[:, :, None] * sk, 1)), input_precision="ieee")
        tl.store(R + trow, tl.sum(rv[:, :, None] * sr, 1) + tl.dot(Pm, delta, input_precision="ieee"), mask=m2)
        tl.store(DELTA + trow, delta, mask=m2)
        if INT8:  # W[t, a, j]: h_j at slot a's unit at t
            W = tl.zeros((C, BK, C), tl.float32)
            for s in tl.static_range(K):
                kj, _, hj, _, _ = _slot(KI, KV, KH, RI, RV, b, t, t < T, s, T, K, SHIFT, SAME)
                W += tl.where(ki[:, :, None] == kj[None, None, :], hj[None, None, :], 0.0)
            new = sk + tl.reshape(tl.dot(tl.reshape(W, (C * BK, C)), delta, input_precision="ieee"),
                                  (C, BK, BD))  # fmt: skip
            sc = tl.maximum(tl.max(tl.abs(new), 2) / 127, 1e-7).to(tl.float16)
            q = libdevice.rint(tl.math.div_rn(new, sc.to(tl.float32)[:, :, None]))
            tl.debug_barrier()  # every gather done before any row is written
            tl.store(S + pk, tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8), mask=m3)
            tl.store(SC + b * N + ki, sc, mask=m)
            tl.debug_barrier()
        else:
            tl.debug_barrier()
            for r in range(rounds):
                tl.atomic_add(S + pk, kh[:, :, None] * delta[:, None, :], mask=m3 & (rank == r)[:, :, None],
                              sem="relaxed")  # fmt: skip
                tl.debug_barrier()
        ki, kv, kh, ri, rv, m = ki_n, kv_n, kh_n, ri_n, rv_n, m_n
        u, beta, Mi, Pm = u_n, beta_n, Mi_n, Pm_n
        rank = rank_n


@triton.jit
def _chunk_bwd(KI, KV, KH, RI, RV, U, BETA, MINV, P, KRANK, RRANK, ROUNDS, S, G, DR, DELTA, W, DKV, DKH,
               DRV, DB, T, N, D, n,
               K: tl.constexpr, C: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr,
               SHIFT: tl.constexpr, SAME: tl.constexpr):  # fmt: skip
    """The chunks in reverse, F (S, from F_T) walked back a chunk at a time and G = dL/dF carried:
    dL/dF at a chunk's end gives dL/d delta (through the write and the reads), W = M^-T dL/d delta,
    and G at its start. Per value block: the gradients through the gathers and the write (DKV,
    DRV, DKH) and through diag(beta) (DB); _chunk_post adds those through A and P. Every add in
    its rank's round, as the forward's; the walk back shares G's rounds."""
    b, pd = tl.program_id(0).to(tl.int64), tl.program_id(1)
    B = tl.num_programs(0)
    e = pd * BD + tl.arange(0, BD)
    me = e < D
    tt = tl.arange(0, C)
    sl = tl.arange(0, BK)
    c = n - 1
    ki, kv, kh, ri, rv, m = _keys(KI, KV, KH, RI, RV, b, c, T, K, C, BK, SHIFT, SAME)
    dr, beta, Mi, Pm = _chunk_in(DR, BETA, MINV, P, b, c, n, T, D, e, C)
    trow = (b * T + c * C + tt)[:, None] * D + e[None, :]
    m2 = (c * C + tt < T)[:, None] & me[None, :]
    delta, u = tl.load(DELTA + trow, mask=m2, other=0.0), tl.load(U + trow, mask=m2, other=0.0)
    krank, rrank = _ranks(KRANK, b, c, T, K, C, BK), _ranks(RRANK, b, c, T, K, C, BK)
    for r in range(tl.load(ROUNDS + (b * n + c) * 2)):
        tl.atomic_add(S + (b * N + ki[:, :, None]) * D + e[None, None, :], -kh[:, :, None] * delta[:, None, :],
                      mask=m[:, :, None] & me[None, None, :] & (krank == r)[:, :, None], sem="relaxed")  # fmt: skip
        tl.debug_barrier()
    for s in range(n):
        c = n - 1 - s
        cn = tl.maximum(c - 1, 0)
        rk, rr = tl.load(ROUNDS + (b * n + c) * 2), tl.load(ROUNDS + (b * n + c) * 2 + 1)
        rk_n = tl.load(ROUNDS + (b * n + cn) * 2)
        t = c * C + tt
        m2 = (t < T)[:, None] & me[None, :]
        m3 = m[:, :, None] & me[None, None, :]
        pk = (b * N + ki[:, :, None]) * D + e[None, None, :]
        pr = (b * N + ri[:, :, None]) * D + e[None, None, :]
        gk = tl.load(G + pk, mask=m3, other=0.0, cache_modifier=".cg")
        sk = tl.load(S + pk, mask=m3, other=0.0, cache_modifier=".cg")
        sr = tl.load(S + pr, mask=m3, other=0.0, cache_modifier=".cg")
        ki_n, kv_n, kh_n, ri_n, rv_n, m_n = _keys(KI, KV, KH, RI, RV, b, cn, T, K, C, BK, SHIFT, SAME)
        dr_n, beta_n, Mi_n, Pm_n = _chunk_in(DR, BETA, MINV, P, b, cn, n, T, D, e, C)
        trn = (b * T + cn * C + tt)[:, None] * D + e[None, :]
        m2n = (cn * C + tt < T)[:, None] & me[None, :]
        delta_n, u_n = tl.load(DELTA + trn, mask=m2n, other=0.0), tl.load(U + trn, mask=m2n, other=0.0)
        krank_n, rrank_n = _ranks(KRANK, b, cn, T, K, C, BK), _ranks(RRANK, b, cn, T, K, C, BK)
        dd = tl.dot(tl.trans(Pm), dr, input_precision="ieee") + tl.sum(kh[:, :, None] * gk, 1)
        w = tl.dot(tl.trans(Mi), dd, input_precision="ieee")
        tl.store(W + (b * T + t)[:, None] * D + e[None, :], w, mask=m2)
        dx = -beta[:, None] * w
        xrow = ((pd * B + b) * T + t[:, None]) * K + sl[None, :]
        tl.store(DKV + xrow, tl.sum(dx[:, None, :] * sk, 2), mask=m)
        tl.store(DRV + xrow, tl.sum(dr[:, None, :] * sr, 2), mask=m)
        tl.store(DKH + xrow, tl.sum(gk * delta[:, None, :], 2), mask=m)
        tl.store(DB + (pd * B + b) * T + t, tl.sum(w * (u - tl.sum(kv[:, :, None] * sk, 1)), 1), mask=t < T)
        if SHIFT:  # read t and key t + 1 share a unit, so their shares to G add as one; key 0 first
            y = dr + tl.dot((tt[None, :] == tt[:, None] + 1).to(tl.float32), dx, input_precision="ieee")
            gr, gk, rounds = rv[:, :, None] * y[:, None, :], kv[:, :, None] * dx[:, None, :], rr
        else:  # keys' rounds, then reads'
            gr, gk, rounds = rv[:, :, None] * dr[:, None, :], kv[:, :, None] * dx[:, None, :], rk + rr
        m3n = m_n[:, :, None] & me[None, None, :] & (c > 0)  # the previous chunk's write undone
        pkn = (b * N + ki_n[:, :, None]) * D + e[None, None, :]
        tl.debug_barrier()  # every gather done before any row is written
        for r in range(tl.maximum(rounds, tl.where(c > 0, rk_n, 0))):
            if SHIFT:
                tl.atomic_add(G + pk, gk, mask=m3 & ((tt == 0) & (r == 0))[:, None, None], sem="relaxed")
                tl.atomic_add(G + pr, gr, mask=m3 & (rrank == r)[:, :, None], sem="relaxed")
            else:
                tl.atomic_add(G + pk, gk, mask=m3 & (krank == r)[:, :, None], sem="relaxed")
                tl.atomic_add(G + pr, gr, mask=m3 & (rrank == r - rk)[:, :, None], sem="relaxed")
            tl.atomic_add(S + pkn, -kh_n[:, :, None] * delta_n[:, None, :], mask=m3n & (krank_n == r)[:, :, None],
                          sem="relaxed")  # fmt: skip
            tl.debug_barrier()
        ki, kv, kh, ri, rv, m = ki_n, kv_n, kh_n, ri_n, rv_n, m_n
        dr, beta, Mi, Pm, delta, u = dr_n, beta_n, Mi_n, Pm_n, delta_n, u_n
        krank, rrank = krank_n, rrank_n


@triton.jit
def _chunk_post(KI, KV, KH, RI, RV, BETA, DR, DELTA, W, DKV, DKH, DRV, DB, OKV, OKH, ORV, OB, T, D, NB,
                K: tl.constexpr, C: tl.constexpr, BD: tl.constexpr, SHIFT: tl.constexpr,
                SAME: tl.constexpr):  # fmt: skip
    """One chunk a program: the value blocks' shares summed, dL/dL = -W delta^T and dL/dP =
    dR delta^T, and the gradients through A and P added, slot by slot: tk[t, j] = h_j at slot a's
    key unit at t, tr the same at its read unit, tkT[j, t] = k_t at slot a's write unit at j,
    tqT[j, t] = q_t there."""
    b, c = tl.program_id(0).to(tl.int64), tl.program_id(1)
    B = tl.num_programs(0)
    tt = tl.arange(0, C)
    e = tl.arange(0, BD)
    t = c * C + tt
    mt = t < T
    m2 = mt[:, None] & (e[None, :] < D)
    trow = (b * T + t)[:, None] * D + e[None, :]
    w = tl.load(W + trow, mask=m2, other=0.0)
    delta = tl.load(DELTA + trow, mask=m2, other=0.0)
    dr = tl.load(DR + trow, mask=m2, other=0.0)
    lower = tt[None, :] < tt[:, None]
    dL = tl.where(lower, -tl.dot(w, tl.trans(delta), input_precision="ieee"), 0.0)
    dP = tl.where(tt[None, :] <= tt[:, None], tl.dot(dr, tl.trans(delta), input_precision="ieee"), 0.0)
    dA = tl.load(BETA + b * T + t, mask=mt, other=0.0)[:, None] * dL
    dAT, dPT = tl.trans(dA), tl.trans(dP)
    A = tl.zeros((C, C), tl.float32)
    db = tl.zeros((C,), tl.float32)
    for p in range(NB):
        db += tl.load(DB + (p * B + b) * T + t, mask=mt, other=0.0)
    for a in range(K):
        ka, kva, _, ra, _ = _slot(KI, KV, KH, RI, RV, b, t, mt, a, T, K, SHIFT, SAME)
        tk, tr = tl.zeros((C, C), tl.float32), tl.zeros((C, C), tl.float32)
        tkT, tqT = tl.zeros((C, C), tl.float32), tl.zeros((C, C), tl.float32)
        for s in range(K):
            ks, kvs, khs, rs, rvs = _slot(KI, KV, KH, RI, RV, b, t, mt, s, T, K, SHIFT, SAME)
            ek = ka[:, None] == ks[None, :]
            tk += tl.where(ek, khs[None, :], 0.0)
            if not SAME:
                tkT += tl.where(ek, kvs[None, :], 0.0)
            tr += tl.where(ra[:, None] == ks[None, :], khs[None, :], 0.0)
            tqT += tl.where(ka[:, None] == rs[None, :], rvs[None, :], 0.0)
        A += kva[:, None] * tk
        dkv, dkh, drv = tl.sum(dA * tk, 1), tl.sum(dPT * tqT, 1), tl.sum(dP * tr, 1)
        for p in range(NB):
            x = ((p * B + b) * T + t) * K + a
            dkv += tl.load(DKV + x, mask=mt, other=0.0)
            dkh += tl.load(DKH + x, mask=mt, other=0.0)
            drv += tl.load(DRV + x, mask=mt, other=0.0)
        out = (b * T + t) * K + a
        if SAME:  # tkT is tk
            tl.store(OKV + out, dkv + dkh + tl.sum(dAT * tk, 1), mask=mt)
        else:
            tl.store(OKV + out, dkv, mask=mt)
            tl.store(OKH + out, dkh + tl.sum(dAT * tkT, 1), mask=mt)
        tl.store(ORV + out, drv, mask=mt)
    tl.store(OB + b * T + t, db + tl.sum(dL * A, 1), mask=mt)


def _prep(ki, kv, kh, ri, rv, beta, kw):
    B, T = beta.shape
    n = triton.cdiv(T, CHUNK)
    Mi = beta.new_empty(B, n, CHUNK, CHUNK)
    Pm = torch.empty_like(Mi)
    krank, rrank = (ri.new_empty(B, T, kw["K"], dtype=torch.int32) for _ in range(2))
    rounds = ri.new_empty(B, n, 2, dtype=torch.int32)
    _chunk_prep[(B, n)](ki, kv, kh, ri, rv, beta, Mi, Pm, krank, rrank, rounds, T, n, K=kw["K"], C=CHUNK,
                        BK=kw["BK"], SHIFT=kw["SHIFT"], SAME=kw["SAME"], num_warps=1)  # fmt: skip
    return Mi, Pm, (krank, rrank, rounds)


def _fwd(ki, kv, kh, ri, rv, u, beta, S, SC, int8, kw):
    """Runs the chunks over S in place; returns the reads, the deltas, M^-1 and P."""
    B, T, D = u.shape
    Mi, Pm, ranks = _prep(ki, kv, kh, ri, rv, beta, kw)
    R, delta = torch.empty_like(u), torch.empty_like(u)
    BD = max(16, triton.next_power_of_2(D)) if int8 else max(16, min(32, triton.next_power_of_2(D)))
    _chunk_fwd[(B, triton.cdiv(D, BD))](ki, kv, kh, ri, rv, u, beta, Mi, Pm, ranks[0], ranks[2], S, SC, R, delta, T,
                                        S.shape[1], D, Mi.shape[1], **kw, BD=BD, INT8=int8,
                                        num_warps=WARPS[0])  # fmt: skip
    return R, delta, Mi, Pm, ranks


class SparseDelta(torch.autograd.Function):
    """F_t = F_{t-1} + beta_t (u_t - F_{t-1} k_t) h_t^T, r_t = F_t q_t, with the key k_t, write
    vector h_t (k_t when None) and read q_t given as K indices and values a step; F is (B, N, D).
    In chunks of CHUNK steps: within a chunk, (I + diag(beta) A) delta = diag(beta) (u - K F) with
    A_tj = k_t . h_j for j < t, the reads Q F + P delta with P_tj = q_t . h_j for j <= t, both
    from the index matches of the chunk's codes; between chunks, a gather and a scatter of the k
    rows a step selects, so the cost is independent of N. Gradients reach the key, write and read
    values, u, beta and F0; the backward walks F back from F_T a chunk at a time."""

    @staticmethod
    def forward(ctx, ki, kv, ri, rv, u, beta, F0, shift, kh, keep):
        ki, kv, ri, rv, u, beta = (t.contiguous() for t in (ki, kv, ri, rv, u, beta))
        same = kh is None
        kh = kv if same else kh.contiguous()
        kw = dict(K=ri.shape[-1], C=CHUNK, BK=triton.next_power_of_2(ri.shape[-1]), SHIFT=shift, SAME=same)
        S = F0 if F0.is_contiguous() and not F0.requires_grad else F0.contiguous().clone()
        R, delta, Mi, Pm, ranks = _fwd(ki, kv, kh, ri, rv, u, beta, S, S, False, kw)
        if S is F0:
            ctx.mark_dirty(F0)
        ctx.kw, ctx.keep = kw, keep
        ctx.save_for_backward(ki, kv, kh, ri, rv, u, beta, Mi, Pm, S, delta, *ranks)
        return R, S

    @staticmethod
    def backward(ctx, dR, dF):
        ki, kv, kh, ri, rv, u, beta, Mi, Pm, S, delta, krank, rrank, rounds = ctx.saved_tensors
        kw = ctx.kw
        B, T, K = ri.shape
        N, D, n = S.shape[1], u.shape[-1], Mi.shape[1]
        BD = max(16, min(32, triton.next_power_of_2(D)))
        nb = triton.cdiv(D, BD)
        G = u.new_zeros(B, N, D) if dF is None else dF.contiguous().clone()
        S = S.clone() if ctx.keep else S  # walked back to F0
        W = torch.empty_like(u)
        dkv, dkh, drv = (rv.new_empty(nb, B, T, K) for _ in range(3))
        db = beta.new_empty(nb, B, T)
        _chunk_bwd[(B, nb)](ki, kv, kh, ri, rv, u, beta, Mi, Pm, krank, rrank, rounds, S, G, dR.contiguous(),
                            delta, W, dkv, dkh, drv, db, T, N, D, n, **kw, BD=BD, num_warps=WARPS[1])  # fmt: skip
        okv, orv, ob = torch.empty_like(rv), torch.empty_like(rv), torch.empty_like(beta)
        okh = None if kw["SAME"] else torch.empty_like(rv)
        _chunk_post[(B, n)](ki, kv, kh, ri, rv, beta, dR, delta, W, dkv, dkh, drv, db, okv, okh, orv, ob,
                            T, D, nb, K=K, C=CHUNK, BD=max(16, triton.next_power_of_2(D)),
                            SHIFT=kw["SHIFT"], SAME=kw["SAME"], num_warps=1)  # fmt: skip
        if kw["SHIFT"]:  # the key at t is the read at t - 1
            orv[:, :-1] += okv[:, 1:]
            okv = okv[:, 0]
        return None, okv, None, orv, beta[..., None] * W, ob, G, None, okh, None


def sparse_delta(ki, kv, ri, rv, u, beta, F0, shift=False, kh=None, keep=True):
    """The delta rule over (B, T) with K-sparse keys (ki, kv) and reads (ri, rv) (`SparseDelta`).
    shift: each key is the last read, and (ki, kv) is the key before the first read, (B, K);
    otherwise (B, T, K). kh: the write vector's values at the key's indices (the key's when None).
    F0 (B, N, D) is updated in place unless it requires grad; keep: the caller keeps the last F
    (the backward then walks a copy back). F0 as (int8 rows, 16-bit scales (B, N, 1)): F carried
    in int8, each row written requantized once a chunk, in place and without gradient. Returns
    each step's read (B, T, D) and the last F."""
    beta = beta.reshape(u.shape[:2])
    if isinstance(F0, tuple):
        assert not torch.is_grad_enabled() or not (u.requires_grad or rv.requires_grad), "int8 F has no gradient"
        ki, kv, ri, rv, u, beta = (t.contiguous() for t in (ki, kv, ri, rv, u, beta))
        K = ri.shape[-1]
        kw = dict(K=K, C=CHUNK, BK=triton.next_power_of_2(K), SHIFT=shift, SAME=kh is None)
        R = _fwd(ki, kv, kv if kh is None else kh.contiguous(), ri, rv, u, beta, *F0, True, kw)[0]
        return R, F0
    return SparseDelta.apply(ki, kv, ri, rv, u, beta, F0, shift, kh, keep)
