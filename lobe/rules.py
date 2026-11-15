"""Learning with no backward pass (architecture.md, The rule). Every learned parameter's gradient
comes from one forward pass: the readout's error at the top of the residual stream, carried to each
block's output by the stream's identity (`identity`, Noise's identity path) or the error of a
readout at the block's own depth (`layerwise`), and from there into each part across linear maps and
at most one nonlinear step. The gradients go to p.grad, so tasks.py's optimizers and graphed steps
serve every rule; autograd runs only in `probe`, never for an update.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from lobe.kernels import lscan
from lobe.layer import Embedding, Lobe, agree, full, rows_sum

RULES = ("identity", "layerwise")
GROUPS = {"W_e": "slow", "slow": "slow", "ln2": "slow", "W_u": "latch", "W_g": "latch", "W_l": "latch",
          "W_o": "latch", "W_uf": "memory", "W_m": "memory", "W_ag": "memory", "ln": "input", "conv": "input"}


def fix(net):
    """The parts no error reaches stay as initialized: the fast code's keys (behind top k) and the
    write rates (behind the memory's transitions), marked by requires_grad, which tasks.optimizers
    reads. Asserts the layers are the ones `lobe` covers: the text candidate's."""
    assert isinstance(net.embed, Embedding) and isinstance(net.head, nn.Linear) and not (net.bidir or net.last)
    for layer in net.layers:
        assert (isinstance(layer, Lobe) and layer.groups == 1 and layer.latch and layer.modes == ("predict",)
                and layer.raw and layer.k >= layer.N and layer.conv is not None and (layer.fast_dv or not layer.hash)
                and not (layer.rings or layer.quats or layer.bregs or layer.aregs or layer.st or layer.write)), \
            "rules.py covers the text candidate's layers"  # fmt: skip
        for part in (layer.W_f, *layer.W_b.values()):
            if part is not None:
                part.requires_grad_(False)
    return net


def norm(h, eps):
    """A LayerNorm's normalized input and 1 / its deviation."""
    var, mean = torch.var_mean(full(h), -1, keepdim=True, unbiased=False)
    r = (var + eps).rsqrt()
    return (full(h) - mean) * r, r


def unnorm(g, n, r):
    """The credit at a LayerNorm's input from g at its normalized output: the norm's one step."""
    return r * (g - g.mean(-1, keepdim=True) - n * (g * n).mean(-1, keepdim=True))


def outer(g, x):
    """A linear map's gradient from the credit g at its output and its input x, summed over positions."""
    return g.flatten(0, -2).T @ x.flatten(0, -2)


def total(g):
    return g.flatten(0, -2).sum(0)


def rscan(a, g):
    """lam_t = g_t + a_{t+1} lam_{t+1}, the transpose of lscan's x_t = a_t x_{t-1} + b_t, run back over
    the chunk: the sum an online learner keeps forward as an eligibility trace."""
    a = torch.cat([a[:, 1:], torch.zeros_like(a[:, :1])], 1)
    return lscan(a.flip(1), g.flip(1)).flip(1)


def readout(net, h, y, scale):
    """The loss at targets y (nats, summed), the credit at h (the loss's gradient there through the
    final norm and head, the readout, scaled by `scale`) and the readout's own gradients."""
    n, r = norm(h, net.ln.eps)
    z = n * net.ln.weight + net.ln.bias
    logits = F.linear(z, net.head.weight, net.head.bias)
    loss = (logits.logsumexp(-1) - logits.gather(-1, y[..., None])[..., 0]).sum()
    el = torch.softmax(logits, -1).scatter_add(-1, y[..., None], torch.full_like(logits[..., :1], -1.0)) * scale
    gz = el @ net.head.weight
    grads = {net.head.weight: outer(el, z), net.head.bias: total(el), net.ln.weight: total(gz * n), net.ln.bias: total(gz)}
    return loss, unnorm(gz * net.ln.weight, n, r), grads


def values(reread, gR, x):
    """The memory's value map W (heads x dv, d). The memory is linear in its values and starts at 0,
    so F = W X with X the same memory written with x: the read's credit gR (B, T, H, dv) against X's
    read is W's exact gradient, from a forward pass alone (online, it is a second memory carried)."""
    B, T, H, _ = gR.shape
    xr = reread(x[:, None].expand(B, H, T, x.shape[-1]).reshape(B * H, T, -1))
    return torch.einsum("bthv,bhtd->hvd", gR, xr.view(B, H, T, -1)).flatten(0, 1)


def lobe(layer, t, e):
    """One Lobe layer's gradients from e, the credit at its output, and t, its forward's trace."""
    t = {k: full(v) if isinstance(v, torch.Tensor) else v for k, v in t.items()}
    x, xin, T, g = t["x"], t["xin"], e.shape[1], {}
    # the slow compartment, read last: its output map exact, its input map one step through the rectifier
    x2 = t["x2"] if layer.seq else x
    a = F.linear(x2, layer.W_e.weight, layer.W_e.bias)
    g[layer.slow.weight] = outer(e, a.relu().square() if layer.square else a.relu())
    da = (e @ layer.slow.weight) * (2 * a.relu() if layer.square else (a > 0).float())
    g[layer.W_e.weight], g[layer.W_e.bias] = outer(da, x2), total(da)
    g2 = da @ layer.W_e.weight  # at x2 = LN2(h1) + the convolution, linear in both
    if layer.seq:
        n2 = norm(t["h1"], layer.ln2.eps)[0]
        g[layer.ln2.weight], g[layer.ln2.bias] = total(g2 * n2), total(g2)
        gx, gcv = 0.0, g2
    else:
        gx, gcv = g2, 0.0
    # the latch: its read map exact; its values and gates through the scan's transpose, the gates a step
    o, sl, u, gate = t["o"], t["sl"], t["u"], torch.sigmoid(t["zg"])
    o1 = o[..., -1:]
    g[layer.W_l.weight] = outer(e, o1 * sl)
    gl = e @ layer.W_l.weight
    dzo = [(gl * sl).sum(-1, keepdim=True) * o1 * (1 - o1)]
    lam = rscan(1 - gate, gl * o1)
    l0 = torch.zeros_like(sl[:, 0]) if t["l0"] is None else t["l0"]
    du, dzg = lam * gate, lam * (u - torch.cat([l0[:, None], sl[:, :-1]], 1)) * gate * (1 - gate)
    W_u = layer.W_u["predict"].weight
    g[W_u], g[layer.W_g.weight], g[layer.W_g.bias] = outer(du, x), outer(dzg, x), total(dzg)
    gx = gx + du @ W_u + dzg @ layer.W_g.weight
    if layer.hash:  # the memories: the read map exact, the read gate and agreement a step, the values exact
        R, H, W_m = t["R"], layer.fast_heads, layer.W_m["predict"].weight
        Ra, cos = agree(R, W_m, layer.W_ag, H, True) if layer.agree else (R, None)
        o0 = o[..., :1]
        g[W_m] = outer(e, o0 * Ra)
        gR = e @ W_m
        dzo.insert(0, (gR * Ra).sum(-1, keepdim=True) * o0 * (1 - o0))
        gR = (gR * o0).unflatten(-1, (H, -1))
        if layer.agree:
            fac = 2 * torch.sigmoid(layer.W_ag[0] * cos + layer.W_ag[1])
            dz = (gR * R.unflatten(-1, (H, -1))).sum(-1) * fac * (1 - fac / 2)
            g[layer.W_ag] = torch.stack([total(dz * cos), total(dz)])
            gR = gR * fac[..., None]
        g[layer.W_uf["predict"].weight] = values(t["reread"], gR, x)
    dzo = torch.cat(dzo, -1)
    g[layer.W_o.weight], g[layer.W_o.bias] = outer(dzo, x), total(dzo)
    gx = gx + dzo @ layer.W_o.weight
    # the input, x = LN(h) + conv: the convolution and the norm's gain linear in what x's readers sent
    # (the memory values' share omitted: `values` gives W its gradient, no credit a position)
    gcv, w = gcv + gx, layer.conv.weight[:, 0]
    K = w.shape[-1]
    g[layer.conv.weight] = torch.stack([total(gcv * xin[:, j : j + T]) for j in range(K)], -1)[:, None]
    g[layer.conv.bias] = total(gcv)
    gin = torch.zeros_like(xin)
    for j in range(K):
        gin[:, j : j + T] += w[:, j] * gcv
    gx0 = gx + gin[:, K - 1 :]
    n1 = norm(t["h"], layer.ln.eps)[0]
    g[layer.ln.weight], g[layer.ln.bias] = total(gx0 * n1), total(gx0)
    return g


@torch.no_grad()
def credit(net, x, states=None, rule="identity"):
    """One forward pass over the windows x (B, T + 1): the loss (nats summed over targets), each
    learned parameter's gradient of the mean loss by `rule`, the new states, and the error each
    stream position got (the embedding's output, then each block's)."""
    assert rule in RULES, rule
    inp, y = x[:, :-1], x[:, 1:]
    h, hs, traces, new = net.embed(inp), [], [], []
    for i, layer in enumerate(net.layers):
        hs.append(h)
        layer.trace = {}
        h, s = layer(h, None if states is None else states[i])
        traces.append(layer.trace)
        layer.trace = None
        new.append(s)
    hs.append(h)
    with torch.autocast("cuda", enabled=False):
        scale = 1 / y.numel()
        loss, top, grads = readout(net, h, y, scale)
        errs = [top if rule == "identity" or i == len(net.layers) else readout(net, hs[i], y, scale)[1]
                for i in range(len(hs))]  # fmt: skip
        for layer, t, e in zip(net.layers, traces, errs[1:], strict=True):
            grads |= lobe(layer, t, e)
        grads[net.embed.weight] = rows_sum(inp, errs[0], net.embed.num_embeddings)
    grads = {p: g for p, g in grads.items() if p.requires_grad}
    missing = [n for n, p in net.named_parameters() if p.requires_grad and p not in grads]
    assert not missing, f"rules.py has no credit for {missing}"
    return loss, grads, (new if states is not None else None), errs


def assign(grads):
    """Gradients into p.grad, in place where one is there: a captured graph or Muon reads it there."""
    for p, g in grads.items():
        if p.grad is None:
            p.grad = g.contiguous()  # the embedding's comes transposed; fused AdamW wants p's layout
        else:
            p.grad.copy_(g)


def step(net, x, states, rule):
    """`credit`'s gradients assigned; returns the new states."""
    _, grads, new, _ = credit(net, x, states, rule)
    assign(grads)
    return new


def cos(a, b):
    a, b = (torch.cat([t.float().flatten() for t in s]) for s in (a, b))
    return F.cosine_similarity(a, b, 0, 1e-30).item()


def probe(net, x, rule):
    """The rule against backprop on the batch x, the mechanism of its loss: the cosine of the error each
    stream position gets with the loss's true gradient there (the embedding's output, then each
    block's), and of each group of parts' gradient with the true one, a value a layer."""
    _, est, _, errs = credit(net, x, None, rule)
    ps, inp, y = list(est), x[:, :-1], x[:, 1:]
    with torch.enable_grad():
        h, hs = net.embed(inp), []
        for layer in net.layers:
            hs.append(h)
            h = layer(h)[0]
        hs.append(h)
        loss = F.cross_entropy(net.head(net.ln(h)).flatten(0, 1).float(), y.flatten())
        true = torch.autograd.grad(loss, hs + ps)
    names, parts = {p: n for n, p in net.named_parameters()}, {}
    for p, tg in zip(ps, true[len(hs) :], strict=True):
        n = names[p].split(".")
        key = (n[0], 0) if n[0] in ("embed", "head") else ("head", 0) if n[0] == "ln" else (GROUPS[n[2]], int(n[1]))
        parts.setdefault(key, ([], []))
        parts[key][0].append(est[p])
        parts[key][1].append(tg)
    out = ["stream " + " ".join(f"{cos([a], [b]):.2f}" for a, b in zip(errs, true[: len(hs)], strict=True))]
    for grp in ("slow", "latch", "memory", "input"):
        out.append(grp + " " + " ".join(f"{cos(*parts[grp, i]):.2f}" if (grp, i) in parts else "-"
                                        for i in range(len(net.layers))))  # fmt: skip
    return " | ".join(out + [f"{k} {cos(*parts[k, 0]):.2f}" for k in ("embed", "head")])
