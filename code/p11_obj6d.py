"""
Phase 11 W10 - 6D pose of UNSEEN objects (POSE), S-train from scratch on synthetic data only.
Every sample shows a NEW random object (six textured ellipsoids, diameter 1). The model never learns an object; it receives a description of it.
  foundationpose  RGB-D + object model.      pose hypotheses -> render-and-compare refiner (3 rounds) -> ranking network over all hypotheses
  sam6d           RGB-D + object model.      proposal selection by template matching -> coarse point matching -> fine point matching
  oneposepp       RGB + posed reference views, no model.  semi-dense 3D points with features -> 2D-3D matching, coarse then fine -> PnP
value = share of test images with ADD < 0.1 diameter (test objects are never seen in training); pass >= best constant pose + 0.20.
Light re-implementations of the core idea, no tuning. Loss rule: last-10% <= 0.8 x first-10%.
"""
import argparse
import math
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import p2common as P
from p11_pose import Rb, cbr

FO = 4.8                                                     # focal length in units of the half image


# ---------------------------------------------------------------- objects and renderer
def uniform(g, dev):
    return lambda *s: torch.rand(*s, device=dev, generator=g)


def quat(q):
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).unflatten(-1, (3, 3))


def expm(v):                                                 # rotation vector -> matrix
    a = v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return quat(torch.cat([(a / 2).cos(), v / a * (a / 2).sin()], -1))


def logm(R):
    a = ((R.diagonal(dim1=-1, dim2=-2).sum(-1) - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6).acos()
    v = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    return v * (a / (2 * a.sin()).clamp(min=1e-6))[..., None]


def objects(B, g, dev, n=6, N=512):
    """Random objects: dict of centres, radii, colours, texture waves and N surface points. Centred, diameter 1."""
    r = uniform(g, dev)
    c = (r(B, n, 3) - .5) * .8
    c[:, 0] = 0
    s = r(B, n, 3) * .16 + .07
    s[:, 0] += .1
    k, w, h = r(B, n, 3) * .8 + .1, torch.randn(B, n, 3, 3, device=dev, generator=g) * 9, r(B, n, 3) * 6.28
    d = F.normalize(torch.randn(B, n, 300, 3, device=dev, generator=g), dim=-1)
    p = (c[:, :, None] + d * s[:, :, None]).flatten(1, 2)
    out = ((((p[:, :, None] - c[:, None]) / s[:, None]) ** 2).sum(-1) > .999).all(-1).float()       # on the outer surface
    i = torch.multinomial(out + 1e-9, N, generator=g)
    p = p.gather(1, i[..., None].expand(-1, -1, 3))
    m = (p.amax(1, keepdim=True) + p.amin(1, keepdim=True)) / 2
    q = torch.cdist(p, p).flatten(1).amax(1)[:, None, None]
    return dict(c=(c - m) / q, s=s / q, k=k, w=w * q[..., None], h=h + (w * m[:, :, None]).sum(-1), p=(p - m) / q)


def take(o, i):
    return {k: v[i] for k, v in o.items()}


def rays(S, dev):
    a = (torch.arange(S, device=dev) + .5) * 2 / S - 1
    y, x = torch.meshgrid(a, a, indexing="ij")
    return torch.stack([x / FO, y / FO, torch.ones_like(x)], -1)


def texture(o, X, i):
    """Colour of the surface points X (B,N,3) on ellipsoid i (B,N)."""
    G = lambda v: v.gather(1, i.view(*i.shape, *[1] * (v.dim() - 2)).expand(-1, -1, *v.shape[2:]))
    return (G(o["k"]) + .3 * torch.sin((G(o["w"]) @ X[..., None])[..., 0] + G(o["h"]))).clamp(0, 1)


def render(o, R, t, S, light=None):
    """Images 3,S,S in 0..1 (0 outside the object), camera points 3,S,S and mask 1,S,S."""
    B, d = len(R), rays(S, R.device).view(1, -1, 3)
    D, O = d @ R, -(t[:, None] @ R)
    A = b = C = None
    e, q = D[:, :, None] / o["s"][:, None], ((O - o["c"]) / o["s"])[:, None]
    A, b, C = (e * e).sum(-1), (e * q).sum(-1), (q * q).sum(-1) - 1
    dl = b * b - A * C
    z, i = torch.where(dl > 0, (-b - dl.clamp(min=0).sqrt()) / A, 1e3).min(-1)
    m = (z < 1e2)[..., None].float()
    X = O + D * z[..., None]
    G = lambda v: v.gather(1, i[..., None].expand(-1, -1, 3))
    n = F.normalize((X - G(o["c"])) / G(o["s"]) ** 2, dim=-1) @ R.transpose(1, 2)
    L = F.normalize(torch.tensor([0., -.4, -1.], device=R.device).expand(B, 1, 3) if light is None else light, dim=-1)
    im = (texture(o, X, i) * ((n * L).sum(-1, keepdim=True).clamp(0, 1) * .6 + .4)).clamp(0, 1) * m
    v = lambda a: a.transpose(1, 2).reshape(B, -1, S, S)
    return v(im), v(d * z[..., None] * m), v(m)


def pose(B, g, dev):
    r = uniform(g, dev)
    return quat(torch.randn(B, 4, device=dev, generator=g)), torch.stack([(r(B) - .5) * .2, (r(B) - .5) * .2, r(B) * .8 + 2.6], 1)


def photo(o, R, t, S, g, depth=True):
    """The query: random light, noise, background; depth noise of 0.5 % of the object diameter."""
    dev, B = R.device, len(R)
    r = uniform(g, dev)
    im, X, m = render(o, R, t, S, torch.randn(B, 1, 3, device=dev, generator=g) * .5 + torch.tensor([0., -.4, -1.], device=dev))
    bg = F.interpolate(r(B, 3, S // 8, S // 8), size=(S, S), mode="bilinear") * .6 + F.interpolate(r(B, 3, S // 2, S // 2), size=(S, S)) * .3
    im = im * m + bg * (1 - m) + torch.randn(im.shape, device=dev, generator=g) * .02
    z = X[:, 2:].clamp(min=1e-3)
    return im, X * (1 + torch.randn(z.shape, device=dev, generator=g) * .005 / z), m


def add(o, R, t, R2, t2):
    return (o["p"] @ (R - R2).transpose(1, 2) + (t - t2)[:, None]).norm(dim=-1).mean(1)


def same(*layers):                                            # start as identity: both sides use the same image features from the first step
    for l in layers:
        nn.init.eye_(l.weight)
        nn.init.zeros_(l.bias)


class Att(nn.Module):
    """Pre-norm attention block; `bias` is added to the attention logits (B,heads,N,M)."""

    def __init__(s, c, h=4):
        super().__init__()
        s.h, s.n1, s.n2, s.n3 = h, nn.LayerNorm(c), nn.LayerNorm(c), nn.LayerNorm(c)
        s.q, s.kv, s.o = nn.Linear(c, c), nn.Linear(c, 2 * c), nn.Linear(c, c)
        s.f = nn.Sequential(nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))

    def forward(s, x, y=None, bias=None):
        y = x if y is None else y
        f = lambda a: a.unflatten(-1, (s.h, -1)).transpose(1, 2)
        k, v = s.kv(s.n2(y)).chunk(2, -1)
        x = x + s.o(F.scaled_dot_product_attention(f(s.q(s.n1(x))), f(k), f(v), attn_mask=bias).transpose(1, 2).flatten(2))
        return x + s.f(s.n3(x))


# ---------------------------------------------------------------- FoundationPose
class Compare(nn.Module):
    """Encodes a rendered and an observed RGB + point image with the same layers and joins them."""

    def __init__(s, c=48):
        super().__init__()
        s.a = nn.Sequential(cbr(7, c, 3, 2), Rb(c), cbr(c, 2 * c, 3, 2), Rb(2 * c))
        s.b = nn.Sequential(cbr(4 * c, 3 * c, 3, 1), Rb(3 * c), cbr(3 * c, 4 * c, 3, 2), Rb(4 * c))

    def forward(s, A, B):
        a, b = s.a(torch.cat([A, B])).chunk(2)
        return s.b(torch.cat([a, b], 1))


class FoundationPose(nn.Module):
    test, bs, lr = 512, 48, 1e-3
    S, RS, TS, K = 64, 1.05, .15, 64                         # RS, TS: scale of the rotation (rad) and translation updates; K hypotheses

    def __init__(s):
        super().__init__()
        c = 48
        s.f1, s.f2 = Compare(c), Compare(c)
        s.pe = nn.Parameter(torch.zeros(1, 64, 4 * c))
        s.tR, s.tt = nn.Sequential(Att(4 * c), nn.LayerNorm(4 * c)), nn.Sequential(Att(4 * c), nn.LayerNorm(4 * c))
        s.oR, s.ot = nn.Linear(4 * c, 3), nn.Linear(4 * c, 3)
        s.at, s.os = nn.ModuleList([Att(4 * c), Att(4 * c)]), nn.Linear(4 * c, 1)
        q = torch.randn(4000, 4, generator=torch.Generator().manual_seed(3))
        q, k = F.normalize(q, dim=1), [0]
        d = (q @ q[0]).abs()
        for _ in range(s.K - 1):                             # farthest-point sampling: evenly spread start rotations
            k.append(int(d.argmin()))
            d = torch.maximum(d, (q @ q[k[-1]]).abs())
        s.register_buffer("R0", quat(q[k]))

    def data(s, B, g, dev):
        o = objects(B, g, dev)
        R, t = pose(B, g, dev)
        im, X, m = photo(o, R, t, s.S, g)
        return o, R, t, im * m, X, m                         # the object is segmented, as the method assumes (2D detection given)

    @staticmethod
    def pack(im, X, m, t):                                   # points relative to the current translation
        return torch.cat([im * 2 - m, ((X - t[..., None, None]) * m * 2).clamp(-2, 2), m], 1)

    def both(s, o, R, t, im, X, m):
        return s.pack(*render(o, R, t, s.S), t), s.pack(im, X, m, t)

    def refine(s, o, R, t, im, X, m):
        h = s.f1(*s.both(o, R, t, im, X, m)).flatten(2).transpose(1, 2) + s.pe
        return s.oR(s.tR(h).mean(1)), s.ot(s.tt(h).mean(1))

    def score(s, o, R, t, im, X, m, K):                      # B*K inputs; the hypotheses of one object look at each other
        h = s.f2(*s.both(o, R, t, im, X, m)).mean((2, 3)).view(-1, K, 192)
        for a in s.at:
            h = a(h)
        return s.os(h)[..., 0]

    def disturb(s, R, t, a, b, g):
        r = lambda *q: torch.randn(*q, device=R.device, generator=g)
        ang = torch.rand(len(R), 1, device=R.device, generator=g) * a
        return expm(F.normalize(r(len(R), 3), dim=-1) * ang) @ R, t + r(len(R), 3) * b

    def loss(s, b, g):
        o, R, t, im, X, m = b
        Rh, th = s.disturb(R, t, 1.05, .06, g)
        w, d = s.refine(o, Rh, th, im, X, m)
        l1 = F.mse_loss(w, logm(R @ Rh.transpose(1, 2)) / s.RS) * 3 + F.mse_loss(d, (t - th) / s.TS)
        n, K = len(R) // 6, 8                                # ranking network: 8 hypotheses of different quality for each of n objects
        i = torch.arange(n, device=R.device).repeat_interleave(K)
        q = take(o, i)
        small = (torch.arange(n * K, device=R.device) % 2 == 0).float()[:, None]
        R1, t1 = s.disturb(R[i], t[i], .25, .02, g)
        R2, t2 = s.disturb(R[i], t[i], 2.5, .05, g)
        Rk, tk = torch.where(small[..., None] > 0, R1, R2), torch.where(small > 0, t1, t2)
        e = add(q, Rk, tk, R[i], t[i]).view(n, K)
        z = s.score(q, Rk, tk, im[i], X[i], m[i], K)
        better = (e[:, :, None] + .02 < e[:, None]).float()  # pairs with a clear winner
        l2 = (F.softplus(-(z[:, :, None] - z[:, None])) * better).sum() / better.sum().clamp(min=1)
        return l1 + .3 * l2

    def predict(s, b):
        o, _, _, im, X, m = b
        B, K, out = len(im), s.K, []
        for k in range(0, B, 8):
            i = torch.arange(k, min(k + 8, B), device=im.device).repeat_interleave(K)
            q, n = take(o, i), len(i) // K
            x = (im[i], X[i], m[i])
            t = ((X * m).sum((2, 3)) / m.sum((2, 3)).clamp(min=1) + torch.tensor([0, 0, .12], device=im.device))[i]
            R = s.R0.repeat(n, 1, 1)
            for _ in range(3):
                w, d = s.refine(q, R, t, *x)
                R, t = expm(w * s.RS) @ R, t + d * s.TS
            j = s.score(q, R, t, *x, K).argmax(1) + torch.arange(n, device=im.device) * K
            out.append((R[j], t[j]))
        return torch.cat([a for a, _ in out]), torch.cat([a for _, a in out])


# ---------------------------------------------------------------- SAM-6D
def kabsch(p, q, w):
    """Weighted rigid fit q = R p + t; p, q B,N,3, w B,N."""
    p, q, w = p.double(), q.double(), w.double()[..., None]
    n = w.sum(1, keepdim=True).clamp(min=1e-9)
    a, b = (w * p).sum(1, keepdim=True) / n, (w * q).sum(1, keepdim=True) / n
    U, _, V = torch.linalg.svd(((q - b) * w).transpose(1, 2) @ (p - a) / n + 1e-9 * torch.eye(3, device=p.device))
    D = torch.diag_embed(torch.stack([torch.ones_like(n[:, 0, 0]), torch.ones_like(n[:, 0, 0]), torch.det(U @ V)], 1))
    R = U @ D @ V
    return R.float(), (b - a @ R.transpose(1, 2))[:, 0].float()


class SAM6D(nn.Module):
    test, bs, lr = 1024, 16, 6e-4
    S, NT, C, NC, NF = 64, 6, 96, 160, 400                   # templates, width, coarse and fine number of points

    def __init__(s):
        super().__init__()
        c = s.C
        s.cnn = nn.Sequential(cbr(4, 48, 3, 1), Rb(48), cbr(48, c, 3, 2), Rb(c), Rb(c))              # pixel features (a ViT in the paper)
        s.glob = nn.Sequential(cbr(c, c, 3, 2), Rb(c), cbr(c, 2 * c, 3, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(2 * c, 64))
        s.i1, s.i2 = nn.Linear(c, c), nn.Linear(c, c)
        s.self1, s.cross1 = nn.ModuleList(Att(c) for _ in range(3)), nn.ModuleList(Att(c) for _ in range(3))
        s.dist = nn.ModuleList(nn.Linear(16, 4) for _ in range(3))                                   # geometric embedding: distances between points
        s.bg1, s.bg2 = nn.Parameter(torch.randn(1, 1, c) * .02), nn.Parameter(torch.randn(1, 1, c) * .02)
        s.pos = nn.Sequential(nn.Linear(3 * 12, c), nn.GELU(), nn.Linear(c, c))
        s.self2, s.cross2 = nn.ModuleList(Att(c) for _ in range(2)), nn.ModuleList(Att(c) for _ in range(2))
        s.o1, s.o2 = nn.Linear(c, c), nn.Linear(c, c)
        same(s.i1, s.i2, s.o1, s.o2)
        s.register_buffer("Rt", quat(torch.tensor([[1., 0, 0, 0], [1, 1, 0, 0], [1, -1, 0, 0], [0, 1, 0, 0], [1, 0, 1, 0], [1, 0, -1, 0]])))     # six template views

    def data(s, B, g, dev):
        o = objects(B, g, dev)
        R, t = pose(B, g, dev)
        im, X, m = photo(o, R, t, s.S, g)
        d = objects(2 * B, g, dev)                           # two other objects in the scene
        R2, t2 = pose(2 * B, g, dev)
        im2, X2, m2 = photo(d, R2, t2, s.S, g)
        r = lambda m_: ((F.avg_pool2d(m_, 3, 1, 1) > .5 + (F.interpolate(uniform(g, dev)(len(m_), 1, 8, 8), size=(s.S, s.S), mode="bilinear") - .5) * .8) & (m_ > 0)).float()
        f = lambda a, b: torch.cat([a[:, None], b.view(B, 2, *b.shape[1:])], 1)
        return o, R, t, f(im, im2), f(X, X2), f(r(m), r(m2)) # proposals: imperfect masks, as from a class-free segmenter; index 0 is right (never shown to the model)

    def templates(s, o):
        B, n = len(o["p"]), s.NT
        q = take(o, torch.arange(B, device=o["p"].device).repeat_interleave(n))
        R, t = s.Rt.repeat(B, 1, 1), torch.tensor([0., 0, 3], device=o["p"].device).expand(B * n, 3)
        im, X, m = render(q, R, t, s.S)
        return im, ((X.flatten(2) - t[..., None]).transpose(1, 2) @ R).view(B, -1, 3), m             # points in the object frame

    def enc(s, im, m):
        return s.cnn(torch.cat([(im * 2 - 1) * m, m], 1))

    def pick(s, f, X, m, n, g):
        """n random object pixels: their features and points. f B,V,c,h,h   X B,V*S*S,3   m B,V,1,S,S"""
        B, V = f.shape[:2]
        i = torch.multinomial(m.reshape(B, -1) + 1e-9, n, generator=g)
        v, y, x = i // s.S ** 2, i % s.S ** 2 // s.S, i % s.S
        xy = (torch.stack([x, y], -1) + .5) * 2 / s.S - 1
        F_ = F.grid_sample(f.flatten(0, 1), xy[:, None].expand(-1, V, -1, -1).flatten(0, 1)[:, None], align_corners=False)[:, :, 0].view(B, V, s.C, n)
        return F_.gather(1, v[:, None, None].expand(-1, 1, s.C, -1))[:, 0].transpose(1, 2), X.gather(1, i[..., None].expand(-1, -1, 3))

    def bias(s, k, p):                                       # rotation-invariant: only distances; row and column 0 = background token
        d = torch.exp(-((torch.cdist(p, p)[..., None] - torch.linspace(0, 1.2, 16, device=p.device)) / .08) ** 2)
        return F.pad(s.dist[k](d).permute(0, 3, 1, 2), (1, 0, 1, 0))

    @staticmethod
    def sim(a, b):
        return F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).transpose(1, 2) / .07

    def coarse(s, fo, po, fm, pm):
        B = len(fo)
        a, b = torch.cat([s.bg1.expand(B, -1, -1), s.i1(fo)], 1), torch.cat([s.bg2.expand(B, -1, -1), s.i1(fm)], 1)
        for k in range(3):
            a, b = s.self1[k](a, bias=s.bias(k, po)), s.self1[k](b, bias=s.bias(k, pm))
            a, b = s.cross1[k](a, b), s.cross1[k](b, a)
        return s.sim(s.o1(a), s.o1(b))

    def four(s, p):
        return s.pos(torch.cat([f(p * 3.14 * 2 ** k) for k in range(6) for f in (torch.sin, torch.cos)], -1))

    def fine(s, fo, po, fm, pm, R, t):                       # observed points are moved into the object frame with the coarse pose
        B = len(fo)
        a, b = s.i2(fo) + s.four((po - t[:, None]) @ R), s.i2(fm) + s.four(pm)
        a, b = torch.cat([s.bg1.expand(B, -1, -1), a], 1), torch.cat([s.bg2.expand(B, -1, -1), b], 1)
        for k in range(2):
            a, b = s.self2[k](a), s.self2[k](b)
            a, b = s.cross2[k](a, b), s.cross2[k](b, a)
        return s.sim(s.o2(a), s.o2(b))

    @staticmethod
    def target(po, pm, R, t, r):                             # index of the matching point + 1, 0 = no partner
        d, i = torch.cdist((po - t[:, None]) @ R, pm).min(2)
        d2, j = torch.cdist(pm, (po - t[:, None]) @ R).min(2)
        return torch.where(d < r, i + 1, 0), torch.where(d2 < r, j + 1, 0)

    def match_loss(s, z, y):
        return F.cross_entropy(z[:, 1:].transpose(1, 2), y[0]) + F.cross_entropy(z[:, :, 1:], y[1])

    def prepare(s, b, g, n, choose):
        o, R, t, im, X, m = b
        B, S = len(R), s.S
        ti, tp, tm = s.templates(o)
        ft, fq = s.enc(ti, tm), s.enc(im.flatten(0, 1), m.flatten(0, 1))
        et, eq = F.normalize(s.glob(ft), dim=1).view(B, s.NT, -1), F.normalize(s.glob(fq), dim=1).view(B, 3, -1)
        sc = (torch.einsum("bpc,atc->bpat", eq, et) / .1).topk(2, -1)[0].mean(-1)                   # proposals b,p against the templates of object a
        own = sc[torch.arange(B), :, torch.arange(B)]                                                # B,3
        k = own.argmax(1) if choose else torch.zeros(B, dtype=torch.long, device=im.device)
        i = torch.arange(B, device=im.device)
        fo, po = s.pick(fq.view(B, 3, s.C, S // 2, S // 2)[i, k][:, None], X[i, k].flatten(2).transpose(1, 2), m[i, k][:, None], n, g)
        fm, pm = s.pick(ft.view(B, s.NT, s.C, S // 2, S // 2), tp, tm.view(B, s.NT, 1, S, S), n, g)
        return own, sc, k, fo, po, fm, pm

    def loss(s, b, g):
        _, R, t = b[:3]
        own, sc, _, fo, po, fm, pm = s.prepare(b, g, s.NF, False)
        y0 = torch.zeros(len(R), dtype=torch.long, device=R.device)
        l = F.cross_entropy(own, y0) + F.cross_entropy(sc[:, 0], torch.arange(len(R), device=R.device))
        c = s.NC
        l = l + s.match_loss(s.coarse(fo[:, :c], po[:, :c], fm[:, :c], pm[:, :c]), s.target(po[:, :c], pm[:, :c], R, t, .10))
        v = torch.randn(len(R), 3, device=R.device, generator=g)
        R1 = expm(F.normalize(v, dim=1) * torch.rand(len(R), 1, device=R.device, generator=g) * .5) @ R
        t1 = t + torch.randn(len(R), 3, device=R.device, generator=g) * .04
        return l + s.match_loss(s.fine(fo, po, fm, pm, R1, t1), s.target(po, pm, R, t, .06))

    def solve_coarse(s, z, po, pm, g, H=300):
        """Point triplets are drawn from the matching probabilities; the pose that brings the observed points closest to the object wins."""
        p = z.softmax(2)[:, 1:, 1:] * z.softmax(1)[:, 1:, 1:]
        B, n, m = p.shape
        i = torch.multinomial(p.flatten(1) + 1e-12, 3 * H, replacement=True, generator=g)
        a, b = (q.gather(1, k[..., None].expand(-1, -1, 3)).view(B * H, 3, 3) for q, k in ((po, i // m), (pm, i % m)))
        R, t = kabsch(b, a, torch.ones(B * H, 3, device=p.device))
        R, t = R.view(B, H, 3, 3), t.view(B, H, 3)
        w = 1 - z.softmax(2)[:, 1:, 0]                       # points that found a partner count more
        q = (po[:, None] - t[:, :, None]) @ R
        d = torch.cat([torch.cdist(q[k].flatten(0, 1), pm[k]).amin(1) for k in range(B)]).view(B, H, n).clamp(max=.2)
        k = (d * w[:, None]).sum(2).argmin(1)
        j = torch.arange(B, device=p.device)
        return R[j, k], t[j, k]

    def predict(s, b):
        g = torch.Generator(b[1].device).manual_seed(5)
        _, _, k, fo, po, fm, pm = s.prepare(b, g, s.NF, True)
        c = s.NC
        R, t = s.solve_coarse(s.coarse(fo[:, :c], po[:, :c], fm[:, :c], pm[:, :c]), po[:, :c], pm[:, :c], g)
        z = s.fine(fo, po, fm, pm, R, t)
        p = z.softmax(2)[:, 1:, 1:] * z.softmax(1)[:, 1:, 1:]
        q = p / p.sum(2, keepdim=True).clamp(min=1e-9)
        s.picked = getattr(s, "picked", []) + [(k == 0).float()]
        return kabsch(q @ pm, po, p.sum(2))

    def extra(s):
        return dict(right_proposal=torch.cat(s.picked).mean().item())


# ---------------------------------------------------------------- OnePose++
class OnePosePP(nn.Module):
    test, bs, lr = 512, 12, 6e-4
    S, C, V, N = 96, 96, 8, 384                              # image size, width, reference views, 3D points

    def __init__(s):
        super().__init__()
        c = s.C
        s.a = nn.Sequential(cbr(3, 32, 3, 1), Rb(32))
        s.b = nn.Sequential(cbr(32, 64, 3, 2), Rb(64), cbr(64, c, 3, 2), Rb(c), Rb(c))                # 1/4: coarse features
        s.fu, s.fo = nn.Conv2d(c, 32, 1), cbr(32, 32, 3, 1)                                           # full size: fine features
        s.p2, s.p3 = nn.Linear(24, c), nn.Linear(36, c)
        s.sa, s.ca = nn.ModuleList(Att(c) for _ in range(3)), nn.ModuleList(Att(c) for _ in range(3))
        s.out, s.agg, s.fin = nn.Linear(c, c), nn.Linear(c, c), nn.Linear(32, 32)
        same(s.agg, s.out)
        a = [(i, j) for i in (-1, 1) for j in (-1, 1)]
        s.register_buffer("Rv", quat(torch.tensor([[math.cos(q), math.sin(q) * x, math.sin(q) * y, .5 * x * y] for q in (.5, 1.2) for x, y in a])))      # eight reference views

    def data(s, B, g, dev):
        o = objects(B, g, dev)
        R, t = pose(B, g, dev)
        im, _, m = photo(o, R, t, s.S, g)
        q = take(o, torch.arange(B, device=dev).repeat_interleave(s.V))
        Rv, tv = s.Rv.repeat(B, 1, 1), torch.tensor([0., 0, 3], device=dev).expand(B * s.V, 3)
        rv, X, mv = photo(q, Rv, tv, s.S, g)
        P3 = ((X.flatten(2) - tv[..., None]).transpose(1, 2) @ Rv).view(B, -1, 3)                    # stands for the points triangulated from the reference views
        i = torch.multinomial(mv.reshape(B, -1) + 1e-9, s.N, generator=g)
        return o, R, t, im, m, rv.view(B, s.V, 3, s.S, s.S), P3.gather(1, i[..., None].expand(-1, -1, 3)), X[:, 2].view(B, s.V, s.S, s.S)

    def feat(s, im):
        a = s.a(im * 2 - 1)
        c = s.b(a)
        return c, s.fo(a + F.interpolate(s.fu(c), scale_factor=4, mode="bilinear"))

    @staticmethod
    def four(p, n):
        return torch.cat([f(p * 3.14 * 2 ** k) for k in range(n) for f in (torch.sin, torch.cos)], -1)

    @staticmethod
    def proj(X, R, t):                                       # normalised image coordinates -1..1
        Y = X @ R.transpose(1, 2) + t[:, None]
        return Y[..., :2] / Y[..., 2:] * FO, Y[..., 2]

    def cloud(s, rv, p, zv):
        """Features of the 3D points: mean over the reference views that see them (multi-view tracks of the reconstruction)."""
        B, n = len(rv), p.shape[1]
        c, f = s.feat(rv.flatten(0, 1))
        q = p.repeat_interleave(s.V, 0)
        uv, z = s.proj(q, s.Rv.repeat(B, 1, 1), torch.tensor([0., 0, 3], device=p.device).expand(B * s.V, 3))
        G = lambda a, mode: F.grid_sample(a, uv[:, None], mode=mode, align_corners=False)[:, :, 0].view(B, s.V, -1, n)
        see = ((G(zv.flatten(0, 1)[:, None], "nearest") - z.view(B, s.V, 1, n)).abs() < .05).float()
        w = see / see.sum(1, keepdim=True).clamp(min=1)
        return ((G(c, "bilinear") * w).sum(1).transpose(1, 2), (G(f, "bilinear") * w).sum(1).transpose(1, 2))

    def coarse(s, im, rv, p, zv):
        c, f = s.feat(im)
        h = c.shape[-1]
        pc, pf = s.cloud(rv, p, zv)
        g = rays(h, im.device)[..., :2].reshape(1, -1, 2) * FO
        a, b = c.flatten(2).transpose(1, 2) + s.p2(s.four(g, 6)), s.agg(pc) + s.p3(s.four(p, 6))
        for k in range(3):
            a, b = s.sa[k](a), s.sa[k](b)
            a, b = s.ca[k](a, b), s.ca[k](b, a)
        return F.normalize(s.out(b), dim=-1) @ F.normalize(s.out(a), dim=-1).transpose(1, 2) / .07, f, s.fin(pf), h

    def refine(s, f, pf, xy):
        """xy: centre in pixels. Correlation of the point feature with a 7 x 7 window -> expected position."""
        d = torch.stack(torch.meshgrid(torch.arange(-3, 4, device=f.device), torch.arange(-3, 4, device=f.device), indexing="xy"), -1).view(1, 1, 49, 2).float()
        w = F.grid_sample(f, (xy[:, :, None] + d + .5) * 2 / s.S - 1, align_corners=False)            # B,32,N,49
        a = (torch.einsum("bcnk,bnc->bnk", w, pf) / 32 ** .5).softmax(-1)
        return xy + (a[..., None] * d).sum(2)

    def loss(s, b, g):
        o, R, t, im, m, rv, p, zv = b
        z, f, pf, h = s.coarse(im, rv, p, zv)
        uv, dep = s.proj(p, R, t)
        px = (uv + 1) * s.S / 2 - .5                         # true pixel position
        with torch.no_grad():                                # visible in the query? compare with the rendered depth
            q = F.grid_sample(render(o, R, t, s.S)[1][:, 2:], uv[:, None], mode="nearest", align_corners=False)[:, 0, 0]
            vis = (q - dep).abs() < .05
            cell = ((px + .5) / s.S * h).long().clamp(0, h - 1)
            y = cell[..., 1] * h + cell[..., 0]
        lp = z.log_softmax(1) + z.log_softmax(2)             # dual softmax
        l1 = -(lp.gather(2, y[..., None])[..., 0] * vis).sum() / vis.sum().clamp(min=1) / 2
        x0 = (cell.float() + .5) * 4 - .5 + (torch.rand(px.shape, device=px.device, generator=g) * 2 - 1).round()
        l2 = ((s.refine(f, pf, x0) - px).abs().sum(-1) * vis).sum() / vis.sum().clamp(min=1)
        return l1 + .5 * l2

    def predict(s, b):
        o, _, _, im, m, rv, p, zv = b
        z, f, pf, h = s.coarse(im, rv, p, zv)
        c, i = (z.softmax(1) * z.softmax(2)).max(2)
        x = s.refine(f, pf, (torch.stack([i % h, i // h], -1).float() + .5) * 4 - .5)
        K = np.array([[FO * s.S / 2, 0, s.S / 2 - .5], [0, FO * s.S / 2, s.S / 2 - .5], [0, 0, 1]])
        R, t = [], []
        for k in range(len(im)):
            j = c[k].topk(min(150, s.N))[1]
            j = j[c[k][j] > .02] if (c[k][j] > .02).sum() >= 8 else j[:20]
            cv2.setRNGSeed(0)
            ok, rv_, tv_, inl = cv2.solvePnPRansac(p[k][j].cpu().double().numpy(), x[k][j].cpu().double().numpy(), K, None, iterationsCount=500, reprojectionError=2., flags=cv2.SOLVEPNP_EPNP)
            if ok and inl is not None and len(inl) >= 6:
                q = inl[:, 0]
                rv_, tv_ = cv2.solvePnPRefineLM(p[k][j].cpu().double().numpy()[q], x[k][j].cpu().double().numpy()[q], K, None, rv_, tv_)
            if not ok:
                rv_, tv_ = np.zeros(3), np.array([0, 0, 3.])
            R.append(cv2.Rodrigues(rv_)[0]), t.append(np.ravel(tv_))
        return (torch.tensor(np.stack(a), device=im.device, dtype=torch.float32) for a in (R, t))


MO = {"foundationpose": FoundationPose, "sam6d": SAM6D, "oneposepp": OnePosePP}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MO))
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--ntest", type=int, default=0)
    a = ap.parse_args()
    M = MO[a.model]

    def body(job):
        torch.manual_seed(P.SEED)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        g, gt = torch.Generator(dev).manual_seed(P.SEED), torch.Generator(dev).manual_seed(12345)
        net = M().to(dev)
        opt = torch.optim.AdamW(net.parameters(), M.lr, weight_decay=1e-4)
        with torch.no_grad():
            T = [net.data(32, gt, dev) for _ in range((a.ntest or M.test) // 32)]
        job.extra(params=sum(p.numel() for p in net.parameters()), data="synthetic", light_reimplementation=True, seed=P.SEED, bs=M.bs, test_images=32 * len(T))
        t0, st = time.time(), 0
        while st < a.steps and time.time() - t0 < a.minutes * 60:
            z = max(st / a.steps, (time.time() - t0) / (a.minutes * 60))
            opt.param_groups[0]["lr"] = M.lr * min(1., (st + 1) / 300) * (.5 + .5 * math.cos(math.pi * z)) + 1e-6
            with torch.no_grad():
                b = net.data(M.bs, g, dev)
            l = net.loss(b, g)
            opt.zero_grad(set_to_none=True)
            l.backward()
            if not torch.isfinite(nn.utils.clip_grad_norm_(net.parameters(), 1.)):
                job.finish(None, "fail", "non_finite_gradient")
                return
            opt.step()
            job.log_step(st, 0, l.item())
            st += 1
            if st % 200 == 0:
                print(st, round(l.item(), 4), f"{(time.time() - t0) / 60:.1f} min", flush=True)
        net.eval()
        torch.save(net.state_dict(), job.dir / "model.pth")
        with torch.no_grad():
            e, rot, ref = [], [], torch.zeros(64, device=dev)
            Rc, tc = pose(64, g, dev)
            for b in T:
                R, t = net.predict(b)
                e.append(add(b[0], R, t, b[1], b[2]))
                rot.append(logm(R @ b[1].transpose(1, 2)).norm(dim=1) * 57.3)
                for k in range(64):
                    ref[k] += (add(b[0], Rc[k:k + 1].expand(len(R), -1, -1), tc[k:k + 1].expand(len(R), -1), b[1], b[2]) < .1).sum()
            e, rot, r = torch.cat(e), torch.cat(rot), (ref.max() / (32 * len(T))).item()
        job.res["criteria"]["metric_min"], job.res["baseline"] = round(r + .2, 4), r
        job.extra(steps=st, simple_reference=r, median_add=e.median().item(), median_rotation_error_deg=rot.median().item(), train_min=round((time.time() - t0) / 60, 1), **(net.extra() if hasattr(net, "extra") else {}))
        job.finish((e < .1).float().mean().item())
    P.run_guarded(lambda: P.Job(a.name, "POSE", "S-train", "ADD_0.1d", baseline=0., criteria={"loss_drop": .8, "metric_min": .2}), body)
