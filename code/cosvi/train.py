"""Training of the drift, the noise scales and the Hurst index.

objective 'elbo'   : log p_lin(y) + mean of Delta over S antithetic samples (a lower bound of the exact grid evidence);
          'iwae'   : log p_lin(y) + log-mean-exp of Delta (tighter bound);
          'laplace': log p_lin(y) alone (not a bound; used as a warm start and as a control).
The posterior has no trainable parameters.  Its linearisation path is carried along and moved by one Gauss-Newton step per
iteration, and gradients flow through that step into (theta, sigma, H)."""
import math
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import fgn
from .nets import Drift
from .posterior import Posterior, initial_path


class Model(nn.Module):
    """G independent models; one noise scale per channel; H shared by the channels or one per channel."""

    def __init__(self, G, d, H_init, width=32, depth=2, sigma_init=0.3, per_channel_H=False):
        super().__init__()
        self.net = Drift(G, d, width, depth)
        self.s_raw = nn.Parameter(torch.full((G, d), math.log(math.expm1(sigma_init))))
        H0 = torch.as_tensor(H_init, dtype=torch.get_default_dtype()).reshape(-1, 1).expand(G, d if per_channel_H else 1).clone()
        self.h_raw = nn.Parameter(torch.logit(H0))

    def sigma(self):
        return F.softplus(self.s_raw)

    def H(self):
        return torch.sigmoid(self.h_raw).clamp(0.01, 0.995)


def cosine_factor(it, n, floor=0.02):
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(it, n) / n))


def objective(post, kind, S):
    base = post.log_evidence_lin()
    if kind == "laplace":
        return base
    dl = post.delta(*post.sample(S))
    return base + (dl.mean(1) if kind == "elbo" else torch.logsumexp(dl, 1) - math.log(S))


def train(model, y, s, T, N, steps=400, kind="elbo", S=4, learn_H=True, lrs=(1e-2, 2e-2, 5e-2), warm=50, X=None, cov=None, weight=None, hold=0, log_every=50,
          clip=3.0, trust=1.0, anneal=150):
    """y (G, M, m, d).  learn_H: True, False, or a bool tensor (G,) with one choice per model.  weight: (G, M), 0 for
    series that are held out in a model (cross-validation in one batch).  hold: steps during which a learned index stays at its start,
    so that each of several starts can find its own optimum.  The first `warm` steps use the 'laplace' objective; a fixed
    Hurst index is moved from 1/2 to its value during the first `anneal` steps (rough noise hides the drift early on).
    A model in which no training series can be evaluated has no gradient; it returns to its last sound state and continues
    with smaller steps, which then grow back by 5 per cent per iteration."""
    G, M = y.shape[:2]
    h = T / N
    X = initial_path(y, N) if X is None else X
    groups = [dict(params=list(model.net.parameters()), base=lrs[0]), dict(params=[model.s_raw], base=lrs[1]), dict(params=[model.h_raw], base=lrs[2])]
    free = torch.as_tensor(learn_H, dtype=torch.bool, device=y.device).reshape(-1, 1).expand(G, 1)
    mask = free.to(y)
    opt = torch.optim.Adam([dict(params=g["params"], lr=g["base"]) for g in groups])
    hist, plist = [], [q for g in groups for q in g["params"]]
    X0, ema = initial_path(y, N), None
    wt = y.new_ones(G, M) if weight is None else weight.to(y)
    sound, scale = [q.detach().clone() for q in plist], y.new_ones(G)
    if cov is not None:                                                 # exact law at the same H, blended into the replacement
        ix = (torch.arange(N, device=y.device)[:, None] - torch.arange(N, device=y.device)).abs()
        K0 = fgn.acf(model.H().detach()[:, 0], N, h)[..., ix]
    for it in range(steps):
        fac = cosine_factor(it, steps)
        for g, b in zip(opt.param_groups, groups):
            g["lr"] = b["base"] * fac
        H = model.H()
        if it < anneal:                                                 # a fixed index is approached from 1/2
            H = torch.where(free, H, 0.5 + (H - 0.5) * it / anneal)
        w = 1.0 if anneal == 0 else min(1.0, (it - anneal) / anneal)
        p = Posterior(model.net, model.sigma(), H, y, s, X, h, None if cov is None or it < anneal else cov if w == 1 else (1 - w) * K0 + w * cov)
        each = objective(p, "laplace" if it < warm else kind, S)
        good = torch.isfinite(each) & (each > -1e6)                     # a diverged series is left out and restarted
        lost = ~(good & (wt > 0)).any(1); clean = (good | (wt == 0)).all(1)
        if it == 0 and bool(lost.any()):
            warnings.warn("the initial drift is unstable over the horizon for some models, which cannot be trained; start from a stable drift (see nets.LinearPlus)")
        with torch.no_grad():
            for q, r in zip(plist, sound):
                r.copy_(torch.where(clean.reshape(G, *([1] * (q.dim() - 1))), q, r))
        val = (torch.where(good, each, torch.zeros_like(each)) * wt).sum(-1) / wt.sum(-1)
        opt.zero_grad(set_to_none=True)
        val.sum().backward()
        with torch.no_grad():                                           # per-model clipping against a running norm
            for q in plist:
                q.grad = torch.zeros_like(q) if q.grad is None else q.grad.neg_().nan_to_num_(0.0, 0.0, 0.0)
            model.h_raw.grad.mul_(mask * (it >= hold))                                 # a fixed index must not enter the norm either
            nrm = sum((q.grad.reshape(G, -1) ** 2).sum(1) for q in plist).sqrt()
            c = torch.ones_like(nrm) if ema is None else (clip * ema / nrm.clamp_min(1e-12)).clamp_max(1.0)
            for q in plist:
                q.grad.mul_(c.reshape(G, *([1] * (q.dim() - 1))))
            ema = nrm if ema is None else 0.95 * ema + 0.05 * nrm * c
        old = [q.detach().clone() for q in plist]
        opt.step()
        with torch.no_grad():
            scale = torch.where(lost, 0.5 * scale, (1.05 * scale).clamp_max(1.0))
            for q, o, r in zip(plist, old, sound):
                c, sc = (v.reshape(G, *([1] * (q.dim() - 1))) for v in (lost, scale))
                q.copy_(torch.where(c, r, torch.where(sc < 1, o + sc * (q - o), q)))
                for k in ("exp_avg", "exp_avg_sq"):
                    opt.state[q][k].mul_(~c)
            D = p.mean_path() - X
            step = (trust / D.abs().amax((-1, -2), keepdim=True).clamp_min(1e-12)).clamp_max(1.0)
            ok = (good & torch.isfinite(D).all(-1).all(-1))[..., None, None]
            X = torch.where(ok, X + step * torch.where(ok, D, torch.zeros_like(D)), X0)
        if it % log_every == 0 or it == steps - 1:
            hist.append((it, val.tolist(), model.H().mean(-1).tolist(), model.sigma().mean(-1).tolist()))
    return hist, X
