import os, sys, json, time, math
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from cosvi import fgn, posterior as po, train as tr, data
RES = os.path.join(HERE, "..", "results")
os.makedirs(RES, exist_ok=True)


def save(name, obj):
    with open(os.path.join(RES, name), "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v))


def tens(a, dev):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)


def drift_rmse_1d(net, occs, dev, true=lambda x: x - x ** 3, lim=1.5):
    """Drift error weighted by the occupation density of the reference paths on [-lim, lim]."""
    xg = np.linspace(-lim, lim, 301); G = len(occs)
    with torch.no_grad():
        f = net(tens(xg, dev)[None, :, None].expand(G, -1, 1).contiguous())[..., 0].cpu().numpy()
    out = []
    for g, occ in enumerate(occs):
        w, e = np.histogram(np.clip(occ, -lim, lim), bins=300, range=(-lim, lim), density=True)
        w = np.interp(xg, 0.5 * (e[1:] + e[:-1]), w); w /= w.sum()
        out.append(float(np.sqrt((((f[g] - true(xg)) ** 2) * w).sum())))
    return np.array(out)


def score(model, Y, s, T, N, K=512, H=None, dtype=torch.float64, cov=None):
    """Held-out log evidence per series (G, M), ESS (G, M), lower bound (G, M) under the exact law with index H,
    or under the replacement law `cov`."""
    import copy
    m = copy.deepcopy(model).to(dtype)
    H = m.H().detach() if H is None else H.to(Y.device, dtype)
    p, it = po.fit(m.net, m.sigma().detach(), H, Y.to(dtype), s, T / N, N, cov=None if cov is None else cov.to(dtype))
    ll, ess, lb = po.evidence(p, K=K)
    return ll.cpu().numpy(), ess.cpu().numpy(), lb.cpu().numpy(), it


def cv_folds(name, F=4):
    """windows (M, 50), held-out mask (F, M) with fold f = windows f, f + F, ..., training mean and sd per fold, sd of the series, observation noise"""
    W = data.windows(data.real_series(name, os.path.join(HERE, "..", "data"))); held = np.arange(len(W))[None] % F == np.arange(F)[:, None]
    unit = W.std(); return W, held, np.array([W[~k].mean() for k in held]), np.array([W[~k].std() for k in held]), unit, 0.29 / unit if name == "range" else 0.1      # log-range error 0.29 (Alizadeh, Brandt, Diebold 2002)
