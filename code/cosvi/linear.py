"""Exact maximum likelihood for the linear drift f(x) = a - lam x with one state.  The evidence is Gaussian, all series share one
covariance matrix, and there is no Monte Carlo error."""
import math
import numpy as np
import torch
from scipy.optimize import minimize
from .posterior import Posterior


class LinearDrift(torch.nn.Module):
    def __init__(self, a, lam):
        super().__init__(); self.a, self.lam = a, lam

    def forward(self, x):
        return self.a - self.lam * x

    def with_jac(self, x):
        return self.forward(x), -self.lam * torch.ones_like(x)[..., None]


def evidence(y, s, h, N, a, lam, sig, H, cov=None):
    """Log evidence of every series; y (M, m) and tensors a, lam, sig, H in double precision; cov (N, N) replaces the noise law."""
    M, m = y.shape; kw = dict(dtype=y.dtype)
    q = Posterior(LinearDrift(a, lam), sig.reshape(1, 1), H.reshape(1, 1), torch.zeros(1, 1, m, 1, **kw), s, torch.zeros(1, 1, N + 1, 1, **kw), h, None if cov is None else cov[None])
    L = q.L.reshape(m, m); r = y + q.r.reshape(m)                       # q.r is minus the mean, because the data passed are zero
    return -0.5 * torch.linalg.solve_triangular(L, r.mT, upper=False).square().sum(0) - L.diagonal().log().sum() - 0.5 * m * math.log(2 * math.pi)


def fit(y, s, h, N, H=None, H_range=None, cov=None, starts=((0.05, 1.0), (1.0, 1.35), (4.5, 2.7))):
    """Maximise the mean log evidence over a, lam > 0, sigma and, if H is None, over H in H_range.  Returns a dict."""
    y = torch.as_tensor(np.asarray(y), dtype=torch.float64); cov = None if cov is None else torch.as_tensor(cov, dtype=torch.float64)

    def nll(p):
        p = torch.tensor(p, requires_grad=True, dtype=torch.float64); hh = p[3] if H is None else torch.tensor(float(H), dtype=torch.float64)
        v = -evidence(y, s, h, N, p[0], torch.exp(p[1]), torch.exp(p[2]), hh, cov).mean(); v.backward()
        return v.item(), p.grad.numpy()

    bounds = [(-8, 8), (-7, math.log(8) + 2), (-4, 4)] + ([H_range] if H is None else [])
    best = None
    for lam, sig in starts:
        for h0 in ([None] if H is not None else np.linspace(*H_range, 5)[1:-1]):
            r = minimize(nll, [0, math.log(lam), math.log(sig)] + ([] if h0 is None else [h0]), jac=True, method="L-BFGS-B", bounds=bounds)
            if best is None or r.fun < best.fun: best = r
    p = best.x
    return dict(a=p[0], lam=math.exp(p[1]), sigma=math.exp(p[2]), H=float(p[3]) if H is None else float(H), evidence=-best.fun)
