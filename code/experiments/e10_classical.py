"""Reference for the real series: a stationary Gaussian model, fractional Gaussian noise plus white noise with a constant mean, fitted by
exact maximum likelihood on the folds of e7_real.py.  usage: e10_classical.py"""
from common import *
from scipy.linalg import cho_factor, cho_solve, toeplitz
from scipy.optimize import minimize


def ll(p, A):
    n = A.shape[1]; H, k = 1 / (1 + np.exp(-p[2])), np.arange(n + 0.0)
    r = 0.5 * ((k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))
    c = cho_factor(np.exp(2 * p[1]) * toeplitz(r) + np.exp(2 * p[3]) * np.eye(n), lower=True); R = (A - p[0]).T
    return -0.5 * (R * cho_solve(c, R)).sum(0) - np.log(np.diag(c[0])).sum() - 0.5 * n * np.log(2 * np.pi)


out = {}
for name in ("nile", "temperature", "range"):
    W = data.windows(data.real_series(name, os.path.join(HERE, "..", "data"))); unit = W.std(); W = (W - W.mean()) / unit; rows = []
    for f in range(4):
        k = np.arange(len(W)) % 4 == f
        fits = [minimize(lambda p: -ll(p, W[~k]).sum(), [0, -0.1, h0, -2], method="Nelder-Mead", options=dict(maxiter=3000, maxfev=3000, xatol=1e-5, fatol=1e-6)) for h0 in (1.5, -1.5)]
        p = min(fits, key=lambda r: r.fun).x
        rows.append(dict(fold=f, H=1 / (1 + np.exp(-p[2])), scale=np.exp(p[1]), noise=np.exp(p[3]), train=ll(p, W[~k]).mean(), windows=np.flatnonzero(k), test_series=ll(p, W[k])))
    out[name] = rows; print(name, "H", np.round([r["H"] for r in rows], 3), "noise", np.round([r["noise"] for r in rows], 3), "train %.2f held out %.2f" % (np.mean([r["train"] for r in rows]), np.concatenate([r["test_series"] for r in rows]).mean()), flush=True)
save("e10_classical.json", dict(series=out))
