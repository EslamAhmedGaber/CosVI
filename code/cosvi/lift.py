"""Law of the type-I Markovian lift B(t) = sum_k w_k (Y_k(t) - Y_k(0)), dY_k = -g_k Y_k dt + dW, on the solver grid.

Used as a comparator only.  The weights minimise the L2 kernel error on [0, 3T] (Daems et al., ICLR 2024, Prop. 5),
computed by weighted least squares, and are rescaled to unit-variance fBm; the OU states take exponential-Euler steps."""
import numpy as np
from scipy.special import gamma as Gamma, roots_legendre

CONFIGS = {"published": dict(K=5, gmax=20.0, gmin=None), "tuned": dict(K=12, gmax=30.0, gmin=1e-6)}


def _graded(a, b, levels, n):
    x0, w0 = roots_legendre(n)
    e = np.r_[0.0, 2.0 ** -np.arange(levels, 0, -1.0), 1.0]
    mid, half = 0.5 * (e[1:] + e[:-1]), 0.5 * (e[1:] - e[:-1])
    return a + (b - a) * (mid[:, None] + half[:, None] * x0).ravel(), (b - a) * (half[:, None] * w0).ravel()


def _half_line(levels, octaves, n):
    x, w = _graded(0.0, 1.0, levels, n)
    x0, w0 = roots_legendre(n)
    for k in range(octaves):
        a, b = 2.0 ** k, 2.0 ** (k + 1)
        x = np.r_[x, 0.5 * (b - a) * x0 + 0.5 * (a + b)]
        w = np.r_[w, 0.5 * (b - a) * w0]
    return x, w


def weights(H, horizon, g):
    """Least-squares weights for the Mandelbrot-Van Ness kernel, scaled to Var B(1) = 1."""
    a, c = H - 0.5, 1.0 / Gamma(H + 0.5)
    tt, vt = _graded(0.0, horizon, 14, 7)
    xs, wx = _half_line(40, 44, 16)
    A, y, W = [], [], []
    for t, v in zip(tt, vt):
        u, wu = _graded(0.0, t, 40, 16)
        A += [np.exp(-np.outer(u, g)), np.exp(-np.outer(xs, g)) * (np.exp(-g * t) - 1.0)]
        y += [c * u ** a, c * ((t + xs) ** a - xs ** a)]
        W += [wu * v, wx * v]
    s = np.sqrt(np.concatenate(W))
    w = np.linalg.lstsq(np.vstack(A) * s[:, None], np.concatenate(y) * s, rcond=None)[0]
    return w * np.sqrt(Gamma(2 * H + 1) * np.sin(np.pi * H))


def increment_cov(H, T, N, config="published"):
    """Covariance (N, N) of the lift's increments on the uniform grid."""
    p, h = CONFIGS[config], T / N
    k = np.arange(1, p["K"] + 1)
    g = p["gmax"] ** ((2 * k - p["K"] - 1) / (p["K"] - 1)) if p["gmin"] is None else np.geomspace(p["gmin"], p["gmax"], p["K"])
    w = weights(H, 3 * T, g)
    ev, V = np.linalg.eigh(1.0 / (g[:, None] + g))
    Y = np.zeros((p["K"], p["K"] + N))
    Y[:, :p["K"]] = V * np.sqrt(np.clip(ev, 0, None))
    dec, phi = np.exp(-g * h), (1 - np.exp(-g * h)) / (g * h)
    M, prev = np.zeros((N, p["K"] + N)), w @ Y
    for n in range(N):
        Y = dec[:, None] * Y
        Y[:, p["K"] + n] += phi * np.sqrt(h)
        cur = w @ Y
        M[n], prev = cur - prev, cur
    return M @ M.T


def path_kl(C, H, T, N):
    """KL( N(0, C) || N(0, K_H) ) between the increment laws, in nats, and the relative Frobenius error."""
    k = np.arange(N, dtype=float)
    r = 0.5 * ((k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H)) * (T / N) ** (2 * H)
    K = r[np.abs(np.subtract.outer(np.arange(N), np.arange(N)))]
    e = np.linalg.eigvals(np.linalg.solve(K, C)).real
    return 0.5 * float(e.sum() - N - np.log(e).sum()), float(np.linalg.norm(C - K) / np.linalg.norm(K))


def best_unit_cov(H, T, N, config="published", horizons=(1.0, 2.0, 5.0, 10.0, 50.0)):
    """The lift in its most favourable unit of time.  fBm is self-similar, so the lift may be computed on a horizon T' and
    rescaled by (T / T')^(2H); its rates are fixed numbers, so the choice matters.  Returns the covariance that is closest
    to the exact law in Kullback-Leibler divergence, that divergence, and T'."""
    best = None
    for Tp in horizons:
        C = increment_cov(H, Tp, N, config)
        kl = path_kl(C, H, Tp, N)[0]
        if best is None or kl < best[1]:
            best = (C * (T / Tp) ** (2 * H), kl, Tp)
    return best


def training_cov(H, T, N, law):
    """published: rates of Daems et al. in the time unit of the data;  rescaled: the same in the best time unit;  tuned: twelve rates, best unit."""
    return increment_cov(H, T, N, "published") if law == "published" else best_unit_cov(H, T, N, {"rescaled": "published", "tuned": "tuned"}[law])[0]
