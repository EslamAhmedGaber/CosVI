"""Reference data that never touches the inference grid: exact fGn on a fine grid (Davies-Harte) and Heun's scheme."""
import numpy as np


def fgn(N, H, M, rng):
    """(M, N) fractional Gaussian noise with unit spacing and unit variance."""
    k = np.arange(N + 1)
    r = 0.5 * (np.abs(k + 1) ** (2 * H) - 2 * k.astype(float) ** (2 * H) + np.abs(k - 1) ** (2 * H))
    lam = np.fft.fft(np.concatenate([r, r[-2:0:-1]])).real
    if lam.min() < -1e-10:
        raise RuntimeError("circulant embedding is not non-negative")
    Z = rng.standard_normal((M, 2 * N)) + 1j * rng.standard_normal((M, 2 * N))
    return np.fft.fft(np.sqrt(np.clip(lam, 0, None) / (2 * N)) * Z, axis=1).real[:, :N]


def simulate(f, sigma, x0, T, N, H, rng):
    """Heun scheme for dX = f(X) dt + sigma dB_H; x0 (M,) or (M, d), one independent fBm per component."""
    x = np.array(x0, float)
    M, h = x.shape[0], T / N
    gen = lambda: fgn(N, H, M, rng).T * h ** H
    dB = gen() if x.ndim == 1 else np.stack([gen() for _ in range(x.shape[1])], -1)
    X = np.empty((N + 1,) + x.shape)
    X[0] = x
    for n in range(N):
        k = f(x)
        x = x + 0.5 * h * (k + f(x + h * k + sigma * dB[n])) + sigma * dB[n]
        X[n + 1] = x
    return X


DW = dict(T=5.0, sigma=0.5, s=0.05, m=20, d=1)
DUFF = dict(T=5.0, sigma=0.5, s=0.05, m=20, d=2)


def double_well(H, seed, Nf=8192):
    """48 training and 16 test series of dX = (X - X^3) dt + 0.5 dB_H, X_0 ~ U(-1.5, 1.5), 20 observations on (0, 5]."""
    rng = np.random.default_rng(1000 + seed)
    x0 = rng.uniform(-1.5, 1.5, 64)
    X = simulate(lambda x: x - x ** 3, DW["sigma"], x0, DW["T"], Nf, H, rng)
    m = DW["m"]
    Y = X[np.arange(1, m + 1) * (Nf // m)].T + DW["s"] * rng.standard_normal((64, m))
    return Y[:48, :, None], Y[48:, :, None], X[::8].ravel()


def duffing_drift(x):
    return np.stack([x[..., 1], x[..., 0] - x[..., 0] ** 3 - 0.5 * x[..., 1]], -1)


def duffing(H, seed, Nf=8192):
    """48 training and 16 test series of the damped Duffing oscillator with one independent fBm per component."""
    rng = np.random.default_rng(3000 + seed)
    x0 = rng.uniform(-1.5, 1.5, (64, 2))
    X = simulate(duffing_drift, DUFF["sigma"], x0, DUFF["T"], Nf, H, rng)
    m = DUFF["m"]
    Y = X[np.arange(1, m + 1) * (Nf // m)].transpose(1, 0, 2) + DUFF["s"] * rng.standard_normal((64, m, 2))
    return Y[:48], Y[48:], X[::8].reshape(-1, 2)


def real_series(name, folder):
    """Annual Nile minima, monthly Northern Hemisphere temperature (CRAN package longmemo), or the log daily range of the
    S&P 500 index (shipped with the Python package arch), as one array."""
    import os
    if name == "nile":
        return np.loadtxt(os.path.join(folder, "nile_min.csv"), delimiter=",", skiprows=1)[:, 1]
    if name == "temperature":
        return np.loadtxt(os.path.join(folder, "nhemi_temp.csv"), delimiter=",", skiprows=1)
    from arch.data import sp500
    d = sp500.load()
    return np.log(np.log(d["High"] / d["Low"]).to_numpy() / np.sqrt(4 * np.log(2)))


def windows(y, width=50):
    """Consecutive windows of `width` values, shape (windows, width)."""
    return y[: len(y) // width * width].reshape(-1, width)
