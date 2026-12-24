"""Whitened cosine coordinates of fBm on [0, T] and the matrix-free two-scale map, for every 0 < H < 1.

xi = L^{-1} Z with Z_k = int_0^T h_k dB_H, h_0 = T^{-1/2}, h_k = sqrt(2/T) cos(k pi t / T), and L L^T = E[Z Z^T].
The closed-form Gram matrix and covariances use N_H(x) = 2H int_0^1 u^{2H-1} e^{ixu} du, evaluated by Gauss-Jacobi."""
import numpy as np
from scipy.special import roots_jacobi


def _N(H, x):
    x = np.asarray(x, float)
    n = int(np.abs(x).max() / 2) + 40
    u, w = roots_jacobi(n, 0.0, 2 * H - 1)
    u, w = 0.5 * (u + 1), w / 2 ** (2 * H) * 2 * H
    f = x.ravel()
    return np.concatenate([np.exp(1j * c[:, None] * u) @ w for c in np.array_split(f, f.size // 8192 + 1)]).reshape(x.shape)


def gram(H, T, J):
    k = np.arange(J)
    M = np.ones(J, complex)
    x = k[1:] * np.pi
    M[1:] = np.exp(1j * x) - 1j * x / (2 * H) * _N(H, x)
    p, r = M.real, M.imag
    C = 2 * H * T ** (2 * H - 1)
    G = np.zeros((J, J))
    for a in range(1, J):
        for b in range(1, J):
            if a == b:
                G[a, a] = C * (p[a] - 2 * (1 - H) / (a * np.pi) * r[a])
            elif (a + b) % 2 == 0:
                G[a, b] = 2 * C / np.pi * (b * r[b] - a * r[a]) / (a ** 2 - b ** 2)
        if a % 2 == 0:
            G[0, a] = G[a, 0] = -np.sqrt(2) * C / np.pi * r[a] / a
    G[0, 0] = T ** (2 * H - 1)
    return G


def loading(H, T, N, J):
    """A[n, k] = E[B_H(t_n) xi_k] for t_n = n T / N, shape (N + 1, J)."""
    t = np.linspace(0, T, N + 1)[:, None]
    a = np.arange(1, J) * np.pi / T
    E = lambda s: s ** (2 * H) / (2 * H) * _N(H, a * s)
    Q = np.zeros((N + 1, J))
    Q[:, 0] = (T ** (2 * H) + t[:, 0] ** (2 * H) - (T - t[:, 0]) ** (2 * H)) / (2 * np.sqrt(T))
    Q[:, 1:] = H * np.sqrt(2 / T) * (E(np.array([[T]])) + np.exp(1j * a * t) * (E(t).conj() - E(T - t))).real
    return np.linalg.solve(np.linalg.cholesky(gram(H, T, J)), Q.T).T


def fbm_cov(H, t):
    return 0.5 * (t[:, None] ** (2 * H) + t ** (2 * H) - np.abs(t[:, None] - t) ** (2 * H))


def residual_cov(H, T, N, J, A=None):
    """Covariance of the residual B - E[B | xi] at the N - 1 interior grid points."""
    A = loading(H, T, N, J) if A is None else A
    return fbm_cov(H, np.linspace(0, T, N + 1)[1:N]) - A[1:N] @ A[1:N].T


class TwoScale:
    """Exact increments from (xi, zeta, zeta'): dB = dA xi + (I - dA C) S zeta - dA F zeta', C = dA^T K^{-1},
    F F^T = I - C dA.  S is the circulant root, so storage is O(N J) and each product costs O(N log N + N J)."""

    def __init__(self, H, T, N, J):
        h = T / N
        k = np.arange(N + 1, dtype=float)
        r = 0.5 * ((k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H)) * h ** (2 * H)
        self.N, self.r = N, r
        self.lam = np.fft.rfft(np.r_[r, r[-2:0:-1]]).real
        self.dA = np.diff(loading(H, T, N, J), axis=0)
        self.C = self.solve(self.dA).T
        ev, V = np.linalg.eigh(np.eye(J) - self.C @ self.dA)
        self.F = V * np.sqrt(np.clip(ev, 0, None))

    def K(self, v):
        return np.fft.irfft(np.fft.rfft(v, 2 * self.N, axis=0) * self.lam[:, None], 2 * self.N, axis=0)[: self.N]

    def solve(self, b):
        """K^{-1} b by conjugate gradients with an optimal circulant preconditioner."""
        N, j = self.N, np.arange(1, self.N)
        c = np.r_[self.r[0], ((N - j) * self.r[1:N] + j * self.r[1:N][::-1]) / N]
        pc = np.fft.rfft(c).real[:, None]
        pre = lambda v: np.fft.irfft(np.fft.rfft(v, axis=0) / pc, N, axis=0)
        x, q = np.zeros_like(b), b.copy()
        z = pre(q); p = z; rz = (q * z).sum(0)
        for _ in range(200):
            Kp = self.K(p); a = rz / (p * Kp).sum(0)
            x, q = x + a * p, q - a * Kp
            if (np.linalg.norm(q, axis=0) <= 1e-14 * np.linalg.norm(b, axis=0)).all():
                break
            z = pre(q); rn = (q * z).sum(0); p = z + rn / rz * p; rz = rn
        return x

    def S(self, zeta):
        return np.fft.irfft(np.fft.rfft(zeta, axis=0) * np.sqrt(np.clip(self.lam, 0, None))[:, None], 2 * self.N, axis=0)[: self.N]

    def apply(self, xi, zeta, zp):
        s = self.S(zeta)
        return self.dA @ (xi - self.C @ s - self.F @ zp) + s

    def cov_times(self, v):
        """Covariance of the map applied to v, computed from its factors (not from K)."""
        w = v - self.C.T @ (self.dA.T @ v)
        return self.dA @ (self.dA.T @ v) + (self.K(w) - self.dA @ (self.C @ self.K(w))) + self.dA @ (self.F @ (self.F.T @ (self.dA.T @ v)))
