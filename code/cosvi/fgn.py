"""Exact fractional Gaussian noise on a uniform grid as an O(N log N) operator, differentiable in H on (0, 1).

K_H is the covariance of the N increments of B_H with step h.  It is embedded in a circulant matrix of size 2N whose
eigenvalues are non-negative for every 0 < H < 1, so K_H v and an exact square root of K_H need two real FFTs."""
import math
import torch


def acf(H, N, h):
    """Autocovariance at lags 0..N; H has any shape (...), result (..., N + 1) in the precision of H.
    Always computed in double precision: the second difference of k^{2H} cancels, and in single precision its error
    reaches several per cent for H near 1 and N in the hundreds."""
    dtype, H = H.dtype, H.double()
    k = torch.arange(1, N + 1, device=H.device, dtype=H.dtype)
    p = 2.0 * H.unsqueeze(-1)
    lk = torch.log(k)
    kp = torch.exp(p * lk)                                              # k^{2H}, k = 1..N
    up = torch.exp(p * torch.log(k + 1.0))
    dn = torch.cat([torch.zeros_like(kp[..., :1]), kp[..., :-1]], -1)
    r = 0.5 * (up - 2.0 * kp + dn)
    r = torch.cat([torch.ones_like(r[..., :1]), r], -1)
    return (r * torch.exp(p * math.log(h))).to(dtype)


def spectrum(H, N, h):
    """Eigenvalues (..., N + 1) of the circulant embedding (half spectrum, real)."""
    r = acf(H.double(), N, h)
    c = torch.cat([r, r[..., 1:-1].flip(-1)], -1)
    return torch.fft.rfft(c).real.clamp_min(0.0).to(H.dtype)


def apply_K(lam, v):
    """K_H v along the last axis; lam broadcasts against v's leading axes with a trailing frequency axis."""
    N = v.shape[-1]
    return torch.fft.irfft(torch.fft.rfft(v, n=2 * N) * lam, n=2 * N)[..., :N]


def sample(lam, zeta):
    """Exact increments from zeta ~ N(0, I_{2N}) (last axis 2N -> N)."""
    N2 = zeta.shape[-1]
    return torch.fft.irfft(torch.fft.rfft(zeta) * lam.sqrt(), n=N2)[..., : N2 // 2]


def solve_K(H, N, h, b, tol=None, maxit=60):
    """K_H^{-1} b along the last axis (no gradient): dense inverse for N <= 512, circulant-preconditioned CG beyond.
    H has shape (G, 1) or (G, d); b is (G, ..., d, N)."""
    with torch.no_grad():
        r = acf(H.double(), N, h)[..., :N]
        lead = b.dim() - 3
        if N <= 512:
            i = torch.arange(N, device=b.device)
            K = r[..., (i[:, None] - i[None]).abs()]                   # (G, d or 1, N, N)
            P = torch.cholesky_inverse(torch.linalg.cholesky(K)).to(b.dtype)
            P = P.reshape(P.shape[0], *([1] * lead), *P.shape[1:])
            return (P @ b.unsqueeze(-1))[..., 0]
        lam = spectrum(H, N, h).to(b.dtype).reshape(H.shape[0], *([1] * lead), H.shape[1], N + 1)
        j = torch.arange(1, N, device=b.device, dtype=b.dtype)
        c = torch.cat([r[..., :1], ((N - j) * r[..., 1:] + j * r[..., 1:].flip(-1)) / N], -1).to(b.dtype)
        pc = torch.fft.rfft(c).real.reshape(H.shape[0], *([1] * lead), H.shape[1], N // 2 + 1)
        pre = lambda v: torch.fft.irfft(torch.fft.rfft(v) / pc, n=N)
        tol = tol or (1e-11 if b.dtype == torch.float64 else 1e-6)
        x, q = torch.zeros_like(b), b.clone()
        z = pre(q); p = z; rz = (q * z).sum(-1, keepdim=True); nb = b.norm(dim=-1).clamp_min(1e-30)
        for _ in range(maxit):
            Kp = apply_K(lam, p)
            a = rz / (p * Kp).sum(-1, keepdim=True).clamp_min(1e-300 if b.dtype == torch.float64 else 1e-37)
            x = x + a * p; q = q - a * Kp
            if float((q.norm(dim=-1) / nb).max()) < tol:
                break
            z = pre(q); rn = (q * z).sum(-1, keepdim=True); p = z + rn / rz.clamp_min(1e-37) * p; rz = rn
        return x


def bilinear_inv(H, N, h, lam, b, g):
    """b^T K_H^{-1} g summed over the last two axes, with exact gradients in b, g and H (one implicit solve each)."""
    ab, ag = solve_K(H, N, h, b.detach()), solve_K(H, N, h, g.detach())
    return (ab * g + ag * b - ab * apply_K(lam, ag)).sum((-1, -2))
