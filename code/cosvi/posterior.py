"""Linearise-and-correct inference for dX = f(X) dt + sigma dB_H + noisy observations, any 0 < H < 1.

Grid model (trapezoidal rule, exact fGn increments v ~ N(0, K_H) in every channel):
    x_{n+1} = x_n + (h/2) (f(x_n) + f(x_{n+1})) + sigma v_n,   x_0 ~ N(0, I_d),   y_i = x_{t_i} + s e_i.
Linearising f along any path X gives a Gaussian model p_lin whose evidence and posterior q = p_lin(x | y) need only K_H v
products (FFT) and (m d) x (m d) matrices.  Because both models share the likelihood,
    log p(y) = log p_lin(y) + log E_q exp(Delta(x)),   Delta = log p(x) - log p_lin(x),
where Delta contains the nonlinearity of f only.  Drift evaluations are parallel in time.
Shapes: groups G, samples S, series M, steps N, state d, observations m.  Jacobians: row = input, column = output."""
import math
import torch
from . import fgn

LOG2PI = math.log(2.0 * math.pi)


def transitions(A, m):
    """Psi(t_i, n+1) for all steps n and observations i = 1..m at the ends of m equal intervals of q = N / m steps.
    Returns (G, M, N, d, m, d) and Psi(t_i, 0) as (G, M, d, m, d); only q + m products are sequential."""
    G, M, N, d, _ = A.shape
    q = N // m
    B = A.reshape(G, M, m, q, d, d)
    eye = torch.eye(d, device=A.device, dtype=A.dtype)
    W = [eye.expand(G, M, m, d, d)]
    for r in range(q - 1, 0, -1):
        W.append(B[:, :, :, r] @ W[-1])
    T = B[:, :, :, 0] @ W[-1]
    W = torch.stack(W[::-1], 3)
    low = torch.tril(torch.ones(m, m, device=A.device, dtype=A.dtype))[..., None, None]
    dia = torch.eye(m, device=A.device, dtype=A.dtype)[..., None, None] * eye
    cur, U = dia[0].expand(G, M, m, d, d), []
    U.append(cur)
    for j in range(1, m):
        cur = (cur @ T[:, :, j:j + 1]) * low[j] + dia[j]
        U.append(cur)
    U = torch.stack(U, 4)                                               # (G, M, i, d, j, d)
    return torch.einsum("gmirab,gmibjc->gmirajc", W, U).reshape(G, M, N, d, m, d), \
        torch.einsum("gmab,gmbjc->gmajc", T[:, :, 0], U[:, :, 0])


def recursion(A, m, g, e0):
    """e_{n+1} = e_n A_n + g_n for g (G, S, M, N, d), e0 (G, S, M, d); returns e_0..e_N.  q + m sequential steps."""
    G, S, M, N, d = g.shape
    q = N // m
    B, gg = A.reshape(G, 1, M, m, q, d, d), g.reshape(G, S, M, m, q, d)
    loc, V = [gg[:, :, :, :, 0]], [B[:, :, :, :, 0]]
    for r in range(1, q):
        loc.append((loc[-1].unsqueeze(-2) @ B[:, :, :, :, r]).squeeze(-2) + gg[:, :, :, :, r])
        V.append(V[-1] @ B[:, :, :, :, r])
    loc, V = torch.stack(loc, 4), torch.stack(V, 4)
    st, cur = [e0], e0
    for i in range(m - 1):
        cur = (cur.unsqueeze(-2) @ V[:, :, :, i, -1]).squeeze(-2) + loc[:, :, :, i, -1]
        st.append(cur)
    st = torch.stack(st, 3)[:, :, :, :, None, None]
    e = (st @ V).squeeze(-2) + loc
    return torch.cat([e0.unsqueeze(3), e.reshape(G, S, M, N, d)], 3)


def _logdet(Q):
    if Q.shape[-1] == 1:
        return torch.log(Q[..., 0, 0].abs())
    if Q.shape[-1] == 2:
        return torch.log((Q[..., 0, 0] * Q[..., 1, 1] - Q[..., 0, 1] * Q[..., 1, 0]).abs())
    return torch.linalg.slogdet(Q)[1]


def _inv(Q):
    if Q.shape[-1] == 1:
        return 1.0 / Q
    if Q.shape[-1] == 2:
        a, b, c, e = Q[..., 0, 0], Q[..., 0, 1], Q[..., 1, 0], Q[..., 1, 1]
        return torch.stack([torch.stack([e, -b], -1), torch.stack([-c, a], -1)], -2) / (a * e - b * c)[..., None, None]
    return torch.linalg.inv(Q)


def _guard(x):
    """Identity whose backward pass drops non-finite entries, so one diverged series cannot spoil its group's gradient."""
    if x.requires_grad:
        x.register_hook(lambda g: torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0))
    return x


class Posterior:
    """q = p_lin(x | y) for the drift linearised along X (G, M, N+1, d).  sig (G, d), H (G, 1) or (G, d), y (G, M, m, d)."""

    def __init__(self, net, sig, H, y, s, X, h, cov=None):
        """cov: optional replacement for the noise law, (G, N, N) covariance of the increments (used for other laws)."""
        G, M, N1, d = X.shape
        N, m = N1 - 1, y.shape[2]
        if N % m:
            raise ValueError("the grid must contain an integer number of steps per observation interval")
        self.net, self.sig, self.H, self.y, self.s, self.X, self.h, self.m, self.N, self.cov = net, sig, H, y, s, X, h, m, N, cov
        # (G, M, d or 1, N + 1)
        self.lam = None if cov is not None else _guard(fgn.spectrum(H, N, h)[:, None].expand(-1, M, -1, -1))
        self.sm = _guard(sig[:, None].expand(G, M, d))
        f, F = (_guard(a) for a in net.with_jac(X.reshape(G, M * N1, d)))
        f, F = f.reshape(G, M, N1, d), F.reshape(G, M, N1, d, d)
        eye = torch.eye(d, device=X.device, dtype=X.dtype)
        Q = eye - 0.5 * h * F[:, :, 1:]
        R = _inv(Q)
        self.f, self.F, self.R, self.Q = f, F, R, Q
        self.A = (eye + 0.5 * h * F[:, :, :-1]) @ R
        self.c = ((X[:, :, :-1] - X[:, :, 1:] + 0.5 * h * (f[:, :, :-1] + f[:, :, 1:])).unsqueeze(-2) @ R).squeeze(-2)
        psi, J0 = transitions(self.A, m)
        md = m * d
        self.B = self.sm[:, :, None, :, None] * R                        # d x_{n+1} / d v_n
        self.J = (self.B @ psi.reshape(G, M, N, d, md)).permute(0, 1, 4, 3, 2)          # (G, M, md, d, N)
        self.J0 = J0.reshape(G, M, d, md).transpose(-1, -2)             # (G, M, md, d)
        off = X[:, :, N // m::N // m].flatten(2) + torch.einsum("gmna,gmnai->gmi", self.c, psi.reshape(G, M, N, d, md)) \
            - torch.einsum("gmia,gma->gmi", self.J0, X[:, :, 0])
        self.r = y.flatten(2) - off
        self.KJ = self.K(self.J)
        self.P = torch.einsum("gmian,gmjan->gmij", self.KJ, self.J) + self.J0 @ self.J0.transpose(-1, -2)
        I = torch.eye(md, device=X.device, dtype=X.dtype)
        C = self.P + s * s * I
        self.info = torch.linalg.cholesky_ex(C.detach())[1]
        bad = (self.info != 0) | ~torch.isfinite(C.detach()).all(-1).all(-1)
        self.L = torch.linalg.cholesky(torch.where(bad[..., None, None], I, C))
        self.failed = bad
        self.Li = torch.linalg.solve_triangular(self.L, I.expand_as(self.L), upper=False)
        self.alpha = self.Cinv(self.r.unsqueeze(-1))[..., 0]
        self.mu_v = torch.einsum("gmian,gmi->gman", self.KJ, self.alpha)
        self.mu_0 = torch.einsum("gmia,gmi->gma", self.J0, self.alpha)

    def K(self, v):
        """K_H v; v (G, M, ..., d, N)."""
        if self.cov is not None:
            return (v.reshape(v.shape[0], -1, self.N) @ self.cov).reshape(v.shape)            # symmetric; no broadcasting, which would copy cov
        lam = self.lam
        return fgn.apply_K(lam.reshape(*lam.shape[:2], *([1] * (v.dim() - 4)), *lam.shape[2:]), v)

    def Cinv(self, b):
        return self.Li.transpose(-1, -2) @ (self.Li @ b)

    def log_evidence_lin(self):
        """Exact log evidence of the linearised model, (G, M)."""
        ll = -0.5 * (self.r * self.alpha).sum(-1) - torch.log(torch.diagonal(self.L, dim1=-2, dim2=-1)).sum(-1) - 0.5 * self.r.shape[-1] * LOG2PI
        return torch.where(self.failed, torch.full_like(ll, -torch.inf), ll)

    def _path(self, v, z):
        """Linearised path for increments v (G, S, M, d, N) and initial states z (G, S, M, d)."""
        g = (v.transpose(-1, -2).unsqueeze(-2) @ self.B.unsqueeze(1)).squeeze(-2) + self.c.unsqueeze(1)
        return self.X.unsqueeze(1) + recursion(self.A, self.m, g, z - self.X[:, None, :, 0])

    def mean_path(self):
        return self._path(self.mu_v.unsqueeze(1), self.mu_0.unsqueeze(1))[:, 0]

    def sd_path(self):
        """Posterior standard deviation of the linearised path at every grid point (G, M, N+1, d); O(N^2) memory."""
        G, M, N, d = *self.X.shape[:2], self.N, self.X.shape[-1]
        kw = dict(device=self.X.device, dtype=self.X.dtype)
        I = torch.eye(N * d + d, **kw)
        v = I[:, :N * d].reshape(1, -1, 1, d, N).expand(G, -1, M, d, N); z = I[:, N * d:].reshape(1, -1, 1, d).expand(G, -1, M, d)
        g = (v.transpose(-1, -2).unsqueeze(-2) @ self.B.unsqueeze(1)).squeeze(-2)
        E = recursion(self.A, self.m, g, z)                             # (G, S, M, N+1, d): response of every state
        Ev = E[:, :N * d].reshape(G, d, N, M, N + 1, d).permute(0, 3, 4, 5, 1, 2)       # (G, M, N+1, d, d, N)
        KE = self.K(Ev.reshape(G, M, (N + 1) * d, d, N)).reshape_as(Ev)
        E0 = E[:, N * d:].permute(0, 2, 3, 4, 1)                        # (G, M, N+1, d, d)
        prior = (Ev * KE).sum((-1, -2)) + (E0 ** 2).sum(-1)
        cr = torch.einsum("gmtban,gmian->gmtbi", KE, self.J) + torch.einsum("gmtba,gmia->gmtbi", E0, self.J0)
        w = torch.einsum("gmij,gmtbj->gmtbi", self.Li, cr)
        return (prior - (w ** 2).sum(-1)).clamp_min(0).sqrt()

    def sample(self, S, antithetic=True, prior=None):
        """Exact samples of q by pathwise conditioning.  Returns the paths (G, S, M, N+1, d) and the increments v."""
        G, M, md, d, N = self.J.shape
        kw = dict(device=self.J.device, dtype=self.J.dtype)
        n = (S + 1) // 2 if antithetic else S
        if prior is not None:
            vs, zs, e = prior
        else:
            if self.cov is None:
                lam = self.lam
                vs = fgn.sample(lam[:, None], torch.randn(G, n, M, d, 2 * N, **kw))
            else:
                vs = (torch.randn(G, n * M * d, N, **kw) @ torch.linalg.cholesky(self.cov).mT).reshape(G, n, M, d, N)
            zs, e = torch.randn(G, n, M, d, **kw), torch.randn(G, n, M, md, **kw)
        g = torch.einsum("gmian,gsman->gsmi", self.J, vs) + torch.einsum("gmia,gsma->gsmi", self.J0, zs) + self.s * e
        dl = self.Cinv(g.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        dv = vs - torch.einsum("gmian,gsmi->gsman", self.KJ, dl)
        dz = zs - torch.einsum("gmia,gsmi->gsma", self.J0, dl)
        if antithetic:
            dv, dz = torch.cat([dv, -dv], 1)[:, :S], torch.cat([dz, -dz], 1)[:, :S]
        v, z = self.mu_v.unsqueeze(1) + dv, self.mu_0.unsqueeze(1) + dz
        return self._path(v, z), v

    def delta(self, x, v):
        """Delta(x) = log p(x) - log p_lin(x) for sampled paths, (G, S, M)."""
        G, S, M, N1, d = x.shape
        f, F = (_guard(a) for a in self.net.with_jac(x.reshape(G, S * M * N1, d)))
        f, F = f.reshape(G, S, M, N1, d), F.reshape(G, S, M, N1, d, d)
        df = f - self.f.unsqueeze(1) - ((x - self.X.unsqueeze(1)).unsqueeze(-2) @ self.F.unsqueeze(1)).squeeze(-2)
        g = (0.5 * self.h * (df[..., :-1, :] + df[..., 1:, :]) / self.sm[:, None, :, None]).transpose(-1, -2)     # (G, S, M, d, N)
        b = v - 0.5 * g
        if self.cov is None:
            q = fgn.bilinear_inv(self.H, self.N, self.h, self.lam[:, None], b, g)
        else:
            Ci = torch.cholesky_inverse(torch.linalg.cholesky(self.cov.double())).to(b.dtype)
            q = ((b.reshape(G, -1, self.N) @ Ci).reshape(b.shape) * g).sum((-1, -2))
        eye = torch.eye(d, device=x.device, dtype=x.dtype)
        return q + (_logdet(eye - 0.5 * self.h * F[..., 1:, :, :]) - _logdet(self.Q).unsqueeze(1)).sum(-1)


@torch.no_grad()
def initial_path(y, N):
    """Piecewise-linear interpolation of the observations (constant before the first one)."""
    G, M, m, d = y.shape
    v = torch.cat([y[:, :, :1], y], 2)
    t = torch.arange(N + 1, device=y.device, dtype=y.dtype) * m / N
    i = t.floor().long().clamp_max(m - 1)
    w = (t - i)[:, None]
    return (v[:, :, i] * (1 - w) + v[:, :, i + 1] * w).contiguous()


@torch.no_grad()
def fit(net, sig, H, y, s, h, N, iters=50, tol=1e-4, X=None, cov=None):
    """Posterior mode by Gauss-Newton with step control on the change of the path; globals frozen."""
    X = initial_path(y, N) if X is None else X
    step, prev = torch.ones(X.shape[:2], device=y.device, dtype=y.dtype), None
    for it in range(iters):
        p = Posterior(net, sig, H, y, s, X, h, cov)
        D = p.mean_path() - X
        ch = D.abs().amax((-1, -2))
        if prev is not None:
            step = torch.where(ch > 0.9 * prev, 0.5 * step, (1.5 * step).clamp_max(1.0)).clamp_min(1 / 32)
        prev = ch
        X = X + step[..., None, None] * D
        if float(ch.max()) < tol:
            break
    return Posterior(net, sig, H, y, s, X, h, cov), it + 1


@torch.no_grad()
def evidence(post, K=512, chunk=64):
    """log p(y) of the grid model: linearised evidence plus the importance-sampled correction.
    Returns the estimate, the effective sample size and the lower bound, each (G, M)."""
    lw = torch.cat([post.delta(*post.sample(chunk)) for _ in range(K // chunk)], 1)
    lw = torch.nan_to_num(lw, nan=-1e30, neginf=-1e30)
    w = torch.softmax(lw, 1)
    base = post.log_evidence_lin()
    return base + torch.logsumexp(lw, 1) - math.log(lw.shape[1]), 1.0 / (w ** 2).sum(1), base + lw.mean(1)
