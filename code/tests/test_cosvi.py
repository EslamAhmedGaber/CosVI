"""Unit tests (CPU, double precision, about one minute).  Run:  python -m pytest -q tests   or   python tests/test_cosvi.py"""
import math, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cosvi import cosine, data, fgn, lift, linear, nets, posterior as po, train as tr
HS = (0.05, 0.15, 0.3, 0.5, 0.75, 0.95)


def setup_module(_=None):
    torch.set_default_dtype(torch.float64); torch.set_num_threads(4); torch.manual_seed(0)


def toeplitz(r, n): return r[(torch.arange(n)[:, None] - torch.arange(n)).abs()]


def test_circulant_embedding_is_exact_and_nonnegative():
    for H in HS:
        for N in (16, 257, 4096):
            c = torch.cat([(a := fgn.acf(torch.tensor(H), N, 0.1)), a[1:-1].flip(-1)])
            assert float(torch.fft.rfft(c).real.min()) > -1e-12
        N = 24; lam = fgn.spectrum(torch.tensor(H), N, 0.1); K = toeplitz(fgn.acf(torch.tensor(H), N, 0.1)[:N], N)
        S = fgn.sample(lam, torch.eye(2 * N))
        assert float((S.T @ S - K).abs().max()) < 1e-13 and float((fgn.apply_K(lam, torch.eye(N)) - K).abs().max()) < 1e-13


def test_single_precision_keeps_the_law():
    for H in (0.1, 0.5, 0.9, 0.98):
        Hf = torch.tensor([[H]], dtype=torch.float32); a, b = fgn.acf(Hf, 200, 0.25), fgn.acf(Hf.double(), 200, 0.25)
        assert a.dtype == torch.float32 and ((a.double() - b).abs().max() / b[0, 0, 0]) < 1e-6           # the second difference of k^{2H} cancels in single precision
        g = torch.randn(1, 3, 1, 200); x = fgn.solve_K(Hf, 200, 0.25, g); i = torch.arange(200); K = b[0, 0][(i[:, None] - i).abs()]
        assert ((x.double() @ K) - g.double()).abs().max() < 1e-3


def test_solve_K_dense_and_iterative():
    for H in HS:
        for N in (100, 700):
            Ht = torch.tensor([[H]]); b = torch.randn(1, 2, 3, 1, N)
            x = fgn.solve_K(Ht, N, 0.01, b); r = fgn.apply_K(fgn.spectrum(Ht, N, 0.01)[:, None, None], x) - b
            assert float(r.abs().max()) < 1e-8


def dense_linear(H, sig, B, T, N, m, s):
    d, h = B.shape[0], T / N; I = torch.eye(d); K = toeplitz(fgn.acf(torch.tensor(H), N, h)[:N], N)
    Q = torch.linalg.inv(I - h / 2 * B); A = (I + h / 2 * B) @ Q; rows, r0 = [], []
    for i in range(1, m + 1):
        t = i * (N // m); blk = torch.zeros(d, N, d)
        for n in range(t): blk[:, n] = (torch.diag(sig) @ Q @ torch.linalg.matrix_power(A, t - 1 - n)).T
        rows.append(blk.permute(0, 2, 1).reshape(d, d * N)); r0.append(torch.linalg.matrix_power(A, t).T)
    J, J0 = torch.cat(rows), torch.cat(r0)
    return J @ torch.block_diag(*[K] * d) @ J.T + J0 @ J0.T + s * s * torch.eye(m * d)


def test_linear_drift_is_exact():
    B = torch.tensor([[-1.0, 0.4], [-0.7, -0.5]]); lin = nets.Analytic(lambda x: x @ B, lambda x: B.expand(*x.shape, 2)); sig = torch.tensor([0.5, 0.8])
    for H in HS:
        y = torch.randn(1, 3, 10, 2)
        ref = torch.distributions.MultivariateNormal(torch.zeros(20), dense_linear(H, sig, B, 5.0, 40, 10, 0.1)).log_prob(y[0].flatten(1))
        p, _ = po.fit(lin, sig[None], torch.tensor([[H]]), y, 0.1, 5.0 / 40, 40); ll, ess, lb = po.evidence(p, K=64)
        assert float((ll[0] - ref).abs().max()) < 1e-10 and float(ess.min()) > 64 - 1e-8 and float((lb[0] - ref).abs().max()) < 1e-10


def test_gradients_match_finite_differences():
    torch.manual_seed(1); mod = tr.Model(1, 1, [0.3], width=8).double(); y, X = torch.randn(1, 2, 10, 1), torch.randn(1, 2, 41, 1) * 0.3
    def val(hr=None):
        torch.manual_seed(5); H = torch.sigmoid(mod.h_raw if hr is None else hr)
        return tr.objective(po.Posterior(mod.net, mod.sigma(), H, y, 0.1, X, 0.125), "elbo", 4).sum()
    P = [mod.h_raw, mod.net.W[1], mod.s_raw]; g = torch.autograd.grad(val(), P); e = 1e-6; h0 = mod.h_raw.detach()
    assert abs(float(g[0]) - float((val(h0 + e) - val(h0 - e)) / (2 * e))) < 1e-4
    for q, gg, ix in ((P[1], g[1], (0, 2, 3)), (P[2], g[2], (0, 0))):
        with torch.no_grad(): q[ix] += e; a = val(); q[ix] -= 2 * e; b = val(); q[ix] += e
        assert abs(float(gg[ix]) - float((a - b) / (2 * e))) < 1e-4


def test_evidence_identity_against_prior_simulation():
    f = lambda x: 1.5 * torch.sin(x) - x; df = lambda x: 1.5 * torch.cos(x) - 1; net = nets.Analytic(f, lambda x: df(x)[..., None])
    for H in (0.2, 0.8):
        torch.manual_seed(3); T, N, s = 2.0, 16, 0.4; h = T / N; y = torch.tensor([0.7, -0.3])[None, None, :, None]; Ht, sg = torch.tensor([[H]]), torch.tensor([[0.8]])
        p, _ = po.fit(net, sg, Ht, y, s, h, N); ll, ess, lb = po.evidence(p, K=20000, chunk=2000)
        n = 200000; v = fgn.sample(fgn.spectrum(torch.tensor(H), N, h), torch.randn(n, 2 * N)); x = torch.randn(n); L = torch.zeros(n)
        for k in range(N):
            r = x + h / 2 * f(x) + 0.8 * v[:, k]; z = r
            for _ in range(20): z = z - (z - r - h / 2 * f(z)) / (1 - h / 2 * df(z))
            x = z
            if (k + 1) % 8 == 0: L += -0.5 * ((y[0, 0, (k + 1) // 8 - 1, 0] - x) / s) ** 2 - 0.5 * math.log(2 * math.pi * s * s)
        w = L.exp(); est, var = float(w.mean().log()), float(w.var() / w.mean() ** 2 / n) + 1 / float(ess)      # both estimates are random
        assert float(ess) > 500, f"H={H}: ESS {float(ess):.0f} of 20000"                 # the ESS itself varies strongly between seeds
        assert abs(float(ll) - est) < 4 * var ** 0.5, f"H={H}: corrected {float(ll):.4f}, simulation {est:.4f}, sd {var ** 0.5:.4f}"
        assert float(lb) <= float(ll) + 1e-9


def test_other_noise_laws_use_the_same_code():
    H, N, h = 0.7, 40, 0.125; y = torch.randn(1, 2, 10, 1); net = nets.Analytic(torch.sin, lambda x: torch.cos(x)[..., None]); sg, Ht = torch.tensor([[0.5]]), torch.tensor([[H]])
    K = toeplitz(fgn.acf(torch.tensor(H), N, h)[:N], N)[None]; X = po.initial_path(y, N)
    a, b = po.Posterior(net, sg, Ht, y, 0.1, X, h), po.Posterior(net, sg, Ht, y, 0.1, X, h, K)
    u = torch.randn(1, 2, 3, 1, N); assert float((a.K(u) - b.K(u)).abs().max()) < 1e-14
    la, lb = a.log_evidence_lin(), b.log_evidence_lin(); cond = float(torch.linalg.cond(a.P + 0.01 * torch.eye(10)).max())
    assert float(((la - lb) / la).abs().max()) < 10 * cond * 2.3e-16                  # rounding, amplified by the condition number of C
    x, v = a.sample(4); assert float((a.delta(x, v) - b.delta(x, v)).abs().max()) < 1e-8


def test_training_with_a_replacement_law_and_a_fixed_index():
    N, y = 20, 0.3 * torch.randn(2, 2, 5, 1); cov = torch.stack([toeplitz(fgn.acf(torch.tensor(H), N, 0.25)[:N], N) for H in (0.3, 0.7)])
    torch.manual_seed(2); a = tr.Model(2, 1, [0.3, 0.7], width=8).double(); torch.manual_seed(2); b = tr.Model(2, 1, [0.3, 0.7], width=8).double()
    fix = torch.tensor([False, False]); out = []
    for mod, C in ((a, None), (b, cov)):
        torch.manual_seed(4); out.append(tr.train(mod, y, 0.1, 5.0, N, steps=12, S=2, learn_H=fix, warm=2, anneal=4, cov=C)[1])
        assert torch.allclose(mod.H()[:, 0], torch.tensor([0.3, 0.7])) and all(torch.isfinite(q).all() for q in mod.parameters())
    # the exact covariance passed as a replacement law must give the same path (other random numbers, so only roughly)
    assert float((out[0] - out[1]).abs().max()) < 0.2


def test_held_out_series_have_no_influence():
    y = 0.3 * torch.randn(1, 3, 5, 1); y2 = y.clone(); y2[0, 1] += 0.4; w = torch.tensor([[1.0, 0.0, 1.0]]); out = []
    for data_, W in ((y, w), (y2, w), (y[:, [0, 2]], None)):
        torch.manual_seed(5); mod = tr.Model(1, 1, [0.4], width=8).double()
        tr.train(mod, data_, 0.1, 5.0, 20, steps=8, kind="laplace", weight=W); out.append(torch.cat([q.detach().reshape(-1) for q in mod.parameters()]))
    assert torch.allclose(out[0], out[1], atol=1e-12) and torch.allclose(out[0], out[2], atol=1e-12) and float((out[0] - torch.zeros(1)).abs().max()) > 0


def test_a_diverged_series_does_not_spoil_its_group():
    mod = tr.Model(1, 1, [0.6], width=8).double(); y = torch.randn(1, 3, 10, 1); y[0, 1] = 1e200
    p = po.Posterior(mod.net, mod.sigma(), mod.H(), y, 0.1, po.initial_path(y, 40), 0.125); each = tr.objective(p, "elbo", 2); good = torch.isfinite(each) & (each > -1e6)
    torch.where(good, each, torch.zeros_like(each)).sum().backward()
    assert good.tolist() == [[True, False, True]] and all(torch.isfinite(q.grad).all() for q in mod.parameters()) and float(mod.net.W[0].grad.abs().max()) > 0


def test_a_model_without_usable_series_returns_to_its_last_sound_state():
    y = torch.randn(2, 3, 5, 1, dtype=torch.float64); real, runs = tr.objective, []
    for fail in (False, True):
        calls = [0]; seen = []
        torch.manual_seed(3); mod = tr.Model(2, 1, 0.4).double()
        def obj(p, kind, S):
            seen.append([q.detach().clone() for q in mod.parameters()]); out = real(p, kind, S); calls[0] += 1
            return torch.where(torch.tensor([[fail and calls[0] == 5], [False]]), out - torch.inf, out)
        tr.objective = obj
        try: tr.train(mod, y, 0.1, 5.0, 20, steps=8, warm=8)
        finally: tr.objective = real
        runs.append(seen)
    a, b = runs
    for q in range(len(b[0])):
        assert torch.equal(b[5][q][0], b[3][q][0]) and all(torch.equal(u[q][1], v[q][1]) for u, v in zip(a, b))      # back to the last sound state; the other model is untouched
    assert any(not torch.equal(u[0], v[0]) for u, v in zip(b[7], b[5]))                                              # and training goes on


def test_cosine_coordinates():
    T, N, J = 5.0, 60, 12
    for H in HS:
        A = cosine.loading(H, T, N, J); t = np.linspace(0, T, N + 1)
        assert abs((A[-1] ** 2).sum() - T ** (2 * H)) < 1e-9                           # B_H(T) is reproduced exactly
        x, w = np.polynomial.legendre.leggauss(6); e = np.linspace(0, T, 4001); u = (0.5 * (e[1:] + e[:-1])[:, None] + 0.5 * np.diff(e)[:, None] * x).ravel(); w = (0.5 * np.diff(e)[:, None] * w).ravel()
        L = np.linalg.cholesky(cosine.gram(H, T, J)); Q = A @ L.T; k = np.arange(1, J) * np.pi / T
        num = np.sqrt(2 / T) * ((-1.0) ** np.arange(1, J) * cosine.fbm_cov(H, np.r_[t[17], T])[0, 1] + ((np.sin(np.outer(u, k)) * k).T * w) @ (0.5 * (t[17] ** (2 * H) + u ** (2 * H) - np.abs(u - t[17]) ** (2 * H))))
        assert np.abs(Q[17, 1:] - num).max() < 2e-3                                    # integration by parts, independent quadrature
        assert np.linalg.eigvalsh(cosine.residual_cov(H, T, N, J, A))[0] > 0
        m = cosine.TwoScale(H, T, 300, J); I = np.eye(300); D = m.cov_times(I) - m.K(I); assert np.abs(D).max() < 1e-13


def test_separation_bounds():
    T, N, m, s, sig, th = 5.0, 160, 20, 0.05, 0.5, 1.0; h = T / N; a = (1 - th * h / 2) / (1 + th * h / 2); idx = np.arange(1, m + 1) * (N // m); e = np.arange(N); sq = lambda F: (F ** 2).sum(0)
    G = np.where(e[None] < idx[:, None], sig / (1 + th * h / 2) * a ** np.maximum(idx[:, None] - 1 - e[None], 0), 0)
    V = np.abs(np.diff(np.c_[G, np.zeros(m)], axis=1)).sum(1); assert V.max() <= 2 * sig
    for H in (0.15, 0.25, 0.5, 0.75, 0.9):
        cH, mu = math.gamma(2 * H + 1) * math.sin(math.pi * H), max(1, 1 / (1 - math.cos(math.pi * H)))
        ast = T ** (2 * H) / s ** 2 * (V ** 2).sum() * max(1, 4 ** H * mu * cH / (H * math.pi ** (1 + 2 * H)))
        kap = max(sum(2.0 ** j * u * math.log1p((2.0 ** j * u) ** (-(1 + 2 * H))) for j in range(-60, 200)) for u in np.linspace(1, 2, 21))
        for J in (4, 16, 64):
            A = cosine.loading(H, T, N, J); LR = np.zeros((N + 1, N - 1)); LR[1:N] = np.linalg.cholesky(cosine.residual_cov(H, T, N, J, A))
            c, r = G @ np.diff(A, axis=0) / s, G @ np.diff(LR, axis=0) / s; P = c @ c.T + r @ r.T; ld = np.linalg.slogdet(np.eye(m) + P)[1]
            mf = 0.5 * (np.log1p(sq(c)).sum() + np.log1p(sq(r)).sum() - ld); bl = 0.5 * (np.linalg.slogdet(np.eye(J) + c.T @ c)[1] + np.log1p(sq(r)).sum() - ld)
            tail = np.r_[np.cumsum(sq(c)[::-1])[::-1] + sq(r).sum(), sq(r).sum()][1:]
            assert (tail <= ast * np.arange(1, J + 1) ** (-2 * H)).all() and 0 <= bl <= 0.5 * sq(r).sum() + 1e-9 and 0.5 * sq(r).sum() <= 0.5 * ast * J ** (-2 * H)
            assert mf <= 0.5 * (math.log1p(np.trace(P)) + kap * ast ** (1 / (1 + 2 * H)) + ast * J ** (-2 * H))


def test_linear_fit_and_linear_start():
    rng = np.random.default_rng(1); H, lam, sig, s, T, N, m = 0.3, 1.0, 0.5, 0.05, 5.0, 40, 10; h = T / N
    A = np.zeros((N + 1, N)); c, r = 1 / (1 + 0.5 * h * lam), (1 - 0.5 * h * lam) / (1 + 0.5 * h * lam)
    for n in range(N): A[n + 1] = r * A[n]; A[n + 1, n] = c * sig                     # x_{n+1} = r x_n + c sigma v_n, x_0 ~ N(0, 1)
    ix = np.arange(N); K = fgn.acf(torch.tensor([H]).double(), N, h).numpy().ravel()[np.abs(ix[:, None] - ix)]; o = slice(N // m, None, N // m); p0 = r ** np.arange(N + 1)
    C = (A @ K @ A.T + np.outer(p0, p0))[o, o] + s ** 2 * np.eye(m); y = rng.standard_normal((200, m)) @ np.linalg.cholesky(C).T
    d = lambda v: torch.tensor(v, dtype=torch.float64)
    e = linear.evidence(d(y), s, h, N, d(0.0), d(lam), d(sig), d(H)).numpy(); ref = -0.5 * ((y @ np.linalg.inv(C)) * y).sum(1) - 0.5 * np.linalg.slogdet(2 * np.pi * C)[1]
    assert np.abs(e - ref).max() < 1e-8                                               # against the covariance matrix written out by hand
    f = linear.fit(y, s, h, N, H_range=(0.05, 0.6)); assert f["evidence"] >= e.mean() and abs(f["H"] - H) < 0.1 and abs(f["sigma"] - sig) < 0.1
    net = nets.LinearPlus(nets.Drift(2, 1).double(), d([[[-1.0]], [[-2.0]]]), d([[[0.5]], [[0.0]]])); x = torch.randn(2, 7, 1, dtype=torch.float64); v, J = net.with_jac(x)
    assert torch.allclose(v, x * d([-1.0, -2.0])[:, None, None] + d([0.5, 0.0])[:, None, None]) and torch.allclose(J[..., 0, 0], d([-1.0, -2.0])[:, None].expand(2, 7)) and torch.equal(v, net(x))


def test_lift_and_data():
    C = lift.increment_cov(0.6, 5.0, 40, "tuned"); assert np.linalg.eigvalsh(C)[0] > 0 and lift.path_kl(C, 0.6, 5.0, 40)[1] < 0.05
    x = data.fgn(64, 0.2, 40000, np.random.default_rng(0)); assert abs((x[:, 0] * x[:, 1]).mean() - 0.5 * (2 ** 0.4 - 2)) < 0.02


if __name__ == "__main__":
    import time
    setup_module()
    for k, f in list(globals().items()):
        if k.startswith("test_"): t = time.time(); f(); print(f"ok  {k}  ({time.time()-t:.1f}s)", flush=True)
