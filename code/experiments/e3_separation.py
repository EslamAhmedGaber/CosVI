"""Divergence lost by diagonal and block Gaussian families in three coordinate systems, linear drift (exact computation)."""
from common import *
from cosvi import cosine
T, m, s, sig, th = 5.0, 20, 0.05, 0.5, 1.0
sq = lambda F: (F ** 2).sum(0)
def one(H, N, Js):
    h = T / N; a = (1 - th * h / 2) / (1 + th * h / 2); idx = np.arange(1, m + 1) * (N // m); e = np.arange(N)
    Jac = np.where(e[None] < idx[:, None], sig / (1 + th * h / 2) * a ** np.maximum(idx[:, None] - 1 - e[None], 0), 0) / s
    b0 = (a ** idx / s)[:, None]; k = np.arange(N, dtype=float)
    r = 0.5 * ((k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H)) * h ** (2 * H); K = r[np.abs(np.subtract.outer(np.arange(N), np.arange(N)))]
    Fg = np.hstack([Jac @ np.linalg.cholesky(K), b0]); P = Fg @ Fg.T; ld = np.linalg.slogdet(np.eye(m) + P)[1]; S = np.trace(P); D = N + 1
    Q = np.linalg.qr(np.random.default_rng(0).standard_normal((D, D)))[0]
    out = dict(H=H, N=N, S=S, limit=0.5 * (S - ld), grid=0.5 * (np.log1p(sq(Fg)).sum() - ld), haar=0.5 * (np.log1p(sq(Fg @ Q)).sum() - ld), J=Js, cos=[], block=[], bound=[])
    for J in Js:
        A = cosine.loading(H, T, N, J); dA = np.diff(A, axis=0); LR = np.zeros((N + 1, N - 1)); LR[1:N] = np.linalg.cholesky(cosine.residual_cov(H, T, N, J, A))
        c, q = np.hstack([Jac @ dA, b0]), sq(Jac @ np.diff(LR, axis=0))
        out["cos"].append(0.5 * (np.log1p(sq(c)).sum() + np.log1p(q).sum() - ld)); out["bound"].append(0.5 * q.sum())
        out["block"].append(0.5 * (np.linalg.slogdet(np.eye(J + 1) + c.T @ c)[1] + np.log1p(q).sum() - ld))
    return out
H = float(sys.argv[1]); rows = [one(H, N, [16, 32, 64] if N < 2560 else [16, 32, 64, 128, 256]) for N in (80, 160, 320, 640, 1280, 2560)]
for o in rows: print(H, o["N"], f"S {o['S']:.0f} limit {o['limit']:.0f} grid {o['grid']:.1f} haar {o['haar']:.1f} cos", np.round(o["cos"], 2), "block", np.round(o["block"], 3), "bound", np.round(o["bound"], 3), flush=True)
b = rows[-1]["block"]; print("  block order", np.round(-np.diff(np.log2(b)), 2), "2H", 2 * H)
save(f"e3_separation_{H}.json", dict(T=T, m=m, s=s, sigma=sig, theta=th, rows=rows))
