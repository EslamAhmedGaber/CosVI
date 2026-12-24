"""Hurst index at which variational EM settles as the number of series grows: exact population bound of a linear model."""
from common import *
from cosvi import cosine
from scipy.optimize import minimize
T, N, m, s, S0, J = 5.0, 80, 20, 0.05, 0.5, 16; h = T / N; a = (1 - h / 2) / (1 + h / 2); idx = np.arange(1, m + 1) * (N // m); e = np.arange(N)
J1 = np.where(e[None] < idx[:, None], a ** np.maximum(idx[:, None] - 1 - e[None], 0) / (1 + h / 2), 0) / s; b0 = (a ** idx / s)[:, None]; I = np.eye(m); C_ = {}
sq = lambda F: (F ** 2).sum(0)
def parts(H):
    H = round(H, 4)
    if H not in C_:
        k = np.arange(N, dtype=float); r = 0.5 * ((k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H)) * h ** (2 * H); K = r[np.abs(np.subtract.outer(e, e))]
        A = cosine.loading(H, T, N, J); LR = np.zeros((N + 1, N - 1)); LR[1:N] = np.linalg.cholesky(cosine.residual_cov(H, T, N, J, A))
        C_[H] = (J1 @ K @ J1.T, J1 @ np.linalg.cholesky(K), np.hstack([J1 @ np.diff(A, axis=0), J1 @ np.diff(LR, axis=0)]))
    return C_[H]
def gap(fam, H, g):
    P, Fg, Fc = parts(H); ld = np.linalg.slogdet(I + g * g * P + b0 @ b0.T)[1]; x = np.log1p(sq(b0)).sum()
    if fam == "exact": return 0.0
    if fam == "grid": return 0.5 * (np.log1p(g * g * sq(Fg)).sum() + x - ld)
    if fam == "cosine": return 0.5 * (np.log1p(g * g * sq(Fc)).sum() + x - ld)
    c = np.hstack([g * Fc[:, :J], b0]); return 0.5 * (np.linalg.slogdet(np.eye(J + 1) + c.T @ c)[1] + np.log1p(g * g * sq(Fc[:, J:])).sum() - ld)
def bound(fam, H, g, Ct):
    C = I + g * g * parts(H)[0] + b0 @ b0.T; return -0.5 * np.trace(np.linalg.solve(C, Ct)) - 0.5 * np.linalg.slogdet(C)[1] - gap(fam, H, g)
FAM, rows = ("exact", "block", "cosine", "grid"), []
grid, sgs = np.arange(0.02, 0.985, 0.02), np.exp(np.linspace(np.log(0.05), np.log(1.5), 45))
for Ht in [float(v) for v in sys.argv[1].split(",")]:
    Ct = I + S0 ** 2 * parts(Ht)[0] + b0 @ b0.T; row = dict(H=Ht)
    for fam in FAM:
        V = np.array([[bound(fam, H, g, Ct) for g in sgs] for H in grid]); i, k = np.unravel_index(V.argmax(), V.shape)
        r = minimize(lambda z: -bound(fam, float(np.clip(z[0], 0.011, 0.99)), np.exp(z[1]), Ct), [grid[i], np.log(sgs[k])], method="Nelder-Mead", options=dict(xatol=2e-3, fatol=1e-7, maxiter=80))
        row[fam] = (float(np.clip(r.x[0], 0.011, 0.99)), float(np.exp(r.x[1])))
    rows.append(row); print({k: np.round(v, 3).tolist() for k, v in row.items()}, flush=True)
save(f"e4_bias_{sys.argv[1]}.json", dict(T=T, N=N, m=m, s=s, sigma=S0, J=J, rows=rows))
