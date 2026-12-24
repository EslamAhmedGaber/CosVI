"""Noise law on the solver grid: circulant spectrum, two-scale map, and the distance of Markovian lifts from fBm
(windows of the synthetic data, T = 5 and N = 80, and of the real data, T = 50 and N = 200)."""
from common import *
from cosvi import cosine, lift
T, N, J = 5.0, 80, 16
rng, rows = np.random.default_rng(0), []
for H in (0.05, 0.15, 0.25, 0.35, 0.5, 0.6, 0.75, 0.9, 0.95):
    A = cosine.loading(H, T, N, J); e = np.linalg.eigvalsh(cosine.residual_cov(H, T, N, J, A))
    row = dict(H=H, resid_min_eig=e[0], resid_cond=e[-1] / e[0])
    for n in (80, 1600, 4096):
        m = cosine.TwoScale(H, T, n, J); v = rng.standard_normal((n, 2)); Kv = m.K(v)
        row[f"map_err_{n}"] = float(np.abs(m.cov_times(v) - Kv).max() / np.abs(Kv).max()); row[f"circ_min_{n}"] = float(m.lam.min() / m.lam.max())
    if H != 0.5:                                                       # no lift is needed for Brownian motion
        row["kl_published"], row["rel_published"] = lift.path_kl(lift.increment_cov(H, T, N, "published"), H, T, N)
        for c, src in (("rescaled", "published"), ("tuned", "tuned")):
            C, row[f"kl_{c}"], row[f"unit_{c}"] = lift.best_unit_cov(H, T, N, src); row[f"rel_{c}"] = lift.path_kl(C, H, T, N)[1]
            _, row[f"kl_{c}_long"], row[f"unit_{c}_long"] = lift.best_unit_cov(H, 50.0, 200, src)
    rows.append(row); print({k: float(f"{v:.3g}") for k, v in row.items()}, flush=True)
save("e1_law.json", dict(T=T, N=N, J=J, rows=rows))
