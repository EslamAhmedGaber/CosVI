"""Real series, linear drift f(x) = a - lam x: exact maximum likelihood in every fold of the four-fold cross-validation (see e7_real.py).
Exact law: the best fit with H < 1/2, the best fit with H > 1/2, and H = 1/2.  Lifts: every H of the grid.  These fits are results of
their own and the starting points of the neural drifts.   usage: e7_linear.py SERIES"""
from common import *
from cosvi import lift, linear
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
name = sys.argv[1]; W, held, mu, sd, unit, s = cv_folds(name); M, m = W.shape; T, N = 50.0, 200; t0 = time.time()
GRID = (0.1, 0.2, 0.3, 0.4, 0.45, 0.55, 0.6, 0.7, 0.8, 0.9); C = {(l, H): lift.training_cov(H, T, N, l) for l in ("rescaled", "tuned") for H in GRID}
jobs = [("exact", "rough", None, (0.02, 0.5)), ("exact", "persistent", None, (0.5, 0.985)), ("exact", "fixed", 0.5, None)] + [(l, "fixed", H, None) for l, H in C]
rows = []
for f in range(len(held)):
    y = (W - mu[f]) / sd[f]
    for law, side, H, rg in jobs:
        cov = C.get((law, H)); r = linear.fit(y[~held[f]], s, T / N, N, H=H, H_range=rg, cov=cov); g = lambda k: torch.tensor(r[k], dtype=torch.float64)
        ll = linear.evidence(torch.tensor(y), s, T / N, N, g("a"), g("lam"), g("sigma"), g("H"), None if cov is None else torch.as_tensor(cov, dtype=torch.float64)).numpy() - m * np.log(sd[f] / unit)
        rows.append(dict(fold=f, law=law, side=side, H=r["H"], a=r["a"], lam=r["lam"], sigma=r["sigma"], train=ll[~held[f]].mean(), windows=np.flatnonzero(held[f]), test_series=ll[held[f]]))
save(f"e7_{name}_linear.json", dict(series=name, N=N, T=T, s=s, unit=unit, mu=mu, sd=sd, n_windows=M, rows=rows))
print(f"{name}: {len(rows)} exact fits in {time.time()-t0:.0f}s")
for r in rows:
    if r["law"] == "exact": print(f"  fold {r['fold']} {r['side']:10s} H {r['H']:.3f} lam {r['lam']:.3g} sigma {r['sigma']:.3g} train {r['train']:.3f} held out {np.mean(r['test_series']):.3f}")
