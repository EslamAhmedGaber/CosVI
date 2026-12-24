"""How well can windows of 50 observations separate the two maxima?  Take one fitted linear model as the truth and compute the smallest
Kullback-Leibler divergence per window to any linear model on the other side of H = 1/2 (exact, no simulation).   usage: e13_ambiguity.py SERIES"""
from common import *
from scipy.optimize import minimize
from cosvi import linear
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
name = sys.argv[1]; W, _, _, _, unit, s = cv_folds(name); y = (W - W.mean()) / unit; m, N = 50, 200; h = m / N; d = lambda v: torch.tensor(v, dtype=torch.float64); t0 = time.time()
SIDE = {"rough": (0.02, 0.5), "persistent": (0.5, 0.985)}; fits = {k: linear.fit(y, s, h, N, H_range=r) for k, r in SIDE.items()}


def moments(a, lam, sig, H):
    q = po.Posterior(linear.LinearDrift(a, lam), sig.reshape(1, 1), H.reshape(1, 1), torch.zeros(1, 1, m, 1, dtype=torch.float64), s, torch.zeros(1, 1, N + 1, 1, dtype=torch.float64), h)
    return -q.r.reshape(m), q.L.reshape(m, m)


def closest(truth, rg):
    m0, L0 = moments(*(d(truth[k]) for k in ("a", "lam", "sigma", "H"))); ld0 = L0.diagonal().log().sum()

    def kl(p):
        p = torch.tensor(p, dtype=torch.float64, requires_grad=True); m1, L1 = moments(p[0], p[1].exp(), p[2].exp(), p[3])
        A = torch.linalg.solve_triangular(L1, torch.cat([L0, (m0 - m1)[:, None]], 1), upper=False); v = 0.5 * A.square().sum() - 0.5 * m + L1.diagonal().log().sum() - ld0
        v.backward(); return v.item(), p.grad.numpy()

    lo, hi = rg; b = [(-8, 8), (-7, math.log(8) + 2), (-4, 4), rg]
    r = min((minimize(kl, [0, math.log(l), math.log(g), x], jac=True, method="L-BFGS-B", bounds=b) for l, g in ((0.05, 1.0), (1.0, 1.35), (4.5, 2.7)) for x in np.linspace(lo, hi, 4)[1:-1]), key=lambda r: r.fun)
    return dict(kl=r.fun, H=r.x[3], lam=math.exp(r.x[1]), sigma=math.exp(r.x[2]))


out = {k: closest(fits[k], SIDE["persistent" if k == "rough" else "rough"]) for k in SIDE}
save(f"e13_ambiguity_{name}.json", dict(series=name, N=N, s=s, n_windows=len(W), fits=fits, closest=out))
for k in SIDE: print(f"{name}: truth {k} (H {fits[k]['H']:.3f}, evidence {fits[k]['evidence']:.3f}); closest on the other side: KL {out[k]['kl']:.3f} nats per window at H {out[k]['H']:.3f}")
print(f"{time.time()-t0:.0f}s")
