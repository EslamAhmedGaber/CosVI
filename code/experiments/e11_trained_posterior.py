"""Standard variational inference as a reference: the same double-well data, network and optimiser, but a trainable Gaussian posterior with diagonal
covariance in exact whitened noise coordinates (H and sigma are learned as well).
usage: e11_trained_posterior.py STEPS S Hs seeds TAG [device]
Coordinates v = B' chol(B K_H B') z:  grid : B = I (innovations);  cosine : B = orthonormal discrete cosine transform (all modes, low frequencies first).
Paths are computed step by step with Heun's scheme; mean and scale of every coordinate and of X_0 are free parameters of every series."""
from common import *
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
steps, S = int(sys.argv[1]), int(sys.argv[2]); Hs, seeds, tag = [float(v) for v in sys.argv[3].split(",")], [int(v) for v in sys.argv[4].split(",")], sys.argv[5]
dev = torch.device(sys.argv[6] if len(sys.argv) > 6 else "cuda"); T, s, N, m = data.DW["T"], data.DW["s"], 80, data.DW["m"]; h, every = T / N, 80 // data.DW["m"]
combos = [(fam, H, q) for fam in ("grid", "cosine") for H in Hs for q in seeds]; G = len(combos)
D = {(H, q): data.double_well(H, q) for _, H, q in combos}
Y, Ye = (tens(np.stack([D[H, q][j] for _, H, q in combos]), dev) for j in (0, 1)); M = Y.shape[1]
k, n = np.arange(N)[:, None], np.arange(N)[None]; dct = np.sqrt(2 / N) * np.cos(np.pi * k * (n + 0.5) / N); dct[0] /= np.sqrt(2)
B = tens(np.stack([np.eye(N) if fam == "grid" else dct for fam, _, _ in combos]), dev)
ix = (torch.arange(N, device=dev)[:, None] - torch.arange(N, device=dev)).abs()
torch.manual_seed(0); mod = tr.Model(G, 1, [0.5] * G).to(dev)


def factor():
    K = fgn.acf(mod.H()[:, 0], N, h)[..., ix]; return torch.linalg.cholesky(B @ K @ B.mT)


def heun(v, x):                                                          # v (G, P, N) noise increments, x (G, P)
    sig, out = mod.sigma(), []
    for i in range(N):
        f = mod.net(x[..., None])[..., 0]; dw = sig * v[..., i]
        x = x + 0.5 * h * (f + mod.net((x + h * f + dw)[..., None])[..., 0]) + dw
        if (i + 1) % every == 0: out.append(x)
    return torch.stack(out, -1)


with torch.no_grad():                                                    # favourable start: the noise of the interpolated data
    X = po.initial_path(Y, N)[..., 0]; v = (X[..., 1:] - X[..., :-1]) / mod.sigma()[..., None]
    z0 = torch.linalg.solve_triangular(factor(), (v @ B.mT).mT, upper=False).mT
loc = [torch.nn.Parameter(q) for q in (z0.clone(), torch.full_like(z0, -2.0), X[..., 0].clone(), torch.full_like(X[..., 0], -2.0))]
glob = [dict(params=list(mod.net.parameters()), lr=1e-2), dict(params=[mod.s_raw], lr=2e-2), dict(params=[mod.h_raw], lr=5e-2), dict(params=loc, lr=2e-2)]; base = [g["lr"] for g in glob]
opt = torch.optim.Adam(glob); hist = []; t0 = time.time()
for it in range(steps):
    for g, b in zip(opt.param_groups, base): g["lr"] = b * tr.cosine_factor(it, steps)
    e, e0 = torch.randn(G, M, S // 2, N, device=dev), torch.randn(G, M, S // 2, device=dev); e, e0 = torch.cat([e, -e], 2), torch.cat([e0, -e0], 2)
    z = loc[0][:, :, None] + loc[1].exp()[:, :, None] * e; x0 = loc[2][:, :, None] + loc[3].exp()[:, :, None] * e0
    v = z.reshape(G, M * S, N) @ factor().mT @ B; x = heun(v, x0.reshape(G, M * S)).reshape(G, M, S, m)
    fit = -0.5 * ((Y[:, :, None, :, 0] - x) / s).square().sum(-1).mean(-1) - m * math.log(s * math.sqrt(2 * math.pi))
    kl = sum(0.5 * (a.square() + (2 * b).exp() - 1 - 2 * b).reshape(G, M, -1).sum(-1) for a, b in ((loc[0], loc[1]), (loc[2], loc[3])))
    each = (fit - kl).mean(-1); opt.zero_grad(set_to_none=True); (-each.sum()).backward()
    with torch.no_grad():                                                # per-model clipping of the shared parameters
        P = [q for g in glob[:3] for q in g["params"]]; nrm = sum(q.grad.reshape(G, -1).square().sum(1) for q in P).sqrt(); c = (100.0 / nrm.clamp_min(1e-9)).clamp_max(1.0)
        for q in P: q.grad.mul_(c.reshape(G, *[1] * (q.dim() - 1))).nan_to_num_(0.0, 0.0, 0.0)
    opt.step()
    if it % 100 == 0 or it == steps - 1: hist.append((it, each.tolist(), mod.H()[:, 0].tolist(), mod.sigma()[:, 0].tolist()))
t1 = time.time(); ll, ess, lb, _ = score(mod, Ye, s, T, N); dr = drift_rmse_1d(mod.net, [D[H, q][2] for _, H, q in combos], dev)
H_, sg = mod.H().detach()[:, 0].cpu().numpy(), mod.sigma().detach()[:, 0].cpu().numpy()
rows = [dict(family=c[0], H=c[1], seed=c[2], H_hat=H_[i], sigma=sg[i], drift=dr[i], ll=ll[i].mean(), ess_min=ess[i].min(), bound=hist[-1][1][i]) for i, c in enumerate(combos)]
save(f"e11_{tag}.json", dict(steps=steps, S=S, N=N, train_s=t1 - t0, local_parameters=2 * (N + 1), device=str(dev), rows=rows, hist=hist))
print(f"trained diagonal posterior: {G} models x {steps} steps in {t1-t0:.0f}s on {dev}")
for i in range(0, G, len(seeds)):
    r = rows[i:i + len(seeds)]; f = lambda k, n=3: np.round([q[k] for q in r], n); print(combos[i][:2], "H", f("H_hat"), "sigma", f("sigma"), "drift", f("drift"), "LL", f("ll", 2), "bound", f("bound", 2), "ESSmin", f("ess_min", 0), flush=True)
