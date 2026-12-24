"""Damped Duffing oscillator, two noise channels.  usage: e6_duffing.py KIND STEPS S Hs seeds tag [device] [LAW]
LAW exact (H fixed and learned) | published | rescaled | tuned (H fixed).  `ll`: exact law; `ll_own`: law of the training."""
from common import *
from cosvi import lift
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
kind, steps, S = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
Hs, seeds, tag = [float(v) for v in sys.argv[4].split(",")], [int(v) for v in sys.argv[5].split(",")], sys.argv[6]
dev = torch.device(sys.argv[7] if len(sys.argv) > 7 else "cuda"); law = sys.argv[8] if len(sys.argv) > 8 else "exact"; two = 2 if law == "exact" else 1
T, s, N = data.DUFF["T"], data.DUFF["s"], 80
combos = [(H, q) for H in Hs for q in seeds]; n = len(combos); D = [data.duffing(*c) for c in combos]
Y, Ye = tens(np.stack([d[0] for d in D] * two), dev), tens(np.stack([d[1] for d in D] * two), dev)
torch.manual_seed(0)
mod = tr.Model(two * n, 2, [c[0] for c in combos] + [0.5] * (two - 1) * n).to(dev)
learn = torch.tensor([False] * n + [True] * (two - 1) * n, device=dev)
cov = None if law == "exact" else tens(np.stack([lift.training_cov(H, T, N, law) for H, _ in combos]), dev)
t0 = time.time(); hist, X = tr.train(mod, Y, s, T, N, steps=steps, kind=kind, S=S, learn_H=learn, cov=cov); t1 = time.time()
ll, ess, lb, it = score(mod, Ye, s, T, N, K=256); own = ll if cov is None else score(mod, Ye, s, T, N, K=256, cov=cov)[0]
xs = np.linspace(-2, 2, 41); XX, YY = np.meshgrid(xs, xs); P = np.stack([XX.ravel(), YY.ravel()], -1)
with torch.no_grad():
    Ff = mod.net(tens(P, dev)[None].expand(two * n, -1, -1).contiguous()).cpu().numpy()
dr = []
for g in range(two * n):
    h2 = np.histogram2d(*D[g % n][2].T, bins=41, range=[[-2.05, 2.05]] * 2)[0].T.ravel(); w = h2 / h2.sum()
    dr.append(float(np.sqrt((((Ff[g] - data.duffing_drift(P)) ** 2).sum(-1) * w).sum())))
dr = np.array(dr); H, sg = mod.H().detach()[:, 0].cpu().numpy(), mod.sigma().detach().cpu().numpy()
rows = [dict(H=combos[i % n][0], seed=combos[i % n][1], learn_H=i >= n, H_hat=H[i], sigma=sg[i], drift=dr[i], ll=ll[i].mean(), ll_own=own[i].mean(), ess_min=ess[i].min(), ess_med=float(np.median(ess[i])), lb=lb[i].mean()) for i in range(two * n)]
save(f"e6_{tag}.json", dict(kind=kind, law=law, steps=steps, S=S, N=N, train_s=t1 - t0, device=str(dev), rows=rows, hist=hist))
torch.save(mod.state_dict(), os.path.join(RES, f"e6_{tag}.pt"))
print(f"{kind} S={S} {law}: {two*n} models x {steps} steps in {t1-t0:.0f}s; eval {time.time()-t1:.0f}s, {it} its")
for a, nm in ((0, "fix"), (n, "lrn"))[:two]:
    for i, h in enumerate(Hs):
        k = slice(a + len(seeds) * i, a + len(seeds) * (i + 1))
        print(f"{nm} H={h:.2f} Hhat {H[k].round(3)} sig {sg[k].mean(0).round(3)} drift {dr[k].round(3)} {dr[k].mean():.3f} LL {ll[k].mean(1).round(2)} {ll[k].mean():+.2f} own {own[k].mean():+.2f} lb {lb[k].mean():+.2f} ESSmin {ess[k].min(1).round(0)} med {np.median(ess[k]):.0f}", flush=True)
