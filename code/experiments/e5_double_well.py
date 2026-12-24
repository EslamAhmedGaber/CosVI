"""Double well: drift, noise scale and Hurst index from 48 short series, 0 < H < 1.
usage: e5_double_well.py KIND STEPS S Hs seeds LAW MODE TAG [device]
KIND elbo | iwae | laplace;  LAW exact | published | rescaled | tuned (noise law used for training);  MODE fix | learn | both.
Held-out scores `ll` use the exact law with the fitted Hurst index; `ll_own` uses the law of the training."""
from common import *
from cosvi import lift
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
kind, steps, S = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
Hs, seeds, law, mode, tag = [float(v) for v in sys.argv[4].split(",")], [int(v) for v in sys.argv[5].split(",")], *sys.argv[6:9]
dev = torch.device(sys.argv[9] if len(sys.argv) > 9 else "cuda")
T, s, N = data.DW["T"], data.DW["s"], 80
combos = [(H, q, L) for L in {"fix": [False], "learn": [True], "both": [False, True]}[mode] for H in Hs for q in seeds]; G = len(combos)
D = {(H, q): data.double_well(H, q) for H, q, _ in combos}
Y, Ye = (tens(np.stack([D[H, q][j] for H, q, _ in combos]), dev) for j in (0, 1))
torch.manual_seed(0)
mod = tr.Model(G, 1, [0.5 if L else H for H, q, L in combos]).to(dev)
cov = None if law == "exact" else tens(np.stack([lift.training_cov(H, T, N, law) for H, _, _ in combos]), dev)
t0 = time.time(); hist, X = tr.train(mod, Y, s, T, N, steps=steps, kind=kind, S=S, learn_H=torch.tensor([c[2] for c in combos], device=dev), cov=cov); t1 = time.time()
peak = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else None
ll, ess, lb, it = score(mod, Ye, s, T, N); own = ll if cov is None else score(mod, Ye, s, T, N, cov=cov)[0]
dr = drift_rmse_1d(mod.net, [D[H, q][2] for H, q, _ in combos], dev)
xg = np.linspace(-1.5, 1.5, 61)
with torch.no_grad(): fx = mod.net(tens(xg, dev)[None, :, None].expand(G, -1, 1).contiguous())[..., 0].cpu().numpy()
H_, sg = mod.H().detach()[:, 0].cpu().numpy(), mod.sigma().detach()[:, 0].cpu().numpy()
rows = [dict(H=c[0], seed=c[1], learn_H=c[2], law=law, H_hat=H_[i], sigma=sg[i], drift=dr[i], ll=ll[i].mean(), ll_own=own[i].mean(), ll_series=ll[i], ess_min=ess[i].min(), ess_med=float(np.median(ess[i])), lb=lb[i].mean(), fit=fx[i]) for i, c in enumerate(combos)]
save(f"e5_{tag}.json", dict(kind=kind, steps=steps, S=S, N=N, train_s=t1 - t0, eval_s=time.time() - t1, peak_MiB=peak, device=str(dev), x=xg, rows=rows, hist=hist))
torch.save(mod.state_dict(), os.path.join(RES, f"e5_{tag}.pt"))
print(f"{kind} S={S} {law}: {G} models x {steps} steps in {t1-t0:.0f}s on {dev}; eval {time.time()-t1:.0f}s, {it} its")
for i in range(0, G, len(seeds)):
    k = slice(i, i + len(seeds)); c = combos[i]
    print(f"{'lrn' if c[2] else 'fix'} H={c[0]:.2f} Hhat {H_[k].round(3)} sig {sg[k].round(3)} drift {dr[k].round(3)} {dr[k].mean():.3f} LL {ll[k].mean(1).round(2)} {ll[k].mean():+.2f} own {own[k].mean():+.2f} lb {lb[k].mean():+.2f} ESSmin {ess[k].min(1).round(0)} med {np.median(ess[k]):.0f}", flush=True)
