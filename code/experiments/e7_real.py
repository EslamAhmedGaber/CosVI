"""Real series, four-fold cross-validation over windows of 50 observations: every window is held out once.
usage: e7_real.py SERIES KIND STEPS S seeds MODEL TAG [device [N]]          (run e7_linear.py SERIES first)
SERIES nile | temperature | range;  MODEL  neural : exact law with H learned, started from the best linear model with H < 1/2 and from the
best one with H > 1/2 (per fold and seed the start with the higher training evidence counts), and a Brownian twin with H = 1/2;
rescaled | tuned : the same drift under that Markovian lift in its best time unit, trained at every H of a grid (first seed only).
The drift is a linear part plus a network that starts at zero, so every model starts at an exactly fitted linear model.
Fold f holds out windows f, f + 4, ...  All folds are trained in one batch.  Data are standardised with the training windows of the fold;
scores are converted to one common unit, the standard deviation of the whole series.  Every model is scored by its own evidence."""
import copy
from common import *
from cosvi import lift, nets
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
name, kind, steps, S, seeds, model, tag = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), [int(v) for v in sys.argv[5].split(",")], sys.argv[6], sys.argv[7]
dev = torch.device(sys.argv[8] if len(sys.argv) > 8 else "cuda")
W, held, mu, sd, unit, s = cv_folds(name); M, m = W.shape; F = 4; T, N = 50.0, int(sys.argv[9]) if len(sys.argv) > 9 else 200
law = "exact" if model == "neural" else model
L = {(r["fold"], r["side"] if r["side"] != "fixed" else r["H"]): r for r in json.load(open(os.path.join(RES, f"e7_{name}_linear.json")))["rows"] if r["law"] == law}
Hs = [(True, "rough"), (True, "persistent"), (False, 0.5)] if law == "exact" else [(False, h) for h in (0.1, 0.2, 0.3, 0.4, 0.45, 0.55, 0.6, 0.7, 0.8, 0.9)]
combos = [(f, H, q) for H in Hs for q in (seeds if law == "exact" else seeds[:1]) for f in range(F)]; G = len(combos); fo = np.array([c[0] for c in combos])
L0 = [L[f, H[1]] for f, H, _ in combos]; g0 = lambda k: tens([r[k] for r in L0], dev)
Y = tens(((W[None] - mu[:, None, None]) / sd[:, None, None])[fo][..., None], dev); out = tens(held[fo], dev)
cov = None
if law != "exact":
    C = {H: lift.training_cov(H[1], T, N, model) for H in Hs}; cov = tens(np.stack([C[H] for _, H, _ in combos]), dev)
mod = tr.Model(G, 1, [r["H"] for r in L0]).to(dev)
with torch.no_grad():
    mod.s_raw.copy_(torch.log(torch.expm1(g0("sigma")))[:, None])
    for q in sorted({c[2] for c in combos}):                             # every seed has its own initial network, shared by its folds, starts and noise laws
        torch.manual_seed(q); one = tr.Model(1, 1, [0.5])
        for a, b in zip(mod.net.parameters(), one.net.parameters()):
            for i in [i for i, c in enumerate(combos) if c[2] == q]: a[i] = b[0].to(dev)
mod.net = nets.LinearPlus(mod.net, -g0("lam")[:, None, None], g0("a")[:, None, None]).to(dev)
if dev.type == "cuda": torch.cuda.reset_peak_memory_stats()
t0 = time.time(); hist, X = tr.train(mod, Y, s, T, N, steps=steps, kind=kind, S=S, learn_H=torch.tensor([H[0] for _, H, _ in combos], device=dev), cov=cov, weight=1 - out, warm=0, anneal=0); t1 = time.time()
peak = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else None
with torch.no_grad():
    dm = copy.deepcopy(mod).double(); ll, ess = np.empty((G, M)), np.empty((G, M)); band = [None] * G; at = {F + f: [i for i, c in enumerate(combos) if c[0] == f and c[2] == seeds[0]] for f in range(F)}
    step = max(1, 160 // G)                                              # windows per batch, to stay below 6 GB
    for a in range(0, M, step):
        post = po.fit(dm.net, dm.sigma(), dm.H(), Y[:, a:a + step].double(), s, T / N, N, cov=None if cov is None else cov.double())[0]
        ll[:, a:a + step], ess[:, a:a + step] = (v.cpu().numpy() for v in po.evidence(post, K=256, chunk=32)[:2])
        for w in [w for w in at if a <= w < a + step and law == "exact"]:
            mean, sdp = (v[:, w - a, :, 0].cpu().numpy() for v in (post.mean_path(), post.sd_path()))
            for i in at[w]: band[i] = dict(window=w, mean=mean[i], sd=sdp[i], y=(W[w] - mu[fo[i]]) / sd[fo[i]])
        del post
    ll = ll - m * np.log(sd / unit)[fo][:, None]
    xg = np.linspace(-3, 3, 61); fx = mod.net(tens(xg, dev)[None, :, None].expand(G, -1, 1).contiguous())[..., 0].cpu().numpy()
H_, sg = mod.H().detach()[:, 0].cpu().numpy(), mod.sigma().detach()[:, 0].cpu().numpy()
rows = [dict(fold=f, seed=q, learn_H=H[0], start=H[1], H_init=L0[i]["H"], H=H_[i], sigma=sg[i], train=ll[i][~held[f]].mean(), windows=np.flatnonzero(held[f]), test_series=ll[i][held[f]], ess_min=ess[i][held[f]].min(), ess_med=float(np.median(ess[i][held[f]])), fit=fx[i], band=band[i]) for i, (f, H, q) in enumerate(combos)]
save(f"e7_{tag}.json", dict(series=name, model=model, kind=kind, steps=steps, S=S, N=N, T=T, s=s, unit=unit, mu=mu, sd=sd, n_windows=M, train_s=t1 - t0, peak_MiB=peak, x=xg, rows=rows))
print(f"{name} {model}: {G} models x {steps} steps on {M} windows in {t1-t0:.0f}s, eval {time.time()-t1:.0f}s, peak {peak} MiB")
for i in range(0, G, F):
    r = rows[i:i + F]; f = lambda k, n=3: np.round([v[k] for v in r], n)
    print(f"{'start' if combos[i][1][0] else 'fixed H'} {combos[i][1][1]} seed {combos[i][2]}: H {f('H')} sig {f('sigma')} train {f('train', 2)} held out {np.concatenate([v['test_series'] for v in r]).mean():.2f} ESSmin {f('ess_min', 0)} med {f('ess_med', 0)}", flush=True)
