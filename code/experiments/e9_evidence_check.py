"""Corrected evidence against plain simulation from the prior, one series, known drift.  CPU, under a minute.
Cases: one well with m = 2 observations (the posterior has one mode), and a drift with several wells and few observations,
where the Gaussian q misses modes: the effective sample size (ESS) must flag it."""
from common import *
from cosvi import nets
torch.set_default_dtype(torch.float64); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
CASES = {"one well": dict(a=1.5, b=1.0, sig=0.8, T=2.0, N=16, s=0.4, y=[0.7, -0.3], Hs=[0.2, 0.5, 0.8]),
         "several wells": dict(a=2.0, b=2.0, sig=0.8, T=5.0, N=40, s=0.3, y=[1.0, -0.9, -1.1, 0.8, 1.2], Hs=[0.15, 0.75])}
K, n, rows = 20000, 2000000, []
for name, c in CASES.items():
    f = lambda x: c["a"] * torch.sin(c["b"] * x) - x; df = lambda x: c["a"] * c["b"] * torch.cos(c["b"] * x) - 1
    net = nets.Analytic(f, lambda x: df(x)[..., None]); h, m = c["T"] / c["N"], len(c["y"]); y = torch.tensor(c["y"])[None, None, :, None]; per = c["N"] // m
    assert h / 2 * (c["a"] * c["b"] - 1) < 1                             # assumption of the identity
    for H in c["Hs"]:
        torch.manual_seed(0); Ht, sg = torch.tensor([[H]]), torch.tensor([[c["sig"]]])
        p, it = po.fit(net, sg, Ht, y, c["s"], h, c["N"]); reps = [po.evidence(p, K=K, chunk=2000) for _ in range(5)]
        L = []; lam = fgn.spectrum(torch.tensor(H), c["N"], h)
        for _ in range(n // 100000):
            v = fgn.sample(lam, torch.randn(100000, 2 * c["N"])); x = torch.randn(100000); l = torch.zeros(100000)
            for k in range(c["N"]):
                r = x + h / 2 * f(x) + c["sig"] * v[:, k]; z = r
                for _ in range(12): z = z - (z - r - h / 2 * f(z)) / (1 - h / 2 * df(z))
                x = z
                if (k + 1) % per == 0: l += -0.5 * ((c["y"][(k + 1) // per - 1] - x) / c["s"]) ** 2 - 0.5 * math.log(2 * math.pi * c["s"] ** 2)
            L.append(l)
        res = float((z - r - h / 2 * f(z)).abs().max()); w = torch.cat(L).exp()
        rows.append(dict(case=name, H=H, m=m, sim=float(w.mean().log()), sim_se=float(w.std() / w.mean() / n ** 0.5), corrected=[float(q[0]) for q in reps], ess=[float(q[1]) for q in reps],
                         bound=float(reps[0][2]), linearised=float(p.log_evidence_lin()), its=it, newton_residual=res))
        q = rows[-1]; print(f"{name}, H={H}: simulation {q['sim']:.4f} +- {q['sim_se']:.4f}; corrected {np.round(q['corrected'], 4)}, ESS {np.round(q['ess'], 0)} of {K}; bound {q['bound']:.4f}; linearised {q['linearised']:.4f}; residual {res:.0e}", flush=True)
save("e9_evidence_check.json", dict(K=K, n=n, cases=CASES, rows=rows))
