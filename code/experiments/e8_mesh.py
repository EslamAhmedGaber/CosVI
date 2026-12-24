"""Refining the solver grid with the drift known (double well): evidence, bound gap, effective sample size, time, memory."""
from common import *
from cosvi import nets
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
dev = torch.device(sys.argv[1]); Hs = [float(v) for v in sys.argv[2].split(",")]; Ns = [int(v) for v in sys.argv[3].split(",")]
net = nets.Analytic(lambda x: x - x ** 3, lambda x: (1 - 3 * x * x)[..., None]); rows = []
for H in Hs:
    y = torch.as_tensor(data.double_well(H, 0)[1][None], dtype=torch.float64, device=dev)
    for N in Ns:
        torch.manual_seed(0); sig, h_ = torch.full((1, 1), 0.5, dtype=torch.float64, device=dev), torch.full((1, 1), H, dtype=torch.float64, device=dev)
        p = q = hh = None                                                   # free the previous grid before the peak is reset
        if dev.type == "cuda": torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        p, it = po.fit(net, sig, h_, y, 0.05, 5.0 / N, N); ll, ess, lb = po.evidence(p, K=512, chunk=32)
        hh = h_.clone().requires_grad_(); t = []
        for r in range(4):
            if dev.type == "cuda": torch.cuda.synchronize()
            t0 = time.time(); q = po.Posterior(net, sig, hh, y, 0.05, p.X, 5.0 / N); tr.objective(q, "elbo", 2).sum().backward()
            if dev.type == "cuda": torch.cuda.synchronize()
            t.append(time.time() - t0)
        rows.append(dict(H=H, N=N, ll=ll.mean().item(), se=float(((512 / ess - 1).clamp_min(0) / 512).sum().sqrt() / 16), gap=(ll - lb).mean().item(), ess_min=ess.min().item(), ess_med=ess.median().item(), its=it, step_s=min(t[1:]), peak_MiB=torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else None))
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
save(f"e8_mesh_{sys.argv[4]}.json", dict(device=str(dev), M=16, m=20, rows=rows))
