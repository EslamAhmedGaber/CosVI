"""Exact log evidence of the real series as a function of H for a linear drift f(x) = a - lam x (all windows; a, lam, sigma maximised at every H).
The evidence is Gaussian and has no Monte Carlo error; every window has the same covariance matrix.   usage: e12_profile.py SERIES [N [FACTOR]]   (FACTOR multiplies the assumed observation noise s)"""
from common import *
from cosvi import linear
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2))); torch.set_default_dtype(torch.float64)
name = sys.argv[1]; W = data.windows(data.real_series(name, os.path.join(HERE, "..", "data"))); unit = W.std(); y = (W - W.mean()) / unit
m = 50; N = int(sys.argv[2]) if len(sys.argv) > 2 else 200; h = m / N; c = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0; s = c * (0.29 / unit if name == "range" else 0.1)


rows = []
for H in (.03, .05, .08, .1, .125, .15, .175, .2, .25, .3, .35, .4, .45, .5, .55, .6, .65, .7, .75, .8, .85, .9, .95, .97, .98, .99):
    b = linear.fit(y, s, h, N, H=H); rows.append(dict(H=H, evidence=b["evidence"], reversion=b["lam"], sigma=b["sigma"]))
save(f"e12_profile_{name}_{N}{"" if c == 1 else f"_x{c:g}"}.json", dict(series=name, N=N, s=s, factor=c, n_windows=len(W), rows=rows))
print(name, len(W), "windows; H, evidence, reversion, sigma:", *[f"{r['H']:g} {r['evidence']:.3f} {r['reversion']:.3g} {r['sigma']:.3g}" for r in rows], sep="\n  ")
