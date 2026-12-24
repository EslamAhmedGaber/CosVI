"""Strong error at the grid points of the trapezoidal scheme with exact increments (reference: 2^14 steps of the same noise),
and of the classical Runge-Kutta scheme driven by the piecewise-linear path."""
from common import *
T, M, NF, Ns = 1.0, 2000, 2 ** 14, [16, 32, 64, 128, 256, 512]
f = lambda x: 1.5 * np.sin(2 * x) - x / np.sqrt(1 + x * x)
df = lambda x: 3 * np.cos(2 * x) - (1 + x * x) ** -1.5
def trap(d, h, x):
    for n in range(d.shape[0]):
        r = x + 0.5 * h * f(x) + d[n]; z = r + 0.5 * h * f(x)
        for _ in range(6):
            z = z - (z - r - 0.5 * h * f(z)) / (1 - 0.5 * h * df(z))
        x = z
    return x
def rk4(d, h, x):
    for n in range(d.shape[0]):
        r = d[n] / h; k1 = f(x) + r; k2 = f(x + h / 2 * k1) + r; k3 = f(x + h / 2 * k2) + r; k4 = f(x + h * k3) + r
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x
Hs = [float(v) for v in sys.argv[1].split(",")]; rows = []
for H in Hs:
    rng = np.random.default_rng(int(1000 * H)); d = data.fgn(NF, H, M, rng).T * (T / NF) ** H; x0 = rng.standard_normal(M); ref = trap(d, T / NF, x0)
    for name, s in (("trapezoid", trap), ("rk4", rk4)):
        e2 = [np.mean((s(d.reshape(n, NF // n, M).sum(1), T / n, x0) - ref) ** 2) for n in Ns]; err = np.sqrt(e2)
        p = -np.polyfit(np.log(Ns), np.log(err), 1)[0]
        rows.append(dict(H=H, scheme=name, N=Ns, err=err, order=p)); print(H, name, err, f"order {p:.3f}", flush=True)
save(f"e2_order_{sys.argv[1]}.json", dict(T=T, paths=M, reference_steps=NF, rows=rows))
