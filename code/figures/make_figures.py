"""Rebuild the data figures of the paper from results/.   usage: python make_figures.py <outdir> [name ...]
Every number drawn is read from a result file. The published layout uses the authors' library sps; without it plainstyle.py draws the same data."""
import glob, json, os, sys
import numpy as np
try:
    from sps import StudioFigure, annotate, TOKENS as T                # layout library of the authors, not distributed
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from plainstyle import StudioFigure, annotate, TOKENS as T         # same data and colours, plain matplotlib
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
BLUE, ORANGE, GREEN, PURPLE, SKY, RED, GREY, INK = (T.stroke(c) for c in ("blue", "orange", "green", "purple", "sky", "vermillion", "neutral", "ink"))
LW = T.line("normal") * 1.5
DASH = {"solid": "-", "dash": (0, (5, 1.6)), "dashdot": (0, (5, 1.4, 1, 1.4)), "dot": (0, (1.2, 1.1))}


def rd(f):
    return json.load(open(os.path.join(RES, f)))


def rows(pattern):
    return sorted((r for f in glob.glob(os.path.join(RES, pattern)) for r in rd(os.path.basename(f))["rows"]), key=lambda r: r["H"])


def logticks(ax, axis, ticks, labels=None):
    a = getattr(ax, axis + "axis")
    a.set_major_locator(FixedLocator(ticks)); a.set_minor_locator(NullLocator()); a.set_minor_formatter(NullFormatter())
    a.set_major_formatter(FuncFormatter(lambda v, p: (labels or [f"{t:g}" for t in ticks])[int(np.argmin(np.abs(np.array(ticks) - v)))]))


def theory():
    sf = StudioFigure(preset="elsarticle-3p", height_mm=66)
    g = sf.grid(1, 3)
    a = sf.add_ax(g[0, 0])
    R = rows("e2_order_*.json")
    for h, c, mk in ((.15, PURPLE, "v"), (.5, GREY, "P"), (.9, SKY, "X")):
        for sch, ls in (("trapezoid", "-"), ("rk4", DASH["dash"])):
            r = next(r for r in R if abs(r["H"] - h) < 1e-9 and r["scheme"] == sch)
            a.plot(r["N"], r["err"], color=c, lw=LW, ls=ls, marker=mk, ms=3, mew=0)
        r = next(r for r in R if abs(r["H"] - h) < 1e-9 and r["scheme"] == "trapezoid")
        a.annotate(f"$H={h:g}$", (r["N"][-1], r["err"][-1]), xytext=(0, -5), textcoords="offset points", ha="right", va="top", fontsize=T.fs("label"), color=T.text_colour({.15: "purple", .5: "neutral", .9: "sky"}[h]))
    a.set_xscale("log"); a.set_yscale("log")
    logticks(a, "x", [16, 64, 256]); logticks(a, "y", [1e-4, 1e-3, 1e-2, 1e-1], ["$10^{-4}$", "$10^{-3}$", "$10^{-2}$", "$10^{-1}$"])
    a.set_ylim(1e-5, .3)
    a.set_xlabel("solver steps $N$"); a.set_ylabel("strong error")
    b = sf.add_ax(g[0, 1])
    at = lambda r, k: r[k][r["J"].index(64)]                           # the same J at every N
    E = {h: rd(f"e3_separation_{h}.json")["rows"] for h in ("0.25", "0.75")}
    for h, ls in (("0.75", "-"), ("0.25", DASH["dash"])):
        N = [r["N"] for r in E[h]]
        b.plot(N, [r["grid"] for r in E[h]], color=RED, lw=LW, ls=ls, marker="o", ms=3, mew=0)
        b.plot(N, [r["haar"] for r in E[h]], color=ORANGE, lw=LW, ls=ls, marker="s", ms=3, mew=0)
        b.plot(N, [at(r, "cos") for r in E[h]], color=BLUE, lw=LW, ls=ls, marker="D", ms=3, mew=0)
        b.plot(N, [at(r, "block") for r in E[h]], color=GREEN, lw=LW, ls=ls, marker="^", ms=3, mew=0)
    b.set_xscale("log"); b.set_yscale("log")
    logticks(b, "x", [80, 320, 1280]); logticks(b, "y", [.1, 1, 10, 100, 1000])
    b.set_xlabel("solver steps $N$"); b.set_ylabel("divergence from the posterior (nats)")
    c = sf.add_ax(g[0, 2])
    B = rows("e4_bias_*.json"); h = [r["H"] for r in B]
    c.plot([0, 1], [0, 1], color=GREY, lw=LW * .6)
    for k, col, mk in (("block", GREEN, "^"), ("cosine", BLUE, "D"), ("grid", RED, "o"), ("exact", INK, "*")):
        c.plot(h, [r[k][0] for r in B], color=col, lw=LW if k != "exact" else 0, marker=mk, ms=3.6 if k != "exact" else 6, mew=0)
    c.set_xlim(.08, .97); c.set_ylim(-.03, 1)
    c.set_xlabel("true $H$"); c.set_ylabel("limit of the estimate of $H$")
    sf.letters()
    L = lambda col, mk, ls="-", lw=LW: Line2D([], [], color=col, lw=lw, ls=ls, marker=mk, ms=3.4, mew=0)
    sf.add_key([Line2D([], [], color=INK, lw=0, marker="*", ms=6, mew=0), L(GREEN, "^"), L(BLUE, "D"), L(ORANGE, "s"), L(RED, "o"), L(INK, None), L(INK, None, DASH["dash"])],
               ["full posterior", "cosine, block", "cosine, diagonal", "rotated, diagonal", "grid, diagonal", "a: trapezoid; b: $H=0.75$", "a: Runge-Kutta; b: $H=0.25$"], where="bottom")
    return sf


def synthetic():
    sf = StudioFigure(preset="elsarticle-3p", height_mm=66); g = sf.grid(1, 3)
    F, Lr = rd("e5_exact_fix.json"), rd("e5_exact_learn.json")["rows"]; D = rd("e6_exact.json")["rows"]
    a = sf.add_ax(g[0, 0]); a.plot([0, 1], [0, 1], color=GREY, lw=LW * .6)
    for R, c, mk, dx in ((Lr, BLUE, "o", -.012), ([r for r in D if r["learn_H"]], ORANGE, "s", .012)):
        a.plot([r["H"] + dx for r in R], [r["H_hat"] for r in R], color=c, lw=0, marker=mk, ms=3, mew=0)
    a.set_xlim(.08, .97); a.set_ylim(.08, .97); a.set_xlabel("true $H$"); a.set_ylabel(r"learned $\hat{H}$")
    b = sf.add_ax(g[0, 1]); b.axhline(.5, color=GREY, lw=LW * .6)
    for tag, base, ls in (("e5_lift_", F["rows"], "-"), ("e6_", [r for r in D if not r["learn_H"]], DASH["dash"])):
        for law, c, mk, dx in (("rescaled", RED, "s", 0), ("tuned", GREEN, "^", .008), ("exact", BLUE, "o", -.008)):
            Q = base if law == "exact" else rd(f"{tag}{law}.json")["rows"]; H = sorted({r["H"] for r in Q}); V = [[np.mean(r["sigma"]) for r in Q if r["H"] == h] for h in H]
            b.errorbar(np.array(H) + dx, [np.mean(v) for v in V], yerr=[np.std(v, ddof=1) for v in V], color=c, lw=LW, ls=ls, marker=mk, ms=3, mew=0, elinewidth=LW * .6)
    b.set_xlim(.08, .97); logticks(b, "y", [.5, .55, .6, .65], ["0.50", "0.55", "0.60", "0.65"]); b.set_xlabel("true $H$"); b.set_ylabel(r"estimate of $\sigma$ (true value 0.5)")
    c = sf.add_ax(g[0, 2]); x = np.array(F["x"]); h = .9
    c.plot(x, x - x ** 3, color=GREY, lw=LW * 2.4)
    for R, col, ls in ((F["rows"], BLUE, "-"), (rd("e5_lift_rescaled.json")["rows"], RED, DASH["dash"]), (rd("e5_lift_tuned.json")["rows"], GREEN, DASH["dashdot"])):
        f = np.array([r["fit"] for r in R if r["H"] == h]); assert len(f) == 5; c.plot(x, f.mean(0), color=col, lw=LW, ls=ls)
    c.set_xlim(-1.5, 1.5); c.set_xlabel("$x$"); c.set_ylabel("drift at $H=0.9$")
    sf.letters(); L = lambda col, mk, ls="-", lw=LW, al=1: Line2D([], [], color=col, lw=lw, ls=ls, marker=mk, ms=3.4, mew=0, alpha=al)
    sf.add_key([L(BLUE, "o", lw=0), L(ORANGE, "s", lw=0), L(INK, None), L(INK, None, DASH["dash"]), L(BLUE, "o"), L(RED, "s"), L(GREEN, "^"), L(GREY, None, lw=LW * 2.4)],
               ["a: double well", "a: Duffing", "b: double well", "b: Duffing", "exact law", "rescaled lift", "tuned lift", "c: true drift"], where="bottom")
    return sf


def real():
    sf = StudioFigure(preset="elsarticle-3p", height_mm=66); g = sf.grid(1, 3)
    S = (("nile", BLUE, "-", "o"), ("temperature", ORANGE, DASH["dash"], "s"), ("range", GREEN, DASH["dashdot"], "^"))
    a = sf.add_ax(g[0, 0])
    for k, c, ls, mk in S:
        R = rd(f"e12_profile_{k}_800.json"); h, v = np.array([r["H"] for r in R["rows"]]), np.array([r["evidence"] for r in R["rows"]])
        a.plot(h, v - v.max(), color=c, lw=LW, ls=ls); i = int(np.argmax(v)); a.plot(h[i], 0, color=c, marker=mk, ms=4.2, mew=0)
    a.set_xlim(0, 1); a.set_ylim(-2.7, .15); a.set_xlabel("$H$"); a.set_ylabel("evidence minus maximum (nats)")
    R = rd("e7_nile_neural.json")["rows"]
    r = max((r for r in R if r["fold"] == 0 and r["seed"] == 0 and r["learn_H"]), key=lambda r: r["train"]); q = r["band"]
    b = sf.add_ax(g[0, 1]); m, s = np.array(q["mean"]), np.array(q["sd"]); tt = np.arange(len(m)) * .25
    b.fill_between(tt, m - 1.96 * s, m + 1.96 * s, color=BLUE, alpha=.25, lw=0); b.plot(tt, m, color=BLUE, lw=LW * .8)
    b.plot(np.arange(1, 51), q["y"], color=INK, lw=0, marker="o", ms=1.9, mew=0)
    b.set_xlim(0, 25); b.set_ylim(-2.4, 2.2); b.set_xlabel("year in a held-out Nile window"); b.set_ylabel("standardised level")
    c = sf.add_ax(g[0, 2])
    x = np.linspace(-3, 3, 61); c.plot(x, -x, color=GREY, lw=LW * 2.4)
    for k, col, ls, mk in S:                                             # drift in units of the reversion rate of the linear model it started from
        D = rd(f"e7_{k}_neural.json"); lin = {(r["fold"], r["side"]): r["lam"] for r in rd(f"e7_{k}_linear.json")["rows"] if r["law"] == "exact"}
        best = [r for r in D["rows"] if r["learn_H"] and r["start"] == "persistent"]; assert len(best) == 12
        c.plot(x, np.median([np.array(r["fit"]) / lin[r["fold"], r["start"]] for r in best], 0), color=col, lw=LW, ls=ls)
    c.set_xlim(-2.5, 2.5); c.set_ylim(-3.6, 3.6); c.set_xlabel("$x$ (standardised)"); c.set_ylabel("fitted drift / reversion rate")
    sf.letters(); L = lambda col, mk, ls="-", lw=LW: Line2D([], [], color=col, lw=lw, ls=ls, marker=mk, ms=3.4, mew=0)
    sf.add_key([L(BLUE, "o"), L(ORANGE, "s", DASH["dash"]), L(GREEN, "^", DASH["dashdot"]), L(INK, "o", lw=0), L(GREY, None, lw=LW * 2.4)], ["Nile minima", "temperature", "S&P 500 range", "b: observations", "c: linear drift"], where="bottom")
    return sf


FIGS = dict(fig2_theory=theory, fig3_synthetic=synthetic, fig4_real=real)

if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    for n in sys.argv[2:] or FIGS:
        r = FIGS[n]().save_and_verify(out, n)
        print(n, r if not isinstance(r, dict) else {k: r[k] for k in list(r)[:12]})
