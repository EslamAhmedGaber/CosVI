"""Every number and table of the paper and the supplement, read from ../code/results.  Fails loudly if a file or a claim is missing."""
import glob, json, math, os, re
import numpy as np
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code", "results")
rd = lambda f: json.load(open(os.path.join(RES, f), encoding="utf-8"))
rows = lambda pat: sorted((r for f in glob.glob(os.path.join(RES, pat)) for r in rd(os.path.basename(f))["rows"]), key=lambda r: r["H"])
f2, f3 = (lambda x: f"{x:.2f}".replace("-", "$-$")), (lambda x: f"{x:.3f}".replace("-", "$-$"))
sci = lambda x: r"%s\times10^{%d}" % (f"{x / 10 ** math.floor(math.log10(x)):.1f}", math.floor(math.log10(x)))
sig3 = lambda x: "--" if x is None else f"{x:.3g}" if x < 1000 else f"{x:.0f}"
ms = lambda a, n=2: f"{np.mean(a):.{n}f}".replace("-", "$-$") + r"\,(" + f"{np.std(a, ddof=1):.{n}f}" + ")"


def table(cap, lab, spec, head, body, note=None, wide=False, size=r"\footnotesize", sep=4):
    e = "widetable" if wide else "table"; o = "" if wide else r"\centering"
    return (rf"\begin{{{e}}}[!tbp]{o}" + "\n" + rf"\caption{{{cap}}}\label{{{lab}}}" + "\n" + rf"{size}\setlength{{\tabcolsep}}{{{sep}pt}}\begin{{tabular}}{{@{{}}{spec}@{{}}}}\toprule" + "\n"
            + head + r"\\\midrule" + "\n" + "\n".join(body) + "\n" + r"\bottomrule\end{tabular}" + ("\n" + r"\par\smallskip\parbox{\linewidth}{\footnotesize " + note + "}" if note else "") + "\n" + rf"\end{{{e}}}")


def theory(N):
    E = {h: rd(f"e3_separation_{h}.json")["rows"] for h in ("0.25", "0.75")}
    at = lambda r, k: r[k][r["J"].index(64)]
    for h in E:
        assert [r["N"] for r in E[h]][0] == 80 and E[h][-1]["N"] == 2560
        assert all(at(r, "block") <= at(r, "bound") * (1 + 1e-9) for r in E[h])
    a, b, c, d = E["0.75"][0], E["0.75"][-1], E["0.25"][0], E["0.25"][-1]
    assert max(at(r, "cos") for r in E["0.75"]) - min(at(r, "cos") for r in E["0.75"]) < .05
    N.update(sep_grid_a=f"{a['grid']:.0f}", sep_grid_b=f"{b['grid']:.0f}", sep_cos=f"{at(b, 'cos'):.1f}", sep_block=f"{at(b, 'block'):.1f}", sep_cos_r_a=f"{at(c, 'cos'):.0f}", sep_cos_r_b=f"{at(d, 'cos'):.0f}",
             sep_block_r_a=f"{at(c, 'block'):.0f}", sep_block_r_b=f"{at(d, 'block'):.0f}", sep_grid_r_b=f"{d['grid']:.0f}")
    B = rows("e4_bias_*.json")
    low = [r["H"] for r in B if r["grid"][0] < .02]; mid = [r for r in B if .2 < r["H"] <= .5]
    assert low == [r["H"] for r in B if r["H"] <= max(low)] and all(r[k][0] < .02 for r in B if r["H"] == .15 for k in ("cosine", "block"))
    assert max(abs(r["exact"][0] - r["H"]) for r in B) < 1e-3
    v = [r[k][0] for r in mid for k in ("cosine", "block")]
    N.update(bias_grid_upto=f"{max(low):g}", bias_cos_from=f"{mid[0]['H']:g}", bias_cos_to=f"{mid[-1]['H']:g}", bias_cos_lo=f"{min(v):.2f}", bias_cos_hi=f"{max(v):.2f}")
    N["tab_bias"] = table(r"Limiting estimates $(H^*,\sigma^*)$ of each posterior family, true $\sigma=0.5$.", "t:bias", "lcccc", r"true $H$ & full & cosine, block & cosine, diagonal & grid, diagonal",
                          [" & ".join([f"{r['H']:g}"] + [f"$({r[k][0]:.3f},\\,{r[k][1]:.3f})$" for k in ("exact", "block", "cosine", "grid")]) + r"\\" for r in B], r"$J=16$ cosine coordinates. The search range for $H$ is $[0.01,0.99]$.")
    O = rows("e2_order_*.json"); N["order"] = {(r["H"], r["scheme"]): r["order"] for r in O}
    for r in O:
        if r["scheme"] == "trapezoid": assert abs(r["order"] - r["H"] - .5) < .05, r["H"]
    N["ord_dev"] = f"{max(abs(r['order'] - r['H'] - .5) for r in O if r['scheme'] == 'trapezoid'):.2f}"; N["ord_rk_15"] = f"{N['order'][.15, 'rk4']:.2f}"; N["ord_tr_15"] = f"{N['order'][.15, 'trapezoid']:.2f}"
    L = rd("e1_law.json")["rows"]
    N["map_err"] = "$" + sci(max(r[k] for r in L for k in ("map_err_80", "map_err_1600", "map_err_4096"))) + "$"; N["map_err"] = N["map_err"].strip("$")
    N["res_cond_lo"], N["res_cond_hi"] = f"{L[0]['resid_cond']:.1f}", f"{L[-1]['resid_cond']:.0f}"
    assert L[0]["H"] == .05 and L[-1]["H"] == .95
    q = lambda r, k: sig3(r.get(k))
    N["tab_law"] = table(r"Distance between Markovian lifts and the exact noise law.", "t:law", "lccccccc", r"& \multicolumn{3}{c}{$T=5$, $N=80$} & \multicolumn{2}{c}{$T=50$, $N=200$} & residual & circulant\\ $H$ & published & rescaled & tuned & rescaled & tuned & cond.\ number & min.\ eigenvalue",
                         [" & ".join([f"{r['H']:g}", q(r, "kl_published"), q(r, "kl_rescaled"), q(r, "kl_tuned"), q(r, "kl_rescaled_long"), q(r, "kl_tuned_long"), sig3(r["resid_cond"]), "$" + sci(r["circ_min_80"]) + "$"]) + r"\\" for r in L],
                         r"Columns 2--6: Kullback--Leibler divergence (nats) of the law of one noise path. Rescaled and tuned lifts use the best of five time units. Residual: condition number of $R$ for $J=16$. Circulant: smallest relative to largest eigenvalue. No lift is needed at $H=0.5$.")
    N["law"] = {r["H"]: r for r in L}


def check(N):
    R = rd("e9_evidence_check.json")["rows"]; one, sev = ([r for r in R if r["case"] == c] for c in ("one well", "several wells"))
    for r in one:
        se = math.sqrt(r["sim_se"] ** 2 + np.mean([1 / e for e in r["ess"]]) / len(r["ess"]))
        assert abs(np.mean(r["corrected"]) - r["sim"]) < 3 * se, r["H"]
    assert all(min(r["corrected"]) < r["sim"] and max(r["ess"]) < 200 for r in sev)
    N.update(chk_ess_low=f"{min(e for r in one for e in r['ess']):.0f}", chk_fail=f"{max(r['sim'] - min(r['corrected']) for r in sev):.1f}", chk_ess_fail=f"{max(e for r in sev for e in r['ess']):.0f}")
    worst = min(one, key=lambda r: min(r["ess"])); N["chk_ess_typ"] = f"{np.median(worst['ess']):.0f}"; assert np.median(worst["ess"]) > 2 * min(worst["ess"]) and max(worst["corrected"]) - min(worst["corrected"]) < .05
    N["tab_check"] = table(r"Log evidence of one series: corrected value against simulation from the prior.", "t:check", "llccccc", r"drift & $H$ & simulation & corrected & ESS & bound & linearised",
                           [" & ".join([r["case"], f"{r['H']:g}", f"${r['sim']:.3f}\\pm{r['sim_se']:.3f}$", f"${min(r['corrected']):.3f}$ to ${max(r['corrected']):.3f}$", f"{min(r['ess']):.0f}--{max(r['ess']):.0f}", f"${r['bound']:.3f}$", f"${r['linearised']:.3f}$"]) + r"\\" for r in R],
                           r"Corrected value and ESS: range over five repetitions with $20{,}000$ samples. Simulation: $2\times10^6$ prior paths, $\pm$ one standard error.")


def supp_refs(N):
    """numbers of the supplement's tables, from their order in supp.tex, for references in the main text"""
    s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "supp.tex"), encoding="utf-8").read()
    for i, k in enumerate(re.findall(r"<<(tab_\w+)>>", s), 1): N["s:" + k[4:]] = f"S.{i}"


def build():
    N = {}
    supp_refs(N)
    theory(N); check(N)
    from paper_numbers_learning import learning, STEPS
    if os.environ.get("COSVI_DRAFT"):                                  # unfinished draft: print ?? for results that do not exist yet
        for f in STEPS:
            try: f(N)
            except (FileNotFoundError, KeyError) as e: print("draft,", f.__name__, "missing:", getattr(e, "filename", None) or e)
    else:
        learning(N)
    return N


if __name__ == "__main__":
    n = build()
    print({k: v for k, v in n.items() if isinstance(v, str) and len(v) < 60}); print(n["tab_law"]); print(n["tab_check"])
