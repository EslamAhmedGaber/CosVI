"""Numbers and tables of the learning experiments (double well, Duffing, real series, grid refinement)."""
import json, math, os, re
import numpy as np
from paper_numbers import rd, table, ms, f2, f3, RES
LAWS = ("published", "rescaled", "tuned")
NAME = {"exact": "exact", "published": "published lift", "rescaled": "rescaled lift", "tuned": "tuned lift"}


def pick(R, H, learn=False): return sorted((r for r in R if abs(r["H"] - H) < 1e-9 and r["learn_H"] == learn), key=lambda r: r["seed"])


def nz(v):
    """two decimals without a negative zero"""
    return re.sub(r"^-(0\.0+)$", r"\1", f"{v:.2f}")


def paired(a, b):
    d = np.array(a) - np.array(b)
    return d.mean(), d.std(ddof=1) / len(d) ** .5


def own(r): return r.get("ll_own", r["ll"])


def synthetic(N):
    fix, lrn = rd("e5_exact_fix.json")["rows"], rd("e5_exact_learn.json")["rows"]
    W = {l: rd(f"e5_lift_{l}.json")["rows"] for l in LAWS}
    dE = rd("e6_exact.json")["rows"]; D = {l: rd(f"e6_{l}.json")["rows"] for l in LAWS}
    prob = [("double well", fix, lrn, W), ("Duffing", [r for r in dE if not r["learn_H"]], [r for r in dE if r["learn_H"]], D)]
    main, full, evid, S = [], [], [], {}
    for nm, F, L, Q in prob:
        Hs = sorted({r["H"] for r in F})
        for i, H in enumerate(Hs):
            e, l = pick(F, H), pick(L, H, True); assert len(e) == len(l) == 5, (nm, H, len(e), len(l))
            q = {k: pick(Q[k], H) for k in LAWS}; d = dict(Hhat=[r["H_hat"] for r in l], learn=[r["drift"] for r in l], exact=[r["drift"] for r in e], ll=[r["ll"] for r in e], ll_learn=[r["ll"] for r in l], ess=min(r["ess_min"] for r in e + l), ess_med=min(r["ess_med"] for r in e + l), s_learn=[np.mean(r["sigma"]) for r in l], s_exact=[np.mean(r["sigma"]) for r in e])
            for k in LAWS:
                if q[k]:
                    assert len(q[k]) == 5; d[k] = [r["drift"] for r in q[k]]; d["s_" + k] = [np.mean(r["sigma"]) for r in q[k]]; d["g_" + k] = paired([r["ll"] for r in e], [own(r) for r in q[k]]); d["x_" + k] = paired([r["ll"] for r in e], [r["ll"] for r in q[k]])
            S[nm, H] = d; g = lambda k: f"${nz(d['g_' + k][0])}\\pm{d['g_' + k][1]:.2f}$" if "g_" + k in d else "--"; dr = lambda k: f"{np.mean(d[k]):.3f}" if k in d else "--"; sg = lambda k: f"{np.mean(d['s_' + k]):.2f}" if "s_" + k in d else "--"
            main.append(" & ".join([nm if i == 0 else "", f"{H:g}", ms(d["Hhat"]), dr("learn"), dr("exact"), dr("rescaled"), dr("tuned"), sg("exact"), sg("rescaled"), sg("tuned"), g("rescaled"), g("tuned")]) + r"\\" + (r"\midrule" if nm == "double well" and i == len(Hs) - 1 else ""))
            x = lambda k: f"${nz(d['x_' + k][0])}\\pm{d['x_' + k][1]:.2f}$" if "x_" + k in d else "--"
            full.append(" & ".join([nm if i == 0 else "", f"{H:g}", ms(d["exact"], 3), ms(d["learn"], 3)] + [ms(d[k], 3) if k in d else "--" for k in LAWS]) + r"\\" + (r"\midrule" if nm == "double well" and i == len(Hs) - 1 else ""))
            evid.append(" & ".join([nm if i == 0 else "", f"{H:g}", f2(np.mean(d["ll"])), f2(np.mean(d["ll_learn"])), x("published"), x("rescaled"), x("tuned"), f"{d['ess']:.0f}", f"{d['ess_med']:.0f}"]) + full[-1][full[-1].index(r"\\"):])
    N["syn"] = S
    N["tab_synthetic"] = table(r"Synthetic data: estimates of $H$, the drift and $\sigma$, and the gain in held-out log evidence of the exact law over each lift.", "tab:synthetic", "lccccccccccc",
        r"& & & \multicolumn{4}{c}{drift error} & \multicolumn{3}{c}{$\hat\sigma$ (true value $0.5$)} & \multicolumn{2}{c}{gain over lift (nats)}\\ \cmidrule(lr){4-7}\cmidrule(lr){8-10}\cmidrule(l){11-12} data & $H$ & $\hat H$ & exact, $\hat H$ & exact & rescaled & tuned & exact & rescaled & tuned & rescaled & tuned", main,
        r"Means over five data sets, (standard deviation) or $\pm$ standard error of paired differences. Only the columns $\hat H$ and ``exact, $\hat H$'' learn $H$; all others use the true $H$. Each model is scored under its own noise law, per series.", wide=True, sep=3.2)
    N["tab_dw_full"] = table(r"Synthetic data: drift error under every noise law.", "t:syn", "lcccccc", r"data & $H$ & exact, true $H$ & exact, learned $H$ & published lift & rescaled lift & tuned lift", full, r"Mean\,(standard deviation) over five data sets. The lifts use the true $H$.")
    N["tab_evidence"] = table(r"Synthetic data: held-out log evidence per series under the exact noise law.", "t:evidence", "lcccccccc", r"& & \multicolumn{2}{c}{log evidence} & \multicolumn{3}{c}{loss of a model trained under a lift} & \multicolumn{2}{c}{ESS}\\ data & $H$ & true $H$ & learned $H$ & published & rescaled & tuned & min. & median",
        evid, r"Means over five data sets, $\pm$ standard error of paired differences. Loss: drift and $\sigma$ trained under a lift, then scored with the exact noise law. ESS of the exact models over held-out series, of $512$ samples (double well) and $256$ (Duffing).")


def synthetic_claims(N):
    """numbers quoted in Section 5.2, with the statements they support checked"""
    S = N["syn"]; dw = {h: d for (n, h), d in S.items() if n == "double well"}; du = {h: d for (n, h), d in S.items() if n == "Duffing"}; m = np.mean
    dev = lambda Q: max(abs(m(d["Hhat"]) - h) for h, d in Q.items())
    assert sorted(dw) == [.15, .25, .35, .5, .6, .75, .9] and sorted(du) == [.25, .6, .75, .9] and max(m(d["Hhat"]) - h for h, d in dw.items()) == m(dw[.15]["Hhat"]) - .15 and all(m(d["Hhat"]) > h for h, d in dw.items())
    lifted = [d for d in S.values() if "tuned" in d]
    N.update(syn_dev_dw=f"{dev(dw):.3f}", syn_sd_dw=f"{max(np.std(d['Hhat'], ddof=1) for d in dw.values()):.3f}", syn_dev_du=f"{dev(du):.3f}", x_dw_90=f"{m(dw[.9]['rescaled']) / m(dw[.9]['exact']):.1f}", syn_hat_15=f"{m(dw[.15]['Hhat']):.2f}",
             syn_learn_dr=f"{max(abs(m(d['learn']) - m(d['exact'])) for d in S.values()):.3f}", syn_learn_ll=f"{max(abs(m(d['ll_learn']) - m(d['ll'])) for d in S.values()):.2f}",
             g_r_dw_75=f2(dw[.75]["g_rescaled"][0]), s_r_dw_75=f2(m(dw[.75]["s_rescaled"])), g_r_dw_90=f2(dw[.9]["g_rescaled"][0]), g_r_du_90=f2(du[.9]["g_rescaled"][0]),
             d_r_dw_90=f3(m(dw[.9]["rescaled"])), d_e_dw_90=f3(m(dw[.9]["exact"])), d_r_du_90=f3(m(du[.9]["rescaled"])), d_e_du_90=f3(m(du[.9]["exact"])),
             g_r_rough=f"{max(abs(d['g_rescaled'][0]) for (n, h), d in S.items() if h < .5):.2f}", g_t_max=f"{max(abs(d['g_tuned'][0]) for d in lifted):.2f}")
    assert m(dw[.15]["rescaled"]) < m(dw[.15]["exact"]) and abs(dw[.75]["g_rescaled"][0]) < .1 and m(dw[.75]["s_rescaled"]) > .6
    assert all(abs(m(d["s_tuned"]) - .5) < .03 for (n, h), d in S.items() if h > .2 and "tuned" in d) and m(dw[.15]["s_tuned"]) > .53


SERIES = [("nile", "Nile minima"), ("temperature", "temperature"), ("range", "S\\&P 500 range")]


def held(key, tag):
    """mean held-out evidence of the neural model, first network, for one solver grid"""
    R = rd(f"e7_{key}_neural{tag}.json")["rows"]; v = [max((r for r in R if r["fold"] == f and r["seed"] == 0 and r["learn_H"]), key=lambda r: r["train"])["test_series"] for f in range(4)]; return np.mean(np.concatenate(v))


def real(N):
    body, V = [], {}; cl = rd("e10_classical.json")["series"]
    for key, nm in SERIES:
        R = {m: rd(f"e7_{key}_{m}.json") for m in ("neural", "linear", "rescaled", "tuned")}; M = R["neural"]["n_windows"]; sel = {}
        def collect(rows):                                                  # one score per held-out window, training score, H, smallest ESS
            assert sorted(r["fold"] for r in rows) == [0, 1, 2, 3]; te = np.full(M, np.nan)
            for r in rows: te[np.array(r["windows"], int)] = r["test_series"]
            assert np.isfinite(te).all(); return te, np.mean([r["train"] for r in rows]), [r["H"] for r in rows], min(r["ess_min"] for r in rows)
        m = "neural"; assert R["linear"]["n_windows"] == M; best = lambda rows, f: max((r for r in rows if r["fold"] == f), key=lambda r: r["train"] if math.isfinite(r["train"]) else -np.inf)
        if m:
            for learn, k in ((True, m), (False, m + "_bm")):                # a learned index has three starts; the training evidence selects one per fold
                q = [collect([best([r for r in R[m]["rows"] if r["learn_H"] == learn and r["seed"] == s], f) for f in range(4)]) for s in (0, 1, 2)]
                sel[k] = (np.mean([a[0] for a in q], 0), np.mean([a[1] for a in q]), sum((a[2] for a in q), []), min(a[3] for a in q), np.ptp([a[0].mean() for a in q]))
        for m in ("rescaled", "tuned"):
            ok = [r for r in R[m]["rows"] if math.isfinite(r["train"]) and r["train"] > -1e4]
            sel[m] = collect([max((r for r in ok if r["fold"] == f), key=lambda r: r["train"]) for f in range(4)]); V[key, m, "failed"] = len(R[m]["rows"]) - len(ok)
        lin = [r for r in R["linear"]["rows"] if r["law"] == "exact" and r["side"] != "fixed"]; sel["linear"] = collect([dict(best(lin, f), ess_min=np.inf) for f in range(4)])
        te = np.full(M, np.nan)
        for r in cl[key]: te[np.array(r["windows"], int)] = r["test_series"]
        assert np.isfinite(te).all(); sel["classical"] = (te, np.mean([r["train"] for r in cl[key]]), [r["H"] for r in cl[key]], None)
        base = sel["neural"][0]; V[key, "gain"] = base - sel["linear"][0]; V[key, "M"] = M; V[key, "s"] = R["neural"]["s"]
        lab = [("neural", "exact law, neural drift"), ("linear", "exact law, linear drift"), ("neural_bm", "$H=\\frac12$, neural drift"), ("rescaled", "rescaled lift, neural drift"), ("tuned", "tuned lift, neural drift"), ("classical", "stationary Gaussian")]
        for j, (m, l) in enumerate(lab):
            te, tr, H = sel[m][:3]; d = te - base; se = d.std(ddof=1) / M ** .5; V[key, m] = dict(test=te.mean(), train=tr, d=d.mean(), se=se, H=H, ess=sel[m][3], spread=sel[m][4] if len(sel[m]) > 4 else None)
            hh = "$0.5$" if m == "neural_bm" else f"{min(H):.2f}--{max(H):.2f}" if f"{min(H):.2f}" != f"{max(H):.2f}" else f"{H[0]:.2f}"
            diff = "--" if m == "neural" else (f"${d.mean():+.2f}\\pm{se:.2f}$" if abs(d.mean()) >= .005 else f"$0.00\\pm{se:.2f}$")
            body.append(" & ".join([f"{nm} ({M})" if j == 0 else "", l, hh, f2(tr), f2(te.mean()), diff]) + r"\\" + (r"\midrule" if j == len(lab) - 1 and key != "range" else ""))
    N["real"] = V
    for key, _ in SERIES:
        q = V[key, "neural_bm"]; assert -q["d"] > 2 * q["se"], (key, "gain over Brownian noise not clear"); N["rb_" + key] = f"{-q['d']:.1f}"
    pm = lambda q: f"{-q['d']:.1f}\\pm{q['se']:.1f}"; tq = {m: V["temperature", m] for m in ("linear", "classical", "rescaled")}; assert all(-q["d"] > 3 * q["se"] for q in tq.values()); N.update({"rt_" + m: pm(q) for m, q in tq.items()})
    rest = [abs(V[k, m]["d"]) for k in ("nile", "range") for m in ("linear", "rescaled", "classical")]; assert all(abs(V[k, m]["d"]) < 2.5 * V[k, m]["se"] for k in ("nile", "range") for m in ("linear", "rescaled", "classical")), rest; N["rx_max"] = f"{math.ceil(max(rest) * 10) / 10:.1f}"
    ahead = [V["range", m]["d"] for m in ("rescaled", "tuned")]; assert min(ahead) > 0; N["rr_ahead"] = f"{max(ahead):.2f}"
    tun = [abs(V[k, "tuned"]["d"]) for k, _ in SERIES]; assert max(tun) < .25; N["rx_tuned"] = f"{math.ceil(max(tun) * 10) / 10:.1f}"; N["rs_max"] = f"{max(V[k, 'neural']['spread'] for k, _ in SERIES):.2f}"
    y = np.genfromtxt(os.path.join(RES, "..", "data", "nhemi_temp.csv"), delimiter=",", skip_header=1); M = V["temperature", "M"]; low = y[:50 * M].reshape(M, 50).min(1); g = V["temperature", "gain"]; top = np.argsort(-g)[:3]
    assert set(top) == set(np.argsort(low)[:3]); q = np.delete(g, top); se = q.std(ddof=1) / len(q) ** .5; assert q.mean() > 3 * se; N["rt_rest"] = f"{q.mean():.1f}\\pm{se:.1f}"
    fine = [held(k, e) for k in ("nile", "temperature") for e in ("", "_N400")]
    N["rn_fine"] = f"{max(abs(fine[0] - fine[1]), abs(fine[2] - fine[3])):.2f}"; low = min((V[k, "neural"]["ess"], k) for k, _ in SERIES); assert low[1] == "temperature"; N["rn_ess"] = f"{low[0]:.0f}"
    N["tab_real"] = table(r"Real series, four-fold cross-validation over windows of 50 observations: log evidence per window.", "tab:real", "llcccc", r"series (windows) & model & $\hat H$ & training & held out & difference to first row", body,
                          r"$\hat H$: range over folds (and three initial networks for the exact law); for lifts, selected on a grid by the training evidence. Difference: mean $\pm$ standard error over windows. Stationary Gaussian: fractional Gaussian noise plus white noise, maximum likelihood.", wide=True)


def mesh(N):
    M = rd("e8_mesh_cuda.json")["rows"]; Hs = sorted({r["H"] for r in M}); at = {(r["H"], r["N"]): r for r in M}; Ns = sorted({r["N"] for r in M}); assert Ns[0] == 80 and Ns[-1] == 5120
    N["mesh"] = at
    N["tab_mesh"] = table(r"Refining the solver grid with a known drift (double well, 16 series of 20 observations).", "t:mesh", "r" + "ccccc" * len(Hs), " & " + " & ".join(rf"\multicolumn{{5}}{{c}}{{$H={h:g}$}}" for h in Hs) + r"\\ $N$" + r" & evidence & gap & ESS & time (ms) & memory" * len(Hs),
        [f"{n} & " + " & ".join(f"${at[h, n]['ll']:.3f}$ & {at[h, n]['gap']:.2f} & {at[h, n]['ess_med']:.0f} & {1000 * at[h, n]['step_s']:.0f} & {at[h, n]['peak_MiB']:.0f}" for h in Hs) + r"\\" for n in Ns],
        r"Evidence: corrected value per series. Gap: corrected value minus bound. ESS: median, of $512$ samples. Time: one gradient evaluation of the bound for all series on an NVIDIA RTX 2060. Memory: peak GPU memory in MiB.", size=r"\scriptsize", sep=3)


    a, b = at[.15, 80], at[.15, 5120]; g = [at[.75, n]["gap"] for n in Ns]; dl = max(abs(at[h, n]["ll"] - at[h, Ns[-1]]["ll"]) for h in Hs for n in Ns)
    assert a["gap"] < b["gap"] and a["ess_med"] > b["ess_med"] and a["step_s"] < b["step_s"]
    N.update(mesh_dll=f"{dl:.2f}", mesh_gap_a=f2(a["gap"]), mesh_gap_b=f2(b["gap"]), mesh_gap_lo=f3(min(g)), mesh_gap_hi=f3(max(g)), mesh_ess_a=f"{a['ess_med']:.0f}", mesh_ess_b=f"{b['ess_med']:.0f}", mesh_ms_a=f"{1000 * a['step_s']:.0f}",
             mesh_ms_b=f"{1000 * b['step_s']:.0f}", mesh_ms_ratio=f"{b['step_s'] / a['step_s']:.0f}", mesh_mem_a=f"{a['peak_MiB']:.0f}", mesh_mem_b=f"{b['peak_MiB']:.0f}")


def more(N):
    """multi-sample training, the trained diagonal posterior, and the settings printed in the supplement"""
    L, W = rd("e5_exact_learn.json"), rd("e5_iwae8.json"); g = lambda D, h, k: np.mean([r[k] for r in D["rows"] if r["H"] == h]); assert W["S"] == 8 and L["S"] == 2 and W["steps"] == L["steps"]
    N["text_iwae"] = (r"\paragraph{Training on the multi-sample bound} Replacing $\mathcal L_1$ by $\mathcal L_8$ in training changes little. For the double well at $H=0.15$ and $H=0.6$ the mean estimate of $H$ is $" + f"{g(W, .15, 'H_hat'):.3f}" + "$ and $" + f"{g(W, .6, 'H_hat'):.3f}"
                      + "$ (against $" + f"{g(L, .15, 'H_hat'):.3f}" + "$ and $" + f"{g(L, .6, 'H_hat'):.3f}" + "$), the drift error $" + f"{g(W, .15, 'drift'):.3f}" + "$ and $" + f"{g(W, .6, 'drift'):.3f}" + "$ (against $" + f"{g(L, .15, 'drift'):.3f}" + "$ and $" + f"{g(L, .6, 'drift'):.3f}"
                      + "$), and the held-out evidence $" + f"{g(W, .15, 'll'):.2f}" + "$ and $" + f"{g(W, .6, 'll'):.2f}" + "$ (against $" + f"{g(L, .15, 'll'):.2f}" + "$ and $" + f"{g(L, .6, 'll'):.2f}" + "$).")
    N["steps_dw"], N["steps_other"] = str(L["steps"]), str(rd("e6_exact.json")["steps"]); assert rd("e7_nile_neural.json")["steps"] == rd("e6_exact.json")["steps"]; N["dw_minutes"] = f"{L['train_s'] / 60:.1f}"; assert len(L["rows"]) == 35
    P = [rd(f"e12_profile_{k}_800.json") for k, _ in SERIES]; N["profile"] = {}
    for q in P:
        h, v = np.array([r["H"] for r in q["rows"]]), np.array([r["evidence"] for r in q["rows"]]); lo, hi = h < .5, h > .5; i, j = np.argmax(np.where(lo, v, -np.inf)), np.argmax(np.where(hi, v, -np.inf)); k = int(np.argmin(np.where((h > h[i]) & (h < h[j]), v, np.inf)))
        assert v[k] < min(v[i], v[j]) - .5                                  # two separate maxima
        N["profile"][q["series"]] = dict(lo=h[i], hi=h[j], vlo=v[i], vhi=v[j], valley=v[k], M=q["n_windows"], rlo=q["rows"][i]["reversion"], rhi=q["rows"][j]["reversion"])
    F = [N["profile"][k] for k, _ in SERIES]; three = lambda v, f: f"{v[0]:{f}}$, ${v[1]:{f}}$ and ${v[2]:{f}}"; gap = [(q["vhi"] - q["vlo"]) * q["M"] for q in F]
    assert gap[0] > 0 and gap[1] > 0 and gap[2] < 0 and all(q["rhi"] > 1 for q in F)
    N.update(pf_lo=three([q["lo"] for q in F], "g"), pf_hi=three([q["hi"] for q in F], "g"), pf_slow=three([float(f"{1 / q['rlo']:.2g}") for q in F], ".0f"), pf_valley=f"{min(min(q['vlo'], q['vhi']) - q['valley'] for q in F):.1f}",
             pf_grid=f"{max(np.abs(np.array([r['evidence'] for r in rd(f'e12_profile_{k}_200.json')['rows']]) - np.array([r['evidence'] for r in rd(f'e12_profile_{k}_800.json')['rows']])).max() for k, _ in SERIES):.3f}", pf_gap_nile=f"{gap[0]:.1f}", pf_gap_temp=f"{gap[1]:.0f}", pf_gap_range=f"{-gap[2]:.0f}")
    q = rd("e12_profile_range_200_x0.5.json"); v = np.array([r["evidence"] for r in q["rows"]]); h = np.array([r["H"] for r in q["rows"]]); d = (v[h < .5].max() - v[h > .5].max()) * q["n_windows"]; assert 0 < d < 1; N["pf_half"] = f"{d:.1f}"


def profiles(N):
    """robustness of the two maxima: grid and assumed observation noise"""
    body = []
    for key, nm in SERIES:
        for j, (n, c) in enumerate(((800, 1), (200, 1)) + tuple((200, x) for x in ((.5, .8, 1.2) if key == "range" else (.5, 2, 4)))):
            q = rd(f"e12_profile_{key}_{n}" + ("" if c == 1 else f"_x{c:g}") + ".json"); h, v = np.array([r["H"] for r in q["rows"]]), np.array([r["evidence"] for r in q["rows"]])
            i, k = np.argmax(np.where(h < .5, v, -np.inf)), np.argmax(np.where(h > .5, v, -np.inf)); w = v[i:k + 1].min(); assert w < min(v[i], v[k]) - .1, (key, n, c)
            body.append(" & ".join([f"{nm} ({q['n_windows']})" if j == 0 else "", str(n), f"{q['s']:.2f}", f"{h[i]:g}", f"${v[i]:.3f}$", f"{h[k]:g}", f"${v[k]:.3f}$", f"${w:.3f}$", f"${(v[k] - v[i]) * q['n_windows']:+.1f}$"]) + r"\\" + (r"\midrule" if j == 4 and key != "range" else ""))
    N["tab_profile"] = table(r"The two maxima of the evidence in $H$ for the real series, linear drift.", "t:profile", "lcccccccc", r"& & & \multicolumn{2}{c}{rough maximum} & \multicolumn{2}{c}{persistent maximum} & & \\ series (windows) & $N$ & $s$ & $H$ & evidence & $H$ & evidence & valley & total difference", body,
                             r"Exact Gaussian evidence per window, maximised over $a$, $b$ and $\sigma$ for $f(x)=a+bx$ at $26$ values of $H$. Observation noise $s$ in standard deviations of the series. Total difference: persistent minus rough maximum, summed over windows.")


def ambiguity(N):
    """exact divergence between the two maxima; the closest model on the other side must lie near the maximum found there"""
    K = [rd(f"e13_ambiguity_{k}.json") for k, _ in SERIES]; v = [max(q["closest"][a]["kl"] for a in ("rough", "persistent")) for q in K]
    for q in K: assert abs(q["closest"]["rough"]["kl"] - q["closest"]["persistent"]["kl"]) < .05 and abs(q["closest"]["rough"]["H"] - q["fits"]["persistent"]["H"]) < .08 and abs(q["closest"]["persistent"]["H"] - q["fits"]["rough"]["H"]) < .08
    N["kl_all"] = f"{v[0]:.2f}$, ${v[1]:.2f}$ and ${v[2]:.2f}"; N["kl_windows"] = [math.ceil(5 / x) for x in v]


def trained(N):
    """standard variational inference with a trained diagonal posterior against the closed-form posterior, same data"""
    D, E = rd("e11_diagonal.json"), rd("e5_exact_learn.json"); Hs = sorted({r["H"] for r in D["rows"]}); T, body = {}, []
    for h in Hs:
        ex = {r["seed"]: r for r in E["rows"] if r["H"] == h}
        for fam in ("exact", "cosine", "grid"):
            R = [ex[q] for q in range(5)] if fam == "exact" else sorted((r for r in D["rows"] if r["family"] == fam and r["H"] == h), key=lambda r: r["seed"]); assert len(R) == 5
            T[fam, h] = c = {k: np.array([np.mean(r[k]) for r in R]) for k in ("H_hat", "sigma", "drift", "ll")}
            gap = "--" if fam == "exact" else (lambda d: f"${d.mean():+.2f}\\pm{d.std(ddof=1) / 5 ** .5:.2f}$")(c["ll"] - T["exact", h]["ll"])
            body.append(" & ".join([f"{h:g}" if fam == "exact" else "", {"exact": "closed form", "cosine": "trained, cosine", "grid": "trained, grid"}[fam], f"{c['H_hat'].mean():.2f}\\,({c['H_hat'].std(ddof=1):.2f})", f"{c['sigma'].mean():.2f}\\,({c['sigma'].std(ddof=1):.2f})", f"{c['drift'].mean():.3f}\\,({c['drift'].std(ddof=1):.3f})", gap]) + r"\\" + (r"\midrule" if fam == "grid" and h != Hs[-1] else ""))
    N["trained"] = T; N["tr_steps"], N["tr_local"] = str(D["steps"]), str(D["local_parameters"])
    assert Hs == [.25, .5, .75, .9]; lst = lambda f: "{}$, ${}$, ${}$ and ${}".format(*(f"{T[f, h]['H_hat'].mean():.2f}" for h in Hs)); N.update(tr_grid=lst("grid"), tr_cos=lst("cosine"), tr_exact=lst("exact"))
    loss = {f: [T["exact", h]["ll"].mean() - T[f, h]["ll"].mean() for h in Hs] for f in ("grid", "cosine")}; N.update({f"tr_{a}_{b}": f"{g(loss[f]):.1f}" for f, a in (("grid", "g"), ("cosine", "c")) for b, g in (("lo", min), ("hi", max))})
    r = [T[f, h]["drift"].mean() / T["exact", h]["drift"].mean() for f in ("grid", "cosine") for h in Hs]; assert min(r) > 2; N["tr_ratio_lo"], N["tr_ratio_hi"] = f"{min(r):.1f}", f"{max(r):.1f}"
    assert all(abs(T["cosine", h]["H_hat"].mean() - h) < .06 for h in (.75, .9)) and all(T["cosine", h]["H_hat"].mean() - h > .2 for h in (.25, .5)) and all(h - T["grid", h]["H_hat"].mean() > .2 for h in Hs)
    N["tab_trained"] = table(r"A trained diagonal posterior against the closed-form posterior, double well.", "t:trained", "llcccc", r"$H$ & posterior & $\hat H$ & $\hat\sigma$ & drift error & held-out evidence, difference", body,
                             r"Mean\,(standard deviation) over five data sets; $H$, $\sigma$ and the drift are learned. True $\sigma=0.5$. Difference to the closed form: mean $\pm$ standard error in nats per series; all models are scored by the corrected exact-law evidence.")


STEPS = (trained, profiles, ambiguity, synthetic, synthetic_claims, real, mesh, more)


def learning(N):
    for f in STEPS: f(N)


if __name__ == "__main__":
    import sys
    n = {}
    for f in sys.argv[1:] or [g.__name__ for g in STEPS]:
        globals()[f](n)
    print("\n\n".join(v for v in n.values() if isinstance(v, str)))
