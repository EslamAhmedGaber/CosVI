"""Every command behind the paper.   usage: python run_all.py --list | <name> [<name> ...]
Results go to results/ and replace the stored files.  Everything marked GPU was run on one NVIDIA RTX 2060 (6 GB); the rest needs only a CPU."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
H7, H6, S5 = "0.15,0.25,0.35,0.5,0.6,0.75,0.9", "0.15,0.25,0.35,0.6,0.75,0.9", "0,1,2,3,4"
E = {"e1": ("Table S.3", [["e1_law"]]),
     "e2": ("Fig. 2a", [["e2_order", "0.15,0.25"], ["e2_order", "0.5,0.75,0.9"]]),
     "e3": ("Fig. 2b", [["e3_separation", h] for h in ("0.25", "0.5", "0.75", "0.9")]),
     "e4": ("Fig. 2c, Table S.1", [["e4_hurst_bias", h] for h in ("0.15,0.25,0.35", "0.5,0.6", "0.75,0.9")]),
     "e9": ("Table S.2", [["e9_evidence_check"]]),
     "e5": ("Table 1, Fig. 3, Tables S.4 and S.5 (GPU)", [["e5_double_well", "elbo", "800", "2", H7, S5, "exact", "learn", "exact_learn", "cuda"], ["e5_double_well", "elbo", "800", "2", H7, S5, "exact", "fix", "exact_fix", "cuda"]]
            + [["e5_double_well", "elbo", "800", "2", H6, S5, l, "fix", "lift_" + l, "cuda"] for l in ("published", "rescaled", "tuned")]),
     "e5iwae": ("Section S.6, multi-sample bound (GPU)", [["e5_double_well", "iwae", "800", "8", "0.15,0.6", S5, "exact", "learn", "iwae8", "cuda"]]),
     "e6": ("Table 1, Fig. 3, Tables S.4 and S.5 (GPU)", [["e6_duffing", "elbo", "600", "2", "0.25,0.6,0.75,0.9", S5, l, "cuda", l] for l in ("exact", "published", "rescaled", "tuned")]),
     "e7lin": ("Table 2, linear drift, and the starting points of e7", [["e7_linear", s] for s in ("nile", "temperature", "range")]),
     "e7": ("Table 2, Fig. 4 (GPU)", [["e7_real", s, "elbo", "600", "2", "0,1,2", m, f"{s}_{m}", "cuda"] for s in ("nile", "temperature", "range") for m in ("neural", "rescaled", "tuned")]
            + [["e7_real", s, "elbo", "600", "2", "0", "neural", f"{s}_neural_N400", "cuda", "400"] for s in ("temperature", "nile")]),
     "e10": ("Table 2, classical reference", [["e10_classical"]]),
     "e11": ("Section 5.3, Table S.6 (GPU)", [["e11_trained_posterior", "3000", "8", "0.25,0.5,0.75,0.9", "0,1,2,3,4", "diagonal", "cuda"]]),
     "e12": ("Fig. 4a, Table S.7", [["e12_profile", s, n] for n in ("200", "800") for s in ("nile", "temperature", "range")]
             + [["e12_profile", s, "200", c] for s in ("nile", "temperature") for c in ("0.5", "2", "4")] + [["e12_profile", "range", "200", c] for c in ("0.5", "0.8", "1.2")]),
     "e13": ("Section 5.4, divergence between the two maxima", [["e13_ambiguity", s] for s in ("nile", "temperature", "range")]),
     "e8": ("Table S.8 (GPU, idle machine)", [["e8_mesh", "cuda", "0.15,0.75", "80,160,320,640,1280,2560,5120", "cuda"]])}

if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a == ["--list"]:
        for k, (what, cmds) in E.items():
            print(f"{k:7s}{what}")
            for c in cmds: print("        python experiments/" + c[0] + ".py", *c[1:])
        sys.exit()
    for k in a:
        for c in E[k][1]:
            print("==", *c, flush=True); subprocess.run([sys.executable, os.path.join(HERE, "experiments", c[0] + ".py"), *c[1:]], cwd=HERE, check=True)
