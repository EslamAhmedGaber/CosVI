"""Assemble main.tex (one self-contained source with the reference list pasted in) and compile both editions.
usage: python build_paper.py [quick]"""
import os, re, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
from paper_numbers import build
from titles import TITLE, PLAIN
OUT = os.path.join(HERE, "out")
FIG = os.path.join(os.path.dirname(HERE), "figures_out")
NAMES = ["fig1_overview", "fig2_theory", "fig3_synthetic", "fig4_real"]
PARTS = ["head.tex", "part1_abstract.tex", "part1_intro.tex", "part2.tex", "part3.tex", "part4_back.tex", "part5.tex"]


def fill(s, N):
    miss = sorted({k for k in re.findall(r"<<([^<>]+)>>", s) if k not in N})
    if miss:
        raise KeyError(miss)
    return re.sub(r"<<([^<>]+)>>", lambda m: str(N[m.group(1)]), s)


def run(cmd):
    p = subprocess.run(cmd, cwd=OUT, capture_output=True, text=True, errors="replace")
    return p.returncode, p.stdout


def tex(job, first=None):
    env = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-jobname={job}"]
    return run(env + [first or "main.tex"])


def main():
    os.makedirs(OUT, exist_ok=True)
    N = build()
    N.update(title=TITLE, title_plain=PLAIN)
    rd = lambda f: open(os.path.join(HERE, f), encoding="utf-8").read()
    body = "\n".join(rd(f) for f in PARTS)
    s = fill(body, N)
    for i, n in enumerate(NAMES, 1):
        s = s.replace(n + ".pdf", f"Figure_{i}.pdf")
        shutil.copy(os.path.join(FIG, n + ".pdf"), os.path.join(OUT, f"Figure_{i}.pdf"))
    assert re.findall(r"\{Figure_(\d)\.pdf\}", s) == [str(i + 1) for i in range(len(NAMES))], "file numbers must follow the printed figure numbers"
    shutil.copy(os.path.join(HERE, "references.bib"), OUT)
    w = lambda t: open(os.path.join(OUT, "main.tex"), "w", encoding="utf-8", newline="\n").write(t)
    w(s + "\n\\bibliographystyle{elsarticle-num-names}\n\\bibliography{references}\n\\end{document}\n")
    for f in os.listdir(OUT):
        if f.endswith((".aux", ".bbl", ".out", ".spl")):
            os.remove(os.path.join(OUT, f))
    c, o = tex("main")
    if c:
        print(o[-3000:]); raise SystemExit("first pass failed")
    c, o = run(["bibtex", "main"])
    print("bibtex:", [l for l in o.splitlines() if "arning" in l or "rror" in l])
    bbl = open(os.path.join(OUT, "main.bbl"), encoding="utf-8").read().strip()
    w(s + "\n" + bbl + "\n\\end{document}\n")
    os.remove(os.path.join(OUT, "main.bbl"))
    os.remove(os.path.join(OUT, "references.bib"))
    for job, first in (("one_column", None), ("two_columns", r"\newif\ifTwoColumn\TwoColumntrue\input{main}")):
        for _ in range(3):
            c, o = tex(job, first)
        log = open(os.path.join(OUT, job + ".log"), encoding="latin-1").read()
        flat = log.replace("\n", "")
        print(job, "exit", c, "pages", re.findall(r"\((\d+) pages?", flat)[-1:], "overfull", len(re.findall(r"Overfull", log)), "underfull", len(re.findall("Underfull", log)), "undefined", len(re.findall(r"undefined", log)))
        for m in re.finditer(r"(Overfull.*|LaTeX Warning.*|! .*|Package \w+ Warning.*)", log):
            print("   ", m.group(1)[:170])
        if c:
            print(o[-2500:])


main()
