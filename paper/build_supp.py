"""Assemble Supplementary_Material.tex (self-contained, references pasted in) and compile it. Run build_paper.py first: theorem and table numbers come from its .aux file."""
import os, re, shutil, subprocess, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paper_numbers import build
from titles import TITLE, PLAIN
OUT = os.path.join(HERE, "out")
JOB = "Supplementary_Material"


def run(cmd):
    p = subprocess.run(cmd, cwd=OUT, capture_output=True, text=True, errors="replace")
    return p.returncode, p.stdout


def main():
    N = build()
    N.update(title=TITLE, title_plain=PLAIN)
    aux = open(os.path.join(OUT, "one_column.aux"), encoding="utf-8").read()
    for m in re.finditer(r"\\newlabel\{([^@}]+)\}\{\{([^}]*)\}", aux):
        N["ref:" + m.group(1)] = m.group(2)
    s = open(os.path.join(HERE, "supp.tex"), encoding="utf-8").read()
    miss = sorted({k for k in re.findall(r"<<([^<>]+)>>", s) if k not in N})
    if miss:
        raise KeyError(miss)
    s = re.sub(r"<<([^<>]+)>>", lambda m: str(N[m.group(1)]), s)
    w = lambda t: open(os.path.join(OUT, JOB + ".tex"), "w", encoding="utf-8", newline="\n").write(t)
    for e in (".aux", ".bbl", ".out", ".spl"):
        if os.path.exists(os.path.join(OUT, JOB + e)):
            os.remove(os.path.join(OUT, JOB + e))
    shutil.copy(os.path.join(HERE, "references.bib"), OUT)
    tex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", JOB + ".tex"]
    w(s + "\\bibliographystyle{elsarticle-num-names}\n\\bibliography{references}\n\\end{document}\n")
    c, o = run(tex)
    if c:
        print(o[-3000:]); raise SystemExit("first pass failed")
    c, o = run(["bibtex", JOB])
    print("bibtex:", [l for l in o.splitlines() if "arning" in l or "rror" in l])
    bbl = open(os.path.join(OUT, JOB + ".bbl"), encoding="utf-8").read().strip()
    w(s + bbl + "\n\\end{document}\n")
    os.remove(os.path.join(OUT, JOB + ".bbl")); os.remove(os.path.join(OUT, "references.bib"))
    for _ in range(4):
        c, o = run(tex)
    log = open(os.path.join(OUT, JOB + ".log"), encoding="latin-1").read()
    print(JOB, "exit", c, "pages", re.findall(r"\((\d+) pages?", log.replace("\n", ""))[-1:], "overfull", log.count("Overfull"), "underfull", log.count("Underfull"), "undefined", log.count("undefined"))
    for m in re.finditer(r"(Overfull.*|LaTeX Warning.*|! .*|Package \w+ Warning.*)", log):
        print("   ", m.group(1)[:170])


main()
