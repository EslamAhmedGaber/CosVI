# CosVI

Code, data and stored results for the paper

**Exact-law inference for neural stochastic differential equations driven by fractional noise**
Eslam Ahmed, Mohamed A. El-Beltagy, Ahmed Etman and Sroor M. Elnady

Corresponding author: Sroor M. Elnady, sroor2016@eng.cu.edu.eg

## Use the method

CosVI fits dX = f(X) dt + sigma dB_H to noisy series. The drift f is a neural network, sigma and the Hurst index H in (0, 1) are learned with it, and the
noise keeps its exact law on the solver grid.

```python
import sys, torch; sys.path.insert(0, "code")
from cosvi import posterior, train

# y: tensor (models, series, observations, states); observations are equally spaced on (0, T], with known noise s; steps N: a multiple of their number
model = train.Model(1, 1, [0.5])                                  # one model, one state, H starts at 1/2
train.train(model, y, s=0.05, T=5.0, N=80, steps=400, S=2)        # learn_H=False keeps H fixed
model.H(), model.sigma()

model.double()
q, _ = posterior.fit(model.net, model.sigma(), model.H(), y_new.double(), 0.05, 5.0 / 80, 80)
logp, ess, bound = posterior.evidence(q, K=512)                   # corrected log evidence, effective sample size, lower bound
q.mean_path(), q.sd_path()                                        # posterior mean and standard deviation of the state
```

For long series start from a stable model: fit a linear drift with `linear.fit` and wrap the network in `nets.LinearPlus` (see `code/experiments/e7_real.py`).
`python code/example.py` runs the method on synthetic data. Always look at `ess`: a value far below one per cent of `K` means that the evidence of that series cannot
be trusted.

## Install and test

Python 3.10 or later: `pip install -r requirements.txt`. Then, from this folder,

```
python code/tests/test_cosvi.py           15 tests on the CPU, under a minute (pytest works too)
python code/example.py                    fit one model on the CPU, about a minute
python code/run_all.py --list             every command behind the paper
python code/run_all.py e1 e9              repeat selected experiments (writes to code/results/)
python code/figures/make_figures.py <folder>      redraw the data figures from the stored results
python paper/build_paper.py               fill all numbers and tables from the stored results and typeset both editions
python paper/build_supp.py                the same for the supplement (run after build_paper.py)
```

The last two need pdfLaTeX and BibTeX. They stop with an error if a statement in the text no longer agrees with the stored results. The published figure layout
(`figures_out/`) was made with a layout library of the authors that is not distributed; without it the script draws the same data in plain matplotlib.

## Contents

| Path | Contents |
|---|---|
| `code/cosvi/` | `fgn.py` noise law by FFT; `posterior.py` linearised posterior, evidence identity and ESS; `train.py` training; `nets.py` batched networks; `linear.py` exact maximum likelihood for a linear drift; `cosine.py` cosine coordinates; `lift.py` Markovian lifts used as comparators; `data.py` data sets |
| `code/experiments/` | one script per experiment; `run_all.py --list` maps them to tables and figures |
| `code/tests/` | unit tests, including the evidence identity against simulation from the prior and gradients against finite differences |
| `code/results/` | stored results (JSON) |
| `code/data/` | the two public series and their provenance |
| `code/figures/`, `figures_out/` | figure script and the published figures |
| `paper/` | text templates, number generators and reference list |
| `SHA256SUMS.txt`, `ENVIRONMENT.json` | checksums and software versions |

GPU results repeat up to floating-point and library differences; timings (E8) need an idle machine. The comparators are our own implementation of the published
weights of Daems et al. (2024); their code is not included.
