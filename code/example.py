"""Fit a neural SDE with unknown Hurst index to noisy series (CPU, under a minute)."""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cosvi import data, posterior, train
torch.set_num_threads(2); torch.manual_seed(0)
y, y_test, _ = data.double_well(H=0.75, seed=0)                          # 48 and 16 series, 20 observations each on [0, 5], noise 0.05
y, y_test = (torch.as_tensor(v[None], dtype=torch.float32) for v in (y, y_test))      # leading axis: models trained in parallel, here one
model = train.Model(1, 1, [0.5])                                        # one model, one state, H starts at 1/2
train.train(model, y, s=0.05, T=5.0, N=80, steps=400, S=2)
print("H = %.2f (true 0.75), sigma = %.2f (true 0.50)" % (model.H().item(), model.sigma().item()))
with torch.no_grad():
    model.double()
    q, _ = posterior.fit(model.net, model.sigma(), model.H(), y_test.double(), 0.05, 5.0 / 80, 80)
    logp, ess, bound = posterior.evidence(q, K=256)                     # corrected evidence, effective sample size, lower bound
print("held-out log evidence %.2f per series (bound %.2f), smallest ESS %.0f of 256" % (logp.mean(), bound.mean(), ess.min()))
mean, sd = q.mean_path(), q.sd_path()                                   # posterior mean and standard deviation of the state on the grid
print("posterior path:", tuple(mean.shape), "= models, series, grid points, states")
