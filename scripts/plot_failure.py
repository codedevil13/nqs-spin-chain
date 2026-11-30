"""The failure case: neural variational annealing on a 6-city TSP finds the optimal tour
mid-run, then the distribution collapses onto an invalid assignment as T reaches 0.

usage: python scripts/plot_failure.py [SEED]      (default 0, about a minute)
"""
import json
import sys

import jax
import matplotlib.pyplot as plt
import numpy as np

from nqs import optim, qubo
from nqs import transformer as T
from nqs.anneal import train_annealed

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
n_cities, steps = 6, 500
m = (n_cities - 1) ** 2
_, D = qubo.random_instance(n_cities, seed)
_, optimum = qubo.brute_force_tour(D)
Q, offset, _ = qubo.tsp_qubo(D)


def valid_fraction(flat):
    x = ((1 - flat) / 2).astype(int)
    return {"valid": np.mean([qubo.decode(r, n_cities) is not None for r in x])}


params = T.init_params(jax.random.PRNGKey(0), m)
_, hist, (best_e, _) = train_annealed(
    T.log_psi, params, m, qubo.qubo_connected(Q, offset), jax.random.PRNGKey(1), T.sample,
    optim.adam(0.01), n_steps=steps, temperature=(2.0, 0.0), n_chains=16, n_samples=32,
    metric_fn=valid_fraction)

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 3.8))
x = np.arange(steps)
ax1.semilogy(x, np.array(hist["energy"]) - optimum + 1e-3, label="mean energy of the samples")
ax1.semilogy(x, np.array(hist["batch_min"]) - optimum + 1e-3, label="best sample of each step", alpha=0.7)
ax1.axhline(1e-3, color="k", ls=":", label="optimal tour")
ax1.set(xlabel="step", ylabel="energy above the optimum (+0.001)", title="energy")
ax1.legend(fontsize=8)
ax2.plot(x, hist["valid"], color="tab:green")
ax2.set(xlabel="step", ylabel="fraction of samples that are valid tours", title="valid tours", ylim=(-0.02, 1.02))
ax3.plot(x, hist["entropy"], color="tab:purple", label="entropy of the distribution")
ax3.plot(x, np.array(hist["temperature"]) * 8, color="gray", ls="--", label="temperature (x 8)")
ax3.set(xlabel="step", title="entropy and temperature")
ax3.legend(fontsize=8)
fig.suptitle(f"6 cities, seed {seed}: the best tour is found, then the distribution collapses")
fig.tight_layout()
fig.savefig("docs/figures/tsp_collapse.png", dpi=120)
fig.savefig(("docs/figures/tsp_collapse.png").replace(".png", ".pdf"))
print("saved docs/figures/tsp_collapse.png; best energy ever sampled - optimum =", best_e - optimum,
      "; valid fraction at the end:", hist["valid"][-1])
keys = ["energy", "batch_min", "valid", "entropy", "temperature"]
with open(f"results/tsp_collapse_{n_cities}cities_seed{seed}.json", "w") as f:
    json.dump({"n_cities": n_cities, "seed": seed, "steps": steps, "optimum": float(optimum),
               "best_energy_ever": float(best_e), **{k: [float(v) for v in hist[k]] for k in keys}}, f)
print("saved docs/figures/tsp_collapse.png and results/tsp_collapse_%dcities_seed%d.json" % (n_cities, seed))
