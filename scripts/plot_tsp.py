"""Draw a small TSP instance: the optimal tour, and the best tour the neural annealer found.

usage: python scripts/plot_tsp.py [CITIES] [SEED]      (defaults: 5 cities, seed 0)
"""
import sys

import jax
import matplotlib.pyplot as plt
import numpy as np

from nqs import optim, qubo
from nqs import transformer as T
from nqs.anneal import train_annealed
from nqs.plotting import plot_tour

n_cities = int(sys.argv[1]) if len(sys.argv) > 1 else 5
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
m = (n_cities - 1) ** 2

points, D = qubo.random_instance(n_cities, seed)
best_tour, optimum = qubo.brute_force_tour(D)
Q, offset, _ = qubo.tsp_qubo(D)

params = T.init_params(jax.random.PRNGKey(0), m)
_, _, (best_e, best_s) = train_annealed(
    T.log_psi, params, m, qubo.qubo_connected(Q, offset), jax.random.PRNGKey(1), T.sample,
    optim.adam(0.01), n_steps=400, temperature=(2.0, 0.0), n_chains=16, n_samples=32)
found = qubo.decode(((1 - best_s) / 2).astype(int), n_cities)

fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
plot_tour(points, best_tour, axes[0], title=f"optimal tour (brute force)\nlength {optimum:.3f}",
          show_lengths=True)
if found is None:
    plot_tour(points, None, axes[1], title=f"neural annealer: best sample is not a valid tour\nQUBO energy {best_e:.3f}")
else:
    plot_tour(points, found, axes[1], color="tab:green",
              title=f"neural annealer, best sample\nlength {qubo.tour_length(D, found):.3f}",
              show_lengths=True)
fig.tight_layout()
out = f"docs/figures/tsp_tour_{n_cities}cities.png"
fig.savefig(out, dpi=120)
fig.savefig((out).replace(".png", ".pdf"))
print("saved", out)
