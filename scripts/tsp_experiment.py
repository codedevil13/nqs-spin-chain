"""TSP as a QUBO: neural variational annealing vs simulated annealing vs random search.

usage: python scripts/tsp_experiment.py CITIES INSTANCES [STEPS]
Per instance: optimum by brute force; the transformer trained with free-energy annealing;
simulated annealing and random search with the same number of energy evaluations.
"success" = the best energy seen equals the optimum. Results are also saved to results/.
"""
import json
import sys
import time

import jax
import numpy as np

from nqs import baselines, optim, qubo
from nqs import transformer as T
from nqs.anneal import train_annealed

n_cities = int(sys.argv[1])
n_instances = int(sys.argv[2])
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 500
n_chains, n_samples = 16, 32
budget = steps * n_chains * n_samples
m = (n_cities - 1) ** 2


def feasible_fraction(flat):
    x = ((1 - flat) / 2).astype(int)
    return {"feasible": np.mean([qubo.decode(r, n_cities) is not None for r in x])}


rows = []
for seed in range(n_instances):
    _, D = qubo.random_instance(n_cities, seed)
    _, optimum = qubo.brute_force_tour(D)
    Q, offset, _ = qubo.tsp_qubo(D)
    connected = qubo.qubo_connected(Q, offset)

    t0 = time.time()
    params = T.init_params(jax.random.PRNGKey(0), m)
    _, hist, (best_e, _) = train_annealed(
        T.log_psi, params, m, connected, jax.random.PRNGKey(1), T.sample, optim.adam(0.01),
        n_steps=steps, temperature=(2.0, 0.0), n_chains=n_chains, n_samples=n_samples,
        metric_fn=feasible_fraction)
    nqs_time = time.time() - t0

    rng = np.random.default_rng(seed)
    t0 = time.time()
    sa_e, _ = baselines.simulated_annealing(Q, offset, budget, rng)
    sa_time = time.time() - t0
    t0 = time.time()
    rs_e, _ = baselines.random_search(Q, offset, budget, rng)
    rs_time = time.time() - t0
    row = {"seed": seed, "optimum": optimum,
           "nqs_gap": best_e - optimum, "sa_gap": sa_e - optimum, "random_gap": rs_e - optimum,
           "nqs_feasible_at_peak": max(hist["feasible"]), "nqs_feasible_final": hist["feasible"][-1],
           "nqs_seconds": nqs_time, "sa_seconds": sa_time, "random_seconds": rs_time}
    rows.append(row)
    print(f"seed {seed}: gap NQS {row['nqs_gap']:.2e}  SA {row['sa_gap']:.2e}  random {row['random_gap']:.2e}"
          f"  | feasible peak {row['nqs_feasible_at_peak']:.2f} final {row['nqs_feasible_final']:.2f}"
          f"  | {nqs_time:.0f}s", flush=True)

solved = lambda key: sum(r[key] < 1e-6 for r in rows)
print(f"\n{n_cities} cities ({m} bits), {budget} energy evaluations each, {n_instances} instances")
print(f"  found the optimum: NQS {solved('nqs_gap')}, SA {solved('sa_gap')}, random {solved('random_gap')}")
print(f"  NQS final-step feasible fraction, mean: {np.mean([r['nqs_feasible_final'] for r in rows]):.2f}")
print(f"  seconds per instance, mean: NQS {np.mean([r['nqs_seconds'] for r in rows]):.1f}, "
      f"SA {np.mean([r['sa_seconds'] for r in rows]):.1f}, random {np.mean([r['random_seconds'] for r in rows]):.1f}")
with open(f"results/tsp_{n_cities}cities.json", "w") as f:
    json.dump(rows, f, indent=1)
