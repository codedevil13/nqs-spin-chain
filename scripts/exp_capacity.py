"""Optimisation limit or ansatz limit? RBM at the critical point, against sparse ED.

usage: python scripts/exp_capacity.py ALPHA [N] [SEEDS]
Trains an RBM with ALPHA * N hidden units at h = J = 1 with stochastic reconfiguration on sampled
energies, continuing the same run through the checkpoints below, and measures the energy on 256
chains x 4000 samples (mean local energy) at each checkpoint. Writes
results/exp_capacity_n{N}_alpha{ALPHA}.json. If the error keeps falling with more steps, the
optimiser is the limit; if it falls with more hidden units, the ansatz is.
"""
import json
import sys
import time

import jax

from nqs import optim
from nqs.hamiltonian import connected_from_pauli, tfim_pauli
from nqs.observables import sampled_energy
from nqs.rbm import init_params, log_psi
from nqs.sampling import init_chains, sample, train_sampled
from nqs.sparse_ed import ground_state_sparse

alpha = int(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 2
checkpoints = [250, 1000, 2000]
h, j = 1.0, 1.0

connected = connected_from_pauli(tfim_pauli(n, j, h))
e0, _ = ground_state_sparse(n, j, h)
out = {"n": n, "h": h, "alpha": alpha, "hidden_units": alpha * n, "e0_per_site": e0 / n,
       "checkpoints": checkpoints, "runs": []}

for seed in range(seeds):
    params = init_params(jax.random.PRNGKey(seed), n, alpha * n, scale=0.05)
    n_params = sum(int(x.size) for x in jax.tree_util.tree_leaves(params))
    done, run = 0, {"seed": seed, "n_params": n_params, "points": []}
    out["runs"].append(run)
    for k, target in enumerate(checkpoints):
        t0 = time.time()
        params, _ = train_sampled(log_psi, params, n, connected,
                                  jax.random.PRNGKey(1000 * seed + k), n_steps=target - done,
                                  optimizer=optim.sr(0.05), n_chains=64, n_samples=32)
        done = target
        key = jax.random.PRNGKey(50 + 1000 * seed + k)
        samples, _, _ = sample(log_psi, params, init_chains(key, 256, n), key, 4000, 50 * n, n)
        e, err = (float(a) for a in sampled_energy(log_psi, params, samples, connected))
        run["points"].append({"steps": target, "e_per_site": e, "e_err": err,
                              "rel_error": (e - e0 / n) / abs(e0 / n),
                              "rel_err_bar": err / abs(e0 / n)})
        print(f"alpha {alpha} (m={alpha * n}, {n_params} params) seed {seed} steps {target}: "
              f"rel error {(e - e0 / n) / abs(e0 / n):+.2e} +- {err / abs(e0 / n):.1e}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        with open(f"results/exp_capacity_n{n}_alpha{alpha}.json", "w") as f:
            json.dump(out, f, indent=1)
print("saved", f"results/exp_capacity_n{n}_alpha{alpha}.json")
