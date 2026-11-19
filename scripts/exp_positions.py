"""Absolute against relative positions in the autoregressive transformer, exact gradient.

usage: python scripts/exp_positions.py [N] [SEEDS]
TFIM ring at the critical point (J = h = 1), transformer with the default size, Adam (learning rate
0.01), 400 steps on the exact energy (all 2**N configurations), for both position kinds and each seed.
Relative error against exact diagonalisation at the last step. Writes results/exp_positions_n{N}.json.
"""
import json
import sys
import time

import jax
import numpy as np

from nqs import ed, optim
from nqs import transformer as T
from nqs.hamiltonian import connected_from_pauli, tfim_pauli
from nqs.train import train

n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
STEPS, LR = 400, 0.01
connected = connected_from_pauli(tfim_pauli(n, 1.0, 1.0))
e0 = ed.ground_energy(n, 1.0, 1.0)
out = {"n": n, "j": 1.0, "h": 1.0, "steps": STEPS, "optimizer": f"adam {LR}", "e0": float(e0), "modes": {}}

for mode in ("absolute", "relative"):
    runs = []
    for seed in range(seeds):
        t0 = time.time()
        params = T.init_params(jax.random.PRNGKey(seed), n, position=mode)
        n_params = sum(int(x.size) for x in jax.tree_util.tree_leaves(params))
        _, hist = train(T.log_psi, params, n, connected, n_steps=STEPS, optimizer=optim.adam(LR))
        energy = np.array(hist["energy"])
        runs.append({"seed": seed, "n_params": n_params, "rel_error": float((energy[-1] - e0) / abs(e0))})
        print(f"{mode:8s} seed {seed}: {n_params} parameters, relative error {runs[-1]['rel_error']:+.1e} "
              f"({time.time() - t0:.0f}s)", flush=True)
    out["modes"][mode] = runs
with open(f"results/exp_positions_n{n}.json", "w") as f:
    json.dump(out, f, indent=1)
print("saved", f"results/exp_positions_n{n}.json")
