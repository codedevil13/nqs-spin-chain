"""Half-chain entanglement entropy of the trained RBM against sparse ED, across the transition.

usage: python scripts/exp_entanglement.py N [SEEDS] [STEPS]
Each field is trained from scratch (stochastic reconfiguration on sampled energies, as in
physics_scan.py). The entropy is computed exactly from the full amplitude vector of the
trained state (2^N amplitudes), so there is no sampling noise in it, only the training error.
Cut: the first N/2 sites against the rest (a ring, so the cut has two boundaries).
Writes results/exp_entanglement_n{N}.json.
"""
import json
import sys
import time

import jax

from nqs import optim
from nqs.entanglement import amplitudes, renyi2_entropy, von_neumann_entropy
from nqs.hamiltonian import connected_from_pauli, tfim_pauli
from nqs.rbm import init_params, log_psi
from nqs.sampling import train_sampled
from nqs.sparse_ed import ground_state_sparse

n = int(sys.argv[1])
seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 250
fields = [0.4, 0.6, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.5, 2.0]
j = 1.0

out = {"n": n, "steps": steps, "fields": fields, "results": []}
for h in fields:
    connected = connected_from_pauli(tfim_pauli(n, j, h))
    e0, vec = ground_state_sparse(n, j, h)
    row = {"h": h, "ed": {"s1": von_neumann_entropy(vec, n), "s2": renyi2_entropy(vec, n)},
           "nqs": []}
    for seed in range(seeds):
        t0 = time.time()
        params, _ = train_sampled(log_psi, init_params(jax.random.PRNGKey(seed), n, n, scale=0.05),
                                  n, connected, jax.random.PRNGKey(100 + seed), n_steps=steps,
                                  optimizer=optim.sr(0.05), n_chains=64, n_samples=32)
        psi = amplitudes(log_psi, params, n)
        row["nqs"].append({"seed": seed, "s1": von_neumann_entropy(psi, n),
                           "s2": renyi2_entropy(psi, n),
                           "overlap_with_ed": float(abs(psi @ vec))})
        print(f"N={n} h={h:<4} seed {seed}: S1 {row['nqs'][-1]['s1']:.4f} (ED {row['ed']['s1']:.4f})"
              f"  S2 {row['nqs'][-1]['s2']:.4f} (ED {row['ed']['s2']:.4f})"
              f"  overlap with ED {row['nqs'][-1]['overlap_with_ed']:.5f}  {time.time() - t0:.0f}s",
              flush=True)
    out["results"].append(row)
    with open(f"results/exp_entanglement_n{n}.json", "w") as f:
        json.dump(out, f, indent=1)
print("saved", f"results/exp_entanglement_n{n}.json")
