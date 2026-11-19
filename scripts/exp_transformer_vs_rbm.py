"""RBM against autoregressive transformer on the TFIM ring, exact gradient, with run times.

usage: python scripts/exp_transformer_vs_rbm.py [N]
TFIM ring at the critical point (J = h = 1), default N = 10, all 2**N configurations summed exactly.
RBM with N hidden units (SR 0.1, 200 steps; Adam 0.01, 400 steps) and the default transformer (Adam 0.01,
400 steps). The time includes the compilation of the first call. The run lengths differ between rows, so the
times are not a like-for-like comparison. Writes results/exp_transformer_vs_rbm_n{N}.json.
"""
import json
import sys
import time

import jax

from nqs import ed, optim
from nqs import transformer as T
from nqs.hamiltonian import connected_from_pauli, tfim_pauli
from nqs.rbm import init_params as rbm_init
from nqs.rbm import log_psi as rbm_log_psi
from nqs.train import train

n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
connected = connected_from_pauli(tfim_pauli(n, 1.0, 1.0))
e0 = ed.ground_energy(n, 1.0, 1.0)
key = jax.random.PRNGKey(0)
rbm0, tf0 = rbm_init(key, n, n, scale=0.05), T.init_params(key, n)
runs = {"RBM + SR": (rbm_log_psi, rbm0, optim.sr(0.1), 200),
        "RBM + Adam": (rbm_log_psi, rbm0, optim.adam(0.01), 400),
        "transformer + Adam": (T.log_psi, tf0, optim.adam(0.01), 400)}
out = {"n": n, "e0": float(e0), "runs": {}}
for name, (lp, p0, opt, steps) in runs.items():
    t0 = time.time()
    _, hist = train(lp, p0, n, connected, n_steps=steps, optimizer=opt)
    seconds = time.time() - t0
    out["runs"][name] = {"steps": steps, "rel_error": float((hist["energy"][-1] - e0) / abs(e0)),
                         "seconds": round(seconds, 1),
                         "n_params": sum(int(x.size) for x in jax.tree_util.tree_leaves(p0))}
    print(name, out["runs"][name], flush=True)
with open(f"results/exp_transformer_vs_rbm_n{n}.json", "w") as f:
    json.dump(out, f, indent=1)
print("saved", f"results/exp_transformer_vs_rbm_n{n}.json")
