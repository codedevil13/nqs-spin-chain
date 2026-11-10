"""Scan the transverse field h across the Ising transition: trained NQS against sparse ED.

usage: python scripts/physics_scan.py ANSATZ N [STEPS] [SEEDS] [FIELDS]
    ANSATZ  rbm (Metropolis sampling) or transformer (exact autoregressive sampling)
    N       ring length, 12 to 20 (sparse ED stays cheap up to 20)
    FIELDS  optional comma-separated list of h values, for example 0.6,1.0,1.5
Every h is trained from scratch with stochastic reconfiguration on sampled energies, then
observables are measured on many independent chains (RBM: 256 x 4000 samples, transformer:
128 x 1000). The energy is the mean local energy, which has far lower variance than building
it from <ZZ> and <X>. Results go to
results/physics_scan_{ansatz}_n{N}.json: for each h the ED values and, per seed, the NQS values
with error bars. J = 1 throughout.
"""
import json
import sys
import time

import jax
import numpy as np

from nqs import optim
from nqs import transformer as T
from nqs.hamiltonian import connected_from_pauli, tfim_pauli
from nqs.observables import sampled_energy, sampled_observables
from nqs.rbm import init_params as rbm_init
from nqs.rbm import log_psi as rbm_log_psi
from nqs.sampling import init_chains, sample, train_sampled
from nqs.sparse_ed import ground_state_sparse, state_observables

ansatz, n = sys.argv[1], int(sys.argv[2])
steps = int(sys.argv[3]) if len(sys.argv) > 3 else (250 if ansatz == "rbm" else 150)
seeds = int(sys.argv[4]) if len(sys.argv) > 4 else (3 if ansatz == "rbm" else 1)
fields = ([float(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5
          else [0.4, 0.6, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.5, 2.0])
j = 1.0

if ansatz == "rbm":
    log_psi = rbm_log_psi
    make_params = lambda key: rbm_init(key, n, n, scale=0.05)
    sampler = None
else:
    log_psi = T.log_psi
    make_params = lambda key: T.init_params(key, n)
    sampler = T.sample

out = {"ansatz": ansatz, "n": n, "steps": steps, "fields": fields, "results": []}
for h in fields:
    connected = connected_from_pauli(tfim_pauli(n, j, h))
    e0, vec = ground_state_sparse(n, j, h)
    ed = state_observables(vec, n)
    row = {"h": h, "ed": {"e_per_site": e0 / n, "mx": ed["mx"], "mz2": ed["mz2"],
                          "zz": ed["zz"].tolist()}, "nqs": []}
    for seed in range(seeds):
        t0 = time.time()
        params, hist = train_sampled(log_psi, make_params(jax.random.PRNGKey(seed)), n, connected,
                                     jax.random.PRNGKey(100 + seed), n_steps=steps,
                                     optimizer=optim.sr(0.05), n_chains=64, n_samples=32,
                                     sampler=sampler)
        key = jax.random.PRNGKey(1000 + seed)
        if sampler is None:
            states = init_chains(key, 256, n)
            samples, _, rate = sample(log_psi, params, states, key, 4000, 50 * n, n)
        else:
            samples, rate = T.sample(params, key, (128, 1000)), 1.0
        obs = sampled_observables(log_psi, params, samples)
        e_site, e_err = (float(a) for a in sampled_energy(log_psi, params, samples, connected))
        zz, zz_err = (np.asarray(a) for a in obs["zz"])
        mx, mx_err = (float(a) for a in obs["mx"])
        mz2, mz2_err = (float(a) for a in obs["mz2"])
        row["nqs"].append({"seed": seed, "e_per_site": float(e_site), "e_err": e_err,
                           "mx": mx, "mx_err": mx_err, "mz2": mz2, "mz2_err": mz2_err,
                           "zz": zz.tolist(), "zz_err": zz_err.tolist(),
                           "train_energy_last20": float(np.mean(hist["energy"][-20:])) / n,
                           "acceptance": float(rate), "seconds": time.time() - t0})
        rel = (e_site - e0 / n) / abs(e0 / n)
        print(f"{ansatz} N={n} h={h:<4} seed {seed}: E/N {e_site:.5f} (ED {e0 / n:.5f}, rel {rel:+.1e})"
              f"  mx {mx:.4f} (ED {ed['mx']:.4f})  {time.time() - t0:.0f}s", flush=True)
    out["results"].append(row)
    with open(f"results/physics_scan_{ansatz}_n{n}.json", "w") as f:
        json.dump(out, f, indent=1)
print("saved", f"results/physics_scan_{ansatz}_n{n}.json")
