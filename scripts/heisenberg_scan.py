"""RBM on the Heisenberg / J1-J2 ring against exact diagonalisation in the Sz = 0 sector (N up to 20)
or against DMRG (larger N, J2 = 0, run scripts/dmrg_reference.py first).

usage: python scripts/heisenberg_scan.py N [SEEDS] [J2 values, comma separated]
e.g.   python scripts/heisenberg_scan.py 12 3 0,0.2,0.4,0.5,0.6,0.8

For each J2 (J1 = 1) and seed: an RBM with ALPHA * N hidden units is trained with stochastic
reconfiguration on sampled energies, with swap moves that keep Sz = 0, for the Hamiltonian rotated
by the Marshall sign (nqs.hamiltonian.marshall_rotated). With the rotation, a real positive network
can describe the ground state when the Marshall sign rule holds (J2 = 0 exactly, nearly up to about
0.4 to 0.5); where the rule fails, the error shows what a positive amplitude cannot do. The energy is
measured as the mean local energy over 128 chains x 2000 samples. Also stored: how much of the exact
state's weight carries the Marshall sign (for a degenerate ground state, near J2 = 0.5, this number
depends on which ground state the eigensolver returns, so read it with care).
Writes results/heisenberg_rbm_n{N}.json. Energies are in Pauli units (s.s = XX + YY + ZZ).
"""
import json
import sys
import time

import jax
import numpy as np

from nqs import optim
from nqs.hamiltonian import connected_from_pauli, j1j2_pauli, marshall_rotated
from nqs.observables import sampled_energy
from nqs.rbm import init_params, log_psi
from nqs.sampling import init_chains_sz0, sample, train_sampled
from nqs.sparse_ed import ground_state_j1j2_sz0

ALPHA, STEPS, ETA, EPS = 2, 400, 0.02, 1e-3

n = int(sys.argv[1])
seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
j2_values = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0.0, 0.2, 0.4, 0.5, 0.6, 0.8]


def marshall_weight(vec, basis):
    """Share of the probability weight whose sign agrees with the Marshall rule (best of the two
    global signs)."""
    up_odd = sum(1 - ((basis >> (n - 1 - i)) & 1) for i in range(1, n, 2))
    sign = (1 - 2 * (up_odd % 2)) * np.sign(vec)
    w = vec**2
    return float(max(w[sign > 0].sum(), w[sign < 0].sum()))


out = {"n": n, "alpha": ALPHA, "steps": STEPS, "sr_eta": ETA, "sr_eps": EPS, "units": "Pauli",
       "j2": []}
path = f"results/heisenberg_rbm_n{n}.json"

for j2 in j2_values:
    if n <= 20:
        e0, vec, basis = ground_state_j1j2_sz0(n, 1.0, j2)
        weight, reference = marshall_weight(vec, basis), "exact diagonalisation (Sz = 0)"
    else:                                   # too large for exact diagonalisation: DMRG reference, J2 = 0 only
        assert j2 == 0.0, "beyond N = 20 the only reference is DMRG at J2 = 0 (scripts/dmrg_reference.py)"
        ref = json.load(open(f"results/dmrg_heisenberg_n{n}.json"))["runs"][-1]
        e0, weight = ref["energy_pauli"], None
        reference = f"DMRG, chi_max {ref['chi_max']} (scripts/dmrg_reference.py)"
    connected = marshall_rotated(connected_from_pauli(j1j2_pauli(n, 1.0, j2)))
    entry = {"j2": j2, "e0": e0, "e0_per_site": e0 / n, "marshall_weight": weight,
             "reference": reference, "runs": []}
    out["j2"].append(entry)
    for seed in range(seeds):
        t0 = time.time()
        params = init_params(jax.random.PRNGKey(seed), n, ALPHA * n, scale=0.05)
        params, hist = train_sampled(log_psi, params, n, connected, jax.random.PRNGKey(1000 + seed),
                                     n_steps=STEPS, n_chains=64, n_samples=32,
                                     optimizer=optim.sr(ETA, EPS), move="swap")
        key = jax.random.PRNGKey(5000 + seed)
        samples, _, rate = sample(log_psi, params, init_chains_sz0(key, 128, n), key, 2000, 50 * n, n,
                                  move="swap")
        e, err = (float(a) for a in sampled_energy(log_psi, params, samples, connected))
        e, err = e * n, err * n                                     # sampled_energy is per site
        collapsed = bool(float(rate) < 0.02 or err < 1e-9)          # frozen chains: nothing to trust
        entry["runs"].append({"seed": seed, "energy": e, "energy_err": err,
                              "rel_error": (e - e0) / abs(e0), "acceptance": float(rate),
                              "collapsed": collapsed})
        print(f"N={n} J2={j2}: seed {seed}  rel error {(e - e0) / abs(e0):+.2e}  "
              f"(+- {err / abs(e0):.1e})  acceptance {float(rate):.2f}"
              f"{'  COLLAPSED' if collapsed else ''}  ({time.time() - t0:.0f}s)", flush=True)
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
print("saved", path)
