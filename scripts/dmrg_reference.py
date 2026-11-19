"""DMRG reference energies for the antiferromagnetic Heisenberg ring (J2 = 0), for sizes beyond exact
diagonalisation. Optional dependency: pip install physics-tenpy (not needed for the tests).

usage: python scripts/dmrg_reference.py N CHI [CHI ...]
e.g.   python scripts/dmrg_reference.py 32 200 300

Finite DMRG on a periodic ring (two-site updates, Sz conserved, start from a Neel product state) for
each maximal bond dimension CHI. The energy is reported in the repo's Pauli units (4 times the spin-1/2
S.S convention of TeNPy). Comparing two bond dimensions shows whether the energy has converged. Writes
results/dmrg_heisenberg_n{N}.json. At N = 12 and 16 the result can be compared with exact
diagonalisation (nqs.sparse_ed.ground_state_j1j2_sz0).
"""
import json
import logging
import sys
import time
import warnings

from tenpy.algorithms import dmrg
from tenpy.models.spins import SpinModel
from tenpy.networks.mps import MPS

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

n = int(sys.argv[1])
chis = [int(x) for x in sys.argv[2:]] or [100, 200]
assert n % 2 == 0

out = {"n": n, "j2": 0.0, "units": "Pauli (4 x S.S)", "boundary": "periodic ring", "runs": []}
for chi in chis:
    t0 = time.time()
    model = SpinModel({"lattice": "Chain", "L": n, "S": 0.5, "Jx": 1.0, "Jy": 1.0, "Jz": 1.0, "hz": 0.0,
                       "bc_MPS": "finite", "bc_x": "periodic", "conserve": "Sz"})
    psi = MPS.from_product_state(model.lat.mps_sites(), ["up", "down"] * (n // 2), bc="finite")
    engine = dmrg.TwoSiteDMRGEngine(psi, model, {"trunc_params": {"chi_max": chi, "svd_min": 1e-10},
                                                 "max_sweeps": 60, "mixer": True})
    e_s, psi = engine.run()
    run = {"chi_max": chi, "chi_used": int(max(psi.chi)), "energy_s_units": float(e_s),
           "energy_pauli": 4.0 * float(e_s), "seconds": round(time.time() - t0, 1)}
    out["runs"].append(run)
    print(f"N={n} ring, chi_max {chi}: E = {run['energy_pauli']:.8f} (Pauli units), chi used "
          f"{run['chi_used']}, {run['seconds']}s", flush=True)
    with open(f"results/dmrg_heisenberg_n{n}.json", "w") as f:
        json.dump(out, f, indent=1)
if len(out["runs"]) > 1:
    d = abs(out["runs"][-1]["energy_pauli"] - out["runs"][-2]["energy_pauli"])
    print(f"change between the last two bond dimensions: {d:.2e}")
print("saved", f"results/dmrg_heisenberg_n{n}.json")
