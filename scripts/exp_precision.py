"""Is the plateau of stochastic reconfiguration a limit of the arithmetic? 32 bit against 64 bit.

usage: python scripts/exp_precision.py
TFIM ring, N = 6, J = h = 1, RBM with N hidden units, SR (step 0.1) with the exact gradient, 400 steps,
the same random initialisation. Relative error at the last step in 32-bit and in 64-bit arithmetic.
Writes results/exp_precision_n6.json. (Each precision runs in its own process: the setting must be
made before any array is created.)
"""
import json
import subprocess
import sys

if len(sys.argv) > 1 and sys.argv[1] in ("32", "64"):
    import jax
    if sys.argv[1] == "64":
        jax.config.update("jax_enable_x64", True)
    from nqs import ed, optim
    from nqs.hamiltonian import connected_from_pauli, tfim_pauli
    from nqs.rbm import init_params, log_psi
    from nqs.train import train
    n, j, h, steps = 6, 1.0, 1.0, 400
    e0 = ed.ground_energy(n, j, h)
    params = init_params(jax.random.PRNGKey(0), n, n, scale=0.05)
    _, hist = train(log_psi, params, n, connected_from_pauli(tfim_pauli(n, j, h)), n_steps=steps,
                    optimizer=optim.sr(0.1))
    print(json.dumps({"bits": int(sys.argv[1]), "rel_error_last_step": float((hist["energy"][-1] - e0) / abs(e0)),
                      "rel_error_min_over_steps": float(min((e - e0) / abs(e0) for e in hist["energy"]))}))
else:
    out = {"n": 6, "j": 1.0, "h": 1.0, "optimizer": "SR 0.1", "steps": 400, "runs": []}
    for bits in ("32", "64"):
        r = subprocess.run([sys.executable, __file__, bits], capture_output=True, text=True, check=True)
        out["runs"].append(json.loads(r.stdout.strip().splitlines()[-1]))
        print(out["runs"][-1], flush=True)
    with open("results/exp_precision_n6.json", "w") as f:
        json.dump(out, f, indent=1)
    print("saved results/exp_precision_n6.json")
