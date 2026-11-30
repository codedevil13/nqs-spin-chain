"""Train the RBM with Monte Carlo estimates and compare with exact-gradient training."""
import json

import jax
import matplotlib.pyplot as plt
import numpy as np

from nqs import ed
from nqs.hamiltonian import connected_from_pauli, tfim_pauli
from nqs.rbm import init_params, log_psi
from nqs.sampling import train_sampled
from nqs.train import train

n, j, h, eta, steps = 6, 1.0, 1.0, 0.05, 600
connected = connected_from_pauli(tfim_pauli(n, j, h))
e0 = ed.ground_energy(n, j, h)
params = init_params(jax.random.PRNGKey(0), n, n, scale=0.05)

_, exact_hist = train(log_psi, params, n, connected, eta=eta, n_steps=steps)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
exact_rel = (np.array(exact_hist["energy"]) - e0) / abs(e0)
ax1.semilogy(exact_rel, "k", label="exact gradient")
saved = {"n": n, "j": j, "h": h, "eta": eta, "steps": steps, "e0": float(e0), "exact_gradient_final_rel_error": float(exact_rel[-1]), "sampled": {}}

for n_samples in (8, 64):
    _, hist = train_sampled(log_psi, params, n, connected, jax.random.PRNGKey(1), eta=eta,
                            n_steps=steps, n_chains=64, n_samples=n_samples)
    e = np.array(hist["energy"])
    ax1.semilogy(np.abs(e - e0) / abs(e0), alpha=0.7, label=f"sampled, {64 * n_samples} samples/step")
    ax2.plot(hist["error"], label=f"{64 * n_samples} samples/step")
    saved["sampled"][str(64 * n_samples)] = {"error_bar_first_step": float(hist["error"][0]),
        "error_bar_last_step": float(hist["error"][-1]), "mean_acceptance": float(np.mean(hist["acceptance"])),
        "abs_rel_error_last_step": float(abs(e[-1] - e0) / abs(e0))}

ax1.set(xlabel="step", ylabel="|E - E0| / |E0|", title=f"RBM vs ED, N={n}, J=h=1")
ax2.set(xlabel="step", ylabel="Monte Carlo error bar on E", yscale="log", title="error bar")
ax1.legend()
ax2.legend()
fig.tight_layout()
fig.savefig("docs/figures/sampling_n6.png", dpi=120)
fig.savefig(("docs/figures/sampling_n6.png").replace(".png", ".pdf"))
json.dump(saved, open("results/sampling_n6.json", "w"), indent=1)
print("saved docs/figures/sampling_n6.png and results/sampling_n6.json")
