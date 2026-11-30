"""Train the RBM on the TFIM ring with exact gradients and plot energy and variance."""
import jax
import matplotlib.pyplot as plt
import numpy as np

from nqs import ed
from nqs.hamiltonian import connected_from_pauli, tfim_pauli
from nqs.rbm import init_params, log_psi
from nqs.train import train

n, j, h = 6, 1.0, 1.0
connected = connected_from_pauli(tfim_pauli(n, j, h))
e0 = ed.ground_energy(n, j, h)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
for eta in (0.01, 0.05, 0.2):
    params = init_params(jax.random.PRNGKey(0), n, n, scale=0.05)
    _, hist = train(log_psi, params, n, connected, eta=eta, n_steps=1000)
    rel_err = (np.array(hist["energy"]) - e0) / abs(e0)
    ax1.semilogy(rel_err, label=f"eta = {eta}")
    ax2.semilogy(hist["variance"], label=f"eta = {eta}")

ax1.set(xlabel="step", ylabel="(E - E0) / |E0|", title=f"RBM vs ED, N={n}, J=h=1")
ax2.set(xlabel="step", ylabel="Var(E_loc)", title="local-energy variance")
ax1.legend()
fig.tight_layout()
fig.savefig("docs/figures/training_n6.png", dpi=120)
fig.savefig(("docs/figures/training_n6.png").replace(".png", ".pdf"))
print("saved docs/figures/training_n6.png")
