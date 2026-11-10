"""Compare plain gradient descent, Adam and stochastic reconfiguration on the TFIM ring."""
import jax
import matplotlib.pyplot as plt
import numpy as np

from nqs import ed, optim
from nqs.hamiltonian import connected_from_pauli, tfim_pauli
from nqs.rbm import init_params, log_psi
from nqs.sampling import train_sampled
from nqs.train import train

n, j, h, steps = 6, 1.0, 1.0, 400
connected = connected_from_pauli(tfim_pauli(n, j, h))
e0 = ed.ground_energy(n, j, h)
params = init_params(jax.random.PRNGKey(0), n, n, scale=0.05)
optimisers = {"gradient descent (0.05)": optim.sgd(0.05),
              "Adam (0.01)": optim.adam(0.01),
              "SR (0.1)": optim.sr(0.1)}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for name, opt in optimisers.items():
    _, hist = train(log_psi, params, n, connected, n_steps=steps, optimizer=opt)
    ax1.semilogy((np.array(hist["energy"]) - e0) / abs(e0), label=name)
    _, hist = train_sampled(log_psi, params, n, connected, jax.random.PRNGKey(1),
                            n_steps=steps, optimizer=opt)
    ax2.semilogy(np.abs(np.array(hist["energy"]) - e0) / abs(e0), label=name, alpha=0.8)

ax1.set(xlabel="step", ylabel="|E - E0| / |E0|", title=f"exact gradient, N={n}, J=h=1")
ax2.set(xlabel="step", title="Monte Carlo, 2048 samples/step")
ax1.legend()
fig.tight_layout()
fig.savefig("docs/figures/optimisers_n6.png", dpi=120)
print("saved docs/figures/optimisers_n6.png")
