"""RBM vs autoregressive transformer on the TFIM ring, plus the trained attention maps."""
import json

import jax
import matplotlib.pyplot as plt
import numpy as np

from nqs import ed, optim
from nqs import transformer as T
from nqs.hamiltonian import connected_from_pauli, tfim_pauli
from nqs.rbm import init_params as rbm_init
from nqs.rbm import log_psi as rbm_log_psi
from nqs.train import train

n, j, h = 8, 1.0, 1.0
connected = connected_from_pauli(tfim_pauli(n, j, h))
e0 = ed.ground_energy(n, j, h)
key = jax.random.PRNGKey(0)
rbm0 = rbm_init(key, n, n, scale=0.05)
tf0 = T.init_params(key, n)

runs = {"RBM + Adam": (rbm_log_psi, rbm0, optim.adam(0.01), 400),
        "RBM + SR": (rbm_log_psi, rbm0, optim.sr(0.1), 200),
        "transformer + Adam": (T.log_psi, tf0, optim.adam(0.01), 400),
        "transformer + SR": (T.log_psi, tf0, optim.sr(0.05), 150)}

fig = plt.figure(figsize=(11, 4))
saved = {"n": n, "j": j, "h": h, "e0": float(e0), "runs": {}}
ax = fig.add_subplot(1, 3, (1, 2))
trained = None
for name, (lp, p0, opt, steps) in runs.items():
    params, hist = train(lp, p0, n, connected, n_steps=steps, optimizer=opt)
    rel = (np.array(hist["energy"]) - e0) / abs(e0)
    ax.semilogy(rel, label=name)
    saved["runs"][name] = {"steps": steps, "final_rel_error": float(rel[-1])}
    if name == "transformer + Adam":
        trained = params
ax.set(xlabel="step", ylabel="(E - E0) / |E0|", title=f"exact gradient, N={n}, J=h=1")
ax.legend()

s = np.ones(n)
s[[1, 4]] = -1.0
_, att = T.logits(trained, s, return_attention=True)
ax2 = fig.add_subplot(1, 3, 3)
ax2.imshow(np.asarray(att[0, 0]), cmap="viridis")
ax2.set(xlabel="key site (attended to)", ylabel="query site", title="attention, head 0")
fig.tight_layout()
fig.savefig("docs/figures/transformer_n8.png", dpi=120)
fig.savefig(("docs/figures/transformer_n8.png").replace(".png", ".pdf"))
json.dump(saved, open("results/transformer_n8.json", "w"), indent=1)
print("saved docs/figures/transformer_n8.png and results/transformer_n8.json")
