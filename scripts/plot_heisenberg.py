"""Table and figure from results/heisenberg_rbm_n*.json (written by heisenberg_scan.py).

Writes results/heisenberg_rbm_table.md and docs/figures/heisenberg_marshall.png.
"""
import glob
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

files = sorted(glob.glob("results/heisenberg_rbm_n*.json"), key=lambda p: int(p.split("_n")[-1][:-5]))
data = [json.load(open(f)) for f in files]
if not data:
    raise SystemExit("no results/heisenberg_rbm_n*.json found")

lines = ["| N | J2/J1 | Marshall-sign weight of the exact state (- : no exact state) | seeds | collapsed | relative error "
         "(mean of the others) | min | max |",
         "|---|---|---|---|---|---|---|---|"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
markers = {12: "o", 16: "s", 20: "^"}
colours = {12: "C0", 16: "C1", 20: "C2"}
for d in data:
    n = d["n"]
    xs, ws = [], []
    for entry in d["j2"]:
        runs = entry["runs"]
        good = [r["rel_error"] for r in runs if not r["collapsed"]]
        n_col = sum(r["collapsed"] for r in runs)
        mw = entry["marshall_weight"]
        lines.append(f"| {n} | {entry['j2']} | {'-' if mw is None else format(mw, '.6f')} | {len(runs)} | {n_col} | "
                     + (f"{np.mean(good):+.1e} | {min(good):+.1e} | {max(good):+.1e} |" if good
                        else "- | - | - |"))
        for r in runs:
            y = max(abs(r["rel_error"]), 1e-8)
            axes[0].plot(entry["j2"], y, markers.get(n, "o"), color=colours.get(n, "C4"), alpha=0.8)
            if r["collapsed"]:                                       # ring the collapsed runs
                axes[0].plot(entry["j2"], y, "x", color="k", markersize=11)
        if mw is not None:
            xs.append(entry["j2"])
            ws.append(max(1.0 - mw, 1e-8))
    axes[0].plot([], [], markers.get(n, "o"), color=colours.get(n, "C4"), label=f"N = {n}")
    if xs:                                                          # N > 20 has no ED state, so no sign weight
        axes[1].plot(xs, ws, markers.get(n, "o") + "-", color=colours.get(n, "C4"), label=f"N = {n}")

axes[0].plot([], [], "x", color="k", markersize=11, label="collapsed run")
axes[0].set_yscale("log")
axes[0].set_xlabel("J2 / J1")
axes[0].set_ylabel("|relative energy error| against ED (one point per seed)")
axes[0].set_title("RBM with Marshall-rotated Hamiltonian")
axes[0].legend()
axes[1].set_yscale("log")
axes[1].set_xlabel("J2 / J1")
axes[1].set_ylabel("1 - weight with the Marshall sign (exact state)")
axes[1].set_title("Marshall sign rule in the exact ground state")
axes[1].legend()
fig.tight_layout()
fig.savefig("docs/figures/heisenberg_marshall.png", dpi=150)
fig.savefig(("docs/figures/heisenberg_marshall.png").replace(".png", ".pdf"))

with open("results/heisenberg_rbm_table.md", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
print("wrote results/heisenberg_rbm_table.md and docs/figures/heisenberg_marshall.png")
