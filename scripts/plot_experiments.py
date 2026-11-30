"""Plots and tables for scripts/exp_capacity.py and scripts/exp_entanglement.py."""
import glob
import json

import matplotlib.pyplot as plt
import numpy as np

# ---- 1. optimisation limit or ansatz limit ----
cap = {}
for path in sorted(glob.glob("results/exp_capacity_n*_alpha*.json")):
    with open(path) as f:
        d = json.load(f)
    cap[d["alpha"]] = d

if cap:
    fig, ax = plt.subplots(figsize=(6, 4.2))
    lines = ["| hidden units / N | parameters | steps | rel. error per seed | error bar of the measurement |",
             "|---|---|---|---|---|"]
    for alpha, d in sorted(cap.items()):
        steps = np.array([p["steps"] for p in d["runs"][0]["points"]])
        for k, run in enumerate(d["runs"]):
            pts = run["points"]
            ax.errorbar([p["steps"] for p in pts], [abs(p["rel_error"]) for p in pts],
                        yerr=[p["rel_err_bar"] for p in pts], marker="o", ms=4, lw=1,
                        color=f"C{list(sorted(cap)).index(alpha)}", alpha=0.85,
                        label=f"alpha = {alpha} ({run['n_params']} params)" if k == 0 else None)
        for i, s in enumerate(steps):
            vals = [r["points"][i]["rel_error"] for r in d["runs"] if len(r["points"]) > i]
            errs = [r["points"][i]["rel_err_bar"] for r in d["runs"] if len(r["points"]) > i]
            lines.append(f"| {alpha} | {d['runs'][0]['n_params']} | {s} | "
                         f"{', '.join(f'{v:+.1e}' for v in vals)} | {', '.join(f'{e:.1e}' for e in errs)} |")
    first = next(iter(cap.values()))
    ax.set(xscale="log", yscale="log", xlabel="SR training steps",
           ylabel="|E/N - ED| / |ED|", title=f"RBM at h = J = 1, N = {first['n']}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("docs/figures/exp_capacity.png", dpi=120)
    fig.savefig(("docs/figures/exp_capacity.png").replace(".png", ".pdf"))
    with open("results/exp_capacity_table.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("saved docs/figures/exp_capacity.png and results/exp_capacity_table.md")

# ---- 2. entanglement entropy ----
ent = {}
for path in sorted(glob.glob("results/exp_entanglement_n*.json")):
    with open(path) as f:
        d = json.load(f)
    ent[d["n"]] = d

if ent:
    markers = {12: "o", 16: "s", 20: "^"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    lines = ["| N | h | S1 ED | S1 NQS (mean of seeds) | S1 difference | S2 ED | S2 NQS | 1 - overlap with ED (mean) | seeds |",
             "|---|---|---|---|---|---|---|---|---|"]
    for n, d in sorted(ent.items()):
        fields = np.array([r["h"] for r in d["results"]])
        ed = np.array([r["ed"]["s1"] for r in d["results"]])
        nqs = np.array([[s["s1"] for s in r["nqs"]] for r in d["results"]])      # (fields, seeds)
        miss = np.array([[1 - s["overlap_with_ed"] for s in r["nqs"]] for r in d["results"]])
        axes[0].plot(fields, ed, "-", color="k", alpha=0.35 + 0.2 * (n > 12), lw=1,
                     label=f"ED N={n}")
        axes[0].plot(np.repeat(fields[:, None], nqs.shape[1], 1), nqs, markers[n], ms=4,
                     color=f"C{list(sorted(ent)).index(n)}", alpha=0.8)
        axes[0].plot([], [], markers[n], color=f"C{list(sorted(ent)).index(n)}", label=f"RBM N={n}")
        colour = f"C{list(sorted(ent)).index(n)}"
        for k in range(nqs.shape[1]):                      # one marker per seed, one legend entry per N
            axes[1].plot(fields, nqs[:, k] - ed, markers[n], ms=4, color=colour, alpha=0.8,
                         label=f"N={n}" if k == 0 else None)
            axes[2].semilogy(fields, np.maximum(miss[:, k], 1e-9), markers[n], ms=4, color=colour,
                             alpha=0.8, label=f"N={n}" if k == 0 else None)
        for r, e1, m in zip(d["results"], nqs.mean(axis=1), miss.mean(axis=1)):
            lines.append(f"| {n} | {r['h']} | {r['ed']['s1']:.4f} | {e1:.4f} | {e1 - r['ed']['s1']:+.1e} | "
                         f"{r['ed']['s2']:.4f} | {np.mean([s['s2'] for s in r['nqs']]):.4f} | "
                         f"{m:.1e} | {len(r['nqs'])} |")
    axes[0].set(xlabel="field h", ylabel="half-chain entropy S", title="von Neumann entropy S1")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set(xlabel="field h", ylabel="S1(NQS) - S1(ED)", title="entropy error")
    axes[2].set(xlabel="field h", ylabel="1 - |<NQS|ED>|", title="infidelity with the ED state")
    for ax in axes:
        ax.axvline(1.0, color="gray", ls=":", lw=1)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("docs/figures/exp_entanglement.png", dpi=120)
    fig.savefig(("docs/figures/exp_entanglement.png").replace(".png", ".pdf"))
    with open("results/exp_entanglement_table.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("saved docs/figures/exp_entanglement.png and results/exp_entanglement_table.md")
