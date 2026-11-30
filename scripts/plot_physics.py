"""Plots and a table from the files written by scripts/physics_scan.py (results/*.json).

Everything is shown as a difference from sparse ED, with the Monte Carlo error bar of each
measurement, so a deviation can be compared with its noise.
"""
import glob
import json

import matplotlib.pyplot as plt
import numpy as np

runs = {}
for path in sorted(glob.glob("results/physics_scan_*_n*.json")):
    with open(path) as f:
        d = json.load(f)
    runs[(d["ansatz"], d["n"])] = d
if not runs:
    raise SystemExit("no results/physics_scan_*.json found: run scripts/physics_scan.py first")

colours = {"rbm": "tab:blue", "transformer": "tab:green"}
markers = {12: "o", 16: "s", 20: "^"}
linestyles = {12: ":", 16: "--", 20: "-"}


def per_seed(d, key, err_key=None):
    """arrays (n_seeds, n_fields): values, error bars, and the exact reference (n_fields,)."""
    fields = np.array([r["h"] for r in d["results"]])
    ref = np.array([r["ed"][key] for r in d["results"]])
    val = np.array([[s[key] for s in r["nqs"]] for r in d["results"]]).T
    err = None if err_key is None else np.array([[s[err_key] for s in r["nqs"]] for r in d["results"]]).T
    return fields, val, err, ref


# 1. differences from ED against the field
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
titles = {"e_per_site": "energy per site: relative difference", "mx": "<X>: NQS - ED",
          "mz2": "<mz^2>: NQS - ED"}
for (ansatz, n), d in runs.items():
    for ax, key, err_key in zip(axes, ("e_per_site", "mx", "mz2"), ("e_err", "mx_err", "mz2_err")):
        fields, val, err, ref = per_seed(d, key, err_key)
        scale = np.abs(ref) if key == "e_per_site" else 1.0
        diff, bar = (val - ref) / scale, err / scale
        offset = 0.004 * (list(runs).index((ansatz, n)) - len(runs) / 2)
        for k in range(diff.shape[0]):
            ax.errorbar(fields + offset, diff[k], yerr=bar[k], fmt=markers[n], ms=3.5, lw=0.8,
                        color=colours[ansatz], alpha=0.8,
                        label=f"{ansatz} N={n}" if k == 0 else None)
for ax, key in zip(axes, titles):
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(1.0, color="gray", ls=":", lw=1)
    ax.set(xlabel="field h  (J = 1, transition at h = 1)", title=titles[key])
axes[0].legend(fontsize=8)
fig.suptitle("Trained states against sparse ED (one point per seed, bars: Monte Carlo error of the measurement)")
fig.tight_layout()
fig.savefig("docs/figures/physics_errors.png", dpi=120)
fig.savefig(("docs/figures/physics_errors.png").replace(".png", ".pdf"))

# 2. correlations: C(r) against ED at three fields, and the critical point on log-log axes
n_cmp = 16
fig, axes = plt.subplots(1, 4, figsize=(16, 3.9))
for ax, h in zip(axes[:3], (0.6, 1.0, 1.5)):
    ed = None
    for (ansatz, n), d in runs.items():
        if n != n_cmp:
            continue
        row = next((r for r in d["results"] if abs(r["h"] - h) < 1e-9), None)
        if row is None:
            continue
        r_axis = np.arange(1, n // 2 + 1)
        zz = np.array([s["zz"] for s in row["nqs"]])[:, 1:]
        err = np.array([s["zz_err"] for s in row["nqs"]])[:, 1:]
        ax.errorbar(r_axis, zz.mean(axis=0), yerr=err.mean(axis=0), fmt="o", ms=4,
                    color=colours[ansatz], label=f"{ansatz} (mean of seeds)")
        ed = np.array(row["ed"]["zz"])[1:]
    if ed is not None:
        ax.plot(r_axis, ed, "k-", lw=1, label="ED")
    ax.set(xlabel="distance r", ylabel="<Z_0 Z_r>", title=f"N={n_cmp}, h = {h}")
axes[0].legend(fontsize=8)
for (ansatz, n), d in runs.items():
    row = next((r for r in d["results"] if abs(r["h"] - 1.0) < 1e-9), None)
    if row is None:
        continue
    r_axis = np.arange(1, n // 2 + 1)
    axes[3].loglog(r_axis, np.array(row["ed"]["zz"])[1:], linestyles[n], color="k", lw=1,
                   label=f"ED N={n}" if ansatz == "rbm" else None)
    axes[3].loglog(r_axis, np.mean([s["zz"] for s in row["nqs"]], axis=0)[1:], markers[n], ms=4,
                   color=colours[ansatz], label=f"{ansatz} N={n}")
axes[3].set(xlabel="distance r", ylabel="<Z_0 Z_r>", title="critical point h = 1 (log-log)")
axes[3].legend(fontsize=7)
fig.tight_layout()
fig.savefig("docs/figures/physics_correlations.png", dpi=120)
fig.savefig(("docs/figures/physics_correlations.png").replace(".png", ".pdf"))

# 3. raw table
lines = ["| ansatz | N | h | E/N ED | E/N NQS (mean of seeds) | rel. diff | error bar (rel) | <X> ED | <X> NQS | mz2 ED | mz2 NQS | seeds |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for (ansatz, n), d in sorted(runs.items()):
    for r in d["results"]:
        e = np.array([s["e_per_site"] for s in r["nqs"]])
        e_err = np.mean([s["e_err"] for s in r["nqs"]])
        mx = np.mean([s["mx"] for s in r["nqs"]])
        mz = np.mean([s["mz2"] for s in r["nqs"]])
        ed = r["ed"]
        lines.append(f"| {ansatz} | {n} | {r['h']} | {ed['e_per_site']:.5f} | {e.mean():.5f} | "
                     f"{(e.mean() - ed['e_per_site']) / abs(ed['e_per_site']):+.1e} | "
                     f"{e_err / abs(ed['e_per_site']):.1e} | {ed['mx']:.4f} | {mx:.4f} | "
                     f"{ed['mz2']:.4f} | {mz:.4f} | {len(e)} |")
with open("results/physics_scan_table.md", "w") as f:
    f.write("\n".join(lines) + "\n")
print("saved docs/figures/physics_errors.png, docs/figures/physics_correlations.png, results/physics_scan_table.md")
