"""Slope of the half-chain entropy S1 against ln N at h = 1 (CFT: S1 = (c/3) ln N + const, c = 1/2 gives 1/6).

Reads results/exp_entanglement_n{12,16,20}.json and writes results/entropy_slope.json.
Least-squares line through the three sizes, for ED and for the trained RBM (mean over seeds at each size).
"""
import json

import numpy as np

sizes = (12, 16, 20)
s_ed, s_nqs = [], []
for n in sizes:
    d = json.load(open(f"results/exp_entanglement_n{n}.json"))
    entry = next(e for e in d["results"] if abs(e["h"] - 1.0) < 1e-9)
    s_ed.append(entry["ed"]["s1"])
    s_nqs.append(float(np.mean([r["s1"] for r in entry["nqs"]])))

x = np.log(sizes)
out = {"h": 1.0, "sizes": list(sizes), "s1_ed": s_ed, "s1_nqs_mean": s_nqs, "cft_slope_c_half": 1 / 6}
for name, s in (("ed", s_ed), ("nqs", s_nqs)):
    out[f"slope_{name}"] = float(np.polyfit(x, s, 1)[0])
    out[f"pairwise_slopes_{name}"] = [float((s[i + 1] - s[i]) / (x[i + 1] - x[i])) for i in range(2)]
json.dump(out, open("results/entropy_slope.json", "w"), indent=1)
print(json.dumps(out, indent=1))
