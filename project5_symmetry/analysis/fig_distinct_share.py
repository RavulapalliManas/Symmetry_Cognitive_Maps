"""Distinct share against prediction horizon, C2 arena (parent recomputation). Inputs: Report/data/distinct_share_horizon.json, distinct_share_step0.json. Output: Report/biorxiv_updated/figures/fig_distinct_share.pdf"""
import json, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(__file__), ".."); plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
d = json.load(open(f"{R}/Report/data/distinct_share_horizon.json")); z = json.load(open(f"{R}/Report/data/distinct_share_step0.json"))
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for sig, col, lab in (("full", "#1F4E79", "full heading"), ("parity", "#E07B39", "flip")):
    for x, k in enumerate(("T_k0", "T_k1", "T_k5")):
        v = [s for kk, sg, s in d if kk == k and sg == sig][0]; assert len(v) == 3
        ax.plot(np.full(3, x) + (.08 if sig == "full" else -.08), v, "o", color=col, ms=4, mec="w", mew=.4)
    ax.plot(range(3), [np.mean([s for kk, sg, s in d if kk == k and sg == sig][0]) for k in ("T_k0", "T_k1", "T_k5")], color=col, lw=1, label=lab)
    s0 = [r["odd_share"] for r in z if r["kind"] == "step0" and r["sig"] == sig]; assert len(s0) == 3
    ax.plot(np.full(3, -.8), s0, "s", color=col, ms=3.5, mfc="none")
ax.set_xticks([-.8, 0, 1, 2], ["untrained", "0\n(reconstruct)", "1", "5"]); ax.set_xlabel("prediction horizon in training (views)"); ax.set_ylabel("distinct share of state variance"); ax.legend(frameon=False); ax.set_ylim(-.02, .45)
fig.tight_layout(); fig.savefig(f"{R}/Report/biorxiv_updated/figures/fig_distinct_share.pdf"); fig.savefig(f"{R}/Report/biorxiv_updated/figures/fig_distinct_share.png", dpi=150)
