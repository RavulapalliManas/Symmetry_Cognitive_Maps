"""Rooms: room decoding at the door by interior history at matched lag, and retention against report rate.
Inputs: Report/data/room_history_r1_per_network.csv (parent recomputation of R1, 8 networks per code; 2 x accuracy - 1 on rows
matched on cell, heading, room and lag) and cosyne2027/data/round5_eval/r5eval_networks.csv (6 per arm).
Output: Report/biorxiv_updated/figures/fig_rooms_place.pdf. Peak memory below 200 MB."""
import csv, os, collections
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(__file__), "..")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
d = collections.defaultdict(list)
for r in csv.DictReader(open(f"{R}/Report/data/room_history_r1_per_network.csv")):
    d[(r["kind"], r["lag"])].append((float(r["none"]), float(r["returned"])))
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.15, 1.15, 1]})
lags = ["16-20", "21-30", "31-50"]; x = np.arange(3)
for a, kind, ttl in ((ax[0], "trained", "a  trained networks"), (ax[1], "leaky", "b  leaky integrator of inputs")):
    for j, (col, lab) in enumerate((("#1F4E79", "no interior step"), ("#E07B39", "at least 10 interior steps"))):
        m = np.array([[v[j] for v in d[(kind, l)]] for l in lags]); assert m.shape == (3, 8)
        for k in range(8): a.plot(x + (j - .5) * .12, m[:, k], "o", color=col, ms=2.5, alpha=.45, mec="none")
        a.plot(x + (j - .5) * .12, m.mean(1), "-o", color=col, label=lab, ms=4)
    a.axhline(0, color="k", lw=.5); a.set_xticks(x, [l.replace("-", "–") for l in lags]); a.set_ylim(-.15, 1.1)
    a.set_xlabel("steps since last distinguishing view"); a.set_ylabel("room decoding (2 × accuracy − 1)"); a.set_title(ttl, loc="left")
ax[0].legend(frameon=False, fontsize=6.5, loc="center left", bbox_to_anchor=(0, .35))
e = collections.defaultdict(list)
for r in csv.DictReader(open(f"{R}/cosyne2027/data/round5_eval/r5eval_networks.csv")): e[r["arm"]].append(float(r["rho_tail_logit"]))
names = [("base_tr", "0"), ("room_p008", "0.8"), ("room_p040", "4"), ("room_p200", "20"), ("roomaux", "100")]
for i, (a, l) in enumerate(names):
    v = e[a]; assert len(v) == 6
    ax[2].plot(np.full(6, i) + np.linspace(-.12, .12, 6), v, "o", color="#777", ms=3, mec="w", mew=.3); ax[2].plot([i - .25, i + .25], [np.median(v)] * 2, color="k", lw=1.5)
ax[2].set_xticks(range(5), [l for _, l in names]); ax[2].set_xlabel("report rate (% of interior steps)"); ax[2].set_ylabel("retention at lags $\\geq 20$"); ax[2].set_title("c  with a room report", loc="left"); ax[2].set_ylim(-.1, 1.1)
fig.tight_layout(); fig.savefig(f"{R}/Report/biorxiv_updated/figures/fig_rooms_place.pdf"); fig.savefig(f"{R}/Report/biorxiv_updated/figures/fig_rooms_place.png", dpi=150)
