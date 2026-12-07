"""Parent aggregate of T-A from the per-anchor npz with own sums (G, D, decoders per cell), n = 6 seeds per horizon."""
import sys, json, glob, os
sys.path.insert(0, "/home/manasvenkatasairavulapalli/symm/results/project7/robust_20261124/K/K5/code")
from k5c import *
from scipy import stats
H = Path("/home/manasvenkatasairavulapalli/symm/results/project7/horizon_rooms_20261125/score")
bk = Bank(light=True); cells = dict(bk.cells())
want = ["door_gt50", "door_51-100", "door_101-end", "door_4-10", "door_11-15", "interior_gt50", "interior_11-15", "interior_4-10", "arm_4-10", "arm_11-15"]
res = {}
for k in ("k5", "k13", "k20"):
    for c in want:
        ix = cells[c]; 
        if len(ix) < 40: continue
        G, D, rl = [], [], []
        for s in range(20, 26):
            f = H / "parts" / f"{k}_s{s}"
            z = np.load(str(f) + ".npz"); d = json.loads(open(str(f) + ".json").read()); den = bk.dqq[ix].sum()
            p = {q: z[f"proj_{q}"][ix].astype(float).sum() / den for q in ("twin", "same")}
            G.append(2 * z["gnum"][ix].astype(float).sum() / den); D.append(p["twin"] - p["same"])
            r = [x for x in d["rows"] if x["cell"] == c]; rl.append(r[0]["rho_logit"] if r and not r[0]["void"] else np.nan)
        ti = lambda v: "%.3f [%.3f, %.3f]" % (np.mean(v), np.mean(v) - stats.t.ppf(.975, 5) * np.std(v, ddof=1) / 6 ** .5, np.mean(v) + stats.t.ppf(.975, 5) * np.std(v, ddof=1) / 6 ** .5)
        print(k, c, "n anchors", len(ix), "G", ti(G), "per seed", np.round(G, 3).tolist(), "| D", "%.3f" % np.mean(D), "| dec %.3f" % np.nanmean(rl), flush=True)
