"""Section 104 follow-up 2b: field losses inside D > 0 cells, partial E with linear and non-linear controls (as fb_detail.py). Under 50 MB."""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); import field_birth as fb, fb_detail as fd
R = []
for (arm, w, seed), v in sorted(fd.nets.items()):
    E, D, B = v["E"], v["D"], v["B"]; z = v["z2000"]; fin = np.isfinite(z).any(1); dp = D > 0
    loss = np.where(fin, (z < fd.lo).sum(1).astype(float), np.nan); birth = np.where(fin, (z > fd.hi).sum(1).astype(float), np.nan)
    ok = dp & np.isfinite(loss + E)
    R.append(dict(arm=arm, world=w, seed=seed, loss_pE_lin=fb.partial(loss[ok], E[ok], (D[ok], B[ok])), loss_pE_nonlin=fd.pnl(loss[dp], E[dp], D[dp], B[dp]),
                  turnover_pE_nonlin=fd.pnl((loss + birth)[dp], E[dp], D[dp], B[dp]), net_pE_nonlin=fd.pnl((birth - loss)[dp], E[dp], D[dp], B[dp])))
df = pd.DataFrame(R); df.to_csv(sys.argv[1], index=False)
print(df.groupby(["arm", "world"]).median(numeric_only=True).drop(columns="seed").round(3).T.to_string())
for c in ("loss_pE_nonlin", "net_pE_nonlin"): print(c, df.groupby("arm")[c].apply(lambda x: f"{(x > 0).sum()}/{x.notna().sum()}").to_dict())
