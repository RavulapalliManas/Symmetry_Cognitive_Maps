"""Ledger section 104 follow-up (exploratory, post hoc): break the E-D collinearity by strata.
(a) cells whose views did not change (D == 0): births vs E, partial given B. E there is error from changed transitions, not views.
(b) cells with D > 0: partial E given D and B. (c) field losses (z below the own-arm 5th percentile): same predictors.
Known answers inside (a): dose-matched planting proportional to E (must recover) and to exp(-B/2) (partial E near 0).
Peak: 20 map files x 324 x 500 x 4 B, one at a time, under 50 MB. Run: python fb_strata.py OUT.csv (in fbirth/)."""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); import field_birth as fb
nets = {}
for f in sorted(glob.glob('maps_*.npz')):
    t = Path(f).stem.split('_'); nets[(t[1], '_'.join(t[2:-1]), int(t[-1]))] = dict(np.load(f))
own = lambda s: np.concatenate([v[f'z{s}'].ravel() for k, v in nets.items() if k[0] == 'own'])
hi = {s: float(np.nanpercentile(own(s), 95)) for s in fb.LATE}; lo = {s: float(np.nanpercentile(own(s), 5)) for s in fb.LATE}
rng = np.random.default_rng(1042); R = []
def ps(y, x, Z):
    ok = np.isfinite(y + x) & np.all([np.isfinite(z) for z in Z], 0) if Z else np.isfinite(y + x)
    if ok.sum() < 10 or np.ptp(y[ok]) == 0 or np.ptp(x[ok]) == 0: return np.nan
    return fb.partial(y[ok], x[ok], tuple(z[ok] for z in Z)) if Z else fb.spear(y[ok], x[ok])
for (arm, w, seed), v in sorted(nets.items()):
    E, D, B = v['E'], v['D'], v['B']; z0 = D == 0; zp = D > 0
    for s in fb.LATE:
        z = v[f'z{s}']; fin = np.isfinite(z).any(1)
        birth = np.where(fin, (z > hi[s]).sum(1).astype(float), np.nan); loss = np.where(fin, (z < lo[s]).sum(1).astype(float), np.nan)
        r = dict(arm=arm, world=w, seed=seed, late=s, n_D0=int(z0.sum()), n_Dpos=int(zp.sum()),
                 birth_rate_D0=float(np.nanmean(birth[z0]) / z.shape[1]), birth_rate_Dpos=float(np.nanmean(birth[zp]) / z.shape[1]),
                 a_rhoE=ps(birth[z0], E[z0], []), a_pE_B=ps(birth[z0], E[z0], [B[z0]]), a_rhoB=ps(birth[z0], B[z0], []),
                 b_pE_DB=ps(birth[zp], E[zp], [D[zp], B[zp]]), b_pD_EB=ps(birth[zp], D[zp], [E[zp], B[zp]]),
                 c_rhoE=ps(loss, E, []), c_pE_DB=ps(loss, E, [D, B]), c_rhoD=ps(loss, D, []))
        zo = nets.get(('own', w, seed), {}).get(f'z{s}')
        if arm == 'cross' and zo is not None:
            N = int(max(0, np.nansum(birth[z0]) - np.nansum(np.where(np.isfinite(zo).any(1), (zo > hi[s]).sum(1), np.nan)[z0])))
            ku = np.where(np.isfinite(zo).any(0))[0]; idx = np.where(z0 & np.isfinite(E))[0]
            for name, wt in (('E', E[idx]), ('B', np.exp(-B[idx] / 2))):
                p = wt / wt.sum(); zs = zo.copy(); c, u = idx[rng.choice(len(idx), N, p=p)], rng.choice(ku, N); zs[c, u] = np.maximum(zs[c, u], 2 * hi[s])
                bz = np.where(np.isfinite(zs).any(1), (zs > hi[s]).sum(1).astype(float), np.nan)
                r[f'ka_{name}_pE_B'] = ps(bz[z0], E[z0], [B[z0]]); r['ka_N'] = N
        R.append(r)
df = pd.DataFrame(R); df.to_csv(sys.argv[1], index=False)
cols = ['a_rhoE', 'a_pE_B', 'a_rhoB', 'b_pE_DB', 'b_pD_EB', 'c_rhoE', 'c_pE_DB', 'c_rhoD', 'birth_rate_D0', 'birth_rate_Dpos', 'ka_E_pE_B', 'ka_B_pE_B', 'ka_N']
print('thresholds', hi, lo); print(df.groupby(['late', 'arm'])[cols].median().round(3).T.to_string())
print('a_pE_B > 0 count:', df.groupby(['late', 'arm']).a_pE_B.apply(lambda x: f'{(x > 0).sum()}/{x.notna().sum()}').to_dict())
print('b_pE_DB > 0 count:', df.groupby(['late', 'arm']).b_pE_DB.apply(lambda x: f'{(x > 0).sum()}/{x.notna().sum()}').to_dict())
