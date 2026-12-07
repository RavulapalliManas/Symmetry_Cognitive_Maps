"""Ledger section 104 follow-up 2 (exploratory, post hoc): checks on the strata result.
1. D > 0 cells: partial E with non-linear controls (rank residuals on D-decile and B-level dummies), plus known answers in this
   stratum: planted E (must recover), planted D**4 and planted top-decile D (must give about 0 under the non-linear control).
2. D = 0 cells: add distance to the outer wall (Wd) as a control; report Spearman of E with Wd.
3. Units: among units with a birth, share that also lose a field; E at their birth cells against their loss cells.
Peak: one map file at a time, under 50 MB. Run in fbirth/: python fb_detail.py OUT.csv"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); import field_birth as fb
S = 2000
nets = {}
for f in sorted(glob.glob('maps_*.npz')):
    t = Path(f).stem.split('_'); nets[(t[1], '_'.join(t[2:-1]), int(t[-1]))] = dict(np.load(f))
allo = np.concatenate([v[f'z{S}'].ravel() for k, v in nets.items() if k[0] == 'own'])
hi, lo = float(np.nanpercentile(allo, 95)), float(np.nanpercentile(allo, 5)); rng = np.random.default_rng(1043)

def dummies(v, q=10):
    e = np.unique(np.nanpercentile(v, np.linspace(0, 100, q + 1))); b = np.clip(np.searchsorted(e, v, side='right') - 1, 0, len(e) - 2)
    return np.eye(b.max() + 1)[b][:, 1:]

def pnl(y, x, D, B):                                   # rank partial with non-linear (dummy) controls
    ok = np.isfinite(y + x + D + B); y, x, D, B = y[ok], x[ok], D[ok], B[ok]
    if ok.sum() < 20 or np.ptp(y) == 0: return np.nan
    A = np.column_stack([np.ones(len(y)), dummies(D), np.eye(int(B.max()) + 1)[B.astype(int)][:, 1:]])
    r = lambda v: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]; a, b = r(fb.rk(y)), r(fb.rk(x))
    d = np.sqrt((a * a).sum() * (b * b).sum()); return float((a * b).sum() / d) if d > 0 else np.nan

R = []
for (arm, w, seed), v in sorted(nets.items()):
    E, D, B, xy = v['E'], v['D'], v['B'], v['xy']; L = xy.max(0); Wd = np.minimum.reduce([xy[:, 0] - xy[:, 0].min(), xy[:, 1] - xy[:, 1].min(), L[0] - xy[:, 0], L[1] - xy[:, 1]])
    z = v[f'z{S}']; fin = np.isfinite(z).any(1)
    birth = np.where(fin, (z > hi).sum(1).astype(float), np.nan); dp, d0 = D > 0, D == 0
    r = dict(arm=arm, world=w, seed=seed,
             b_pE_lin=fb.partial(*[a[dp & np.isfinite(birth + E)] for a in (birth, E)], tuple(a[dp & np.isfinite(birth + E)] for a in (D, B))),
             b_pE_nonlin=pnl(birth[dp], E[dp], D[dp], B[dp]),
             a_rho_E_Wd=fb.spear(E[d0 & np.isfinite(E)], Wd[d0 & np.isfinite(E)]),
             a_pE_B=fb.partial(*[a[d0 & np.isfinite(birth + E)] for a in (birth, E)], (B[d0 & np.isfinite(birth + E)],)),
             a_pE_BW=fb.partial(*[a[d0 & np.isfinite(birth + E)] for a in (birth, E)], tuple(a[d0 & np.isfinite(birth + E)] for a in (B, Wd))),
             a_rho_birth_Wd=fb.spear(birth[d0 & np.isfinite(birth)], Wd[d0 & np.isfinite(birth)]))
    # units
    kb, kl = z > hi, z < lo; has_b = kb.any(0); both = has_b & kl.any(0)
    r['units_with_birth'] = int(has_b.sum()); r['share_birth_units_with_loss'] = float(both.sum() / max(has_b.sum(), 1))
    eb = [np.nanmean(E[kb[:, u]]) for u in np.where(both)[0]]; el = [np.nanmean(E[kl[:, u]]) for u in np.where(both)[0]]
    r['E_birth_minus_loss_median'] = float(np.nanmedian(np.array(eb) - np.array(el))) if len(eb) else np.nan
    r['D_birth_share_Dpos'] = float(np.nansum(birth[dp]) / np.nansum(birth))
    zo = nets.get(('own', w, seed), {}).get(f'z{S}')
    if arm == 'cross' and zo is not None:
        bo = np.where(np.isfinite(zo).any(1), (zo > hi).sum(1).astype(float), np.nan)
        N = int(max(0, np.nansum(birth[dp]) - np.nansum(bo[dp]))); r['ka_N'] = N
        idx = np.where(dp & np.isfinite(E))[0]; ku = np.where(np.isfinite(zo).any(0))[0]
        Dq = D[idx]; top = (Dq >= np.percentile(Dq, 90)).astype(float) + 1e-9
        for name, wt in (('E', E[idx]), ('D4', Dq ** 4), ('Dtop', top)):
            p = wt / wt.sum(); zs = zo.copy(); c, u = idx[rng.choice(len(idx), N, p=p)], rng.choice(ku, N); zs[c, u] = np.maximum(zs[c, u], 2 * hi)
            bz = np.where(np.isfinite(zs).any(1), (zs > hi).sum(1).astype(float), np.nan)
            ok = dp & np.isfinite(bz + E)
            r[f'ka_{name}_lin'] = fb.partial(bz[ok], E[ok], (D[ok], B[ok])); r[f'ka_{name}_nonlin'] = pnl(bz[dp], E[dp], D[dp], B[dp])
    R.append(r)
df = pd.DataFrame(R)
if __name__ != "__main__": R = []
else: df.to_csv(sys.argv[1], index=False)
print(df.groupby(['arm', 'world']).median(numeric_only=True).drop(columns='seed').round(3).T.to_string())
for c in ('b_pE_nonlin', 'a_pE_BW'):
    print(c, '> 0:', df.groupby('arm')[c].apply(lambda x: f'{(x > 0).sum()}/{x.notna().sum()}').to_dict())
