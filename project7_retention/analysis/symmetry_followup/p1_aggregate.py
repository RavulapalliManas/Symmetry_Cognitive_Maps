#!/usr/bin/env python3
"""P1 aggregate: per-network curves, half-lags, verdicts per lag range, the causal curve on the two clocks (frozen.json, P1).
Reads OUT/parts, oracle.npz (without dq), nulls.npz; writes OUT/p1_*.csv and p1_summary.json (never overwritten)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.symmetry_followup import common as C  # noqa: E402
from project7_retention.analysis.symmetry_followup import p1  # noqa: E402

import json  # noqa: E402

import numpy as np  # noqa: E402

RANGES = [(4, 10), (11, 15), (16, 20), (21, 30), (31, 50), (51, 100), (101, 10 ** 6)]
MIN_N = 200
CONDS = ('twin', 'same', 'twin_fresh', 'same_fresh', 'rand_iso', 'rand_cov', 'twin_sidek', 'twin_side1', 'twin_posk', 'twin_randk')
GSETS = {'interior': (0,), 'door': (1,), 'arm': (2,), 'outside': (1, 2), 'all': (0, 1, 2)}


def causal(z, dqq, sel, w=None):
    """Causal quantities over the anchors `sel` (index into the anchor list, value anchors). Ratio of sums; donors required for
    both twin and same so that the contrast uses one set of anchors."""
    has = np.isfinite(z['proj_twin'][sel]) & np.isfinite(z['proj_same'][sel])
    ix = sel[has]
    w = np.ones(len(dqq)) if w is None else w
    out = dict(n_value=len(sel), n_donor=len(ix))
    if len(ix) == 0:
        return out
    den = float((w[ix] * dqq[ix]).sum())
    for c in CONDS:
        if c in ('rand_iso', 'rand_cov'):
            out[f'F_{c}'] = float(np.mean([(w[ix] * z[f'proj_{c}{r}'][ix]).sum() for r in range(3)]) / den)
            out[f'rms_{c}'] = float(np.sqrt(np.mean([(z[f'dpp_{c}{r}'][ix]).mean() for r in range(3)]) / 735))
            continue
        v = z[f'proj_{c}'][ix]
        f = np.isfinite(v)
        d2 = float((w[ix][f] * dqq[ix][f]).sum())
        out[f'F_{c}'] = float((w[ix][f] * v[f]).sum() / d2) if d2 > 0 else np.nan
        out[f'n_{c}'] = int(f.sum())
        out[f'rms_{c}'] = float(np.sqrt(np.nanmean(z[f'dpp_{c}'][ix][f]) / 735)) if f.any() else np.nan
    out['D'] = out['F_twin'] - out['F_same']
    out['D_fresh'] = out['F_twin_fresh'] - out['F_same_fresh']
    out['G'] = float(2 * (w[ix] * z['gnum'][ix]).sum() / den)
    out['rms_dq'] = float(np.sqrt(dqq[ix].mean() / 735))
    return out


def zero_rows(z, sel):
    """Absolute prediction change on anchors without an ideal difference (rms per pixel)."""
    has = np.isfinite(z['dpp_twin'][sel]) & np.isfinite(z['dpp_same'][sel])
    ix = sel[has]
    if len(ix) == 0:
        return dict(n_zero=0)
    r = dict(n_zero=len(ix))
    for c in ('twin', 'same', 'twin_fresh', 'same_fresh', 'twin_posk', 'twin_sidek'):
        r[f'rms0_{c}'] = float(np.sqrt(np.nanmean(z[f'dpp_{c}'][ix]) / 735))
    r['rms0_rand_iso'] = float(np.sqrt(np.mean([z[f'dpp_rand_iso{k}'][ix].mean() for k in range(3)]) / 735))
    return r


def main():
    o = p1.load_oracle(light=True)
    meta = json.loads((p1.OUT / 'oracle.json').read_text())
    null = dict(np.load(p1.OUT / 'nulls.npz'))
    s2 = p1.s2()
    bins = [tuple(b) for b in s2.BINS]
    lb = p1.bin_of(o['lag_d'])
    room, cell, bound = o['label'].astype(int), o['cell'], o['bound']
    nat, val = o['natural'].astype(bool), o['value'].astype(bool)
    av, kv = np.array(meta['available_value'], float), np.array(meta['kept_value'], float)
    rows_b, rows_r, rows_c, halves, zeros = [], [], [], [], []
    for step in (80000, 0):
        for seed in range(20, 28):
            f = p1.OUT / 'parts' / f's{seed}_{step}.npz'
            if not f.exists():
                print('MISSING', f); continue
            z = dict(np.load(f))
            aix = z['aix']; isv = z['is_v'].astype(bool)
            dqq = o['dqq'][aix] * 735.0
            lag, lagm, grp = o['lag_d'][aix], o['lag_m'][aix], o['group'][aix].astype(int)
            ab = p1.bin_of(lag)
            pred = {w: z[f'pred_{w}'] for w in p1.DECODERS}
            ident = dict(seed=seed, step=step)
            for gname, gs in GSETS.items():
                gm, gmn = np.isin(grp, gs), np.isin(o['group'], gs)
                subsets = {'natural': gmn & nat, 'value': gmn & val, 'zero': gmn & nat & (o['dqq'] <= p1.VMIN)}
                dec = {k: p1.score_bins(pred, null, room, cell, bound, lb, m, 7, bins, o['lag_d']) for k, m in subsets.items()}
                for bi, (lo, hi) in enumerate(bins):
                    cr = causal(z, dqq, np.flatnonzero(gm & isv & (ab == bi)))
                    sens = causal(z, dqq, np.flatnonzero(gm & isv & (ab == bi) & (dqq / 735 > 1e-4)))
                    r = ident | dict(group=gname, lo=lo, hi=hi) | cr | {'D_sens': sens.get('D', np.nan), 'n_sens': sens['n_donor']}
                    for k in dec:
                        r |= {f'{k}_{q}': v for q, v in dec[k][bi].items() if q not in ('lo', 'hi')}
                    r |= zero_rows(z, np.flatnonzero(gm & ~isv & (ab == bi)))
                    rows_b.append(r)
                for lo, hi in RANGES:
                    m = (lag >= lo) & (lag <= hi)
                    cr = causal(z, dqq, np.flatnonzero(gm & isv & m))
                    r = ident | dict(group=gname, lo=lo, hi=hi) | cr
                    for k, sm in subsets.items():
                        sc = p1.score_bins(pred, null, room, cell, bound, np.where((o['lag_d'] >= lo) & (o['lag_d'] <= hi), 0, -1),
                                           sm, 11, [(lo, hi)], o['lag_d'])[0]
                        r |= {f'{k}_{q}': v for q, v in sc.items() if q not in ('lo', 'hi')}
                    r |= zero_rows(z, np.flatnonzero(gm & ~isv & m))
                    rows_r.append(r)
                # half-lags
                h = ident | dict(group=gname)
                for k in dec:
                    good = [x for x in dec[k] if x['n_scored'] >= MIN_N]
                    for w in p1.DECODERS:
                        h[f'half_{k}_{w}'] = s2.half_lag([x['lag_mean'] for x in good], [x.get(f'rho_{w}', np.nan) for x in good])
                gb = [x for x in rows_b if x['seed'] == seed and x['step'] == step and x['group'] == gname and x.get('n_donor', 0) >= MIN_N]
                L = [x['value_lag_mean'] for x in gb]
                from project7_retention.analysis import causal_geometry as cg
                for q in ('D', 'G', 'F_twin'):
                    v = [x[q] for x in gb]
                    h[f'half_{q}_rel'] = cg.half_life_rel(L, v) if v else np.nan
                    h[f'half_{q}_abs'] = s2.half_lag(L, v) if v else np.nan
                    h[f'first_{q}'] = v[0] if v else np.nan
                h['last_lag_causal'] = L[-1] if L else np.nan
                # the same from the pooled ranges (interior bins below lag 11 hold fewer than 200 value anchors each)
                gr = [x for x in rows_r if x['seed'] == seed and x['step'] == step and x['group'] == gname and x.get('n_donor', 0) >= MIN_N]
                Lr = [x['value_lag_mean'] for x in gr]
                for q in ('D', 'G', 'F_twin', 'value_rho_logit', 'value_rho_knn', 'value_rho_bin_logit_c', 'natural_rho_logit', 'natural_rho_knn', 'natural_rho_bin_logit_c'):
                    v = [x.get(q, np.nan) for x in gr]
                    h[f'half_range_{q}_rel'] = cg.half_life_rel(Lr, v) if v else np.nan
                    h[f'half_range_{q}_abs'] = s2.half_lag(Lr, v) if v else np.nan
                halves.append(h)
            # two clocks, causal, value anchors, inverse-inclusion weights
            w = np.where(kv[grp, ab] > 0, av[grp, ab] / np.maximum(kv[grp, ab], 1), 0.0)
            for gname in ('interior', 'all'):
                gm = np.isin(grp, GSETS[gname]) & isv
                for clock, L_, m in (('discriminating', lag, gm), ('moved', lagm, gm), ('moved_no_later_view', lagm, gm & (lag == lagm)),
                                     ('discriminating_later_view', lag, gm & (lag != lagm))):
                    lbm = p1.bin_of(np.maximum(L_, 0))
                    cv = []
                    for bi, (lo, hi) in enumerate(bins):
                        sel = np.flatnonzero(m & (lbm == bi) & (L_ >= 0))
                        c_ = causal(z, dqq, sel, w)
                        lm_ = float(np.average(L_[sel], weights=w[sel])) if len(sel) else np.nan
                        rows_c.append(ident | dict(group=gname, clock=clock, lo=lo, hi=hi, lag_mean=lm_) | {k: c_.get(k, np.nan) for k in ('n_value', 'n_donor', 'D', 'F_twin', 'G')})
                        if c_['n_donor'] >= MIN_N:
                            cv.append((lm_, c_['D'], c_['G']))
                    from project7_retention.analysis import causal_geometry as cg
                    if cv:
                        x = [c[0] for c in cv]
                        halves.append(ident | dict(group=f'{gname}:{clock}', half_D_rel=cg.half_life_rel(x, [c[1] for c in cv]),
                                                   half_D_abs=s2.half_lag(x, [c[1] for c in cv]), half_G_rel=cg.half_life_rel(x, [c[2] for c in cv]),
                                                   half_G_abs=s2.half_lag(x, [c[2] for c in cv]), last_lag_causal=x[-1]))
            print(step, seed, flush=True)
    C.write_csv(p1.OUT / 'p1_bins.csv', rows_b)
    C.write_csv(p1.OUT / 'p1_ranges.csv', rows_r)
    C.write_csv(p1.OUT / 'p1_clocks_causal.csv', rows_c)
    C.write_csv(p1.OUT / 'p1_halves.csv', halves)
    # verdicts
    summ = dict(bins=meta, verdicts=[], halves={})
    for step in (80000, 0):
        for gname in ('interior', 'outside'):
            for lo, hi in RANGES:
                rr = [r for r in rows_r if r['step'] == step and r['group'] == gname and r['lo'] == lo]
                if not rr:
                    continue
                v = dict(step=step, group=gname, lo=lo, hi=hi, n=len(rr), n_value=rr[0]['n_value'], n_donor=[r['n_donor'] for r in rr],
                         n_scored_natural=rr[0].get('natural_n_scored'), n_scored_value=rr[0].get('value_n_scored'))
                for s in ('natural', 'value'):
                    pres, absn = [], []
                    for w in p1.DECODERS:
                        q = [r.get(f'{s}_rho_{w}', np.nan) for r in rr]
                        ci, cb = C.tci(q), C.tci(q, 0.9917)
                        v[f'{s}_rho_{w}'] = ci
                        ok = rr[0].get(f'{s}_n_scored', 0) >= MIN_N
                        pres.append(ok and cb[1] > 0.1); absn.append(ok and ci[2] < 0.1)
                    v[f'{s}_info'] = 'present' if any(pres) else 'absent' if all(absn) else 'undecided'
                for q in ('D', 'G', 'F_twin', 'F_same', 'D_fresh', 'F_rand_iso', 'F_rand_cov', 'F_twin_sidek', 'F_twin_posk', 'F_twin_randk', 'rms_dq', 'rms_twin', 'rms_same', 'rms0_twin', 'rms0_same'):
                    v[q] = C.tci([r.get(q, np.nan) for r in rr])
                enough = min(v['n_donor']) >= MIN_N
                d = v['D']
                v['use'] = 'not scorable' if not enough else 'used' if d[1] > 0.1 else 'unused' if d[2] < 0.1 else 'undecided'
                for s in ('natural', 'value'):
                    i, u = v[f'{s}_info'], v['use']
                    v[f'{s}_verdict'] = ('probe failure (used, not decoded)' if i == 'absent' and u == 'used' else 'absent' if i == 'absent' and u == 'unused'
                                         else f'present and {u}' if i == 'present' and u in ('used', 'unused') else f'not decided (info {i}, use {u})')
                summ['verdicts'].append(v)
    for step in (80000, 0):
        for g in sorted({h['group'] for h in halves}):
            hs = [h for h in halves if h['step'] == step and h['group'] == g]
            summ['halves'][f'{step}:{g}'] = {k: dict(values=[h.get(k, np.nan) for h in hs], mean_ci=C.tci([h.get(k, np.nan) for h in hs]),
                                                      median=float(np.nanmedian([h.get(k, np.nan) for h in hs])) if np.isfinite([h.get(k, np.nan) for h in hs]).any() else None)
                                             for k in hs[0] if k.startswith(('half', 'first'))}
    with open(p1.OUT / 'p1_summary.json', 'x') as f:
        json.dump(summ, f, indent=1, default=float)
    print('done')


if __name__ == '__main__':
    main()
