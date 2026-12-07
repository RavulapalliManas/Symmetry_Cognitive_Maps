"""Pool sessions within rat, apply the frozen rule, write tables and figures.

    python -I aggregate.py planted --in DIR/planted_v1 --out DIR      -> planted_summary.csv, planted verdicts
    python -I aggregate.py real --in DIR/scores --planted DIR/planted_v1 --out DIR
Unit: rat (sessions within rat; intervals by resampling sessions, 2,000 draws). Nothing here is an inference over rats for
the sham group: two sham rats have trajectories."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.animal_retention import core  # noqa: E402

NB = 5
EARLY, LATE = [0, 1], [3, 4]
SHAM = ('5409', '5414')
GROUP = {'5409': 'sham', '5414': 'sham'}
BOOT = 2000


def write(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)


def summarise(L):
    """alpha per bin, pooled alpha, early alpha, late alpha, contrast from a B x G table."""
    early, late = ([0], [2]) if L.shape[0] == 3 else (EARLY, LATE)
    e, l = core.peak(L[early].sum(0)), core.peak(L[late].sum(0))
    return np.array([core.peak(x) for x in L] + [core.peak(L.sum(0)), e, l, e - l])


def names(nb):
    return [f'a{b}' for b in range(nb)] + ['pooled', 'early', 'late', 'contrast']


def planted(a):
    rows = []
    for f in sorted(Path(a.indir).glob('planted_*.csv')):
        rows += list(csv.DictReader(open(f)))
    out = []
    for cfg in ('Parallel', 'Radial'):
        for kind in dict.fromkeys(r['kind'] for r in rows):
            for rat in sorted({r['rat'] for r in rows}):
                q = [r for r in rows if (r['cfg'], r['kind'], r['rat']) == (cfg, kind, rat)]
                if not q:
                    continue
                A = np.array([[float(r[f'a{b}']) for b in range(NB)] for r in q]); c = np.array([float(r['contrast']) for r in q])
                out.append(dict(cfg=cfg, kind=kind, rat=rat, draws=len(q), **{f'a{b}': A[:, b].mean() for b in range(NB)}, **{f'sd{b}': A[:, b].std() for b in range(NB)},
                                contrast=c.mean(), contrast_sd=c.std(), contrast_lo=np.quantile(c, .025), contrast_hi=np.quantile(c, .975), contrast_min=c.min(), contrast_max=c.max()))
    write(Path(a.out) / 'planted_summary.csv', out)
    K = {(r['cfg'], r['kind'], r['rat']): r for r in out}
    ok = []
    for cfg in ('Parallel', 'Radial'):
        for rat in SHAM:
            f = lambda k: K[(cfg, k, rat)]
            ok += [(cfg, rat, 'decay above constant in every draw', f('decay5')['contrast_min'] > f('constant')['contrast_max']),
                   (cfg, rat, 'weak decay above weak constant: mean gap > 2 sd', f('weak_decay5')['contrast'] - f('weak_constant')['contrast'] > 2 * np.hypot(f('weak_decay5')['contrast_sd'], f('weak_constant')['contrast_sd'])),
                   (cfg, rat, 'constant code at 0.7-1.1 in every bin', all(0.7 < f('constant')[f'a{b}'] < 1.1 for b in range(NB))),
                   (cfg, rat, 'nulls: |mean alpha| < 0.15 in every bin', all(abs(f(k)[f'a{b}']) < 0.15 for k in ('none', 'drift', 'direction', 'rate_tau', 'speed') for b in range(NB)))]
    for o in ok:
        print(*o)
    print('PLANTED', 'PASS' if all(o[3] for o in ok if 'weak' not in o[2]) else 'FAIL')


def load(indir, variant='main'):
    D = {}
    for f in sorted(Path(indir).glob('*.npz')):
        z = np.load(f); k = (str(z['rat']), str(z['cfg']))
        L = z[f'{variant}_L']; L = L.sum(-1) if L.ndim == 3 else L
        D.setdefault(k, []).append(dict(L=L, P=z[f'{variant}_P'], N=int(z['N']), V=int(z['n_visits']), date=str(z['date']), z=f, zones=int(z[f'{variant}_zones'])))
    return D


def rat_table(D, rng):
    rows = []
    for (rat, cfg), S in sorted(D.items()):
        L = np.stack([s['L'] for s in S]); nb = L.shape[1]
        est = summarise(L.sum(0))
        row = dict(rat=rat, cfg=cfg, group=GROUP.get(rat, 'unlabelled'), sessions=len(S), cells=sum(s['N'] for s in S), visits=sum(s['V'] for s in S), zones=np.median([s['zones'] for s in S]))
        row.update(zip(names(nb), est))
        if len(S) > 1:
            b = np.array([summarise(L[rng.integers(0, len(S), len(S))].sum(0)) for _ in range(BOOT)])
            for n, lo, hi in zip(names(nb), np.nanquantile(b, .025, 0), np.nanquantile(b, .975, 0)):
                row[f'{n}_lo'], row[f'{n}_hi'] = lo, hi
        P = [s['P'] for s in S]
        m = min(len(p) for p in P)
        if m:
            nul = np.array([summarise(sum(p[i] for p in P)) for i in range(m)])
            for j, n in enumerate(names(nb)):
                row[f'{n}_null'], row[f'{n}_nullhi'] = nul[:, j].mean(), np.quantile(nul[:, j], .975)
                row[f'{n}_p'] = (1 + (nul[:, j] >= est[j]).sum()) / (1 + m)
        rows.append(row)
    return rows


def real(a):
    rng = np.random.default_rng(41); allrows = {}
    for v in ('main', 'early', 'allspeed', 'nozone', 'nodir', 'nogain', 'long6', 'allcells', 'late_exit'):
        D = load(a.indir, v)
        allrows[v] = rat_table(D, rng)
        write(Path(a.out) / f'rats_{v}.csv', allrows[v])
    # session-level rows and the decoder
    sess, dec = [], []
    for (rat, cfg), S in load(a.indir, 'main').items():
        acc, w, nul, B = [], [], [], []
        for s in S:
            z = np.load(s['z']); e = summarise(s['L'])
            sess.append(dict(rat=rat, cfg=cfg, date=s['date'], cells=s['N'], visits=s['V'], **dict(zip(names(NB), e))))
            acc.append(z['dec_acc']); nul.append(z['dec_null']); B.append(z['beh'])
            w.append([z['win_w'][z['win_bin'] == b].sum() for b in range(NB)])
        acc, w, nul, B = np.array(acc), np.array(w), np.array(nul), np.array(B)
        wm = lambda X: np.nansum(X * w, 0) / np.maximum(np.nansum(w * np.isfinite(X), 0), 1e-9)
        boot = np.array([wm2 for wm2 in (np.nansum(acc[i] * w[i], 0) / np.maximum(np.nansum(w[i] * np.isfinite(acc[i]), 0), 1e-9) for i in (rng.integers(0, len(acc), len(acc)) for _ in range(BOOT)))])
        np_ = min(len(x) for x in nul)
        nm = np.array([np.nansum(nul[:, p] * w, 0) / np.maximum(np.nansum(w * np.isfinite(nul[:, p]), 0), 1e-9) for p in range(np_)])
        row = dict(rat=rat, cfg=cfg, sessions=len(S))
        for b in range(NB):
            row.update({f'acc{b}': wm(acc)[b], f'acc{b}_lo': np.quantile(boot[:, b], .025), f'acc{b}_hi': np.quantile(boot[:, b], .975), f'null{b}': nm[:, b].mean(), f'nullhi{b}': np.quantile(nm[:, b], .975),
                        f'sec{b}': B[:, b, 0].sum(), f'sec_run{b}': B[:, b, 1].sum(), f'speed{b}': np.nanmean(B[:, b, 2]), f'posbins{b}': B[:, b, 3].mean(), f'rate{b}': np.nanmean(B[:, b, 4])})
        dec.append(row)
    write(Path(a.out) / 'sessions_main.csv', sess); write(Path(a.out) / 'decoder_rats.csv', dec)
    # the frozen rule
    pl = {(r['cfg'], r['kind'], r['rat']): r for r in csv.DictReader(open(Path(a.out) / 'planted_summary.csv'))}
    M = {(r['rat'], r['cfg']): r for r in allrows['main']}
    v = {}
    for cfg in ('Parallel', 'Radial'):
        for rat in SHAM:
            r = M[(rat, cfg)]
            cmax = float(pl[(cfg, 'constant', rat)]['contrast_hi'])
            above = r['pooled'] > r['pooled_nullhi']
            falls = above and r['contrast_lo'] > cmax and r['late'] < 0.5 * r['early']
            floor = (not above) and r['pooled_hi'] < 0.5 * np.mean([float(pl[(cfg, 'weak_constant', rat)][f'a{b}']) for b in range(NB)])
            flat = above and r['contrast'] <= cmax
            v[(cfg, rat)] = 'falls' if falls else 'floor' if floor else 'flat_or_rises' if flat else 'undecided'
            print(cfg, rat, {k: round(float(r[k]), 3) for k in names(NB) + ['pooled_nullhi', 'contrast_lo', 'contrast_hi']}, 'planted constant contrast hi', round(cmax, 3), '->', v[(cfg, rat)])
    p = [v[('Parallel', r)] for r in SHAM]; q = [v[('Radial', r)] for r in SHAM]
    if all(x == 'falls' for x in p) and not any(x == 'falls' for x in q):
        out = 'a'
    elif all(x == 'flat_or_rises' for x in p):
        out = 'b'
    elif all(x == 'floor' for x in p):
        out = 'c'
    else:
        out = 'none of the four (rats or layouts disagree)'
    print('OUTCOME', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=('planted', 'real')); ap.add_argument('--in', dest='indir', required=True); ap.add_argument('--out', required=True); ap.add_argument('--planted', default='')
    a = ap.parse_args(); globals()[a.cmd](a)
