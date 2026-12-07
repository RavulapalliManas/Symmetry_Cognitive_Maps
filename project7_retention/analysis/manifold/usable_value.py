#!/usr/bin/env python3
"""Usable value at initialisation (EXPERIMENT_LEDGER.md section 103, registered 26 Nov 2026 17:12 UTC; exploratory).

Does the hold ratio rho follow the value a network can reach from its untrained (step-0) state, U = mean V5 x max(D, 0),
better than the ideal-observer value mean V5?

  D      chance-corrected linear decodability of the latent class from the step-0 hidden state at value-carrying anchors
         (stored oracle_all tables; V5 > 1e-12, 1 <= lag <= required median lag; at most 3,000 anchors in path order).
         State minus its alias-group mean (training fold), L2 logistic regression (C = 1, standardised), 5-fold CV grouped
         by path, accuracy a; null a0 = the same with labels permuted inside alias groups (3 permutations, mean);
         D = (a - a0) / (1 - a0).
  rho    ext_score.rho_of at the required median lag (stored parts_all at 80,000 and step 0; ideal s9000).

Stages:
  planted  --checkpoint <rooms_translation step-0 ckpt>   known-answer check -> OUT/planted.csv
  network  --tag T --checkpoint C                         D of one step-0 network -> OUT/parts/T_s<seed>.json
  summary                                                 rho, competitors, Spearman, bootstrap -> OUT/usable_value.csv,
                                                          OUT/summary.json
Peak memory (network and planted stages): torch and one network about 350 MB; one chunk of 40 paths x 200 steps x H
float32 (H <= 1,024: 33 MB); kept anchor states 3,000 x H x 4 B (12 MB); world tables (M6 N = 620, Y3 N <= 2,068) about
400 MB. Bound 1.0 GB; measured ru_maxrss is written to every output. Summary stage: JSON and CSV only.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

LATCH = Path.home() / 'symm/results/project7/weights_20261121/latch'
VALUE_EPS, N_MAX, N_FOLD, N_PERM, CHUNK = 1e-12, 3000, 5, 3, 40
WORLDS = ('compartments_full', 'cue_delay_10', 'cue_delay_20', 'rooms_translation', 'y3_floor_n1_r2', 'y3_odour_n1_r1',
          'y3_vision_patch', 'y3_wall_n1_r1', 'y3b2_odour', 'y3b2_wall', 'matched_doorway_cue', 'matched_none',
          'matched_odour', 'matched_path_integration', 'matched_texture')


def _sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def odir(tag):
    return LATCH / ('m6' if tag.startswith('matched_') else 'ideal')


# ================================================================ decoder (validated by the planted stage)
def permute_within(y, grp, rng):
    y2 = y.copy()
    for g in np.unique(grp):
        i = np.flatnonzero(grp == g)
        y2[i] = y[rng.permutation(i)]
    return y2


def cv_accuracy(X, y, grp, path):
    """Pooled accuracy over 5 path-grouped folds; X minus the training fold's alias-group mean."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    hit = 0
    for tr, te in GroupKFold(N_FOLD).split(X, y, path):
        gm, glob = {}, X[tr].mean(0)
        for g in np.unique(grp[tr]):
            gm[g] = X[tr][grp[tr] == g].mean(0)
        Xc = X - np.stack([gm.get(g, glob) for g in grp])
        sc = StandardScaler().fit(Xc[tr])
        if len(np.unique(y[tr])) < 2:
            continue
        clf = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(Xc[tr]), y[tr])
        hit += int((clf.predict(sc.transform(Xc[te])) == y[te]).sum())
    return hit / len(y)


def decodability(X, y, grp, path, seed):
    rng = np.random.default_rng([seed, 0x05AB])
    a = cv_accuracy(X, y, grp, path)
    a0s = [cv_accuracy(X, permute_within(y, grp, rng), grp, path) for _ in range(N_PERM)]
    a0 = float(np.mean(a0s))
    return dict(acc=a, acc_null=a0, acc_null_runs=a0s, D=(a - a0) / (1 - a0) if a0 < 1 else np.nan)


# ================================================================ step-0 states at the anchors
def anchors(tag):
    z = np.load(odir(tag) / f'oracle_all_{tag}.npz')
    o = json.loads((odir(tag) / f'oracle_all_{tag}.json').read_text())
    med = int(o['required_lag']['median'])
    V, lag, p, t, s = z['value_V'], z['value_lag'], z['value_path'], z['value_t'], z['value_state']
    sel = np.flatnonzero((V > VALUE_EPS) & (lag >= 1) & (lag <= med))
    sel = sel[np.lexsort((t[sel], p[sel]))][:N_MAX]
    return dict(path=p[sel].astype(int), t=t[sel].astype(int), y=z['label'][s[sel]].astype(int),
                grp=z['base'][s[sel]].astype(int), lag=lag[sel].astype(int), median=med, n_eligible=int(len(sel)))


def step0_states(tag, ck, an):
    import torch
    from project7_retention.analysis.weights import latch as lt
    from project7_retention.analysis.weights import m6_ideal
    m6_ideal.patch()
    torch.set_num_threads(4)
    tw, w, latent, lay, exp = lt.world_of(tag)
    core, seed, init_sigma = lt.load(tag, ck)
    H = core.rnn.cell.hidden_size
    gen = torch.Generator().manual_seed(seed + 7)
    out = np.empty((len(an['path']), H), np.float32)
    lo0, hi0 = int(an['path'].min()), int(an['path'].max()) + 1
    for lo in range(lo0, hi0, CHUNK):
        m = min(CHUNK, hi0 - lo)
        idx = np.flatnonzero((an['path'] >= lo) & (an['path'] < lo + m))
        if not len(idx):
            continue
        _, _, xo, xa = lt.inputs(w, lay, lo, m)
        h0 = torch.rand(m, H, generator=gen) * init_sigma
        with torch.no_grad():
            Hc = core._forward_main_trajectory(torch.from_numpy(xo), torch.from_numpy(xa), state=h0)
        out[idx] = Hc[an['path'][idx] - lo, an['t'][idx]].numpy()
        del Hc
    return out, seed, H


# ================================================================ stages
def stage_network(a):
    out = Path(a.out) / 'parts'
    out.mkdir(parents=True, exist_ok=True)
    if Path(a.checkpoint).stem != 'ckpt_0':
        raise SystemExit('not a step-0 checkpoint')
    t0 = time.time()
    an = anchors(a.tag)
    X, seed, H = step0_states(a.tag, a.checkpoint, an)
    fo = out / f'{a.tag}_s{seed}.json'
    if fo.exists():
        raise FileExistsError(fo)
    r = decodability(X.astype(np.float64), an['y'], an['grp'], an['path'], seed)
    doc = dict(tag=a.tag, seed=seed, checkpoint=a.checkpoint, H=H, n_anchors=int(len(an['y'])), n_eligible=an['n_eligible'],
               n_paths=int(len(np.unique(an['path']))), n_groups=int(len(np.unique(an['grp']))), required_median=an['median'],
               classes=np.bincount(an['y']).tolist(), **r, seconds=round(time.time() - t0, 1), peak_rss_mb=_rss(),
               script_sha256=_sha(__file__))
    with open(fo, 'x') as f:
        json.dump(doc, f, indent=1)
    print(json.dumps({k: doc[k] for k in ('tag', 'seed', 'n_anchors', 'acc', 'acc_null', 'D', 'seconds', 'peak_rss_mb')}), flush=True)


def stage_planted(a):
    """Known-answer cases with equal V5 (one world): visible signal, labels permuted inside groups, and a synthetic
    group-level confound with no within-group class signal."""
    fo = Path(a.out) / 'planted.csv'
    if fo.exists():
        raise FileExistsError(fo)
    tag = 'rooms_translation'
    an = anchors(tag)
    X, seed, H = step0_states(tag, a.checkpoint, an)
    X = X.astype(np.float64)
    y, grp, path = an['y'], an['grp'], an['path']
    V5 = float(next(r for r in csv.DictReader(open(LATCH / 'value_all/value_all.csv')) if r['world'] == tag)['mean_V'])
    rng = np.random.default_rng(0x9A17)
    gm = {g: X[grp == g].mean(0) for g in np.unique(grp)}
    resid = np.linalg.norm(X - np.stack([gm[g] for g in grp]), axis=1).mean()
    E = rng.standard_normal((y.max() + 1, H))
    E *= 0.5 * resid / np.linalg.norm(E, axis=1, keepdims=True)
    rows = []
    cases = [('visible: step-0 states + class signal (0.5 x residual norm)', X + E[y], y, 'D > 0.5'),
             ('invisible: step-0 states, labels permuted inside alias groups', X, permute_within(y, grp, rng), '|D| < 0.05')]
    # synthetic confound: per-group class share varies, group mean carries the share, no within-group class signal
    G, n_per, Hs = 30, 100, 64
    share = rng.uniform(0.1, 0.9, G)
    g_syn = np.repeat(np.arange(G), n_per)
    y_syn = (rng.uniform(size=G * n_per) < share[g_syn]).astype(int)
    mu = rng.standard_normal((G, Hs)) * 2.0
    mu[:, 0] += 4.0 * share
    X_syn = mu[g_syn] + rng.standard_normal((G * n_per, Hs))
    p_syn = np.repeat(np.arange(G * n_per // 10), 10)
    cases.append(('confound: synthetic group means track class share, no within-group signal', X_syn, y_syn, '|D| < 0.05'))
    Xpos = mu[g_syn] + rng.standard_normal((G * n_per, Hs)) + 1.5 * np.eye(Hs)[y_syn]
    cases.append(('synthetic visible: same groups plus a within-group class signal', Xpos, y_syn, 'D > 0.5'))
    for i, (name, Xc, yc, bar) in enumerate(cases):
        syn = name.startswith(('confound', 'synthetic'))
        r = decodability(Xc, yc, g_syn if syn else grp, p_syn if syn else path, seed + i)
        D = r['D']
        ok = (D > 0.5) if bar == 'D > 0.5' else (abs(D) < 0.05)
        rows.append(dict(row_type='planted', case=name, world=tag if not syn else 'synthetic', seed=seed if not syn else '',
                         V5=V5, D=D, U=V5 * max(D, 0), acc=r['acc'], acc_null=r['acc_null'], bar=bar, passed=bool(ok),
                         n_anchors=len(yc)))
    vis, inv = rows[0], rows[1]
    rows.append(dict(row_type='planted', case='ranking: U(visible) > U(invisible), equal V5', world=tag, seed=seed, V5=V5,
                     D='', U='', acc='', acc_null='', bar='U_visible > U_invisible',
                     passed=bool(vis['U'] > inv['U']), n_anchors=''))
    with open(fo, 'x', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        print(r, flush=True)
    print('peak_rss_mb', _rss(), 'all_passed', all(r['passed'] for r in rows), flush=True)


def _spear(x, y):
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return np.nan
    return float(spearmanr(x[ok], y[ok])[0])


def _partial(x, y, z):
    """Spearman partial correlation of x and y given z: Pearson of the rank residuals."""
    from scipy.stats import rankdata
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    if np.ptp(rz) == 0:
        return np.nan
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    if ex.std() == 0 or ey.std() == 0:
        return np.nan
    return float(np.corrcoef(ex, ey)[0, 1])


def _boot(fn, n, reps=2000, seed=0xB007):
    rng = np.random.default_rng(seed)
    v = np.array([fn(rng.integers(0, n, n)) for _ in range(reps)])
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), int(len(v))) if len(v) else (np.nan, np.nan, 0)


def stage_summary(a):
    from project7_retention.analysis.weights import ext_score as es
    out = Path(a.out)
    fc, fs = out / 'usable_value.csv', out / 'summary.json'
    for f in (fc, fs):
        if f.exists():
            raise FileExistsError(f)
    V5 = {r['world']: float(r['mean_V']) for r in csv.DictReader(open(LATCH / 'value_all/value_all.csv'))}
    dqq = {}
    for t in ('ideal', 'm6'):
        for r in csv.DictReader(open(LATCH / t / 'ideal_table_value.csv')):
            dqq[r['world']] = (float(r['dqq_p90']), int(r['required_median']))
    frac = {}
    for f in sorted((LATCH.parent.parent / 'audit_20261121/review').glob('vfrac_*.jsonl')):
        for line in open(f):
            d = json.loads(line)
            frac[d['world']] = float(d['frac5'])
    rows, excluded = [], []
    for w in WORLDS:
        od = odir(w)
        ideal = json.loads((od / 'parts_all' / f'{w}_s9000_cTinf.json').read_text())
        med = int(json.loads((od / f'oracle_all_{w}.json').read_text())['required_lag']['median'])
        if med != dqq[w][1]:
            raise SystemExit(f'{w}: required median {med} differs from ideal_table_value {dqq[w][1]}')
        pdir = LATCH / ('m6' if w.startswith('matched_') else 'table') / 'parts_all'
        for pf in sorted((out / 'parts').glob(f'{w}_s*.json')):
            d = json.loads(pf.read_text())
            s = int(d['seed'])
            p80, p0 = pdir / f'{w}_s{s}_c80000.json', pdir / f'{w}_s{s}_c0.json'
            if not p80.exists():
                excluded.append(dict(world=w, seed=s, reason='no stored part at 80,000'))
                continue
            rows.append(dict(row_type='network', world=w, seed=s, rho=es.rho_of(p80, ideal, med),
                             rho_step0=es.rho_of(p0, ideal, med) if p0.exists() else np.nan, V5=V5[w], dqq_p90=dqq[w][0],
                             frac5=frac.get(w, np.nan), D=d['D'], U=V5[w] * max(d['D'], 0), acc=d['acc'],
                             acc_null=d['acc_null'], n_anchors=d['n_anchors'], required_median=med))
    for w in WORLDS:
        if not any(r['world'] == w for r in rows):
            excluded.append(dict(world=w, seed='all', reason='no step-0 decodability part'))
    for w in WORLDS:
        if np.isnan(frac.get(w, np.nan)):
            excluded.append(dict(world=w, seed='all', reason='frac5 not stored (frac5 competitor only)'))
    nets = sorted(rows, key=lambda r: (r['world'], r['seed']))
    wrows = []
    for w in WORLDS:
        rs = [r for r in nets if r['world'] == w]
        if not rs:
            continue
        Dm = float(np.mean([r['D'] for r in rs]))
        wrows.append(dict(row_type='world', world=w, seed='mean', rho=float(np.mean([r['rho'] for r in rs])),
                          rho_step0=float(np.nanmean([r['rho_step0'] for r in rs])) if np.isfinite([r['rho_step0'] for r in rs]).any() else np.nan,
                          V5=V5[w], dqq_p90=dqq[w][0], frac5=frac.get(w, np.nan), D=Dm,
                          U=float(np.mean([r['U'] for r in rs])), acc=float(np.mean([r['acc'] for r in rs])),
                          acc_null=float(np.mean([r['acc_null'] for r in rs])), n_anchors=int(np.mean([r['n_anchors'] for r in rs])),
                          required_median=rs[0]['required_median'], n_networks=len(rs)))
    preds = ('U', 'V5', 'dqq_p90', 'frac5', 'D')
    col = lambda rs, k: np.array([r[k] for r in rs], float)  # noqa: E731
    n = len(wrows)
    stats = []

    def add(name, level, val, ci, nn):
        stats.append(dict(row_type='stat', world=name, seed=level, rho=val, ci_lo=ci[0], ci_hi=ci[1], n_boot=ci[2], n=nn))

    for k in preds:
        x, y = col(wrows, k), col(wrows, 'rho')
        ok = np.isfinite(x)
        xi, yi = x[ok], y[ok]
        add(f'spearman_{k}_vs_rho', 'world', _spear(xi, yi), _boot(lambda i: _spear(xi[i], yi[i]), len(xi)), int(ok.sum()))
    U, V, R = col(wrows, 'U'), col(wrows, 'V5'), col(wrows, 'rho')
    add('spearman_U_minus_spearman_V5', 'world', _spear(U, R) - _spear(V, R),
        _boot(lambda i: _spear(U[i], R[i]) - _spear(V[i], R[i]), n), n)
    add('partial_spearman_U_rho_given_V5', 'world', _partial(U, R, V), _boot(lambda i: _partial(U[i], R[i], V[i]), n), n)
    Dw = col(wrows, 'D')
    add('partial_spearman_D_rho_given_V5', 'world', _partial(Dw, R, V), _boot(lambda i: _partial(Dw[i], R[i], V[i]), n), n)
    for si in range(3):
        rs = []
        for w in WORLDS:
            ws = [r for r in nets if r['world'] == w]
            if len(ws) > si:
                rs.append(ws[si])
        for k in preds:
            x, y = col(rs, k), col(rs, 'rho')
            ok = np.isfinite(x)
            xi, yi = x[ok], y[ok]
            add(f'spearman_{k}_vs_rho', f'seed_index_{si}', _spear(xi, yi), _boot(lambda i: _spear(xi[i], yi[i]), len(xi)), int(ok.sum()))
        Us, Vs, Rs = col(rs, 'U'), col(rs, 'V5'), col(rs, 'rho')
        add('partial_spearman_U_rho_given_V5', f'seed_index_{si}', _partial(Us, Rs, Vs),
            _boot(lambda i: _partial(Us[i], Rs[i], Vs[i]), len(rs)), len(rs))
    w0 = [r for r in wrows if np.isfinite(r['rho_step0'])]
    for k in ('U', 'V5', 'D'):
        x, y = col(w0, k), col(w0, 'rho_step0')
        add(f'untrained_null_spearman_{k}_vs_rho_step0', 'world', _spear(x, y), _boot(lambda i: _spear(x[i], y[i]), len(x)), len(x))
    S = {(s['world'], s['seed']): s for s in stats}
    sU, sV = S[('spearman_U_vs_rho', 'world')]['rho'], S[('spearman_V5_vs_rho', 'world')]['rho']
    part = S[('partial_spearman_U_rho_given_V5', 'world')]
    clause1, clause2 = bool(sU - sV >= 0.2), bool(part['ci_lo'] > 0)
    verdict = 'supports' if (clause1 and clause2) else 'does not support'
    fields = ['row_type', 'world', 'seed', 'rho', 'rho_step0', 'V5', 'dqq_p90', 'frac5', 'D', 'U', 'acc', 'acc_null',
              'n_anchors', 'required_median', 'n_networks', 'ci_lo', 'ci_hi', 'n_boot', 'n', 'reason']
    with open(fc, 'x', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in nets + wrows + stats:
            wr.writerow(r)
        for e in excluded:
            wr.writerow(dict(row_type='excluded', world=e['world'], seed=e['seed'], reason=e['reason']))
    doc = dict(section='EXPERIMENT_LEDGER.md 103', n_networks=len(nets), n_worlds=n, excluded=excluded, stats=stats,
               rule=dict(clause1_spearman_gain_ge_0_2=clause1, clause2_partial_ci_above_0=clause2, verdict=verdict),
               script_sha256=_sha(__file__), ext_score_sha256=_sha(es.__file__))
    with open(fs, 'x') as f:
        json.dump(doc, f, indent=1, default=float)
    for s in stats:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}, flush=True)
    print(json.dumps(doc['rule']), 'networks', len(nets), 'worlds', n, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('planted', 'network', 'summary'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag')
    ap.add_argument('--checkpoint')
    a = ap.parse_args(argv)
    dict(planted=stage_planted, network=stage_network, summary=stage_summary)[a.stage](a)


if __name__ == '__main__':
    main()
