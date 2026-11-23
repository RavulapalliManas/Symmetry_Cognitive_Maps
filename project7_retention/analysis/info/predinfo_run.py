#!/usr/bin/env python3
"""Predictive information per world, and against the ideal-referenced rho (parent task, 22 Nov 2026; exploratory).

stages
  world    --tag T --out DIR [--variant predicted|all_cols]
           held-out paths 1,400-2,399 (the paths and chunks of weights/value_all.py: latch.inputs, chunks of 20), the oracle
           filter of latch.world_of(T). Writes DIR/predinfo_<variant>_<T>.npz (per-path sums and counts) and .json.
           variant predicted: the targets O are the channels with predicted = True (the network's loss);
           variant all_cols: every observation column of the layout (what latch.predicted_O used), written only when it differs.
  summary  --out DIR
           bootstrap over paths, joins the ideal-referenced rho of latch/ideal/ideal_table.json and latch/m6/ideal_table.json,
           Spearman of rho against each measure (n = worlds), single-threshold separation of holders from non-holders.
           Writes DIR/predinfo_table.csv and DIR/predinfo_summary.json.
Peak memory: predinfo.py's bound (about 250 MB for N = 2,392) plus the torch import of latch (about 350 MB) and one chunk of
network inputs; stated and measured per world (peak_rss_mb in each JSON).
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.info import predinfo as pi  # noqa: E402

LO, N_PATHS, CHUNK, KS = 1400, 1000, 20, (1, 5, 20)
LATCH = Path('~/symm/results/project7/weights_20261121/latch').expanduser()
WORLDS = ['rooms_translation', 'compartments_full', 'cue_delay_10', 'cue_delay_20', 'y3_floor_n1_r2', 'y3_wall_n1_r1',
          'y3b2_wall', 'y3_odour_n1_r1', 'y3b2_odour', 'y3_vision_patch', 'matched_texture', 'matched_odour',
          'matched_path_integration', 'matched_doorway_cue', 'matched_none']


def _sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def oracle_json(tag):
    for d in ('ideal', 'm6', 'table'):
        f = LATCH / d / f'oracle_all_{tag}.json'
        if f.exists():
            return f
    return None


def stage_world(a):
    from project7_retention.analysis.weights import m6_ideal
    m6_ideal.patch()
    from project7_retention.analysis.weights import latch as lt
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import oracle
    out = Path(a.out)
    fz, fj = out / f'predinfo_{a.variant}_{a.tag}.npz', out / f'predinfo_{a.variant}_{a.tag}.json'
    for f in (fz, fj):
        if f.exists():
            raise FileExistsError(f)
    t0 = time.time()
    tw, w, latent, lay, exp = lt.world_of(a.tag)
    L = w.latents[latent]
    label, base = L.label.astype(np.int64), L.base.astype(np.int64)
    multi = lt.multi_class(label, base)
    probs = RandomWalk().p[:w.A]
    pred_cols = [c.name for c in lay.obs if c.predicted]
    all_cols = [c.name for c in lay.obs]
    if a.variant == 'all_cols' and pred_cols == all_cols:
        print(f'{a.tag}: all_cols equals predicted; nothing to run', flush=True)
        return
    targets = pred_cols if a.variant == 'predicted' else all_cols
    conditions = ['hd'] if 'hd' in w.channels else []
    cols = {}
    gate = None
    for lo in range(LO, LO + a.n_paths, CHUNK):
        st, obs, _, _ = lt.inputs(w, lay, lo, CHUNK)
        S = st[:, :lt.T1].astype(np.int64)
        r = pi.pmi(w, probs, S, obs, latent, targets, conditions, ks=KS, chunk=CHUNK)
        if gate is None:       # the forward filter against oracle.run on the first chunk
            ref = oracle.run(w, probs, S, obs, latents=[latent], ks=(1,))[latent]['post']
            want = np.take_along_axis(ref, r['true'][:, :, None], axis=2)[:, :, 0]
            gate = float(np.abs(r['post_true'] - want).max())
        tot = pi.per_path_totals(r['pmi'], r['true'], KS)
        mu = multi[S]
        for k in KS:
            ok = ~np.isnan(r['pmi'][k])
            d = dict(tot[k])
            d['sum_multi'] = np.where(ok & mu, r['pmi'][k], 0).sum(1)
            d['count_multi'] = (ok & mu).sum(1)
            d['n_neg'] = ((r['pmi'][k] < 0) & ok).sum(1)
            for key, v in d.items():
                cols.setdefault(f'k{k}_{key}', []).append(v)
        cols.setdefault('steps', []).append(np.full(len(S), S.shape[1]))
        cols.setdefault('multi_steps', []).append(mu.sum(1))
        del r, st, obs
    arr = {k: np.concatenate(v) for k, v in cols.items()}
    with open(fz, 'xb') as f:
        np.savez_compressed(f, **arr)
    oj = oracle_json(a.tag)
    spec = json.loads(oj.read_text())['spec_hash'] if oj else None
    doc = dict(tag=a.tag, variant=a.variant, exp=exp, latent=latent, K=int(L.K), N=int(w.N), targets=targets,
               conditions=conditions, first_path=LO, n_paths=int(len(arr['steps'])), T=int(lt.T1), ks=list(KS),
               gate_post_true_maxabs_vs_oracle_run=gate, spec_hash=w.spec_hash(), oracle_json=str(oj),
               spec_hash_matches_oracle_json=(spec == w.spec_hash()) if spec else None,
               seconds=round(time.time() - t0, 1), host=socket.gethostname(),
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 if sys.platform != 'darwin' else 1024 ** 2),
               script_sha256=_sha(__file__), predinfo_sha256=_sha(pi.__file__))
    with open(fj, 'x') as f:
        json.dump(doc, f, indent=1)
    print(json.dumps(doc), flush=True)


# ---------------------------------------------------------------- summary
def _ratio_boot(num, den, n_boot=2000, seed=0):
    return pi.bootstrap(num, den, n_boot, seed)


def separation(vals, holds):
    """holds: bool per world. Single threshold between the groups: the margin min(holders) - max(non-holders) (positive:
    perfect separation), the ratio, the best achievable accuracy over thresholds and the misclassified worlds."""
    v, h = np.asarray(vals, float), np.asarray(holds, bool)
    mh, mn = v[h].min(), v[~h].max()
    order = np.sort(v)
    cands = np.r_[order[0] - 1, (order[1:] + order[:-1]) / 2, order[-1] + 1]
    errs = [int(((v > c) != h).sum()) for c in cands]
    best = cands[int(np.argmin(errs))]
    mis = [i for i in range(len(v)) if (v[i] > best) != h[i]]
    auc = float(np.mean([(x > y) + 0.5 * (x == y) for x in v[h] for y in v[~h]]))
    return dict(min_holder=float(mh), max_nonholder=float(mn), margin=float(mh - mn),
                ratio=float(mh / mn) if mn > 0 else None, perfect=bool(mh > mn), min_errors=int(min(errs)),
                threshold=float(best), misclassified_idx=mis, auc=auc)


def stage_summary(a):
    from scipy.stats import spearmanr
    out = Path(a.out)
    fc, fs = out / 'predinfo_table.csv', out / 'predinfo_summary.json'
    for f in (fc, fs):
        if f.exists():
            raise FileExistsError(f)
    rho = {}
    for t in (LATCH / 'ideal' / 'ideal_table.json', LATCH / 'm6' / 'ideal_table.json'):
        for r in json.loads(t.read_text())['table']:
            rho[r['world']] = dict(rho=r['rho_at_median'], cls=r['cls'], req=r['required_median'], src=str(t))
    rows, meta = [], {}
    for tag in WORLDS:
        z, j = out / f'predinfo_predicted_{tag}.npz', out / f'predinfo_predicted_{tag}.json'
        if not z.exists():
            continue
        d, m = np.load(z), json.loads(j.read_text())
        meta[tag] = m
        row = dict(world=tag, exp=m['exp'], K=m['K'], n_paths=m['n_paths'], rho=rho[tag]['rho'], cls=rho[tag]['cls'],
                   frac_multi=float(d['multi_steps'].sum() / d['steps'].sum()))
        for k in KS:
            s, c = d[f'k{k}_sum'], d[f'k{k}_count']
            row[f'bits_step_k{k}'], row[f'lo_k{k}'], row[f'hi_k{k}'] = _ratio_boot(s, c)
            row[f'bits_step_multi_k{k}'] = float(d[f'k{k}_sum_multi'].sum() / d[f'k{k}_count_multi'].sum())
            row[f'bits_run_k{k}'], row[f'run_lo_k{k}'], row[f'run_hi_k{k}'] = _ratio_boot(s, d[f'k{k}_runs'])
            row[f'runs_per_path_k{k}'] = float(d[f'k{k}_runs'].sum() / m['n_paths'])
            cn = d[f'k{k}_complete'].sum()
            row[f'bits_complete_run_k{k}'] = float(d[f'k{k}_complete_sum'].sum() / cn) if cn else None
            row[f'n_complete_runs_k{k}'] = int(cn)
            row[f'frac_neg_k{k}'] = float(d[f'k{k}_n_neg'].sum() / c.sum())
        rows.append(row)
    holds = [('holds' in r['cls']) for r in rows]
    n = len(rows)
    measures = [f'bits_step_k{k}' for k in KS] + [f'bits_step_multi_k{k}' for k in KS] + [f'bits_run_k{k}' for k in KS]
    res = {}
    for mname in measures:
        v = [r[mname] for r in rows]
        sp = spearmanr(v, [r['rho'] for r in rows])
        res[mname] = dict(spearman=float(sp[0]), p=float(sp[1]), n=n, separation=separation(v, holds))
        lo_key = mname.replace('bits_step', 'lo').replace('bits_run', 'run_lo')
        hi_key = mname.replace('bits_step', 'hi').replace('bits_run', 'run_hi')
        if lo_key in rows[0]:   # CI-aware margin: the weakest holder's lower bound against the strongest non-holder's upper
            hl = min(r[lo_key] for r, h in zip(rows, holds) if h)
            nh = max(r[hi_key] for r, h in zip(rows, holds) if not h)
            res[mname]['ci_margin'] = dict(holder_lo_min=float(hl), nonholder_hi_max=float(nh), separated=bool(hl > nh))
    ctx = {}
    for key in ('mean_V', 'mean_dqq'):       # the squared-error measure of weights/value_all.py, read-only, if present
        vals = []
        for r in rows:
            f = LATCH / 'value_all' / f'value_all_{r["world"]}.json'
            vals.append(json.loads(f.read_text())[key] if f.exists() else None)
        if all(v is not None for v in vals):
            sp = spearmanr(vals, [r['rho'] for r in rows])
            ctx[key] = dict(spearman=float(sp[0]), p=float(sp[1]), n=n, separation=separation(vals, holds),
                            by_world={r['world']: v for r, v in zip(rows, vals)})
    with open(fc, 'x', newline='') as fh:
        wr = csv.DictWriter(fh, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    doc = dict(note='exploratory; parent task 22 Nov 2026', worlds=[r['world'] for r in rows], holders=[r['world'] for r, h in zip(rows, holds) if h],
               missing=sorted(set(WORLDS) - {r['world'] for r in rows}), rho_source={t: rho[t]['src'] for t in rho},
               stats=res, squared_error_measure_for_context=ctx, hosts=sorted({m['host'] for m in meta.values()}),
               peak_rss_mb={t: m['peak_rss_mb'] for t, m in meta.items()},
               gates={t: m['gate_post_true_maxabs_vs_oracle_run'] for t, m in meta.items()},
               spec_hash_matches={t: m['spec_hash_matches_oracle_json'] for t, m in meta.items()},
               script_sha256=_sha(__file__))
    with open(fs, 'x') as f:
        json.dump(doc, f, indent=1)
    for r in sorted(rows, key=lambda r: -r['bits_step_k5']):
        print(f"{r['world']:26s} rho {r['rho']:.3f}  k1 {r['bits_step_k1']:.3g}  k5 {r['bits_step_k5']:.3g}  k20 {r['bits_step_k20']:.3g}  {r['cls']}")
    print(json.dumps({k: dict(spearman=v['spearman'], p=v['p'], n=v['n'], margin=v['separation']['margin']) for k, v in res.items()}), flush=True)


def stage_posthoc(a):
    """Post hoc (after the summary was read): Spearman of rho against each measure inside subsets of worlds, and the M6
    worlds with every layout column as target (variant all_cols) against the predicted-only run. Reads predinfo_table.csv."""
    from scipy.stats import spearmanr
    out = Path(a.out)
    fo = out / 'predinfo_posthoc.json'
    if fo.exists():
        raise FileExistsError(fo)
    rows = list(csv.DictReader(open(out / 'predinfo_table.csv')))
    subsets = dict(all=[r for r in rows],
                   without_M6=[r for r in rows if r['exp'] != 'M6'],
                   Y3_family=[r for r in rows if r['exp'] in ('Y3', 'Y3b2')])
    res = {}
    for name, rs in subsets.items():
        res[name] = dict(n=len(rs), worlds=[r['world'] for r in rs])
        for m in [f'bits_step_k{k}' for k in KS] + [f'bits_run_k{k}' for k in KS]:
            sp = spearmanr([float(r[m]) for r in rs], [float(r['rho']) for r in rs])
            res[name][m] = dict(spearman=float(sp[0]), p=float(sp[1]))
    allc = {}
    for tag in ('matched_texture', 'matched_odour', 'matched_doorway_cue'):
        z, j = out / f'predinfo_all_cols_{tag}.npz', out / f'predinfo_all_cols_{tag}.json'
        if z.exists():
            d, m = np.load(z), json.loads(j.read_text())
            allc[tag] = dict(targets=m['targets'], **{f'bits_step_k{k}': _ratio_boot(d[f'k{k}_sum'], d[f'k{k}_count']) for k in KS})
    with open(fo, 'x') as f:
        json.dump(dict(note='post hoc, exploratory', subsets=res, all_cols_M6_mean_lo_hi=allc, script_sha256=_sha(__file__)), f, indent=1)
    print(json.dumps(res, indent=0)[:3000], json.dumps(allc), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('world', 'summary', 'posthoc'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag')
    ap.add_argument('--variant', default='predicted', choices=('predicted', 'all_cols'))
    ap.add_argument('--n-paths', type=int, default=N_PATHS)
    a = ap.parse_args(argv)
    dict(world=stage_world, summary=stage_summary, posthoc=stage_posthoc)[a.stage](a)


if __name__ == '__main__':
    main()
