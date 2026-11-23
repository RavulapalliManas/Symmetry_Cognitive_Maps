#!/usr/bin/env python3
"""Follow-ups to the cross-figure audit (parent request, 21 November 2026); descriptive, no timing test.

y1_shuffle  For every Y1 network (registered seeds) at step 0 and at the final checkpoint: the registered
            forbidden-merge index (symmetry_part1.measure_fold + merge_indices) on (a) the network's own code,
            (b) the same code with its rows permuted across all held-out samples (position-shuffled: no state
            information; default_rng(20261121 + seed)), and (c) the distance-matched sham targets the Y1 analysis
            defines (forbidden_sham, from the own-code row). Held-out paths as the registered Y1 scorer
            (symmetry_part1.collect, 200 paths x 200 steps). One JSON line per network and step.
y1_table    Per condition and step: mean own, shuffle and sham indices, and own - shuffle and own - sham with
            95% t-intervals over seeds.
s2_curves   For every S2 network (registered seeds): the registered q (senses_retention.score_network, at the
            prediction steps, count rule 200) at every checkpoint, all checkpoints run through one pass over the
            held-out paths (senses_retention.collect with one core per checkpoint). Paths: 500 x 1,000 steps
            (200 paths give about 115 scored states, below the count rule of 200: the S2 score files give 1,142
            at 2,000 paths). One JSON line per network.
s2_table    Curve classes, fixed before any curve was computed (delta = 0.10, the q units):
              rise_then_fall  max q - q(0) >= delta and max q - q(T) >= delta
              fall            q(0) - q(T) >= delta, not rise_then_fall
              rise            q(T) - q(0) >= delta, not rise_then_fall
              flat            otherwise
            q(0) and q(T): the first and last checkpoints; checkpoints with q undefined (count or gap rule) are
            skipped; a network with fewer than 3 defined checkpoints is "undefined". Counts per sense.
a3_curves   For every A3 network (registered seeds 0-4): the A3 near-far repetition (figure6_a3.state_maps and
            a3_measures, unchanged: twins.repetition_index rule v2 over the shared-symbol bins) and pv_last_grey at
            every checkpoint and at ckpt_final, on the same held-out paths (figure6.held_out_paths, generated once
            per network; the function is deterministic, so these are the paths figure6_a3.measure draws).
a3_table    Per world: n networks (from the manifest rows), mean and 95% t-interval over seeds at every checkpoint,
            the step-0 and final values, the sign of the change (final - step 0, per seed and of the mean), and the
            check against the value of record (fig6_20261120/networks_A3/A3_<world>_seed<s>_final.json).
Peak memory: y1_shuffle as symmetry_part1.collect (78 MB per code, two codes); s2_curves keeps the training and
scored states of 500 paths for 25 checkpoints (500 x 21 x 500 x 4 B x 25 = 525 MB) plus one oracle chunk
(under 0.4 GB): bound 1.6 GB. 4 BLAS threads, nice 19, under guarded_run.sh.
"""
from __future__ import annotations

import argparse
import csv
import json
import resource
import time
from pathlib import Path

import numpy as np

DELTA = 0.10
S2_PATHS = 500


def manifest_rows(manifest, exp):
    return sorted([r for r in csv.DictReader(open(manifest)) if r['experiment'] == exp and r['complete'] == 'True'
                   and r.get('registered_seed') == 'True'], key=lambda r: (r['world'], int(r['seed'])))


def stage_y1_shuffle(a):
    from project7_retention.analysis import symmetry_part1 as sp
    from project7_retention.training import bridge
    entries = json.load(open('project7_retention/predictions/Y1.json'))['entries']
    rows = manifest_rows(a.manifest, 'Y1')
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / f'y1_shuffle_{a.step}.jsonl'
    done = {json.loads(l)['run'] for l in open(target)} if target.exists() else set()
    worlds = {}
    for i, r in enumerate(rows):
        if r['run'] in done:
            continue
        if r['world'] not in worlds:
            worlds.clear()
            worlds[r['world']] = bridge.world_from_entry(entries[r['world']]['document'])
        w = worlds[r['world']]
        col = sp.collect(Path(r['run']), w, 200, step=a.step if a.step == 'final' else int(a.step))
        st, H = col['states'], col['hidden']
        X = H.reshape(-1, H.shape[-1])
        Hs = X[np.random.default_rng(20261121 + int(r['seed'])).permutation(len(X))].reshape(H.shape)
        out = dict(world=r['world'], seed=int(r['seed']), run=r['run'], step=a.step)
        for name, code in (('own', H), ('shuffle', Hs)):
            res = sp.measure_fold(w, st, code)
            mi = sp.merge_indices(dict(fold=res['fold'], groups=res['groups']))
            out[name] = dict(forbidden=mi['forbidden'], required=mi['required'], c_e=mi['c_e'],
                             forbidden_sham=mi.get('forbidden_sham'), off_quotient=res['off_quotient'])
        out['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        with open(target, 'a') as f:
            f.write(json.dumps(out, default=float) + '\n')
        (a.out / f'HEARTBEAT_y1_{a.step}').write_text(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {i + 1}/{len(rows)}\n')
    (a.out / f'DONE_y1_shuffle_{a.step}').write_text(f'{len(rows)} networks\n')


def stage_y1_table(a):
    from project7_retention.analysis.audit.untrained import t_interval
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = [json.loads(l) for s in ('0', 'final') for l in open(a.rows / f'y1_shuffle_{s}.jsonl')]
    by = {}
    for r in rows:
        by.setdefault((r['world'], r['step']), []).append(r)
    tab = []
    for (w, s), rs in sorted(by.items()):
        own = [r['own']['forbidden'] for r in rs]
        if not any(v == v for v in own):
            continue
        sh = [r['shuffle']['forbidden'] for r in rs]
        sham = [r['own']['forbidden_sham'] for r in rs]
        d1 = t_interval([x - y for x, y in zip(own, sh)])
        d2 = t_interval([x - y for x, y in zip(own, sham)])
        tab.append(dict(condition=w, step=s, n=len(rs), own=t_interval(own)['mean'], shuffle=t_interval(sh)['mean'],
                        sham=t_interval(sham)['mean'], own_minus_shuffle=d1['mean'], own_minus_shuffle_lo=d1['lo'],
                        own_minus_shuffle_hi=d1['hi'], own_minus_sham=d2['mean'], own_minus_sham_lo=d2['lo'],
                        own_minus_sham_hi=d2['hi'], c_e_own=float(np.mean([r['own']['c_e'] for r in rs])),
                        c_e_shuffle=float(np.mean([r['shuffle']['c_e'] for r in rs]))))
    with open(a.out, 'x', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(tab[0]))
        wr.writeheader()
        wr.writerows(tab)
    print(f'{len(tab)} rows -> {a.out}')


def stage_s2_curves(a):
    from project7_retention.analysis import senses_retention as sr
    from project7_retention.analysis.symmetry_part1 import load_network
    from project7_retention.analysis.audit.timing import ckpt_steps
    rows = manifest_rows(a.manifest, 'S2')
    if a.worlds:
        rows = [r for r in rows if r['world'] in a.worlds]
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / f"s2_curves{'_' + a.tag if a.tag else ''}.jsonl"
    done = {json.loads(l)['run'] for l in open(target)} if target.exists() else set()
    for i, r in enumerate(rows):
        if r['run'] in done:
            continue
        t0 = time.time()
        run = Path(r['run'])
        tw, w, latent, _ = sr.world_of('S2', r['world'])
        steps = ckpt_steps(run)
        cores = {s: load_network(run, s)[0] for s in steps}
        arr, H = sr.collect(tw, w, latent, 'S2', cores, n_paths=S2_PATHS, seed=0)
        q, n_sc, q_all = [], [], []
        for s in steps:
            res = sr.score_network(arr, H[s], int(r['seed']), K=sr.K_CLASSES['S2'])
            q.append(res['at_scored']['q'])
            n_sc.append(res['at_scored']['n_scored'])
            q_all.append(res['all_steps']['q'])
        del H, cores
        out = dict(world=r['world'], seed=int(r['seed']), run=r['run'], n_paths=S2_PATHS, steps=steps, q=q,
                   n_scored=n_sc, q_all=q_all, seconds=round(time.time() - t0, 1),
                   peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
        with open(target, 'a') as f:
            f.write(json.dumps(out, default=float) + '\n')
        (a.out / f'HEARTBEAT_{target.stem}').write_text(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {i + 1}/{len(rows)}\n')
    (a.out / f'DONE_{target.stem}').write_text(f'{len(rows)} networks\n')


def curve_class(q) -> str:
    v = [x for x in q if x is not None and x == x]
    if len(v) < 3:
        return 'undefined'
    q0, qT, qm = v[0], v[-1], max(v)
    if qm - q0 >= DELTA and qm - qT >= DELTA:
        return 'rise_then_fall'
    if q0 - qT >= DELTA:
        return 'fall'
    if qT - q0 >= DELTA:
        return 'rise'
    return 'flat'


def stage_s2_table(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if a.out.exists():
        raise FileExistsError(a.out)
    import glob
    rows = [json.loads(l) for f in sorted(glob.glob(str(a.rows / 's2_curves*.jsonl'))) for l in open(f)]
    counts = {}
    for r in rows:
        r['class'] = curve_class(r['q'])
        sense = r['world'].split('_')[1]
        counts.setdefault(sense, {}).setdefault(r['class'], 0)
        counts[sense][r['class']] += 1
    res = dict(n_networks=len(rows), delta=DELTA, counts_per_sense=counts,
               total=sum(sum(c.values()) for c in counts.values()),
               networks=[{k: r[k] for k in ('world', 'seed', 'class')} for r in rows])
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1)
    worlds = sorted({r['world'] for r in rows})
    fig, axes = plt.subplots(3, 3, figsize=(11, 9), sharex=True, sharey=True)
    for ax, w in zip(axes.ravel(), worlds):
        for r in [x for x in rows if x['world'] == w]:
            s = np.asarray(r['steps'], float)
            ax.plot(np.log10(s + 1), [x if x is not None else np.nan for x in r['q']], marker='.', lw=1,
                    label=f"s{r['seed']} {r['class']}")
        ax.axhline(0, color='0.7', lw=0.8)
        ax.set_title(w, fontsize=9)
        ax.legend(fontsize=6)
    for ax in axes[-1]:
        ax.set_xlabel('log10(update + 1)')
    for ax in axes[:, 0]:
        ax.set_ylabel('q at the prediction step')
    fig.suptitle(f'S2: q against checkpoint ({S2_PATHS} paths x 1,000 steps); class threshold {DELTA}')
    fig.tight_layout()
    fig.savefig(a.out.with_suffix('.png'), dpi=110)
    print(json.dumps({k: res[k] for k in ('n_networks', 'counts_per_sense', 'total')}))


def stage_a3_curves(a):
    from project7_retention.analysis import figure6 as f6
    from project7_retention.analysis import figure6_a3 as f3
    from project7_retention.analysis.audit.timing import ckpt_steps
    rows = manifest_rows(a.manifest, 'A3')
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / 'a3_curves.jsonl'
    done = {json.loads(l)['run'] for l in open(target)} if target.exists() else set()
    for i, r in enumerate(rows):
        if r['run'] in done:
            continue
        run = Path(r['run'])
        world, policy = f6.world_of('A3', r['world'])
        st, ac = f6.held_out_paths(world, policy)
        steps = ckpt_steps(run) + ['final']
        rep, pv, nun = [], [], []
        for s_ in steps:
            core, _ = f6.load_core(run, s_)
            maps, visits, signed = f3.state_maps(world, f6.hidden_batches(core, world, st, ac))
            m = f3.a3_measures(maps, world.params['extend'])
            rep.append(m['repetition'])
            pv.append(m['pv_last_grey'])
            nun.append(m['repetition_n_units'])
            del core, maps
        out = dict(world=r['world'], seed=int(r['seed']), run=r['run'], steps=steps, repetition=rep, pv_last_grey=pv,
                   n_units=nun, peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
        with open(target, 'a') as f:
            f.write(json.dumps(out, default=float) + '\n')
        (a.out / 'HEARTBEAT_a3').write_text(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {i + 1}/{len(rows)}\n')
    (a.out / 'DONE_a3_curves').write_text(f'{len(rows)} networks\n')


def stage_a3_table(a):
    from project7_retention.analysis.audit.untrained import t_interval
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = [json.loads(l) for l in open(a.rows / 'a3_curves.jsonl')]
    n_manifest = {}
    for r in manifest_rows(a.manifest, 'A3'):
        n_manifest[r['world']] = n_manifest.get(r['world'], 0) + 1
    rec_dir = Path(a.record)
    res = {}
    for w in sorted({r['world'] for r in rows}):
        rs = sorted([r for r in rows if r['world'] == w], key=lambda r: r['seed'])
        steps = rs[0]['steps']
        curve = [dict(step=s_, **t_interval([r['repetition'][j] for r in rs])) for j, s_ in enumerate(steps)]
        d = [r['repetition'][-1] - r['repetition'][0] for r in rs]
        rec = {}
        for r in rs:
            f = rec_dir / f"A3_{w}_seed{r['seed']}_final.json"
            if f.exists():
                rec[r['seed']] = json.load(open(f))['measures']['repetition']
        diff = [abs(r['repetition'][-1] - rec[r['seed']]) for r in rs if r['seed'] in rec]
        res[w] = dict(n_networks_rows=len(rs), n_networks_manifest=n_manifest.get(w, 0), steps=steps, curve=curve,
                      step0=t_interval([r['repetition'][0] for r in rs]),
                      final=t_interval([r['repetition'][-1] for r in rs]),
                      change=t_interval(d), sign_of_mean_change='+' if np.mean(d) > 0 else '-',
                      seeds_with_positive_change=int(sum(x > 0 for x in d)),
                      ckpt80000_equals_final=all(abs(r['repetition'][-2] - r['repetition'][-1]) < 1e-12 for r in rs),
                      record_check=dict(n=len(diff), max_abs_diff=max(diff) if diff else None, source=str(rec_dir)))
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1, default=float)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for w, v in res.items():
        x = [np.log10((s_ if s_ != 'final' else 80000) + 1) for s_ in v['steps']]
        m = np.array([c['mean'] for c in v['curve']])
        lo = np.array([c['lo'] for c in v['curve']])
        hi = np.array([c['hi'] for c in v['curve']])
        ax.plot(x, m, label=w)
        ax.fill_between(x, lo, hi, alpha=0.2)
    ax.set_xlabel('log10(update + 1)')
    ax.set_ylabel('near-far repetition (rule v2)')
    ax.set_title('A3: repetition across training, mean and 95% CI over seeds')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out.with_suffix('.png'), dpi=120)
    print(json.dumps({w: dict(n=v['n_networks_rows'], step0=round(v['step0']['mean'], 3), final=round(v['final']['mean'], 3),
                              change=[round(v['change'][k], 3) for k in ('mean', 'lo', 'hi')], record=v['record_check'])
                      for w, v in res.items()}, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    s = sub.add_parser('y1_shuffle')
    s.add_argument('--manifest', type=Path, required=True)
    s.add_argument('--step', required=True, choices=('0', 'final'))
    s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('y1_table')
    s.add_argument('--rows', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('s2_curves')
    s.add_argument('--manifest', type=Path, required=True)
    s.add_argument('--worlds', nargs='*', default=None)
    s.add_argument('--tag', default='')
    s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('s2_table')
    s.add_argument('--rows', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('a3_curves')
    s.add_argument('--manifest', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('a3_table')
    s.add_argument('--rows', type=Path, required=True)
    s.add_argument('--manifest', type=Path, required=True)
    s.add_argument('--record', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    dict(y1_shuffle=stage_y1_shuffle, y1_table=stage_y1_table, s2_curves=stage_s2_curves, s2_table=stage_s2_table,
         a3_curves=stage_a3_curves, a3_table=stage_a3_table)[a.stage](a)


if __name__ == '__main__':
    main()
