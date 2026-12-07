#!/usr/bin/env python3
"""Explainer figure: what folding and over-folding look like in the hidden state of saved networks.
No training. Reuses stage2_subspace (World, Net, load_paths, h0_for, translation_maps) and teleport_jezek.Filter.

Networks: j3_comp two-room maze, final checkpoints, one seed per mode (default 20).
Room states are kept only where the exact room filter (eps = 0) gives B = max posterior >= 0.99, so the
room is knowable from the full history at every plotted state.

  room axis  u = unit(mean h | room A - mean h | room B) over states in the first 4 lags present (translation:
             lag since the
             last step whose view differs from its translation twin's, which is in the corridor, so the
             first room lag is 4; rotation: steps since room entry).
             Room coordinate y = (h - midpoint of the two means) . u.  x = PC1 of all plotted states.
  a, b       translation: (x, y) in the first 4 lags and at lag >= 30.
  c          path-held-out room decoding (logistic, 5 folds grouped by path, --n-dec states) against lag.
  d, e       held input at one matched position (d translation, e rotation) (view identical to the twin's). 10 start states from visits
             to s and 10 from visits to twin(s) (translation: first 6 lags; rotation: any lag); all are iterated under the SAME input (room A's
             view and movement) for --n-iter steps; y per iteration. The plotted position is the one with
             the largest end-point split between the two start groups among --n-pos scanned positions, the
             same rule in both modes. A position 'keeps two end points' if the split exceeds 0.1; counts in stats.json.
  f          Round 5 tail retention (rho_tail_net_logit) against room-report rate, per network and median,
             from cosyne2027/data/round5_eval/parts/*_final_summary.csv.

Peak memory (stated before the run): codes 1500 paths x 200 steps x 500 x 4 B = 600 MB per network, one
network at a time; filter posteriors 1500 x 200 x 3 x 8 B = 7 MB. Estimate < 2 GB; measured peak in stats.json.
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '4')
import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint  # noqa: E402
from project5_symmetry.analysis.stage2_subspace import (World, Net, load_paths, h0_for,  # noqa: E402
                                                        translation_maps)
from project5_symmetry.analysis.teleport_jezek import Filter  # noqa: E402

torch.set_grad_enabled(False)
P_RATE = {'base_tr': 0., 'room_p008': .008, 'room_p040': .04, 'room_p200': .2, 'roomaux': 1.}


def lags(world, st, mode, silent):
    """Lag per (path, step): translation, steps since the last non-silent step; rotation, steps since entry.
    -1 outside rooms or before the first informative step."""
    n, T = st.shape
    out = np.full((n, T), -1)
    for p in range(n):
        last = -1
        for t in range(T):
            s = st[p, t]
            if mode == 'translation':
                if not silent[s]:
                    last = t
            elif world.room[s] < 0 or (t > 0 and world.room[st[p, t - 1]] != world.room[s]):
                last = t if world.room[s] >= 0 else -1
            if world.room[s] >= 0 and last >= 0:
                out[p, t] = t - last
    return out


def analyse(mode, args, rng):
    world = World(mode)
    tw, silent = translation_maps(world) if mode == 'translation' else (world.twin, None)
    if mode == 'rotation':
        silent = np.array([world.room[i] >= 0 and np.array_equal(world.views[i], world.views[world.twin[i]])
                           for i in range(len(world.states))])
    ck = torch.load(args.runs / mode / f'seed_{args.seed}' / 'ckpt_final.pt', map_location='cpu', weights_only=False)
    net = Net(model_from_checkpoint(ck, torch.device('cpu')))
    idx = rng.permutation(args.n_files)[:args.n_paths]
    obs, act, st = load_paths(world, args.data / mode, idx)
    H = net.run(torch.from_numpy(obs), torch.from_numpy(act), h0_for(len(idx), args.seed)).numpy()
    post = Filter(world).run(st, act[:, :, 0] > .5, 0.)
    B = post[:, :, :2].max(-1)
    lag = lags(world, st, mode, silent)
    room = world.room[st]
    ok = (room >= 0) & (lag >= 0) & (B >= .99)

    lmin = int(lag[ok].min())                     # translation: the room is visible only in the corridor
    early = ok & (lag <= lmin + 3)
    mA, mB = H[early & (room == 0)].mean(0), H[early & (room == 1)].mean(0)
    u = (mA - mB) / np.linalg.norm(mA - mB)
    mid = (mA + mB) / 2
    y = (H - mid) @ u
    Hc = H[ok] - H[ok].mean(0)
    pc1 = np.linalg.svd(Hc[rng.permutation(len(Hc))[:5000]], full_matrices=False)[2][0]
    x = (H - H[ok].mean(0)) @ pc1

    # path-held-out room decoding per lag (logistic, 5 folds grouped by path)
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    P_, T_ = np.nonzero(ok)
    sel = rng.permutation(len(P_))[:args.n_dec]
    P_, T_ = P_[sel], T_[sel]
    X, yr, g = H[P_, T_], room[P_, T_], P_
    pred = np.empty(len(yr), int)
    for tr, te in GroupKFold(5).split(X, yr, g):
        clf = LogisticRegression(C=1., max_iter=2000).fit(X[tr], yr[tr])
        pred[te] = clf.predict(X[te])
    L_ = lag[P_, T_]
    curve = []
    for L in range(0, args.max_lag + 1):
        m = L_ == L
        if m.sum() >= 20:
            curve.append(dict(mode=mode, lag=L, n=int(m.sum()), acc=float((pred[m] == yr[m]).mean())))

    # held input: room-A state s with an identical-view twin, both visited in the first 6 lags
    visits = {}
    win = ok & (lag <= lmin + 5) if mode == 'translation' else ok   # rotation: heading separates at every lag
    for p, t in zip(*np.nonzero(win)):
        visits.setdefault(int(st[p, t]), []).append((p, t))
    cand = [s for s in np.flatnonzero((world.room == 0) & silent)
            if len(visits.get(int(s), [])) >= 10 and len(visits.get(int(tw[s]), [])) >= 10]
    cand = [cand[i] for i in rng.permutation(len(cand))][:args.n_pos]
    scan = []
    for s in cand:
        ts = int(tw[s])
        assert np.array_equal(world.views[s], world.views[ts])
        acts, cnt = np.unique(np.array([act[p, t] for p, t in visits[int(s)]]), axis=0, return_counts=True)
        xin = torch.from_numpy(np.concatenate([world.views[s], acts[np.argmax(cnt)]]).astype(np.float32)) @ net.Wih.T
        pick = lambda v: [v[i] for i in rng.permutation(len(v))[:10]]
        h = torch.from_numpy(np.stack([H[p, t] for p, t in pick(visits[int(s)])] +
                                      [H[p, t] for p, t in pick(visits[ts])]))
        traj = [((h.numpy() - mid) @ u)]
        for _ in range(args.n_iter):
            h = net.cell(xin[None], h)
            traj.append((h.numpy() - mid) @ u)
        traj = np.array(traj)                                   # (n_iter+1, 20)
        end = traj[-1]
        split = abs(np.median(end[:10]) - np.median(end[10:]))
        resid = float(np.abs(net.cell(xin[None], h).numpy() - h.numpy()).max())
        scan.append(dict(state=int(s), split=float(split), start_split=float(abs(np.median(traj[0, :10]) -
                         np.median(traj[0, 10:]))), max_step_residual=resid, traj=traj))
    best = max(scan, key=lambda d: d['split'])
    pts = dict(x_early=x[early], y_early=y[early], r_early=room[early],
               x_late=x[ok & (lag >= 30)], y_late=y[ok & (lag >= 30)], r_late=room[ok & (lag >= 30)])
    stats = dict(mode=mode, seed=args.seed, early_lags=[lmin, lmin + 3], n_paths=len(idx), n_states_plotted=int(ok.sum()),
                 n_early=int(early.sum()), n_late=int((ok & (lag >= 30)).sum()),
                 room_axis_separation_lag0_3=float(np.linalg.norm(mA - mB)),
                 n_pos_scanned=len(scan), splits=[round(d['split'], 4) for d in scan],
                 start_splits=[round(d['start_split'], 4) for d in scan],
                 n_pos_split=int(sum(d['split'] > .1 for d in scan)),
                 plotted_state=best['state'], plotted_split=best['split'],
                 plotted_max_step_residual=best['max_step_residual'])
    return pts, curve, best['traj'], stats


def round5(parts):
    rows = []
    for f in sorted(parts.glob('*_final_summary.csv')):
        arm = f.name.split('_s')[0]
        with f.open() as fh:
            r = next(csv.DictReader(fh))
        rows.append(dict(arm=arm, p=P_RATE[arm], seed=int(r['seed']), rho=float(r['rho_tail_net_logit'])))
    return rows


def plot(res, r5, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cA, cB = '#1f77b4', '#d62728'
    fig, ax = plt.subplots(2, 3, figsize=(14, 9))
    pt = res['translation'][0]
    lim = np.quantile(np.abs(np.r_[pt['y_early'], pt['y_late']]), .995) * 1.1
    lo, hi = res['translation'][3]['early_lags']
    for a, key, title in ((ax[0, 0], 'early', f'a  Translation, just after the room was visible\n(lag {lo}-{hi})'),
                          (ax[0, 1], 'late', 'b  Translation, long after\n(lag >= 30; room still knowable)')):
        xs, ys, rs = pt[f'x_{key}'], pt[f'y_{key}'], pt[f'r_{key}']
        sub = np.random.default_rng(0).permutation(len(xs))[:3000]
        for r, c, lab in ((0, cA, 'room A'), (1, cB, 'room B')):
            m = sub[rs[sub] == r]
            a.scatter(xs[m], ys[m], s=4, alpha=.4, c=c, label=lab)
        a.set_ylim(-lim, lim); a.axhline(0, c='k', lw=.5)
        a.set_xlabel('PC1 of hidden states (mostly position)'); a.set_ylabel('room coordinate y')
        a.set_title(title, fontsize=10, loc='left'); a.legend(markerscale=4, fontsize=8)
    a = ax[0, 2]
    for mode, c in (('translation', 'k'), ('rotation', 'C1')):
        cv = res[mode][1]
        a.plot([d['lag'] for d in cv], [d['acc'] for d in cv], c=c, label=mode)
    a.axhline(.5, c='grey', lw=.8, ls=':'); a.text(60, .51, 'chance', ha='right', fontsize=8, color='grey')
    a.set_ylim(.4, 1.02)
    a.set_xlabel('translation: steps since the room was last visible\nrotation: steps since room entry')
    a.set_ylabel('room decoding, path-held-out')
    a.set_title('c  Room decoding against lag\n(every plotted state: room knowable, B >= 0.99)', fontsize=10, loc='left')
    a.legend(fontsize=8)
    for a, mode, title in ((ax[1, 0], 'translation', 'd  Translation: one input held fixed'),
                           (ax[1, 1], 'rotation', 'e  Rotation: room A input held fixed')):
        traj = res[mode][2]
        for j in range(traj.shape[1]):
            a.plot(traj[:, j], c=cA if j < 10 else cB, lw=.7, alpha=.6)
        a.axhline(0, c='k', lw=.5)
        st = res[mode][3]
        a.set_xlabel('iterations of the recurrent update'); a.set_ylabel('room coordinate y')
        a.set_title(f'{title}\nblue: starts in room A, red: in room B\n'
                    f'{st["n_pos_split"]} of {st["n_pos_scanned"]} positions keep two end points; shown: largest',
                    fontsize=9, loc='left')
    a = ax[1, 2]
    ps = sorted(set(d['p'] for d in r5))
    xpos = {p: i for i, p in enumerate(ps)}
    for p in ps:
        v = [d['rho'] for d in r5 if d['p'] == p]
        a.scatter(np.full(len(v), xpos[p]) + np.random.default_rng(1).uniform(-.12, .12, len(v)), v, s=14, c='k', alpha=.6)
        a.plot([xpos[p] - .25, xpos[p] + .25], [np.median(v)] * 2, c='C2', lw=2)
    a.set_xticks(range(len(ps))); a.set_xticklabels([str(p) for p in ps])
    a.set_xlabel('room-report rate p (0 = prediction only)'); a.set_ylabel('tail retention (lag >= 20)')
    a.set_title(f'f  Round 5: a sparse room report keeps the room\n'
                f'n = {len(r5)} networks, {len(r5) // len(ps)} per rate', fontsize=10, loc='left')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'fig_fold_explainer.{ext}', dpi=160)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, default=Path.home() / 'symm/runs_l40s/j3_comp/compartment')
    ap.add_argument('--data', type=Path, default=Path.home() / 'symm/data/compartment')
    ap.add_argument('--round5', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path.home() / 'symm/results/fig_fold_explainer')
    ap.add_argument('--seed', type=int, default=20)
    ap.add_argument('--n-files', type=int, default=10000)
    ap.add_argument('--n-paths', type=int, default=1500)
    ap.add_argument('--max-lag', type=int, default=60)
    ap.add_argument('--n-pos', type=int, default=40)
    ap.add_argument('--n-dec', type=int, default=20000)
    ap.add_argument('--n-iter', type=int, default=300)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    res = {m: analyse(m, a, np.random.default_rng(100 + i)) for i, m in enumerate(('translation', 'rotation'))}
    r5 = round5(a.round5)
    plot(res, r5, a.out)
    stats = {m: res[m][3] for m in res}
    stats['round5'] = r5
    stats['peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    (a.out / 'stats.json').write_text(json.dumps(stats, indent=1))
    with (a.out / 'room_decoding_by_lag.csv').open('w', newline='') as fh:
        rows = res['translation'][1] + res['rotation'][1]
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps({m: {k: v for k, v in stats[m].items() if k not in ('splits', 'start_splits')}
                      for m in ('translation', 'rotation')}, indent=1))
    print('peak_rss_mb', stats['peak_rss_mb'])


if __name__ == '__main__':
    main()
