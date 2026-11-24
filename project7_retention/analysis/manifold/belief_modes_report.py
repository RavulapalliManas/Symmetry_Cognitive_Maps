#!/usr/bin/env python3
"""Figure and raw-mode table of analysis A (section 39). Reads manifold_20261123/A (modes, ext, targets, nets2, posthoc_trajectories.json) and
writes raw_modes.json and belief_modes.{png,pdf} into --out. Window 3, seeds 23-31 (rooms 23-27, cue_delay 3-4, matched_none 23-24).
Peak memory: one targets file (a3: 39,200 x 60 x 4 B = 9 MB) at a time, under 0.5 GB."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.manifold import belief_modes as bm  # noqa: E402

COL = dict(orig='#2a78d6', L='#c8432b', E='#1f8a5b')
NAME = dict(orig='original', L='arm L (cue weight up)', E='arm E (cue weight down)')
MK = dict(orig='o', L='s', E='^')
WORLDS = dict(y3_wall_n1_r1=range(23, 32), y3_odour_n1_r1=range(23, 32), rooms_translation=range(23, 28), cue_delay_10=(3, 4), matched_none=(23, 24))


def gains(A, arm, tag, seeds, key='3'):
    out, r2 = [], []
    for s in seeds:
        z = np.load(A / 'nets2' / f'{arm}_{tag}_s{s}_c80000.npz')
        out.append(bm.gain(z['num' + key], z['den' + key]))
        r2.append(z['r2_mlp' + key])
    return np.stack(out), np.stack(r2)


def footprint(A, tag, i):
    """Mean squared coefficient of window-3 mode i by position: (xs, ys, value), from the GAIN targets."""
    tg = np.load(A / f'targets_{tag}.npz')
    c = bm.Ctx(tag)
    pose = np.asarray(c.w.pose)[tg['GAIN_S'].astype(int)]
    a2 = tg['GAIN_a3'][:, i].astype(float) ** 2
    H, W = pose[:, 1].max() + 1, pose[:, 0].max() + 1
    s, n = np.zeros((H, W)), np.zeros((H, W))
    np.add.at(s, (pose[:, 1], pose[:, 0]), a2); np.add.at(n, (pose[:, 1], pose[:, 0]), 1)
    with np.errstate(invalid='ignore'):
        m = s / n
    p = m[n > 0] * n[n > 0] / a2.sum()                           # share of the mode's energy per cell
    return np.where(n > 0, m, np.nan), float((np.sort(p)[::-1].cumsum() < 0.5).sum() + 1), int((n > 0).sum())


def main(argv=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    A = Path(a.out)
    raw, fig_modes = {}, {}
    for tag, seeds in WORLDS.items():
        b = bm.basis(A, tag, '3')
        D = b['D']
        G, R = gains(A, 'orig', tag, seeds)
        g, r2 = G.mean(0), R.mean(0)
        ok = np.flatnonzero(b['ok'][:40])
        kept = sorted(ok, key=lambda i: -g[i])[:3]
        dropped = sorted([i for i in ok if r2[i] >= 0.3] or ok, key=lambda i: g[i])[:3]
        rows = []
        for lab, ids in (('kept', kept), ('dropped', dropped)):
            for i in ids:
                u = b['U'][:, i].reshape(5, D)
                fp, half, n = footprint(A, tag, i)
                top = np.argsort((u ** 2).sum(0))[::-1][:4]
                rows.append(dict(group=lab, mode=int(i), gain_mean=float(g[i]), gain_min=float(G[:, i].min()), gain_max=float(G[:, i].max()), n=len(G),
                                 variance_share=float(b['s2'][i] / np.load(A / f'modes_{tag}.npz')['diag3'].sum()), age50_steps=float(b['age'][i]),
                                 cue_share=float(b['share'][i]), horizon_energy=(u ** 2).sum(1).round(3).tolist(), top_columns=top.tolist(),
                                 top_column_share=(u ** 2).sum(0)[top].round(3).tolist(), r2_mlp=float(r2[i]),
                                 cells_for_half_of_energy=half, cells_visited=n))
                fig_modes[tag, lab, int(i)] = fp
        raw[tag] = rows
        for r in rows:
            print(tag, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    with open(A / 'raw_modes.json', 'x') as f:
        json.dump(raw, f, indent=1)
    post = json.loads((A / 'posthoc_trajectories.json').read_text())
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#888', 'pdf.fonttype': 42})
    fig, ax = plt.subplots(3, 4, figsize=(13, 9.2))
    for r, (tag, arms) in enumerate((('y3_wall_n1_r1', ('orig', 'L', 'E')), ('y3_odour_n1_r1', ('orig', 'L')))):
        b = bm.basis(A, tag, '3')
        nc, cu = b['ok'] & (b['share'] < .05), b['ok'] & (b['share'] >= .2)
        W = {arm: gains(A, arm, tag, WORLDS[tag])[0] for arm in arms}
        world = tag.split('_')[1]
        x = ax[r, 0]
        g = W['orig'].mean(0)
        x.scatter(b['s2'][nc], g[nc], s=22, c='#8a8a86', label=f'other modes (n={nc.sum()})', edgecolor='w', lw=.6)
        x.scatter(b['s2'][cu], g[cu], s=34, marker='D', c='#d9a400', label=f'cue modes (n={cu.sum()})', edgecolor='w', lw=.6)
        x.set_xscale('log'); x.set_ylim(0, 1.05); x.set_xlabel('mode variance (= value, unweighted loss)'); x.set_ylabel('gain, original networks')
        x.set_title(f'{world}: gain per mode (9 seeds)', loc='left', fontsize=9); x.legend(frameon=False, fontsize=7, loc='lower right')
        x = ax[r, 1]
        rng = np.random.default_rng(0)
        for k, arm in enumerate(arms[1:]):
            d = (W[arm] - W['orig']).mean(0)
            for j, (m, lab) in enumerate(((cu, 'cue'), (nc, 'other'))):
                x.scatter(k * 2.6 + j + rng.uniform(-.18, .18, m.sum()), d[m], s=16, c=COL[arm], marker=MK[arm], alpha=.75, edgecolor='w', lw=.4)
                x.text(k * 2.6 + j, .33, f'{lab}\n{d[m].mean():+.3f}', ha='center', fontsize=7, color='#333')
            x.text(k * 2.6 + .5, .42, f'arm {arm}', ha='center', fontsize=8, color='#333')
        x.axhline(0, c='#aaa', lw=.8); x.set_xticks([]); x.set_ylim(-.3, .47); x.set_ylabel('gain change against original'); x.set_title('seed-mean change per mode', loc='left', fontsize=9)
        x = ax[r, 2]
        st = [4683, 12061, 31063, 49850, 80000]
        for arm in arms:
            y = [np.mean(post[tag][str(s)][arm]['noncue']) for s in st]
            x.plot(st, y, c=COL[arm], marker=MK[arm], lw=2, ms=5, label=NAME[arm])
        e = post[tag]['extended_orig']
        x.plot([int(k) for k in e], [np.mean(v['noncue']) for v in e.values()], c=COL['orig'], ls='--', marker='o', mfc='w', ms=5, lw=1.5, label='original, continued')
        x.set_xscale('log'); x.set_ylim(0, 1); x.set_xlabel('updates'); x.set_ylabel('mean gain, other modes'); x.set_title('training (post hoc, seeds 20-22)', loc='left', fontsize=9)
        x.legend(frameon=False, fontsize=7)
        x = ax[r, 3]
        for arm in arms:
            y = [np.mean(post[tag][str(s)][arm]['cue']) for s in st]
            x.plot(st, y, c=COL[arm], marker=MK[arm], lw=2, ms=5, label=NAME[arm])
        x.plot([int(k) for k in e], [np.mean(v['cue']) for v in e.values()], c=COL['orig'], ls='--', marker='o', mfc='w', ms=5, lw=1.5, label='original, continued')
        x.set_xscale('log'); x.set_ylim(0, 1); x.set_xlabel('updates'); x.set_ylabel('mean gain, cue modes'); x.set_title('training, cue modes', loc='left', fontsize=9)
        x.legend(frameon=False, fontsize=7, loc='upper left')
    for k, (key, lab) in enumerate((((('y3_wall_n1_r1', 'kept')), 'wall, kept'), (('y3_wall_n1_r1', 'dropped'), 'wall, dropped'),
                                    (('y3_odour_n1_r1', 'kept'), 'odour, kept'), (('y3_odour_n1_r1', 'dropped'), 'odour, dropped'))):
        r0 = [r for r in raw[key[0]] if r['group'] == key[1]][0]
        x = ax[2, k]
        im = x.imshow(fig_modes[key[0], key[1], r0['mode']], cmap='Blues', origin='upper')
        x.set_xticks([]); x.set_yticks([]); fig.colorbar(im, ax=x, shrink=.7)
        x.set_title(f"{lab}: mode {r0['mode']}, gain {r0['gain_mean']:.2f}\nage {r0['age50_steps']:.1f} steps, cue share {r0['cue_share']:.2f}", loc='left', fontsize=8)
        x.set_xlabel('mean squared coefficient by cell', fontsize=7)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(A / f'belief_modes.{ext}', dpi=200)


if __name__ == '__main__':
    main()
