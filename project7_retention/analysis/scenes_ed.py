#!/usr/bin/env python3
"""Extended-data measures and panels of the scene experiments (N1, N1b, N3; brief of 20 November 2026,
priority update: N1-N3 are extended data, a robustness check of the main results on the naturalistic rung).

N1 and N1b, per network (symmetry_part1.collect: 200 held-out paths of the network's own training policy):
  position_acc     held-out position decoding: symmetry_part1.centroid_decoder fitted on even paths, read on odd
                   paths (the decoder of Y1).
  twin_confusion   rooms: P(decoded cell = the twin cell in the other room | true cell in a room). The twin rooms
                   look alike, so telling them apart needs memory: this is the map result of N1.
  orbit_acc        C4 arena: P(decoded cell in the quarter-turn orbit of the true cell). With hd const absolute
                   position is unknowable (oracle bound 0.25); one view tells the orbit in 100% of states under
                   white and natural textures and in 92.9% under plain and random_cells (N1b.json
                   single_view_check), so the arena numbers are view decoding, not a map result.
  curve            the same at up to `max_ckpts` checkpoints (log-spaced subset of the saved ones, plus final);
                   learning speed = first step where position_acc reaches 90% of its final value
                   (symmetry_part1.time_to_threshold, linear interpolation).
  pred_loss        mean training prediction loss over the last 10 logged steps (training_log.json).
N3: the owners' measures run on the N3 networks (symmetry_part1 for Y1 and Y2; the G1, Y3 and cue-lag owners'
code); `pair` sets each N3 row next to its source row by tag (n3_<source tag>), with seed means and 95%
intervals over seeds.

Peak memory: one collect at a time (200 x 195 x 500 x 4 bytes = 78 MB of hidden states) plus the network.

CLI:
  scenes_ed.py measure --runs GLOB --predictions FILE --tags REGEX --out DIR [--max-ckpts 12]
  scenes_ed.py panel --rows FILE --png FILE
  scenes_ed.py pair --source FILE --n3 FILE --field NAME --out FILE
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import time
from pathlib import Path

import numpy as np
from scipy import stats

ARMS = ('plain', 'random_cells', 'white', 'natural')


# ---------------------------------------------------------------- helpers with known-answer tests
def cell_twin(world) -> np.ndarray:
    """(n_cells,) the twin cell of each room cell under the `room` latent (-1 outside the rooms)."""
    lat, pos = world.latents['room'], world.latents['position'].label
    out = np.full(world.latents['position'].K, -1, np.int64)
    for b in np.unique(lat.base):
        m = np.flatnonzero(lat.base == b)
        if len(m) == 2 and (lat.label[m] < 2).all():
            out[pos[m[0]]], out[pos[m[1]]] = pos[m[1]], pos[m[0]]
    return out


def cell_orbits(world) -> np.ndarray:
    """(n_cells,) orbit id of each cell under the arena's rotations (symmetry_part1.cell_perm)."""
    from project7_retention.analysis.symmetry_part1 import cell_perm
    n = world.latents['position'].K
    perms = [p for p in (cell_perm(world, k) for k in range(4)) if p is not None]
    orbit = np.min(np.stack(perms), 0) if perms else np.arange(n)
    return np.unique(orbit, return_inverse=True)[1].ravel()


def ci95(x) -> dict:
    """Mean and the 95% t interval over seeds."""
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 2:
        return dict(mean=float(x.mean()) if len(x) else float('nan'), lo=float('nan'), hi=float('nan'), n=len(x))
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return dict(mean=float(x.mean()), lo=float(x.mean() - h), hi=float(x.mean() + h), n=len(x))


def decode(world, states, H) -> dict:
    from project7_retention.analysis.symmetry_part1 import _halves, centroid_decoder
    pos = world.latents['position'].label[states].ravel()
    X = H.reshape(-1, H.shape[-1])
    fit = _halves(states)
    pred = centroid_decoder(X[fit], pos[fit], X[~fit], world.latents['position'].K)
    true = pos[~fit]
    out = dict(position_acc=float((pred == true).mean()), n_test=int(len(true)))
    if 'room' in world.latents:
        tw = cell_twin(world)
        inroom = tw[true] >= 0
        out['twin_confusion'] = float((pred[inroom] == tw[true[inroom]]).mean())
        out['n_room_test'] = int(inroom.sum())
    if 'quarter_turn' in world.latents:
        orb = cell_orbits(world)
        out['orbit_acc'] = float((orb[pred] == orb[true]).mean())
    return out


def check_policy_kernel(cfg: dict):
    """For a network trained on a policy other than the random walk, the sha256 of the policy file it
    trained with (config policy_record) must equal the file that draws the held-out paths now; otherwise
    the network would be scored on movement it never saw. Returns that sha256 (None for the random walk)."""
    import hashlib
    pol = cfg.get('policy', 'random_walk')
    if pol == 'random_walk':
        return None
    rec = (cfg.get('policy_record') or {}).get('sha256')
    from project7_retention import rodent
    now = hashlib.sha256(Path(rodent.__file__).read_bytes()).hexdigest()
    if rec is None or rec != now:
        raise ValueError(f'policy {pol!r}: trained with rodent.py sha256 {rec}, held-out paths would use {now}')
    return now


def checkpoint_steps(run_dir: Path, max_ckpts: int) -> list:
    steps = sorted(int(m.group(1)) for p in run_dir.glob('ckpt_*.pt') if (m := re.match(r'ckpt_(\d+)\.pt$', p.name)))
    steps = [s for s in steps if s > 0]
    if len(steps) > max_ckpts:
        idx = np.unique(np.round(np.geomspace(1, len(steps), max_ckpts)).astype(int) - 1)
        steps = [steps[i] for i in idx]
    return steps


# ---------------------------------------------------------------- per network
def measure_network(run_dir: Path, world, max_ckpts: int = 12, n_paths: int = 200) -> dict:
    from project7_retention.analysis.symmetry_part1 import collect, time_to_threshold
    run_dir = Path(run_dir)
    cfg0 = json.load(open(run_dir / 'config.json'))
    n_steps = cfg0['n_steps']
    kernel = check_policy_kernel(cfg0)
    curve = []
    for s in [s for s in checkpoint_steps(run_dir, max_ckpts) if s < n_steps]:   # final is read separately
        col = collect(run_dir, world, n_paths, step=str(s))
        curve.append(dict(step=s, **decode(world, col['states'], col['hidden'])))
    col = collect(run_dir, world, n_paths, step='final')
    final = decode(world, col['states'], col['hidden'])
    cfg = col['config']
    log = json.load(open(run_dir / 'training_log.json')) if (run_dir / 'training_log.json').exists() else {}
    pl = log.get('pred_loss') or []
    steps = [c['step'] for c in curve] + [cfg['n_steps']]
    acc = [c['position_acc'] for c in curve] + [final['position_acc']]
    return dict(run=str(run_dir), tag=cfg['world'], seed=cfg['seed'], spec_hash=cfg['spec_hash'],
                policy=cfg.get('policy', 'random_walk'), policy_sha256=kernel, n_paths=n_paths, final=final, curve=curve,
                learning_speed=float(time_to_threshold(steps, acc, 0.9 * final['position_acc'])),
                pred_loss=float(np.mean(pl[-10:])) if len(pl) else None)


def run_measure(runs: str, predictions: str, tags: str, out: Path, max_ckpts: int = 12) -> Path:
    """Every network under the runs glob whose config names a tag of the prediction file matching `tags`.
    Appends one JSON line per network; skips networks already in the file; heartbeat per network."""
    from project7_retention.training import bridge
    entries = json.load(open(predictions))['entries']
    out.mkdir(parents=True, exist_ok=True)
    target = out / f'{Path(predictions).stem}_networks.jsonl'
    done = {json.loads(l)['run'] for l in open(target)} if target.exists() else set()
    worlds = {}
    for cfg in sorted({Path(c) for root in glob.glob(runs) for c in Path(root).rglob('config.json')}):
        rd = cfg.parent
        c = json.load(open(cfg))
        if c.get('world') not in entries or not re.search(tags, c['world']) or str(rd) in done \
                or not (rd / 'ckpt_final.pt').exists():
            continue
        if c['world'] not in worlds:
            worlds[c['world']] = bridge.world_from_entry(entries[c['world']]['document'])
        row = measure_network(rd, worlds[c['world']], max_ckpts)
        with open(target, 'a') as f:
            f.write(json.dumps(row, default=float) + '\n')
        (out / 'HEARTBEAT').write_text(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {rd}\n')
    return target


# ---------------------------------------------------------------- N3 pairing
def pair(source_rows, n3_rows, field: str) -> list:
    """Per source tag: seed mean and 95% interval of `field` for the source networks and for n3_<tag>."""
    def by_tag(rows):
        out = {}
        for r in rows:
            v = r
            for k in field.split('.'):
                v = v.get(k) if isinstance(v, dict) else None
            out.setdefault(r['tag'], []).append(v)
        return out
    s, n = by_tag(source_rows), by_tag(n3_rows)
    return [dict(tag=t, field=field, source=ci95(s[t]), n3=ci95(n.get('n3_' + t, []))) for t in sorted(s)]


# ---------------------------------------------------------------- panel
def panel(rows: list, png: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups = [('rooms', r'n1_rooms_(\w+?)(_rodent)?$', 'twin_confusion', 'map result: twin-room confusion'),
              ('arena hd const (N1b)', r'n1b_arena_s4_const_(\w+?)(_rodent)?$', 'orbit_acc',
               'orbit readable from the current view'),
              ('arena hd full (secondary)', r'n1_arena_s4_(\w+?)(_rodent)?$', 'position_acc',
               'position readable from the current view')]
    fig, ax = plt.subplots(len(groups), 3, figsize=(13, 3.4 * len(groups)), squeeze=False)
    for r, (name, rx, key, note) in enumerate(groups):
        for pi, pol in enumerate(('random_walk', 'rodent')):
            for j, arm in enumerate(ARMS):
                sel = [x for x in rows if (m := re.match(rx, x['tag'])) and m.group(1) == arm and x['policy'] == pol]
                if not sel:
                    continue
                xs = j + 0.18 * (2 * pi - 1)
                for col, k in ((0, 'position_acc'), (1, key)):
                    vals = [x['final'].get(k) for x in sel]
                    c = ci95(vals)
                    ax[r, col].errorbar(xs, c['mean'], yerr=[[c['mean'] - c['lo']], [c['hi'] - c['mean']]],
                                        fmt='o' if pol == 'random_walk' else 's', color=f'C{j}', capsize=3)
                    ax[r, col].plot([xs] * len(vals), vals, '.', color=f'C{j}', alpha=0.4)
                st = sorted({c['step'] for x in sel for c in x['curve']})
                mean = [np.mean([c['position_acc'] for x in sel for c in x['curve'] if c['step'] == s]) for s in st]
                ax[r, 2].plot(st, mean, '-' if pol == 'random_walk' else '--', color=f'C{j}',
                              label=f'{arm} ({pol})')
        for col, t in enumerate(('final position decoding', note, 'position decoding over training')):
            ax[r, col].set_title(f'{name}: {t}', fontsize=8)
        for col in (0, 1):
            ax[r, col].set_xticks(range(len(ARMS)))
            ax[r, col].set_xticklabels(ARMS, fontsize=7)
        ax[r, 2].set_xscale('log')
        ax[r, 2].legend(fontsize=6)
    fig.suptitle('N1 / N1b (extended data): mean and 95% interval over seeds; circles random walk, squares rodent',
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('measure')
    m.add_argument('--runs', required=True)
    m.add_argument('--predictions', required=True)
    m.add_argument('--tags', default='.')
    m.add_argument('--out', required=True)
    m.add_argument('--max-ckpts', type=int, default=12)
    p = sub.add_parser('panel')
    p.add_argument('--rows', nargs='+', required=True)
    p.add_argument('--png', required=True)
    q = sub.add_parser('pair')
    q.add_argument('--source', required=True)
    q.add_argument('--n3', required=True)
    q.add_argument('--field', required=True)
    q.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'measure':
        print(run_measure(a.runs, a.predictions, a.tags, Path(a.out), a.max_ckpts))
    elif a.cmd == 'panel':
        rows = [json.loads(l) for f in a.rows for l in open(f)]
        panel(rows, Path(a.png))
        print(a.png)
    else:
        rows = pair([json.loads(l) for l in open(a.source)], [json.loads(l) for l in open(a.n3)], a.field)
        if Path(a.out).exists():
            raise SystemExit(f'{a.out} exists; refusing to overwrite')
        Path(a.out).write_text(json.dumps(rows, indent=1))
        print(a.out)


if __name__ == '__main__':
    main()
