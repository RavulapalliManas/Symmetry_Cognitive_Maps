#!/usr/bin/env python3
"""Q2 of the weights brief (21 November 2026), exploratory: which pathway separates aliased places, the input
drive or the recurrent memory. Weight surgery on trained networks, each with random controls of the same
dimension. No training; outputs only under --out (never overwritten).

Surgeries (Q orthonormal (H, k), a hidden-state subspace; P = I - Q Q^T):
  zero_in      Y1 only: the head-direction columns of W_ih set to 0 (the distinguishing input channel).
  rand_in      W_ih (I - R R^T), R a random orthonormal subspace of the input space of the head-direction width.
  write_in     P W_ih: the input cannot write the subspace.       control: the same with a random k-dim subspace.
  read_rec     W_hh P: the recurrence does not read the subspace.  control: the same with a random k-dim subspace.
  write_rec    P W_hh: the recurrence cannot write the subspace.   control: the same with a random k-dim subspace.

Y1 (stage y1): every Y1 network (final checkpoint) whose world has rotations the heading forbids to merge
(G_arena minus G_q non-empty). Q (heading subspace) = top singular vectors of the per-cell mean-state differences
M[c] - M[g(c)] over the forbidden rotations g, 90% energy, k <= 16, from the unsurgered network's even (fit) paths.
Outcome: symmetry_part1.merge_indices on symmetry_part1.measure_fold of the surgered network's held-out states
(the registered forbidden-merge index; the decoder is refitted on the surgered states, so this measures the
representation). One JSON line per network and surgery.
Peak memory: one network, held-out hidden states 200 x 195 x 500 x 4 B = 78 MB (two copies), decoder 20,000 x 500
x 8 B = 80 MB; torch 350 MB. Bound 0.8 GB.

Rooms (stage rooms_ckpts): surgered copies of the translated-room checkpoints (Q = sidek of causal_geometry, same
fit), for causal_geometry.py network to score (R of the side ablation, prediction error). The original networks'
causal parts are the unsurgered reference. Peak memory: the causal fit pass (about 0.8 GB). Bound 1.2 GB.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import contextlib  # noqa: E402
import copy  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

N_CTRL = 5
ENERGY, K_MAX = 0.90, 16


def projector_out(Q):
    return np.eye(Q.shape[0]) - Q @ Q.T


def random_orthonormal(rng, n, k):
    q, r = np.linalg.qr(rng.standard_normal((n, k)))
    return q * np.where(np.diag(r) < 0, -1.0, 1.0)


def surgeries(W_ih, W_hh, Q, cols, rng, n_ctrl=N_CTRL):
    """{name: (W_ih', W_hh')} for every surgery and control (numpy float64). cols: the head-direction input
    columns (None: no zero_in / rand_in)."""
    H, n_in = W_ih.shape
    P = projector_out(Q)
    out = {'none': (W_ih, W_hh)}
    if cols is not None:
        Z = W_ih.copy(); Z[:, cols] = 0
        out['zero_in'] = (Z, W_hh)
        for i in range(n_ctrl):
            R = random_orthonormal(rng, n_in, len(cols))
            out[f'rand_in_{i}'] = (W_ih @ projector_out(R), W_hh)
    out['write_in'] = (P @ W_ih, W_hh)
    out['read_rec'] = (W_ih, W_hh @ P)
    out['write_rec'] = (W_ih, P @ W_hh)
    for i in range(n_ctrl):
        Pr = projector_out(random_orthonormal(rng, H, Q.shape[1]))
        out[f'write_in_rand_{i}'] = (Pr @ W_ih, W_hh)
        out[f'read_rec_rand_{i}'] = (W_ih, W_hh @ Pr)
        out[f'write_rec_rand_{i}'] = (W_ih, Pr @ W_hh)
    return out


def top_subspace(D, energy=ENERGY, k_max=K_MAX):
    """Top left singular vectors (H, k) of D (H, n) reaching `energy` of the squared norm, k <= k_max."""
    U, s, _ = np.linalg.svd(D, full_matrices=False)
    cum = np.cumsum(s ** 2) / (s ** 2).sum()
    k = int(min(k_max, np.searchsorted(cum, energy) + 1, len(s)))
    return U[:, :k]


def heading_subspace(world, states, Hh, fit_mask, forbidden, perms, min_visits=5):
    """Q from per-cell means on the fit paths: differences M[c] - M[g(c)] over forbidden rotations g."""
    pos = world.latents['position'].label[states]
    K = world.latents['position'].K
    X = Hh.reshape(-1, Hh.shape[-1])[fit_mask]
    p = pos.ravel()[fit_mask]
    sums = np.zeros((K, X.shape[1])); np.add.at(sums, p, X)
    cnt = np.bincount(p, minlength=K)
    M = sums / np.maximum(cnt, 1)[:, None]
    ok = cnt >= min_visits
    D = [M[c] - M[perms[g][c]] for g in forbidden for c in range(K) if ok[c] and ok[perms[g][c]]]
    return top_subspace(np.array(D).T), len(D)


@contextlib.contextmanager
def patched_loader(sp, core, cfg):
    old = sp.load_network
    sp.load_network = lambda run_dir, step='final': (core, cfg)
    try:
        yield
    finally:
        sp.load_network = old


def stage_y1(a):
    import torch
    from project7_retention import provenance
    from project7_retention.analysis import symmetry_part1 as sp
    from project7_retention.training import bridge
    from theory.symmetry import harmonic as hm
    torch.set_num_threads(min(4, a.threads))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f'y1_lane{a.lane}of{a.lanes}.jsonl'
    if target.exists():
        raise FileExistsError(f'{target} exists; a result is never overwritten')
    entries = json.load(open(a.predictions))['entries']
    cfgs = sorted({Path(c) for root in glob.glob(str(Path(a.runs).expanduser())) for c in Path(root).rglob('config.json')})
    t0 = time.time()
    worlds, n_done, seen = {}, 0, set()
    for j, cf in enumerate(cfgs):
        if j % a.lanes != a.lane:
            continue
        rd = cf.parent
        c = json.load(open(cf))
        if c.get('world') not in entries or not (rd / 'ckpt_final.pt').exists():
            continue
        ident = (c['world'], int(c['seed']), c.get('config_hash'))
        if ident in seen:                                   # the same network mirrored twice
            continue
        seen.add(ident)
        if c['world'] not in worlds:
            worlds[c['world']] = bridge.world_from_entry(entries[c['world']]['document'])
        world = worlds[c['world']]
        gr = hm.groups(world)
        forbidden = [k for k in gr['arena'] if k not in gr['quotient']]
        if not forbidden:
            continue
        core, cfg = sp.load_network(rd, 'final')
        lay = cfg['layout']
        obs_dim = sum(col['width'] for col in lay['obs'])
        cols, off = None, obs_dim
        for col in lay['act']:
            if col['name'] == 'hd':
                cols = list(range(off, off + col['width']))
            off += col['width']
        W_ih0 = core.rnn.cell.weight_ih.detach().double().numpy().copy()
        W_hh0 = core.rnn.cell.weight_hh.detach().double().numpy().copy()
        with patched_loader(sp, core, cfg):
            base = sp.collect(rd, world, a.n_paths)
        perms = {k: sp.cell_perm(world, k) for k in gr['arena']}
        Q, n_diff = heading_subspace(world, base['states'], base['hidden'], sp._halves(base['states']), forbidden, perms)
        rng = np.random.default_rng([int(c['seed']), 0x51A6])
        surg = surgeries(W_ih0, W_hh0, Q, cols, rng)
        rows = []
        for nm, (Wi, Wh) in surg.items():
            with torch.no_grad():
                core.rnn.cell.weight_ih.copy_(torch.from_numpy(Wi).float())
                core.rnn.cell.weight_hh.copy_(torch.from_numpy(Wh).float())
            with patched_loader(sp, core, cfg):
                col_ = sp.collect(rd, world, a.n_paths)
            fold = sp.measure_fold(world, col_['states'], col_['hidden'])
            mi = sp.merge_indices(fold)
            rows.append(dict(run=str(rd), tag=c['world'], seed=int(c['seed']), surgery=nm, k=int(Q.shape[1]),
                             n_hd_cols=len(cols) if cols else 0, n_diff=n_diff, F_q=fold['F_q'],
                             off_quotient=fold['off_quotient'], **mi))
            del col_
        with torch.no_grad():
            core.rnn.cell.weight_ih.copy_(torch.from_numpy(W_ih0).float())
            core.rnn.cell.weight_hh.copy_(torch.from_numpy(W_hh0).float())
        with open(target, 'a') as f:
            for r in rows:
                f.write(json.dumps(r, default=float) + '\n')
        n_done += 1
        (out / f'HEARTBEAT_y1_lane{a.lane}').write_text(
            f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {n_done} networks, last {rd}, '
            f'peak rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB\n')
        del base, core
    (out / f'y1_lane{a.lane}of{a.lanes}.json').open('x').write(json.dumps(dict(
        networks=n_done, seconds=round(time.time() - t0, 1),
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        script_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest(),
        manifest=provenance.manifest(vars(a))), indent=1, default=str))


def stage_rooms_ckpts(a):
    """Surgered copies of one translated-room checkpoint: OUT/<surgery>/seed_<s>/ckpt_<step>.pt (+ config.json for a
    trainer network), Q = sidek of causal_geometry's fit; one random control draw per surgery (the controls over
    networks give the control distribution)."""
    import shutil

    import torch
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis import retention_l4 as r4
    from project7_retention.analysis import side_retention as sr
    from project7_retention.analysis.weights import jacobian_retention as jr
    out = Path(a.out)
    world, _ = r4.heldout_world('rooms_translation')
    core, seed, kind, ck, init_sigma, ident = cg.load_network(a.checkpoint, world)
    perm, tab = cg.twin_perm(world)
    n_cells = int(tab['loc'][tab['label'] >= 0, 0].max() + 1) * sr.WIDTH
    hb = r4.Heartbeat(out / f'heartbeat_ckpts_s{seed}.txt')
    sub, named, _ = jr.subspaces_like_causal(core, seed, a, tab, n_cells, hb)
    Q = sub['sidek']
    W_ih = core.rnn.cell.weight_ih.detach().double().numpy()
    W_hh = core.rnn.cell.weight_hh.detach().double().numpy()
    rng = np.random.default_rng([seed, 0x5E61])
    surg = surgeries(W_ih, W_hh, Q, None, rng, n_ctrl=1)
    keep = ('write_in', 'read_rec', 'write_rec', 'write_in_rand_0', 'read_rec_rand_0', 'write_rec_rand_0')
    raw = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    keys = [k_ for k_ in raw['model'] if k_.endswith('rnn.cell.weight_ih') or k_.endswith('rnn.cell.weight_hh')]
    if len(keys) != 2:
        raise SystemExit(f'expected one weight_ih and one weight_hh in the checkpoint, found {keys}')
    rec = {}
    for nm in keep:
        Wi, Wh = surg[nm]
        dest = out / nm / f'seed_{seed}' / Path(a.checkpoint).name
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        ck2 = copy.deepcopy(raw)
        for k_ in keys:
            src = Wi if k_.endswith('weight_ih') else Wh
            ck2['model'][k_] = torch.from_numpy(src).to(raw['model'][k_].dtype)
        if isinstance(ck2.get('meta'), dict):
            ck2['meta'] = dict(ck2['meta'], surgery=nm, surgery_k=int(Q.shape[1]))
        ck2['surgery'] = dict(name=nm, k=int(Q.shape[1]), source=str(a.checkpoint))
        torch.save(ck2, dest)
        cfg = Path(a.checkpoint).parent / 'config.json'
        if cfg.exists():
            shutil.copy(cfg, dest.parent / 'config.json')
        rec[nm] = str(dest)
    (out / f'ckpts_s{seed}.json').open('x').write(json.dumps(dict(seed=seed, k=int(Q.shape[1]), source=str(a.checkpoint),
                                                                   files=rec), indent=1))
    hb.beat('done', force=True)
    print(json.dumps(rec), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('y1', 'rooms_ckpts'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--runs', default='~/symm/results/project7/gpu_mirror_*/runs/Y1')
    ap.add_argument('--predictions', default=str(Path(__file__).resolve().parents[2] / 'predictions' / 'Y1.json'))
    ap.add_argument('--n-paths', type=int, default=200)
    ap.add_argument('--lane', type=int, default=0)
    ap.add_argument('--lanes', type=int, default=1)
    ap.add_argument('--checkpoint')
    ap.add_argument('--store', default=str(Path.home() / 'symm/scratch/p7_side_inputs/data/compartment/translation'))
    ap.add_argument('--r2', default=str(Path.home() / 'symm/results/project7/side_retention_20261118_r2'))
    ap.add_argument('--fit-paths', type=int, default=2_000)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args(argv)
    dict(y1=stage_y1, rooms_ckpts=stage_rooms_ckpts)[a.stage](a)


if __name__ == '__main__':
    main()
