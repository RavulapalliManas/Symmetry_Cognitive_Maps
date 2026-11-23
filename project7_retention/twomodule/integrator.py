#!/usr/bin/env python3
"""Test 3 of the 22 November decisions (EXPERIMENT_LEDGER.md, 08:20 UTC): the M6 predictive network with a path
integrator, against a yoked integrator. Registration: project7_retention/predictions/T_integrator_carpenter.json.

The integrator is the manipulation, imposed on purpose. It is a control for H-hold (a distinction is kept when its
predictive return beats the cost of holding it; a path integrator supplies corridor evidence as state at no hold
cost). It is not a model of entorhinal cortex.

Integrator. Exact displacement from the path start, in cells, from self-motion only. Step u adds the heading's unit
vector (policies.STEP: heading -> (dcol, drow)) when action u is forward and the agent's cell changed; a blocked
forward step, a turn and a stop add nothing. A randomised door destination (matched_none) is one forward step of
self-motion; the jump to the other room is not self-motion and is not integrated. The reading that enters with
act[t] is D_t = sum of the steps u < t (D_0 = 0), as two input-only columns D / scale, scale = the largest extent of
the world's cells (67 in M6). In M6 the speed bit is 1 exactly for the forward action and a forward step's outcome
(moved or blocked) is a function of the view and heading (gate, below), so D_t is a function of the network's own
input history: the integrator adds no information, only the state that would otherwise have to be held.

Arms. 'integrator': the path's own D. 'yoked': the D of another path of the same batch (path i gets path i + 1,
cyclically): the same statistics, independent of the current path. 'none': no columns (train.py itself; the
identity test). One process trains both arms of one world for seeds lo..hi (S = 2 x seeds networks, one vmap
ensemble): the arms of a seed share the initial weights (init 'seed') and every training path, and differ only in
the integrator columns.

Training: train.py's update (twomodule.hippocampus.Hippocampus), M6's settings (hidden 500, k 5, B 8, T 200,
80,000 updates, 20 log-spaced checkpoints plus 0, 2,000, 8,000, 32,000). Batches: bridge.online_batch's own paths
and encoding (random walk, key (ONLINE_STREAM, seed, b)), computed in a fork pool started before CUDA.

    python -m project7_retention.twomodule.integrator train --world matched_junction --seeds 20-29 \\
        --out runs/T_integrator --device cuda --state-every 2000 --resume
    python -m project7_retention.twomodule.integrator gate --out DIR
    python -m project7_retention.twomodule.integrator measure --runs RUN [RUN ...] --out DIR --tag T
    python -m project7_retention.twomodule.integrator summary --out DIR

Peak memory: train, train.py's for S = 20 (GPU about 0.2 GB per network) plus the pool's batches (S x prefetch x
8 x 201 x 160 bytes, under 30 MB); measure, carpenter_twin's (under 1 GB per network and checkpoint); gate, the
oracle's (calibrate.exit_bound at n = 400, T = 1,000: 471 MB of views).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import resource
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

FORWARD = 2
ARMS = ('integrator', 'yoked')
PREDICTIONS = 'project7_retention/predictions/M6.json'
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STEP = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)])           # policies.STEP: heading -> (dcol, drow)


# ---------------------------------------------------------------- the integrator
def scale_of(world) -> float:
    c = world.pose[:, :2]
    return float((c.max(0) - c.min(0)).max())


def increments(world, states, actions):
    """(n, T, 2) int: the self-motion of each step (module docstring)."""
    cell, hd = world.pose[:, :2], world.pose[:, 2]
    s0, s1 = states[:, :-1], states[:, 1:]
    moved = (np.asarray(actions) == FORWARD) & (cell[s0] != cell[s1]).any(-1)
    return STEP[hd[s0]] * moved[..., None]


def displacement(world, states, actions):
    """(n, T, 2) int: D_t, the displacement integrated over the steps before t."""
    inc = increments(world, states, actions)
    D = np.zeros_like(inc)
    D[:, 1:] = np.cumsum(inc, axis=1)[:, :-1]
    return D


def reading(world, states, actions, kind='relative'):
    """(n, T, 2) int: the integrator's reading. 'relative': D_t. 'absolute': cell(s_0) + D_t, the start cell plus
    the integrated self-motion (equal to the true cell until a randomised destination moves the agent)."""
    D = displacement(world, states, actions)
    if kind == 'relative':
        return D
    if kind == 'absolute':
        return D + world.pose[states[:, :1], :2]
    raise ValueError(kind)


def columns(D, arm, scale):
    """(n, T, 2) float32 input columns of an arm from a reading, or None for 'none'."""
    if arm == 'none':
        return None
    if arm == 'yoked':
        D = np.roll(D, -1, axis=0)
    elif arm != 'integrator':
        raise ValueError(arm)
    return (D / scale).astype(np.float32)


# ---------------------------------------------------------------- data
_W: dict = {}


def batch(world, lay, B, T, seed, b, arms, scale, kind='relative'):
    """[dict(u8, extra, act, label)] per arm: bridge.online_batch's random-walk batch (same paths, same encoding),
    with the arm's integrator columns appended to act."""
    from project7_retention.training import bridge
    st, ac = bridge.paths(world, B, T, (bridge.ONLINE_STREAM, seed, b))
    enc = bridge.encode(world, lay, st, ac, seed, b, 'room')
    D = reading(world, st, ac, kind)
    out = []
    for arm in arms:
        e = dict(enc)
        c = columns(D, arm, scale)
        if c is not None:
            e['act'] = np.concatenate([enc['act'], c], -1)
        out.append(e)
    return out


def _task(seed, b):
    return batch(_W['world'], _W['lay'], _W['B'], _W['T'], seed, b, _W['arms'], _W['scale'], _W['kind'])


class Source:
    """Batches of step b for every (seed, arm) slot, slot order: arms outer, seeds inner. Workers are forked before
    CUDA starts and share the world; workers = 0 computes in the calling process."""

    def __init__(self, world, B, T, seeds, arms, workers=4, prefetch=4, kind='relative'):
        from project7_retention.training import bridge
        _W.update(world=world, lay=bridge.layout(world), B=B, T=T, arms=tuple(arms), scale=scale_of(world), kind=kind)
        self.seeds, self.arms, self.prefetch = list(seeds), tuple(arms), int(prefetch)
        self.pool = mp.get_context('fork').Pool(workers) if workers > 0 else None
        self.pending, self.next_b = [], None

    def _submit(self, b):
        if self.pool is None:
            self.pending.append((b, [_task(s, b) for s in self.seeds]))
        else:
            self.pending.append((b, [self.pool.apply_async(_task, (s, b)) for s in self.seeds]))

    def get(self, b, device):
        from project7_retention.training.sampler import to_device
        if self.next_b != b:
            self.pending, self.next_b = [], b
            for k in range(self.prefetch):
                self._submit(b + k)
        bb, res = self.pending.pop(0)
        assert bb == b
        self._submit(b + self.prefetch)
        self.next_b = b + 1
        per_seed = res if self.pool is None else [r.get() for r in res]
        parts = [per_seed[i][j] for j in range(len(self.arms)) for i in range(len(self.seeds))]
        return to_device(parts, device)

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()


# ---------------------------------------------------------------- train
def source_sha256():
    return {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in ('integrator.py', 'hippocampus.py')}


def config(a, world, lay, arm, scale, cols):
    from project7_retention.training import train as tr
    ns = SimpleNamespace(k=a.k, hidden=a.hidden, paths_per_update=0, batch_size=a.batch_size, path_len=a.path_len,
                         anchors=a.anchors, n_steps=a.n_steps, init=a.init, source='online', amp='fp32',
                         report_weight=0.0)
    c = tr.config_of(ns, a.world, world, lay, cols, None, None, 0.0)
    if arm != 'none':
        c['integrator'] = dict(arm=arm, width=2, scale=scale, registration='T_integrator_carpenter', reading=a.reading,
                               definition='exact displacement from the path start, self-motion only (forward and '
                                          'moved), D_t over steps u < t; reading relative = D_t, absolute = start '
                                          'cell + D_t; input-only columns reading / scale',
                               yoke='path i takes the displacement of path i + 1 of the same batch (cyclic)',
                               sources=source_sha256())
    return c


def train(a):
    import torch
    from project5_symmetry.experiments import run_round3_train as r3
    from project5_symmetry.experiments.run_ensemble_sweep import _enable_tf32
    from project5_symmetry.training import ensemble as ens
    from project7_retention.training import bridge
    from project7_retention.training import train as tr
    from project7_retention.twomodule.hippocampus import Hippocampus
    lo, _, hi = a.seeds.partition('-')
    seeds = list(range(int(lo), int(hi or lo) + 1))
    arms = tuple(a.arms)
    world = bridge.worlds_from_predictions(a.predictions, [a.world])[a.world]
    lay = bridge.layout(world)
    scale = scale_of(world)
    width = 0 if arms == ('none',) else 2
    if width and 'none' in arms:
        raise ValueError("'none' trains alone (one input width per ensemble)")
    src = Source(world, a.batch_size, a.path_len, seeds, arms, a.workers, a.prefetch, a.reading)      # before CUDA
    dev = torch.device(a.device)
    _enable_tf32(dev)
    torch.set_num_threads(a.threads)
    cols_np = lay.loss_mask if a.loss_mask == 'auto' else None
    cols = None if cols_np is None else ens.loss_columns(torch.as_tensor(cols_np)).to(dev)
    slots = [(arm, s) for arm in arms for s in seeds]
    cfgs = {arm: config(a, world, lay, arm, scale, cols) for arm in arms}
    hashes = {arm: tr.digest(c) for arm, c in cfgs.items()}
    outs = [Path(a.out) / hashes[arm] / f'seed_{s:02d}' for arm, s in slots]
    sp = Path(a.out) / f'resume_{tr.digest([sorted(hashes.items()), seeds])}.pt'
    resume = a.resume and sp.exists()
    if not a.no_ckpt:
        for o in outs:
            if (o.exists() and not resume) or (o / 'ckpt_final.pt').exists():
                raise FileExistsError(f'{o}: refusing to overwrite (one writer per output)')
    hpc = Hippocampus(lay.obs_dim, lay.act_dim, [s for _, s in slots], width=width, k=a.k, hidden=a.hidden,
                      anchors=a.anchors, path_len=a.path_len, lr_batch=a.batch_size, init=a.init, cols=cols,
                      compile=a.compile, device=dev)
    obs, act, room = src.get(0, dev)
    hpc.start(obs, act)
    lrs = [g['lr'] for g in hpc.opt.param_groups]
    metas = [cfgs[arm] | {'lr_batch': a.batch_size, 'lr': lrs, 'seed': s, 'config_hash': hashes[arm],
                          'runner': 'project7_retention.twomodule.integrator', 'ensemble': [list(x) for x in slots],
                          'policy_record': bridge.policy_record('random_walk')} for arm, s in slots]
    keep = set(r3.ckpt_schedule(a.n_steps, a.keep_ckpts, a.log_ckpts))
    logs = [{'steps': [], 'loss': [], 'pred_loss': [], 'room_loss': []} for _ in slots]
    start, sec0 = 0, 0.0
    if resume:
        st = torch.load(sp, map_location='cpu', weights_only=False)
        with torch.no_grad():
            for k, v in hpc.leaves.items():
                v.copy_(st['leaves'][k])
        hpc.opt.load_state_dict(st['opt'])
        torch.set_rng_state(st['rng_cpu'])
        if st['rng_cuda'] is not None:
            torch.cuda.set_rng_state(st['rng_cuda'], dev)
        logs, start, sec0 = st['logs'], st['step'], st['sec']
        print(f'resumed from {sp} at step {start}', flush=True)

    def save(step):
        if a.no_ckpt:
            return
        for i, (o, m) in enumerate(zip(outs, metas)):
            hpc.save(o, step, m, i)

    def dump(extra=None):
        if a.no_ckpt:
            return
        for o, lg, m in zip(outs, logs, metas):
            with open(o / 'training_log.json', 'w') as f:
                json.dump(lg | {'meta': m} | (extra or {}), f)

    if not resume:
        save(0)
        if not a.no_ckpt:
            for o, m in zip(outs, metas):
                with open(o / 'config.json', 'w') as f:
                    json.dump(m, f, indent=1, default=str)
    print(f'integrator world={a.world} arms={arms} seeds={seeds} S={len(slots)} hashes={hashes} device={dev}',
          flush=True)
    t0 = time.perf_counter()
    t_check = None
    step = start
    for step in range(start + 1, a.n_steps + 1):
        obs, act, room = src.get(step, dev)
        tot, pl, rl, acc = hpc.update(obs, act, room)
        if a.max_projected_hours and step == start + 200:
            if dev.type == 'cuda':
                torch.cuda.synchronize(dev)
            t_check = time.perf_counter()
        if a.max_projected_hours and step == start + 1000 and t_check is not None:
            if dev.type == 'cuda':
                torch.cuda.synchronize(dev)
            rate = (time.perf_counter() - t_check) / 800                 # after compilation and warm-up
            hours = rate * (a.n_steps - start) / 3600
            print(f'rate check at step {step}: {rate * 1000:.1f} ms/update, projected {hours:.2f} h for the run '
                  f'(limit {a.max_projected_hours} h)', flush=True)
            if hours > a.max_projected_hours:
                print('STOP: projected hours exceed --max-projected-hours; no checkpoint beyond this step is written',
                      flush=True)
                src.close()
                raise SystemExit(3)
        if step % a.log_every == 0 or step == 1:
            v = torch.stack([tot, pl, rl]).detach().cpu().tolist()
            if not all(np.isfinite(x) for row in v for x in row):
                raise FloatingPointError(f'non-finite loss at step {step}')
            for i, lg in enumerate(logs):
                lg['steps'].append(step); lg['loss'].append(v[0][i]); lg['pred_loss'].append(v[1][i])
                lg['room_loss'].append(v[2][i])
        if step % a.print_every == 0 or step == a.n_steps:
            el = time.perf_counter() - t0
            print(f'step {step}/{a.n_steps} pred loss {float(pl.detach().mean()):.5f} {el / (step - start) * 1000:.1f} '
                  f'ms/update rss {r3.rss_mb():.0f} MB', flush=True)
            dump()
        if step in keep:
            save(step)
        if a.state_every and step % a.state_every == 0 and not a.no_ckpt:
            st = {'step': step, 'sec': sec0 + time.perf_counter() - t0, 'logs': logs,
                  'leaves': {k: v.detach().cpu() for k, v in hpc.leaves.items()}, 'opt': hpc.opt.state_dict(),
                  'rng_cpu': torch.get_rng_state(),
                  'rng_cuda': torch.cuda.get_rng_state(dev) if dev.type == 'cuda' else None}
            torch.save(st, sp.with_suffix('.tmp'))
            os.replace(sp.with_suffix('.tmp'), sp)
        if a.max_seconds and time.perf_counter() - t0 > a.max_seconds:
            print(f'stopped at step {step}: --max-seconds {a.max_seconds}', flush=True)
            break
    else:
        save('final')
    done = max(step - start, 1)
    dump({'seconds': sec0 + time.perf_counter() - t0, 'ms_per_update': (time.perf_counter() - t0) / done * 1000})
    src.close()
    return outs, hpc


# ---------------------------------------------------------------- gate
def room_information(world, n=4000, T=200, seed=0, kind='relative'):
    """Memoryless room information: the accuracy of the Bayes rule for `room` from the current integrator reading
    D_t alone, on in-room steps (rooms 0 and 1), per arm. Frequency tables fitted on the first half of the paths and
    scored on the second (cross-fitted). Chance is the larger room's share of in-room steps."""
    from project7_retention.training import bridge
    st, ac = bridge.paths(world, n, T, (bridge.HELDOUT_STREAM, seed))
    D = reading(world, st, ac, kind)
    room = world.latents['room'].label[st[:, :T]]
    out = {}
    for arm in ARMS:
        Dk = D if arm == 'integrator' else np.roll(D, -1, axis=0)
        key = (Dk[..., 0] + 1000) * 10000 + (Dk[..., 1] + 1000)
        inroom = room < 2
        half = np.zeros_like(inroom)
        half[: n // 2] = True
        fit, test = inroom & half, inroom & ~half
        tab = {}
        for k_, r_ in zip(key[fit], room[fit]):
            tab.setdefault(int(k_), [0, 0])[int(r_)] += 1
        prior = int(np.bincount(room[fit], minlength=2).argmax())
        pred = np.array([np.argmax(tab[int(k_)]) if int(k_) in tab else prior for k_ in key[test]])
        acc = float((pred == room[test]).mean())
        chance = float(np.bincount(room[test], minlength=2).max() / test.sum())
        out[arm] = dict(accuracy=acc, chance=chance, n_test_steps=int(test.sum()),
                        unseen_keys=int(sum(int(k_) not in tab for k_ in key[test])))
    return out


def gate(a):
    """The registration gate (written to <out>/gate.json):
      1. the speed bit is 1 exactly for the forward action, and a forward step's outcome (moved or blocked) is a
         function of (view, heading): then D_t is a function of the input history and the oracle bound with the
         integrator equals the bound without it (integrator arm); the yoked reading is independent of the path, so
         its bound equals it too;
      2. the oracle exit bound on `side` of each world (calibrate.exit_bound, random walk, n = 400, T = 1,000, seed
         0): must be 1.0 (matched_junction) and 0.5 (matched_none) within calibrate.ACCEPT;
      3. the memoryless room information of each arm's reading (room_information)."""
    import collections
    from project7_retention.pomdp import calibrate
    from project7_retention.training import bridge
    out = {}
    worlds = bridge.worlds_from_predictions(a.predictions, list(a.worlds))
    for tag, w in worlds.items():
        speed = w.action_channels['speed'].sample(np.arange(w.A)[None], np.random.default_rng(0))[0]
        u8, hd, cell = bridge._u8_table(w), w.pose[:, 2], w.pose[:, :2]
        F = w.transition[FORWARD]
        mixed, grp = 0, collections.defaultdict(set)
        for s in range(w.N):
            mv = {bool((cell[j] != cell[s]).any()) for j in F.indices[F.indptr[s]:F.indptr[s + 1]]}
            mixed += len(mv) > 1
            grp[(u8[s].tobytes(), int(hd[s]))] |= mv
        ambiguous = sum(len(v) > 1 for v in grp.values())
        function_of_inputs = bool(list(speed) == [int(i == FORWARD) for i in range(w.A)] and mixed == 0
                                  and ambiguous == 0)
        t0 = time.time()
        eb = calibrate.exit_bound(w, calibrate.WALK, 'side', n=a.n, T=a.T, seed=0)
        target = 1.0 if tag == 'matched_junction' else 0.5
        ok = abs(eb['mean'] - target) <= calibrate.ACCEPT
        out[tag] = dict(spec_hash=w.spec_hash(), speed_bit=[int(x) for x in speed], forward_mixed_outcomes=mixed,
                        view_heading_groups=len(grp), groups_with_ambiguous_movement=ambiguous,
                        integrator_is_function_of_inputs=function_of_inputs,
                        exit_bound=dict(mean=eb['mean'], mean_over_paths=eb['mean_over_paths'], se=eb['se'],
                                        n_events=eb['n_events'], n_paths=eb['n_paths'], n=a.n, T=a.T, seed=0),
                        target=target, bound_without_integrator_ok=bool(ok),
                        bound_integrator=eb['mean'] if function_of_inputs else None,
                        bound_yoked=eb['mean'],
                        memoryless_room_information={k: room_information(w, kind=k) for k in ('relative', 'absolute')},
                        scale=scale_of(w),
                        seconds=round(time.time() - t0, 1))
        print(tag, json.dumps({k: v for k, v in out[tag].items() if k != 'memoryless_room_information'}), flush=True)
        print(tag, 'memoryless', out[tag]['memoryless_room_information'], flush=True)
    out['pass'] = all(v['bound_without_integrator_ok'] and v['integrator_is_function_of_inputs']
                      for v in out.values() if isinstance(v, dict))
    out['peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / 'gate.json').write_text(json.dumps(out, indent=1))
    print('gate pass', out['pass'], flush=True)


# ---------------------------------------------------------------- measure
def measure(a):
    """Carpenter's between-room r (carpenter_twin.population_value, unchanged) of every checkpoint of each run, on
    the T_carpenter_twin paths (repchange.run_paths: random walk, key (HELDOUT_STREAM,), 400 x 200 steps), with the
    run's arm's integrator columns (yoked: path i takes path i + 1 of the 400). Hidden states as repchange.hidden_many
    (main trajectory, torch seed 0, batches of 25). One JSON line per (run, checkpoint) in <out>/<tag>.jsonl."""
    import torch
    from project7_retention.analysis import carpenter_twin as ct
    from project7_retention.analysis import twins
    from project7_retention.analysis.audit import repchange as rc
    from project7_retention.training import bridge
    from project7_retention.training import train as tr
    torch.set_num_threads(a.threads)
    out_file = Path(a.out) / f'{a.tag}.jsonl'
    Path(a.out).mkdir(parents=True, exist_ok=True)
    done = set()
    if out_file.exists():
        for line in open(out_file):
            r = json.loads(line)
            done.add((r['run'], str(r['step'])))
    for run in map(Path, a.runs):
        cfg = json.loads((run / 'config.json').read_text())
        arm = cfg.get('integrator', {}).get('arm', 'none')
        kind = cfg.get('integrator', {}).get('reading', 'relative')
        world = bridge.worlds_from_predictions(a.predictions, [cfg['world']])[cfg['world']]
        if world.spec_hash() != cfg['spec_hash']:
            raise ValueError(f'{run}: world spec hash differs from the run config')
        bins = twins.aligned_bins(world, 'room')
        st, ac = rc.run_paths(world, 'random_walk', ct.N_PATHS, ct.T)
        cols = columns(reading(world, st, ac, kind), arm, scale_of(world))
        encs = rc.encode_batches(world, st, ac, 25)
        if cols is not None:
            encs = [(o, torch.cat([x, torch.from_numpy(cols[i * 25:(i + 1) * 25])], -1))
                    for i, (o, x) in enumerate(encs)]
        lay = bridge.layout(world)
        width = 0 if cols is None else 2
        steps = ct.checkpoints(run) + (['final'] if (run / 'ckpt_final.pt').exists() else [])
        for step in steps:
            if (str(run), str(step)) in done:
                continue
            t0 = time.time()
            net = tr.build_net(lay.obs_dim, lay.act_dim + width, cfg['k'], cfg['hidden'], 0)
            ck = torch.load(run / f'ckpt_{step}.pt', map_location='cpu', weights_only=False)
            core = net.core
            core.load_state_dict(ck['model'])
            core.eval()
            torch.manual_seed(0)
            hs = []
            with torch.inference_mode():
                for obs, act in encs:
                    T_k = act.size(1) - core.k
                    hs.append(core._forward_main_trajectory(core.droplayer(obs)[:, :act.size(1), :], act)[:, :T_k, :]
                              .numpy().astype(np.float32))
            H = np.concatenate(hs)
            S = st[:, :H.shape[1]].ravel()
            Hf = H.reshape(-1, H.shape[-1])
            v = ct.population_value(Hf, S, world, bins, place=False)
            v.pop('_r'), v.pop('_active')
            cls, grp, ncl = rc.latent_arrays(world, 'room', S)       # room decoder: the audit's within-twin-class
            dm = rc.distinction_measures(Hf, Hf, cls, grp, np.repeat(np.arange(H.shape[0]), H.shape[1]), ncl,
                                         boot=False)                  # nearest residual class mean, even/odd paths
            v.update(room_decode_acc=dm.get('acc_TT'), room_decode_chance=dm.get('chance'),
                     room_decode_classes=dm.get('n_classes'))
            row = dict(world=cfg['world'], arm=arm, seed=int(cfg['seed']), config_hash=cfg['config_hash'],
                       run=str(run), step=step, n_paths=ct.N_PATHS, T=ct.T, **v, seconds=round(time.time() - t0, 1),
                       peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
            with open(out_file, 'a') as f:
                f.write(json.dumps(row) + '\n')
            del H, core, net


# ---------------------------------------------------------------- summary (the registered analysis)
def sign_test_p(k, n):
    """One-sided exact sign test: P(X >= k), X ~ Binomial(n, 1/2)."""
    from math import comb
    return sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n


def bootstrap_median_ci(x, reps=10_000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    meds = np.median(x[rng.integers(0, len(x), (reps, len(x)))], axis=1)
    return [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]


def summary(a):
    rows = [json.loads(l) for f in Path(a.out).glob('*.jsonl') for l in open(f)]
    val, dec = {}, {}
    for r in rows:
        if r['step'] in (0, 'final'):
            val[(r['world'], r['arm'], r['seed'], str(r['step']))] = r['median_r_active']
            dec[(r['world'], r['arm'], r['seed'], str(r['step']))] = r.get('room_decode_acc')
    res = {}
    for w in ('matched_junction', 'matched_none'):
        seeds = sorted({s for (ww, arm, s, st) in val if ww == w})
        pairs = [s for s in seeds if all((w, arm, s, st) in val for arm in ARMS for st in ('0', 'final'))]
        if not pairs:
            continue
        r0 = {arm: np.array([val[(w, arm, s, '0')] for s in pairs]) for arm in ARMS}
        rf = {arm: np.array([val[(w, arm, s, 'final')] for s in pairs]) for arm in ARMS}
        drop = {arm: r0[arm] - rf[arm] for arm in ARMS}
        d = drop['integrator'] - drop['yoked']
        k = int((d > 0).sum())
        res[w] = dict(seeds=pairs, n=len(pairs),
                      drop_integrator=drop['integrator'].tolist(), drop_yoked=drop['yoked'].tolist(),
                      paired_drop_difference=d.tolist(), n_positive=k, sign_test_p=sign_test_p(k, len(pairs)),
                      median_difference=float(np.median(d)), bootstrap_95=bootstrap_median_ci(d),
                      step0_difference=(r0['integrator'] - r0['yoked']).tolist(),
                      step0_difference_median=float(np.median(r0['integrator'] - r0['yoked'])),
                      step0_difference_bootstrap_95=bootstrap_median_ci(r0['integrator'] - r0['yoked']),
                      final_r={arm: dict(median=float(np.median(rf[arm])), min=float(rf[arm].min()),
                                         max=float(rf[arm].max())) for arm in ARMS},
                      step0_r={arm: dict(median=float(np.median(r0[arm])), min=float(r0[arm].min()),
                                         max=float(r0[arm].max())) for arm in ARMS},
                      room_decode={arm: {st: float(np.nanmedian([np.nan if dec[(w, arm, s, st)] is None
                                                                 else dec[(w, arm, s, st)] for s in pairs]))
                                         for st in ('0', 'final')} for arm in ARMS})
    if 'matched_junction' in res:
        j = res['matched_junction']
        j['primary_pass'] = bool(j['n'] == 10 and j['sign_test_p'] <= 0.05)
    (Path(a.out) / 'summary.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def parser():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    t = sp.add_parser('train')
    t.add_argument('--world', required=True, choices=['matched_junction', 'matched_none'])
    t.add_argument('--seeds', required=True, help='lo-hi')
    t.add_argument('--arms', nargs='+', default=list(ARMS), choices=list(ARMS) + ['none'])
    t.add_argument('--predictions', default=PREDICTIONS)
    t.add_argument('--reading', default='relative', choices=['relative', 'absolute'])
    t.add_argument('--out', required=True)
    t.add_argument('--k', type=int, default=5)
    t.add_argument('--hidden', type=int, default=500)
    t.add_argument('--anchors', type=int, default=32)
    t.add_argument('--path-len', type=int, default=200)
    t.add_argument('--batch-size', type=int, default=8)
    t.add_argument('--init', default='seed', choices=['seed'])
    t.add_argument('--loss-mask', default='auto', choices=['auto', 'off'])
    t.add_argument('--n-steps', type=int, default=80_000)
    t.add_argument('--keep-ckpts', type=int, nargs='+', default=[0, 2000, 8000, 32000])
    t.add_argument('--log-ckpts', type=int, default=20)
    t.add_argument('--log-every', type=int, default=40)
    t.add_argument('--print-every', type=int, default=1000)
    t.add_argument('--state-every', type=int, default=0)
    t.add_argument('--resume', action='store_true')
    t.add_argument('--device', default='cpu')
    t.add_argument('--threads', type=int, default=4)
    t.add_argument('--compile', default='none', choices=['none', 'default', 'reduce-overhead'])
    t.add_argument('--workers', type=int, default=4)
    t.add_argument('--prefetch', type=int, default=4)
    t.add_argument('--no-ckpt', action='store_true')
    t.add_argument('--max-seconds', type=float, default=0)
    t.add_argument('--max-projected-hours', type=float, default=0,
                   help='stop at step 1,000 when the rate over steps 200-1,000 projects the run above this')
    g = sp.add_parser('gate')
    g.add_argument('--out', required=True)
    g.add_argument('--worlds', nargs='+', default=['matched_junction', 'matched_none'])
    g.add_argument('--predictions', default=PREDICTIONS)
    g.add_argument('--n', type=int, default=400)
    g.add_argument('--T', type=int, default=1000)
    m = sp.add_parser('measure')
    m.add_argument('--runs', nargs='+', required=True)
    m.add_argument('--out', required=True)
    m.add_argument('--tag', required=True)
    m.add_argument('--predictions', default=PREDICTIONS)
    m.add_argument('--threads', type=int, default=4)
    s = sp.add_parser('summary')
    s.add_argument('--out', required=True)
    return ap


if __name__ == '__main__':
    a = parser().parse_args()
    {'train': train, 'gate': gate, 'measure': measure, 'summary': summary}[a.cmd](a)
