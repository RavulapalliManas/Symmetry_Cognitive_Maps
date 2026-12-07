#!/usr/bin/env python3
"""Train an ensemble of predictive RNNs on pomdp Worlds, one vmap graph on one GPU.

The network, loss, optimiser, noise and update are those of the j3_comp networks, taken from
project5_symmetry/experiments/run_round3_train.py (R3Net, RMSprop groups, clip 1.0 per network,
T = 200, B = 8, 32 anchors, dropout 0.15, hidden noise 0.03, k = 5). Changes are options, each off
by default where an old run exists:
  --source online  batches drawn from the World as training runs (bridge.online_batch; sampler.py)
                   instead of a fixed store; --source store reads a legacy store with the old
                   LeanStore and the old random-number order
  loss mask        columns of input-only channels (Layout.loss_mask) enter the input and not the
                   loss (ensemble.masked_mse). --loss-mask auto applies it when the layout has such
                   columns; a layout without them trains with the unmasked loss.
  --k, --hidden    rollout horizon and network size (L8, L6)
  --init           'seed': torch.manual_seed(network seed) before the constructor, the same draw
                   for every world of one layout; 'j3_comp': run_multi.torch_seed of the
                   translated rooms, which reproduces j3_comp's ckpt_0 (layout must be legacy)
  --amp bf16       autocast in the loss; a numerical change, for measurement only
  staged hd        an entry whose `training` block holds `hd_sigma_schedule` draws its harmonic
                   head-direction noise from that schedule, per update (sampler.py); the config
                   records the schedule. Entries without it are unchanged (same config hash).
  --source fixed   L4d, finite data: --store-paths N paths of length T made once per world
                   (bridge.store_paths, key --store-seed), minibatches drawn from them
                   (bridge.store_draw). At every checkpoint the training log adds the prediction
                   loss on --heldout-paths (1,000) fresh paths of one fixed key, never in a store
                   (bridge.heldout_paths), computed as the training loss is (train mode: dropout
                   and noise), with a fixed seed and without touching the training random stream.
                   Peak host memory of the store: N x 1,004 bytes per world at T = 200
                   (N = 100,000: 100,400,000 bytes); the held-out encodings 1,000 x 33,547 bytes
                   per world (33.5 MB).
  --store-seed-offset K   L4d: each network gets its own store, store seed = network seed + K, saved
                   once as .npy files in --store-dir (default <out>/stores; reused when present) and
                   opened memory-mapped by the sampler workers. Peak host memory: the files' pages
                   (N x 1,004 bytes per network), shared by the workers.
  --tbptt W        link 2 (a): truncated backpropagation through time, the gradient cut every W steps
                   of the 200-step main trajectory with the forward state carried (pRNN_th's own
                   `trunc`; W >= 200 is full BPTT, bit for bit). k and everything else unchanged.
  --replay-compress p, --replay-sham p   link 2 (b, c): each online path holding a cue is replaced
                   with probability p (1 in the design) by a cut replay path, the window whose cue
                   count equals the replaced path's (factor c): 'compress' cuts each cue-to-payoff
                   gap, 'sham' cuts the idle steps before each cue (the same jumps, the gap kept);
                   bridge.cut. p = 0 is the online stream, bit for bit. Lagged worlds only. The log
                   records each logged batch's cue events (`cues`), replaced paths and jumps.
  --path-len P     path length (default T = 200). M1 trains windows of 2x and 4x the 200-step path on
                   paths of 400 and 800 steps, with --batch-size and --anchors scaled so an update sees
                   the same 1,600 steps and 256 anchors.
  --paths-per-update P   paths per update for longer paths (M1): the data batch is P paths, and the
                   learning-rate rule (ensemble.stacked_rmsprop scales by sqrt(8 / batch)) gets the
                   200-step-equivalent batch P x path_len / 200, so every M1 arm trains at the learning
                   rate of the 200-step arm (review fix, 20 November 2026). --batch-size keeps its old
                   meaning (data batch and learning-rate batch). Every config.json records lr and lr_batch.
  tag:lo-hi@w      a per-network report weight w in --nets (default --report-weight): networks of one
                   ensemble may differ in report weight (M3, M7); the config records each one's weight.
  --report-labels  an npz with one integer label per state (key = the tag, else 'label'; -1 is
                   unscored) and --report-weight w: the readout gets one output per class and
                   its cross-entropy enters the loss with weight w (default 0: the readout is
                   trained with weight 0, as before). The log records the readout accuracy on
                   each logged batch, before that batch's update.
Every network of one invocation shares the input widths, loss mask, k and hidden size (one graph).

    python -m project7_retention.training.train --nets rooms_translation:0-4 cue_lag_L8:0-4 \\
        --predictions project7_retention/predictions/deciding_run.json --device cuda --compile default \\
        --n-steps 320000 --log-ckpts 40 --state-every 5000 --resume --out runs/L4

Output: <out>/<config_hash>/seed_<s>/ per network (config.json, ckpt_<step>.pt, training_log.json);
config_hash is the sha256 (16 hex) of the network's configuration without its seed. A finished
directory (ckpt_final.pt) is never overwritten. Resume state: <out>/resume_<ensemble hash>.pt.

Peak memory: GPU as run_round3_train (j3_comp S = 16: 5.1 GB on an L40S; measured here per S in
the packing benchmark). Host: the worlds (lagged L = 32: 22,340 states, < 100 MB) plus the
prefetch queue (sampler.py) plus about 1 GB of torch; the forked workers share the worlds.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from project5_symmetry.experiments import run_round3_train as r3
from project5_symmetry.experiments.run_ensemble_sweep import (DROPOUT_P, HIDDEN_INIT_SIGMA, NOISE_STD, PRED_OFFSET, T,
                                                             _enable_tf32, _sample_anchor_idx)
from project5_symmetry.experiments.run_multi import torch_seed
from project5_symmetry.training import ensemble as ens
from project7_retention.training import bridge
from utils.Architectures import pRNN_th
from utils.thetaRNN import LayerNormRNNCellEager

PREDICTIONS = 'project7_retention/predictions/deciding_run.json'


def stop_compile_workers():
    """Shut down torch inductor's compile-worker subprocesses (torch._inductor.async_compile), so no
    child process that may hold CUDA state is alive while the trainer runs or exits. L4 ensemble
    0c9cec91a09b hung at exit with the trainer and a child of it, started about 14 s after the sampler
    workers (when compilation starts), both in uvm_global_gpu_release (19 November 2026). A later
    recompilation restarts the pool by itself. Returns True when the call exists."""
    from torch._inductor import async_compile
    if not hasattr(async_compile, 'shutdown_compile_workers'):
        return False
    async_compile.shutdown_compile_workers()
    return True


def init_seed(rule, seed):
    if rule == 'seed':
        return int(seed)
    if rule == 'j3_comp':
        return torch_seed({'group': 'compartment', 'name': 'translation', 'seed': seed})
    raise ValueError(rule)


class NoRolloutActions(pRNN_th):
    """pRNN_th whose rollout steps 2 to k+1 receive zero actions (--rollout-actions zero): step 1 still
    has the action taken, inside the main-trajectory state. Parameters, shapes and draws are unchanged."""

    def _rollout_from_anchors(self, h_all, act, anchor_idx, noise_roll=torch.tensor([])):
        return super()._rollout_from_anchors(h_all, torch.zeros_like(act), anchor_idx, noise_roll=noise_roll)


CELLS = {'layernorm_rnn': LayerNormRNNCellEager, 'layernorm_gru': None}    # gru: training/cells.py (imported lazily)
CELLS.update(dict.fromkeys(('layernorm_leak02', 'layernorm_leak05', 'relu_rnn', 'relu_leak02')))   # leaky cells, section 105 (cells.py)
DEFAULT_CELL = 'layernorm_rnn'


def cell_class(name):
    if name == 'layernorm_gru':
        from project7_retention.training.cells import LayerNormGRUCell
        return LayerNormGRUCell
    if CELLS[name] is None:
        from project7_retention.training.cells import LEAKY_CELLS
        return LEAKY_CELLS[name]
    return CELLS[name]


def trainable(cell=DEFAULT_CELL):
    """Stacked parameter keys that train: r3.TRAINABLE, plus the GRU's gate parameters."""
    if cell != 'layernorm_gru':      # the leaky cells have the current cell's parameters
        return r3.TRAINABLE
    from project7_retention.training.cells import GATE_KEYS
    return r3.TRAINABLE + tuple('core.' + k for k in GATE_KEYS)


def build_net(obs_dim, act_dim, k, hidden, seed, device='cpu', n_out=2, trunc=None, cell=DEFAULT_CELL,
              rollout_actions='given'):
    """r3.build with the sizes as arguments: manual_seed, the core, then the readout from the same
    stream. At (147, 5, 5, 500) with seed torch_seed(...) it equals r3.build('base_tr', s) (tested).
    n_out: readout classes (2: the room readout). trunc: BPTT window (None: T, the full path).
    cell: 'layernorm_rnn' (default) or 'layernorm_gru' (architecture control B; training/cells.py)."""
    torch.manual_seed(seed)
    core = (pRNN_th if rollout_actions == 'given' else NoRolloutActions)(obs_size=obs_dim, act_size=act_dim, k=k, hidden_size=hidden, cell=cell_class(cell),
                   dropp=DROPOUT_P, trunc=T if trunc is None else int(trunc), neuralTimescale=2, predOffset=PRED_OFFSET,
                   hidden_init_sigma=HIDDEN_INIT_SIGMA).to('cpu')
    return r3.R3Net(core, nn.Linear(hidden, n_out)).to(device)


def draw_noise(S, B, Tlen, A, k, hidden, device):
    """r3.draw_noise with k and the hidden size as arguments (same order of draws)."""
    shp = () if S is None else (S,)
    state = torch.rand(*shp, B, hidden, device=device) * HIDDEN_INIT_SIGMA
    nm = NOISE_STD * torch.randn(*shp, B, Tlen, hidden, device=device)
    nr = NOISE_STD * torch.randn(*shp, B, k, A, hidden, device=device)
    aidx = _sample_anchor_idx(Tlen - k, device, A)
    return state, nm, nr, aidx


def losses(pred, target, logits, room, room_weight, cols=None):
    """r3.losses with the prediction loss over the columns `cols` (None: all, r3.losses itself)
    and any number of readout classes; also the readout accuracy on the scored steps."""
    pred_loss = ens.masked_mse(pred, target, cols)
    mask = room >= 0
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), room.clamp_min(0).reshape(-1),
                         reduction='none').reshape(room.shape)
    room_loss = (ce * mask).sum() / mask.sum().clamp_min(1)
    acc = ((logits.argmax(-1) == room) & mask).sum() / mask.sum().clamp_min(1)
    return pred_loss + room_weight * room_loss, pred_loss, room_loss, acc


def make_grad_fn(base, buffers, cols=None, amp=None):
    from torch.func import functional_call, grad_and_value, vmap

    def loss_fn(p, obs, act, room, w, state, nm, nr, aidx):
        if amp is None:
            pred, target, logits = functional_call(base, (p, buffers), (obs, act, aidx, state, nm, nr))
        else:
            with torch.autocast('cuda', dtype=amp):
                pred, target, logits = functional_call(base, (p, buffers), (obs, act, aidx, state, nm, nr))
            pred, target, logits = pred.float(), target.float(), logits.float()
        total, pl, rl, acc = losses(pred, target, logits, room, w, cols)
        return total, (pl, rl, acc)
    return vmap(grad_and_value(loss_fn, has_aux=True), in_dims=(0, 0, 0, 0, 0, 0, 0, 0, None),
                randomness='different')


def make_eval_fn(base, buffers, cols=None):
    """Per-network prediction loss without gradients (the held-out loss of a fixed-data run)."""
    from torch.func import functional_call, vmap

    def f(p, obs, act, state, nm, nr, aidx):
        pred, target, _ = functional_call(base, (p, buffers), (obs, act, aidx, state, nm, nr))
        return ens.masked_mse(pred, target, cols)
    return vmap(f, in_dims=(0, 0, 0, 0, 0, 0, None), randomness='different')


class HeldOut:
    """The held-out paths of each world of an ensemble, encoded once (bridge.heldout_paths)."""

    def __init__(self, worlds, lays, nets, n, B, path_len=T):
        self.nets, self.n, self.B = nets, int(n), int(B)
        self.enc = {}
        for t in {t for t, _ in nets}:
            st, ac = bridge.heldout_paths(worlds[t], self.n, path_len)
            self.enc[t] = bridge.encode_paths(worlds[t], lays[t], st, ac, bridge.HELDOUT_STREAM, np.arange(self.n), None)

    def loss(self, efn, leaves, device, A, k, H):
        """(S,) mean prediction loss over the held-out paths, in chunks of B paths. Its random
        draws (noise, anchors, dropout) come from a fixed seed inside fork_rng, so the training
        stream is the same with or without this call."""
        from project7_retention.training.sampler import to_device
        S = len(self.nets)
        devs = [device] if device.type == 'cuda' else []
        tot = torch.zeros(S, device=device)
        with torch.no_grad(), torch.random.fork_rng(devices=devs):
            torch.manual_seed(bridge.HELDOUT_STREAM)
            for lo in range(0, self.n, self.B):
                parts = [{kk: v[lo:lo + self.B] if isinstance(v, np.ndarray) else v for kk, v in self.enc[t].items()}
                         for t, _ in self.nets]
                obs, act, _ = to_device(parts, device)
                nb = act.shape[1]
                state, nm, nr, aidx = draw_noise(S, nb, act.shape[2], A, k, H, device)
                tot += efn(leaves, obs, act, state, nm, nr, aidx) * nb
        return (tot / self.n).cpu().tolist()


def save_store(world, n, store_seed, sdir, path_len=T):
    """The store of one network as two .npy files (states, actions) in sdir, made once (written to a
    temporary name, then renamed) and reused when present with the right shape. Returns the paths."""
    sdir = Path(sdir)
    sdir.mkdir(parents=True, exist_ok=True)
    stem = sdir / f'{world.spec_hash()[:16]}_N{n}_seed{store_seed}_T{path_len}'
    files = (f'{stem}_states.npy', f'{stem}_actions.npy')
    if all(os.path.exists(f) for f in files):
        st = np.load(files[0], mmap_mode='r')
        if st.shape == (n, path_len + 1):
            return files
    st, ac = bridge.store_paths(world, n, path_len, store_seed)
    for f, x in zip(files, (st, ac)):
        tmp = f + f'.tmp{os.getpid()}.npy'
        np.save(tmp, x)
        os.replace(tmp, f)
    return files


def parse_nets(items):
    out = []
    for it in items:
        tag, _, seeds = it.partition('@')[0].rpartition(':')
        lo, _, hi = seeds.partition('-')
        out += [(tag, s) for s in range(int(lo), int(hi or lo) + 1)]
    return out


def parse_weights(items, default):
    """Report weight of each network of parse_nets(items): the '@w' suffix, else `default`."""
    out = []
    for it in items:
        spec, _, w = it.partition('@')
        lo, _, hi = spec.rpartition(':')[2].partition('-')
        out += [float(w) if w else float(default)] * (int(hi or lo) - int(lo) + 1)
    return out


OPTIMIZERS = dict(sgd='sgd, momentum 0.9 (stacked_rmsprop groups and learning rates)',
                  adam='adam, betas 0.9 and 0.999, eps of rmsprop (stacked_rmsprop groups and learning rates)')


def config_of(a, tag, world, lay, cols, schedule=None, extra=None, room_weight=None):
    """The network's configuration; `schedule` and `extra` add keys only when given, so a
    network without them keeps its config hash."""
    c = dict(world=tag, spec_hash=world.spec_hash(), world_params=getattr(world, 'entry_params', world.params), layout=lay.describe(),
                loss_mask=cols is not None, k=a.k, hidden=a.hidden, batch_size=a.paths_per_update or a.batch_size,
                path_len=a.path_len,
                anchors=a.anchors, n_steps=a.n_steps, init=a.init, source=a.source, amp=a.amp, policy='random_walk',
                noise_std=NOISE_STD, dropout_p=DROPOUT_P, hidden_init_sigma=HIDDEN_INIT_SIGMA, pred_offset=PRED_OFFSET,
                optimizer='rmsprop (ensemble.stacked_rmsprop + readout group)', clip=1.0,
                room_weight=a.report_weight if room_weight is None else room_weight, train_stream=r3.TRAIN_STREAM,
                data_stream=bridge.ONLINE_STREAM)
    if schedule is not None:
        c['hd_sigma_schedule'] = dict(schedule, granularity_updates=1)
    return c | (extra or {})


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


class StoreSource:
    """The old data path: run_round3_train.LeanStore and its draw per network, unchanged."""

    def __init__(self, store_dir, S, B, device, n_paths=None):
        self.store = r3.LeanStore(store_dir, 'translation', limit=n_paths, device=device)
        self.S, self.B = S, B

    def get(self, b, device):
        o, ac, r = zip(*(self.store.batch(self.B) for _ in range(self.S)))
        return torch.stack(o), torch.stack(ac), torch.stack(r)

    def close(self):
        pass


def train(a):
    nets = parse_nets(a.nets)
    wts = parse_weights(a.nets, a.report_weight)
    PT = a.path_len
    tags = sorted({t for t, _ in nets})
    worlds = bridge.worlds_from_predictions(a.predictions, tags, a.forage_stores)
    if (a.source == 'forage_store') != all(hasattr(w, 'forage_store') for w in worlds.values()) or \
            (a.source != 'forage_store') == any(hasattr(w, 'forage_store') for w in worlds.values()):
        raise ValueError('--source forage_store takes forage worlds only, and they need it')
    if a.source == 'forage_store' and not a.forage_stores:
        raise ValueError('--source forage_store needs --forage-stores')
    lays = {t: bridge.layout(worlds[t]) for t in tags}
    lay = lays[tags[0]]
    if len({bridge.graph_key(l) for l in lays.values()}) != 1:
        raise ValueError('one ensemble needs one input width and loss mask (bridge.graph_key)')
    cols_np = lay.loss_mask if a.loss_mask == 'auto' else None
    S, B = len(nets), a.paths_per_update or a.batch_size
    lr_batch = B * a.path_len / 200 if a.paths_per_update else a.batch_size
    blocks = bridge.training_blocks(a.predictions, tags)
    schedules = {t: (blocks[t] or {}).get('hd_sigma_schedule') for t in tags}
    policies = {t: (blocks[t] or {}).get('policy', 'random_walk') for t in tags}   # Part 4: rodent.policy_paths
    labels, n_out, extra = None, 2, {}
    if a.report_labels:
        z = np.load(a.report_labels)
        labels = {t: np.asarray(z[t] if t in z.files else z['label']) for t in tags}
        for t, lab in labels.items():
            if not np.issubdtype(lab.dtype, np.integer) or lab.shape != (worlds[t].N,) or lab.min() < -1:
                raise ValueError(f'{a.report_labels}: {t} needs {worlds[t].N} integer labels >= -1')
        n_out = max(2, max(int(lab.max()) for lab in labels.values()) + 1)
        extra['report'] = dict(labels=str(a.report_labels), n_classes=n_out,
                               labels_sha256=hashlib.sha256(open(a.report_labels, 'rb').read()).hexdigest())
    elif any(wts):
        raise ValueError('--report-weight needs --report-labels')
    store = None
    if a.source == 'fixed':
        if not a.store_paths or (a.store_seed is None) == (a.store_seed_offset is None):
            raise ValueError('--source fixed needs --store-paths and one of --store-seed, --store-seed-offset')
        if a.store_seed is not None:
            extra['store'] = dict(paths=a.store_paths, seed=a.store_seed, heldout_paths=a.heldout_paths,
                                  stream=bridge.STORE_STREAM, heldout_stream=bridge.HELDOUT_STREAM)
            store = {t: bridge.store_paths(worlds[t], a.store_paths, PT, a.store_seed) for t in tags}
        else:
            extra['store'] = dict(paths=a.store_paths, seed_offset=a.store_seed_offset, heldout_paths=a.heldout_paths,
                                  stream=bridge.STORE_STREAM, heldout_stream=bridge.HELDOUT_STREAM)
            sdir = Path(a.store_dir or Path(a.out) / 'stores')
            store = {(t, s): save_store(worlds[t], a.store_paths, s + a.store_seed_offset, sdir, PT) for t, s in nets}
    if a.cell != DEFAULT_CELL:
        extra['cell'] = a.cell
    if a.rollout_actions != 'given':
        extra['rollout_actions'] = a.rollout_actions
    if a.lr_scale != 1.0:
        extra['lr_scale'] = a.lr_scale
    if a.optimizer != 'rmsprop':
        extra['optimizer'] = OPTIMIZERS[a.optimizer]
    if a.parents:
        extra['parents'] = dict(json.load(open(a.parents)), data_offset=a.data_offset)
    if a.source == 'forage_store':
        extra['forage'] = dict(burn_in=500, sha256=bridge.file_sha256('project7_retention/forage.py'))
    if a.tbptt:
        extra['tbptt'] = int(a.tbptt)
    replay = None
    if a.replay_compress and a.replay_sham:
        raise ValueError('--replay-compress and --replay-sham exclude each other')
    if a.replay_compress or a.replay_sham:
        if a.source != 'online':
            raise ValueError('replay replaces online paths: --source online only')
        missing = [t for t in tags if bridge.timer_of(worlds[t]) is None]
        if missing:
            raise ValueError(f'replay needs a cue timer (lagged worlds); none in {missing}')
        replay = dict(mode='compress' if a.replay_compress else 'sham', p=float(a.replay_compress or a.replay_sham))
        extra['replay'] = dict(replay, stream=bridge.REPLAY_STREAM, pick=bridge.REPLAY_PICK,
                               paths='paths holding a cue', match='window with the cue count of the replaced path')
    if a.source in ('online', 'fixed', 'forage_store'):           # fork the workers before CUDA starts
        from project7_retention.training.sampler import OnlineSource
        src = OnlineSource(worlds, nets, B, PT, a.workers, a.prefetch, pin=a.pin, schedules=schedules,
                           labels=labels, store=store, store_seed=a.store_seed or 0, replay=replay, policies=policies,
                           store_seed_offset=a.store_seed_offset or 0)
    elif any(v is not None for v in schedules.values()):
        raise ValueError('--source store: a staged head-direction schedule needs the online source')
    elif not lay.legacy:
        raise ValueError('--source store reads the legacy translated-room store: the layout must be legacy')
    device = torch.device(a.device)
    _enable_tf32(device)
    torch.set_num_threads(a.threads)
    if a.source == 'store':
        src = StoreSource(a.store, S, B, device, a.n_paths)
    cols = None if cols_np is None else ens.loss_columns(torch.as_tensor(cols_np)).to(device)
    amp = {'fp32': None, 'bf16': torch.bfloat16}[a.amp]
    # Policy provenance (parent rule, 20 Nov 2026): every config.json records the policy record (name, parameters,
    # implementing file and its sha256). A non-random-walk policy also puts the file's sha256 in the hashed config,
    # so a changed rodent kernel trains into a new folder; random-walk hashes are unchanged.
    precs = {t: bridge.policy_record(policies[t]) for t in tags}
    cfgs = [config_of(a, t, worlds[t], lays[t], cols, schedules[t],
                      extra | ({} if policies[t] == 'random_walk'
                               else {'policy': policies[t], 'policy_sha256': precs[t]['sha256']}), w)
            for (t, _), w in zip(nets, wts)]
    hashes = [digest(c) for c in cfgs]
    outs = [Path(a.out) / h / f'seed_{s:02d}' for h, (_, s) in zip(hashes, nets)]
    state_path = Path(a.out) / f'resume_{digest([hashes, nets])}.pt'
    resume = a.resume and state_path.exists()
    if not a.no_ckpt:
        for o in outs:
            if (o.exists() and not resume) or (o / 'ckpt_final.pt').exists():
                raise FileExistsError(f'{o}: refusing to overwrite (one writer per output)')
    parents = json.load(open(a.parents)) if a.parents else None
    A, k, H = a.anchors, a.k, a.hidden
    print(f'ensemble S={S} B={B} T={PT} k={k} hidden={H} obs={lay.obs_dim} act={lay.act_dim} '
          f'mask={"on" if cols is not None else "off"} source={a.source} compile={a.compile} amp={a.amp} '
          f'device={device}', flush=True)
    if a.cell != DEFAULT_CELL and a.init != 'seed':
        raise ValueError(f'--cell {a.cell} needs --init seed (j3_comp loads the RNN cell\'s reference weights)')
    models = [build_net(lay.obs_dim, lay.act_dim, k, H, init_seed(a.init, s), device, n_out, a.tbptt or PT, a.cell,
                        a.rollout_actions)
              for _, s in nets]
    if parents:                                        # continue from a checkpoint with an empty optimiser state
        for m, (t, s) in zip(models, nets):
            ck = torch.load(parents[f'{t}:{s}'], map_location=device, weights_only=False)
            miss, unexp = m.core.load_state_dict(ck['model'], strict=False)
            if unexp or set(x for x, _ in m.core.named_parameters()) & set(miss):
                raise ValueError(f'parent of {t}:{s}: missing {miss}, unexpected {unexp}')
            m.head.load_state_dict(ck['room_readout'])
    if a.init == 'j3_comp' and not lay.legacy:
        raise ValueError('--init j3_comp needs the legacy layout')
    TRAIN = trainable(a.cell)
    torch.manual_seed(r3.TRAIN_STREAM + min(s for _, s in nets))
    weights = torch.tensor(wts, dtype=torch.float32, device=device)
    obs, act, room = src.get(a.data_offset, device)
    Tlen = act.shape[2]
    state, nm, nr, aidx = draw_noise(S, B, Tlen, A, k, H, device)
    for i, m in enumerate(models):                   # materialise the lazy Toeplitz buffers
        m.eval()
        with torch.no_grad():
            m(obs[i], act[i], aidx, state[i], nm[i], nr[i])
        m.train()
    from torch.func import stack_module_state
    params, _ = stack_module_state(models)
    buffers = dict(models[0].named_buffers())
    base = copy.deepcopy(models[0]).train()
    leaves = {kk: v.detach().requires_grad_(kk in TRAIN) for kk, v in params.items()}
    core = {kk.removeprefix('core.'): v for kk, v in leaves.items() if kk.startswith('core.')}
    opt = ens.stacked_rmsprop(core, batch_size=lr_batch)
    opt.add_param_group(dict(params=[leaves['head.weight'], leaves['head.bias']],
                             lr=ens.GLOBAL_LR * H ** -0.5, weight_decay=0.0))
    if a.cell == 'layernorm_gru':    # gate weights take the learning rate of their input (W_in) or hidden (W) group,
        g_h, g_io, g_b = opt.param_groups[0], opt.param_groups[1], opt.param_groups[3]   # gate bias that of bias
        opt.add_param_group(dict(params=[leaves['core.rnn.cell.gate_hh']], lr=g_h['lr'], weight_decay=0.0))
        opt.add_param_group(dict(params=[leaves['core.rnn.cell.gate_ih']], lr=g_io['lr'], weight_decay=0.0))
        opt.add_param_group(dict(params=[leaves['core.rnn.cell.gate_bias']], lr=g_b['lr'],
                                 weight_decay=g_b['weight_decay']))
    if a.optimizer != 'rmsprop':     # same parameter groups, learning rates and weight decay; only the update rule changes
        groups = [{kk: g[kk] for kk in ('params', 'lr', 'weight_decay')} for g in opt.param_groups]
        opt = (torch.optim.SGD(groups, momentum=0.9) if a.optimizer == 'sgd'
               else torch.optim.Adam(groups, betas=(0.9, 0.999), eps=ens.RMSPROP_EPS))
    gfn = make_grad_fn(base, buffers, cols, amp)
    held = HeldOut(worlds, lays, nets, a.heldout_paths, B, PT) if a.source == 'fixed' else None
    efn = make_eval_fn(base, buffers, cols) if held is not None else None
    if a.compile != 'none':
        gfn = torch.compile(gfn, mode=a.compile)
    for g in opt.param_groups:
        g['lr'] *= a.lr_scale
    lrs = dict(lr_batch=lr_batch, lr=[g['lr'] for g in opt.param_groups])   # recorded, not hashed
    metas = [c | lrs | {'seed': s, 'config_hash': h, 'runner': 'project7_retention.training.train',
                        'policy_record': precs[t]}
             for c, (t, s), h in zip(cfgs, nets, hashes)]
    logs = [{'steps': [], 'loss': [], 'pred_loss': [], 'room_loss': []} for _ in nets]
    keep = set(r3.ckpt_schedule(a.n_steps, a.keep_ckpts, a.log_ckpts))
    start, sec_before = 0, 0.0

    def save_state(step, sec):
        st = {'step': step, 'nets': nets, 'hashes': hashes, 'n_steps': a.n_steps, 'sec': sec, 'logs': logs,
              'leaves': {kk: v.detach().cpu() for kk, v in leaves.items()}, 'opt': opt.state_dict(),
              'rng_cpu': torch.get_rng_state(),
              'rng_cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None}
        torch.save(st, state_path.with_suffix('.tmp'))
        os.replace(state_path.with_suffix('.tmp'), state_path)

    if resume:
        st = torch.load(state_path, map_location='cpu', weights_only=False)
        if st['hashes'] != hashes or [tuple(x) for x in st['nets']] != nets:
            raise ValueError(f'{state_path}: saved for another ensemble')
        with torch.no_grad():
            for kk, v in leaves.items():
                v.copy_(st['leaves'][kk])
        opt.load_state_dict(st['opt'])
        torch.set_rng_state(st['rng_cpu'])
        if st['rng_cuda'] is not None:
            torch.cuda.set_rng_state(st['rng_cuda'], device)
        logs, start, sec_before = st['logs'], st['step'], st['sec']
        print(f'resumed from {state_path} at step {start}', flush=True)

    def save(step):
        at = a.n_steps if step == 'final' else step
        if held is not None and at not in logs[0].get('heldout_steps', []):
            hl = held.loss(efn, leaves, device, A, k, H)
            for lg, x in zip(logs, hl):
                lg.setdefault('heldout_steps', []).append(at)
                lg.setdefault('heldout_loss', []).append(x)
            print(f'step {step} held-out pred loss mean {np.mean(hl):.5f}', flush=True)
        if a.no_ckpt:
            return
        for i, (o, m) in enumerate(zip(outs, metas)):
            sd = ens.unstack_state_dict({kk.removeprefix('core.'): v for kk, v in leaves.items()
                                         if kk.startswith('core.')}, i)
            for kk in TRAIN[len(r3.TRAINABLE):]:      # GRU gate parameters: unstack_state_dict knows only the RNN's
                sd[kk.removeprefix('core.')] = leaves[kk][i].detach().clone()
            hd = {'weight': leaves['head.weight'][i].detach().clone().cpu(),
                  'bias': leaves['head.bias'][i].detach().clone().cpu()}
            r3.save_ckpt(o, step, {kk: v.cpu() for kk, v in sd.items()}, hd, m)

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
        if a.state_every:
            save_state(0, 0.0)
    times = open(a.step_times, 'w', buffering=1) if a.step_times else None
    t0 = time.perf_counter()
    t_first = None
    for step in range(start + 1, a.n_steps + 1):
        obs, act, room = src.get(step + a.data_offset, device)
        state, nm, nr, aidx = draw_noise(S, B, Tlen, A, k, H, device)
        if a.compile == 'reduce-overhead':      # CUDA graphs: this step's outputs replace the last step's
            torch.compiler.cudagraph_mark_step_begin()
        grads, (tot, (pl, rl, acc)) = gfn(leaves, obs, act, room, weights, state, nm, nr, aidx)
        grads = {kk: grads[kk].clone() for kk in TRAIN}
        ens.clip_per_slice(grads, max_norm=1.0, keys=TRAIN)
        opt.zero_grad(set_to_none=True)
        ens.apply_grads(leaves, grads, keys=TRAIN)
        opt.step()
        if times is not None:
            if a.time_sync == 'step' and device.type == 'cuda':
                torch.cuda.synchronize(device)
            times.write(f'{step} {time.time():.6f}\n')
        if step == start + 1:
            t_first = time.perf_counter()
            mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else r3.rss_mb() / 1e3
            print(f'first step (incl. compile) {t_first - t0:.0f}s peak {mem:.2f} GB', flush=True)
            if a.compile != 'none':
                print(f'inductor compile workers shut down: {stop_compile_workers()}', flush=True)
        if step % a.log_every == 0 or step == 1:
            v = torch.stack([tot, pl, rl, acc.float()]).detach().cpu().tolist()
            if not all(np.isfinite(x) for row in v for x in row):
                raise FloatingPointError(f'non-finite loss at step {step}')
            for i, lg in enumerate(logs):
                lg['steps'].append(step); lg['loss'].append(v[0][i]); lg['pred_loss'].append(v[1][i])
                lg['room_loss'].append(v[2][i]); lg.setdefault('report_acc', []).append(v[3][i])
                if hasattr(src, 'last_cues'):
                    lg.setdefault('cues', []).append(int(src.last_cues[i]))
                    lg.setdefault('replayed', []).append(int(src.last_replayed[i]))
                    lg.setdefault('jumps', []).append(int(src.last_jumps[i]))
        if step % 1000 == 0 or step == a.n_steps:
            el, done = time.perf_counter() - t0, step - start
            mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else r3.rss_mb() / 1e3
            print(f'step {step:>6}/{a.n_steps} mean pred loss {float(pl.detach().mean()):.5f} '
                  f'{el / done * 1000:.1f} ms/step peak {mem:.2f} GB eta {(a.n_steps - step) * el / done / 60:.0f} min',
                  flush=True)
            dump()
        if step in keep:
            save(step)
        if a.state_every and step % a.state_every == 0:
            save_state(step, sec_before + time.perf_counter() - t0)
        if a.max_seconds and t_first is not None and time.perf_counter() - t_first > a.max_seconds:
            print(f'stopped at step {step}: --max-seconds {a.max_seconds}', flush=True)
            break
    else:
        save('final')
        tot_s = sec_before + time.perf_counter() - t0
        dump({'hours': tot_s / 3600, 'ms_per_ensemble_step': tot_s / a.n_steps * 1000})
        print(f'DONE {a.n_steps} steps in {tot_s / 60:.1f} min ({tot_s / a.n_steps * 1000:.1f} ms/step, S={S})',
              flush=True)
    if a.loss_log:
        with open(a.loss_log, 'w') as f:
            json.dump({'nets': nets, 'logs': logs}, f)
    if a.compile != 'none':
        stop_compile_workers()
    src.close()


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nets', nargs='+', required=True, help='tag:lo-hi ... (tags of the prediction file)')
    ap.add_argument('--predictions', default=PREDICTIONS)
    ap.add_argument('--out', required=True)
    ap.add_argument('--source', default='online', choices=['online', 'store', 'fixed', 'forage_store'])
    ap.add_argument('--forage-stores', default=None, help='--source forage_store: folder of the stores (forage.generate_store)')
    ap.add_argument('--optimizer', choices=('rmsprop', 'sgd', 'adam'), default='rmsprop',
                    help='update rule over the same parameter groups (hashed only if not rmsprop)')
    ap.add_argument('--lr-scale', type=float, default=1.0, help='multiplies every learning rate (hashed only if not 1)')
    ap.add_argument('--parents', default=None, help='json {tag:seed -> checkpoint}: start from these weights, empty optimiser')
    ap.add_argument('--data-offset', type=int, default=0, help='--parents: batch b + offset (disjoint from the parent run)')
    ap.add_argument('--rollout-actions', default='given', choices=['given', 'zero'],
                    help='zero: rollout steps after the first receive no action (hashed only if set)')
    ap.add_argument('--store-paths', type=int, default=0, help='--source fixed: paths in the store (L4d)')
    ap.add_argument('--store-seed', type=int, default=None, help='--source fixed: key of the store paths')
    ap.add_argument('--heldout-paths', type=int, default=1000, help='--source fixed: held-out paths per world')
    ap.add_argument('--report-labels', default=None, help='npz: one integer label per state (key tag or label)')
    ap.add_argument('--report-weight', type=float, default=0.0, help='weight of the readout cross-entropy')
    ap.add_argument('--store-seed-offset', type=int, default=None, help='--source fixed: store seed = network seed + this')
    ap.add_argument('--store-dir', default=None, help='--store-seed-offset: folder of the .npy stores (default <out>/stores)')
    ap.add_argument('--tbptt', type=int, default=0, help='BPTT window W (0: the full path)')
    ap.add_argument('--path-len', type=int, default=T, help='path length (default 200)')
    ap.add_argument('--paths-per-update', type=int, default=0,
                    help='data batch for longer paths; the learning rate follows the 200-step-equivalent batch')
    ap.add_argument('--replay-compress', type=float, default=0.0, help='replay: cut cue-to-payoff gaps (probability)')
    ap.add_argument('--replay-sham', type=float, default=0.0, help='sham replay: cut the steps before each cue (probability)')
    ap.add_argument('--store', default=None, help='legacy store directory (--source store)')
    ap.add_argument('--n-paths', type=int, default=None, help='limit the store (smoke tests only)')
    ap.add_argument('--loss-mask', default='auto', choices=['auto', 'off'])
    ap.add_argument('--init', default='seed', choices=['seed', 'j3_comp'])
    ap.add_argument('--cell', default=DEFAULT_CELL, choices=list(CELLS),
                    help='recurrent cell; layernorm_gru is architecture control B (in the hashed config only if set)')
    ap.add_argument('--k', type=int, default=r3.K)
    ap.add_argument('--hidden', type=int, default=500)
    ap.add_argument('--anchors', type=int, default=32)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--n-steps', type=int, default=80_000)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--workers', type=int, default=8, help='online sampler processes')
    ap.add_argument('--prefetch', type=int, default=4, help='online steps in flight')
    ap.add_argument('--log-every', type=int, default=40)
    ap.add_argument('--compile', default='none', choices=['none', 'default', 'reduce-overhead'])
    ap.add_argument('--amp', default='fp32', choices=['fp32', 'bf16'])
    ap.add_argument('--keep-ckpts', type=int, nargs='+', default=list(r3.KEEP_CKPTS))
    ap.add_argument('--log-ckpts', type=int, default=0)
    ap.add_argument('--state-every', type=int, default=0)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--no-ckpt', action='store_true', help='benchmark: write no checkpoint, log or config')
    ap.add_argument('--max-seconds', type=float, default=0, help='benchmark: stop this long after the first step')
    ap.add_argument('--step-times', default=None, help='benchmark: write "step unix_time" per step')
    ap.add_argument('--time-sync', default='step', choices=['step', 'none'],
                    help='benchmark: synchronise the GPU before each time stamp (step) or not (none)')
    ap.add_argument('--pin', action='store_true', help='online source: page-locked, non-blocking copies')
    ap.add_argument('--loss-log', default=None, help='write every logged loss of every network to this JSON')
    return ap


if __name__ == '__main__':
    train(parser().parse_args())
