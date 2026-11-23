"""Pack networks into ensembles: one process and one graph per ensemble, as many networks as fit
in GPU memory (or a throughput cap), worlds of one input shape together.

    ens = pack(items, gpu_gb=GPU_4090_GB, S_cap=None)            # pure: no file, no GPU
    items = items_from_predictions(predictions, experiment)      # (tag, world, seed, settings) per network

An item is (tag, world, seed, settings). `settings` is a dict of launch.settings form (k, hidden,
n_steps, log_ckpts, init, source, and the arm's path_len, batch_size, anchors, tbptt, ...) plus the
per-network keys PER_NET (report_weight, policy, hd_sigma_schedule), which may differ inside one
ensemble (train.py: tag:lo-hi@w; the sampler's per-tag policies and schedules). Two networks share
an ensemble only when they share bridge.graph_key, the action column kinds (gpu_sampler needs them
equal), and every other setting. `experiment` and `labels` (the report-label file) are settings too,
so by default experiments do not mix; drop them from the items to pack across experiments (train.py
then needs one prediction file and one label file for the mixed ensemble: not supported today).

Memory model (GPU, GB = 1e9 bytes), fitted to measured peaks, never to a guess:
  torch peak (torch.cuda.max_memory_allocated, the trainer's 'peak' line) = BASE + S x per_net, with
  per_net at 500 units and k = 5 the least-squares slope through
    S = 16: 4.58 GB  (bench rooms_S16_ro, first step line)
    S = 25: 7.12 GB  (L4 ensemble 0c9cec91a09b, obs 149)
    S = 30: 8.47 GB  (L4 ensemble 1b4005b8e0d7, obs 147)
    S = 32: 8.84 GB  (bench rooms_S32_ro_mark and rooms_S32_pin)
  (gpu_mirror_61130084/runs/L4/logs/ and gpu_mirror_61130084/phase1/bench/ on cpu-angad);
  hidden-size factors from the S = 16 benches at 250 units (1.49 GB) and 1,000 units (15.56 GB);
  k factors from the S = 16 benches at k = 1 (4.17 GB) and k = 8 (4.88 GB), linear in k between.
  Device memory = torch peak + OVERHEAD_GB (CUDA context and allocator reserve: nvidia-smi minus
  torch peak was 2.01 GB at S = 16, 1.85 GB at S = 32 and 2.50 GB at 1,000 units; 2.5 GB is used).
  per_net scales with batch_size x path_len / 1,600 (activation memory; M1's arms keep 1,600:
  untested beyond that) and is otherwise extrapolated past S = 32: the benchmark (bench_throughput.py)
  reports the measured peak per S, and `measured` replaces the model with it.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from project7_retention.training import bridge

GPU_4090_GB = 24564 * 2 ** 20 / 1e9          # nvidia-smi total on the RTX 4090 pool: 24,564 MiB
HEADROOM = 0.90                              # fraction of device memory a packing may plan to use
OVERHEAD_GB = 2.5
PEAKS_500 = {16: 4.58, 25: 7.12, 30: 8.47, 32: 8.84}       # S -> torch peak GB, 500 units, k = 5
PEAK_S16_HIDDEN = {250: 1.49, 500: 4.58, 1000: 15.56}      # S = 16, k = 5
PEAK_S16_K = {1: 4.17, 5: 4.58, 8: 4.88}                   # S = 16, 500 units
PER_NET = ('report_weight', 'policy', 'hd_sigma_schedule')


def _fit():
    S = np.array(sorted(PEAKS_500), float)
    y = np.array([PEAKS_500[s] for s in sorted(PEAKS_500)])
    slope, base = np.polyfit(S, y, 1)
    return float(base), float(slope)


BASE_GB, PER_NET_500_GB = _fit()


def per_net_gb(hidden=500, k=5, batch_size=8, path_len=200) -> float:
    """Torch-peak GB per network (module docstring)."""
    hs = sorted(PEAK_S16_HIDDEN)
    pn_h = np.interp(hidden, hs, [(PEAK_S16_HIDDEN[h] - BASE_GB) / 16 for h in hs])
    ks = sorted(PEAK_S16_K)
    pn_k = np.interp(k, ks, [(PEAK_S16_K[x] - BASE_GB) / 16 for x in ks])
    pn_500 = (PEAK_S16_HIDDEN[500] - BASE_GB) / 16
    scale = (pn_h / pn_500) * (pn_k / pn_500)
    return float(PER_NET_500_GB * scale * batch_size * path_len / 1600.0)


def device_gb(S, settings, measured=None) -> float:
    """Predicted device memory (GB) of an ensemble of S networks with these settings."""
    key = (settings.get('hidden', 500), settings.get('k', 5))
    if measured and key in measured:
        base, slope = measured[key]
        return base + S * slope + OVERHEAD_GB
    return BASE_GB + S * per_net_gb(settings.get('hidden', 500), settings.get('k', 5),
                                    settings.get('batch_size', 8), settings.get('path_len', 200)) + OVERHEAD_GB


def max_S(settings, gpu_gb=GPU_4090_GB, headroom=HEADROOM, measured=None) -> int:
    """Largest S whose predicted device memory fits in headroom x gpu_gb."""
    S = 1
    while device_gb(S + 1, settings, measured) <= headroom * gpu_gb:
        S += 1
    if device_gb(S, settings, measured) > headroom * gpu_gb:
        raise ValueError(f'one network does not fit: {device_gb(1, settings, measured):.2f} GB')
    return S


def _act_kinds(world):
    return tuple((c.kind, c.width) for c in bridge.layout(world).act)


def group_key(world, settings):
    shared = tuple(sorted((k, json.dumps(v, sort_keys=True)) for k, v in settings.items() if k not in PER_NET))
    return (bridge.graph_key(bridge.layout(world)), _act_kinds(world), shared)


def pack(items, gpu_gb=GPU_4090_GB, S_cap=None, headroom=HEADROOM, measured=None) -> list:
    """Ensembles from items (tag, world, seed, settings): grouped by group_key, each group cut into
    the fewest ensembles of at most min(max_S, S_cap) networks, of near-equal size, worlds kept
    together (networks ordered by tag, report weight, seed). Pure: same input, same output.
    Each ensemble: dict(settings (shared), nets [(tag, seed, weight)], spec (train.py --nets),
    policies, schedules (per tag), S, device_gb (predicted), S_max, id)."""
    groups, worlds = {}, {}
    for tag, world, seed, st in items:
        worlds.setdefault(tag, world)
        groups.setdefault(group_key(world, st), []).append((tag, int(seed), st))
    out = []
    for key in sorted(groups, key=lambda k: json.dumps(k, default=str)):
        nets = sorted(groups[key], key=lambda x: (x[0], x[2].get('report_weight') or 0.0, x[1]))
        shared = {k: v for k, v in nets[0][2].items() if k not in PER_NET}
        cap = max_S(shared, gpu_gb, headroom, measured)
        if S_cap:
            cap = min(cap, int(S_cap))
        n = math.ceil(len(nets) / cap)
        size = math.ceil(len(nets) / n)
        for i in range(n):
            part = nets[i * size:(i + 1) * size]
            spec = [f'{t}:{s}-{s}' + ('' if st.get('report_weight') is None else f'@{st["report_weight"]}')
                    for t, s, st in part]
            pols = {t: st.get('policy', 'random_walk') for t, _, st in part}
            sch = {t: st.get('hd_sigma_schedule') for t, _, st in part if st.get('hd_sigma_schedule')}
            out.append(dict(settings=shared, nets=[(t, s, st.get('report_weight')) for t, s, st in part],
                            spec=spec, policies=pols, schedules=sch, S=len(part), S_max=cap,
                            device_gb=round(device_gb(len(part), shared, measured), 2),
                            id=hashlib.sha256(json.dumps([spec, shared], sort_keys=True, default=str).encode()).hexdigest()[:12]))
    return out


def items_from_predictions(predictions: str, experiment: str, seeds=None, tags=None) -> list:
    """The networks of one experiment as packing items, with launch.settings and launch.EXPERIMENTS
    (the arms), as launch.plan builds them; `experiment` is added to each item's settings."""
    from project7_retention.training import launch
    entries = list(json.load(open(predictions))['entries'])
    tags = entries if tags is None else list(tags)
    worlds = bridge.worlds_from_predictions(predictions, tags)
    blocks = bridge.training_blocks(predictions, tags)
    items = []
    for arm in launch.EXPERIMENTS[experiment]:
        for t in tags:
            block = dict(blocks[t] or {})
            pol = block.pop('policy', None) or 'random_walk'
            sch = block.pop('hd_sigma_schedule', None)
            sp = launch.settings(block, arm)
            if (sp.get('replay_compress') or sp.get('replay_sham')) and bridge.timer_of(worlds[t]) is None:
                continue
            ss = seeds if seeds is not None else (blocks[t] or {}).get('seeds', launch.parse_seeds(launch.DEFAULT_SEEDS))
            ws = sp.pop('report_weights', None) or (None,)
            sp.pop('seeds', None)
            for w in ws:
                for s in ss:
                    st = dict(sp, experiment=experiment, policy=pol, report_weight=w)
                    if sch is not None:
                        st['hd_sigma_schedule'] = sch
                    items.append((t, worlds[t], int(s), st))
    return items
