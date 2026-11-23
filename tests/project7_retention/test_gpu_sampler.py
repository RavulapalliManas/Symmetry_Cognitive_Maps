"""The device sampler (training/gpu_sampler.py) against the exact world tables and the CPU sampler.

1. Encoding: given the CPU sampler's own paths (cpu_paths=True), every noise-free column, the labels
   and the cue counts equal sampler.OnlineSource's batch value for value.
2. Distribution, per world family in use (n = 10^6 steps per world: 25 networks x 25 updates x 8 paths
   x 200 steps), each against the exact tables by chi-square (bins with expected count < 5 merged in
   state order) or, for Gaussian columns, by z-tests on the residual mean, variance and lag-1
   correlation: the start state; the action given the state; the next state given the state and
   action (deterministic rows: equal to the table, every step); the state marginal at steps 1, 2, 5,
   25 and 200 (p_t = p_{t-1} P; state bins and 16 equal-mass bins in state order, Bonferroni over the
   ten tests); every observation and efference
   column given the state or action.
3. Ground truth for the tests themselves: the CPU sampler (bridge.paths, bridge.encode) passes the
   same path and marginal tests (known positive); perturbed tables fail them (known negatives: the
   walk's forward probability 0.60 -> 0.57, a wrong successor in one action, the slip 0.30 -> 0.32,
   a Gaussian sigma x 1.02, a categorical emission row mixed 5% toward uniform, start mass x 1.2 on
   the first half of the states). Limits found (20 November 2026, 10^6 steps): the marginal test does
   not detect the walk change in the rooms (p = 0.178; the action test does: p < 1e-300), nor the start
   change (state bins alone p = 0.070; with the 16 equal-mass bins p = 9.3e-4; the start test detects
   it). Both are strict xfails below: the marginal test has low power at 5,000 paths per step and is a
   weak check; the binding tests are start, action given state and next state given state and action.
4. Policies: the turning-bias and shuttle tables on the device; the rodent policy's paths equal
   rodent.policy_paths bit for bit (CPU paths, device observations).
5. Staged head direction: the harmonic noise follows the schedule per update.

A test fails at p < ALPHA = 1e-5 (about 20 tests per world, 21 worlds: a false failure somewhere in
the file has probability below 0.5%). Memory: one world at a time; the views are checked per batch
and dropped. Run one test per process to bound memory (peak per process reported by the runner).
"""
from __future__ import annotations

import copy
import os

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from scipy.stats import chi2, norm

from project7_retention.policies import RandomWalk
from project7_retention.pomdp import senses
from project7_retention.pomdp.channels import CategoricalChannel, TableChannel, speed_bit
from project7_retention.pomdp.model import World
from project7_retention.training import bridge, gpu_sampler as gs
from project7_retention.training.sampler import OnlineSource

ALPHA = 1e-5
COARSE = 16                             # marginal test: also 16 contiguous bins of equal expected mass
DEV = os.environ.get('GPU_SAMPLER_TEST_DEVICE', 'cpu')     # 'cuda' runs the device sampler on the GPU
S, B, T, NB = 25, 8, 200, 25           # 25 x 8 x 200 x 25 = 10^6 steps
P = 'project7_retention/predictions/'
WORLDS = {                              # family in use -> (prediction file, tag)
    'rooms': ('M1', 'rooms_translation'),
    'lagged_refractory': ('M1', 'l4_cue_lag_refractory_L8'),
    'contrast': ('M7', 'contrast_corrected_c5'),
    'payoff_views': ('L4', 'l4_payoff_views_v16'),
    'arena_hd_noise': ('deciding_run', 'arena_s4_hd_full_noise0.2'),
    'arena_harmonic_noisy': ('Y1', 'Y1_s4_harmonic1_noisy'),
    'hex_arena': ('Y1', 'Y1_hexC1_harmonic1'),
    'arena_hd_absent': ('Y1', 'Y1_s1_absent'),
    'mirror': ('Y2', 'Y2_mirror_const'),
    'rectangle': ('Y2', 'Y2_rectangle_const'),
    'graded_lag': ('Y4', 'Y4_L16_mu0'),
    'track_linear': ('Y6', 'Y6_track_linear_const_walk'),
    'track_loop_shuttle': ('Y6', 'Y6_track_loop_const_shuttle'),
    'mirror_turning_bias': ('Y5', 'Y5_mirror_bias0.5'),
    'senses_odour': ('matched_information', 'matched_odour'),
    'senses_texture': ('matched_information', 'matched_texture'),
    'senses_path_integration': ('matched_information', 'matched_path_integration'),
    'senses_doorway_cue': ('matched_information', 'matched_doorway_cue'),
}


# ---------------------------------------------------------------- worlds
def entry(pf, tag):
    w = bridge.worlds_from_predictions(f'{P}{pf}.json', [tag])[tag]
    pol = (bridge.training_blocks(f'{P}{pf}.json', [tag])[tag] or {}).get('policy') or 'random_walk'
    return w, pol


def toy(slip=0.3):
    """Stochastic transitions and noisy categorical channels: the corridor of test_pomdp_senses with a
    slipping forward step, a Gaussian view, a noisy bell, a noisy speed bit and a noisy self-motion."""
    from tests.project7_retention.test_pomdp_senses import grid_world
    w = grid_world(slip)
    rng = np.random.default_rng(5)
    N = w.N
    w.channels = {'view': TableChannel('view', rng.integers(0, 3, (N, 3)) / 2.0, sigma=0.2),
                  'bell': CategoricalChannel('bell', rng.dirichlet(np.ones(3), N))}
    w.action_channels = {'speed': senses.noisy_speed_bit(0.1), 'self_motion': senses.self_motion(4, 0.1)}
    return w


def get_world(name):
    if name == 'toy_slip':
        return toy(), 'random_walk'
    return entry(*WORLDS[name])


# ---------------------------------------------------------------- statistics
def chi2_p(counts, probs):
    """Chi-square p of counts against probabilities, bins with expected < 5 merged in index order."""
    counts, probs = np.asarray(counts, float), np.asarray(probs, float)
    n = counts.sum()
    keep = probs > 0
    assert counts[~keep].sum() == 0, f'{counts[~keep].sum()} draws at probability 0'
    c, e = counts[keep], probs[keep] * n
    cb, eb, acc_c, acc_e = [], [], 0.0, 0.0
    for ci, ei in zip(c, e):
        acc_c += ci
        acc_e += ei
        if acc_e >= 5:
            cb.append(acc_c); eb.append(acc_e); acc_c = acc_e = 0.0
    if acc_e > 0:
        if eb:
            cb[-1] += acc_c; eb[-1] += acc_e
        else:
            cb.append(acc_c); eb.append(acc_e)
    cb, eb = np.array(cb), np.array(eb)
    if len(cb) < 2:
        return 1.0, 0.0, 0
    x = float(((cb - eb) ** 2 / eb).sum())
    return float(chi2.sf(x, len(cb) - 1)), x, len(cb) - 1


def grouped_p(rows, symbols, table):
    """Conditional chi-square: symbol ~ table[row], draws pooled over rows with an identical table
    row (independent given the rows); chi-squares and degrees of freedom summed over groups."""
    rows, symbols = np.asarray(rows).ravel(), np.asarray(symbols).ravel()
    uniq, gid = np.unique(table, axis=0, return_inverse=True)
    gid = gid.ravel()[rows]
    X, D = 0.0, 0
    M = table.shape[1]
    for g in range(len(uniq)):
        m = gid == g
        if not m.any() or (uniq[g] == 1).any():
            if m.any():
                assert np.all(uniq[g][symbols[m]] == 1), 'a deterministic row emitted another symbol'
            continue
        _, x, d = chi2_p(np.bincount(symbols[m], minlength=M), uniq[g])
        X += x
        D += d
    return (float(chi2.sf(X, D)) if D else 1.0), X, D


def gauss_ps(resid, sigma):
    """z-test p-values of a Gaussian residual (n, T, D) / sigma: mean 0, variance 1, lag-1 correlation
    0 along time (paths independent)."""
    z = np.asarray(resid, np.float64) / sigma
    n = z.size
    p_mean = 2 * norm.sf(abs(z.mean()) * np.sqrt(n))
    p_var = 2 * norm.sf(abs((z ** 2).sum() - n) / np.sqrt(2 * n))
    a, b = z[:, :-1].ravel(), z[:, 1:].ravel()
    p_lag = 2 * norm.sf(abs(np.mean(a * b)) * np.sqrt(len(a)))
    return dict(mean=p_mean, var=p_var, lag1=p_lag)


def marginals(world, probs, ts=(1, 2, 5, 25, 200)):
    Pm = world.policy_matrix(probs).T.tocsr()
    p, out = world.start.astype(np.float64), {}
    for t in range(1, max(ts) + 1):
        p = Pm @ p
        if t in ts:
            out[t] = p.copy()
    return out


def path_tests(world, probs, states, actions):
    """p-values of the path tests on local states (n, T + 1) and actions (n, T)."""
    res = {}
    res['start'] = chi2_p(np.bincount(states[:, 0], minlength=world.N), world.start)[0]
    res['action|state'] = grouped_p(states[:, :-1], actions, probs)[0]
    X, D = 0.0, 0
    s, a, s1 = states[:, :-1].ravel().astype(np.int64), actions.ravel().astype(np.int64), states[:, 1:].ravel()
    for act in np.unique(a):
        T_ = world.transition[act].tocsr()
        T_.sort_indices()
        m = a == act
        sm, s1m = s[m], s1[m]
        cnt = np.diff(T_.indptr)
        det = cnt[sm] == 1
        assert np.array_equal(s1m[det], T_.indices[T_.indptr[sm[det]]]), f'deterministic step wrong (action {act})'
        ss, nn = sm[~det], s1m[~det]
        order = np.argsort(ss, kind='stable')
        ss, nn = ss[order], nn[order]
        rows, first = np.unique(ss, return_index=True)
        for st, lo_i, hi_i in zip(rows, first, [*first[1:], len(ss)]):
            lo, hi = T_.indptr[st], T_.indptr[st + 1]
            cols = T_.indices[lo:hi]
            k = np.searchsorted(cols, nn[lo_i:hi_i])
            assert np.all(k < hi - lo) and np.array_equal(cols[k], nn[lo_i:hi_i]), 'a step outside the row support'
            _, x, d = chi2_p(np.bincount(k, minlength=hi - lo), T_.data[lo:hi])
            X += x; D += d
    res['next|state,action'] = float(chi2.sf(X, D)) if D else 1.0
    mg = marginals(world, probs)
    ps = []
    for t, p in mg.items():
        cnt = np.bincount(states[:, t], minlength=world.N)
        ps.append(chi2_p(cnt, p)[0])
        g = np.minimum(((np.cumsum(p) - p / 2) * COARSE).astype(np.int64), COARSE - 1)   # contiguous, equal mass
        ps.append(chi2_p(np.bincount(g, cnt, COARSE), np.bincount(g, p, COARSE))[0])
    res['marginal'] = min(1.0, len(ps) * min(ps))            # Bonferroni over steps and both binnings
    return res


# ---------------------------------------------------------------- collection
def collect(world, pol, schedules=None, nets=None):
    """10^6 steps of the device sampler on one world: local states and actions, the non-view obs
    and act columns; the u8 view is checked against the table per batch and dropped."""
    nets = nets or [('w', s) for s in range(S)]
    src = gs.GpuSource({'w': world}, nets, B, T, DEV, policies={'w': pol}, schedules=schedules, workers=0)
    lay = src.tab.lay
    u8 = bridge._u8_table(world) if lay.obs and lay.obs[0].kind == 'u8' else None
    V = lay.obs[0].width if u8 is not None else 0
    out = dict(states=[], actions=[], obs=[], act=[], label=[])
    for b in range(NB):
        obs, act, lab = src.get(b, 'cpu')
        st, ac = src.states[:, b % src.G].cpu().numpy(), src.actions[:, b % src.G].cpu().numpy()
        o = obs.cpu().numpy()
        if u8 is not None:
            assert np.array_equal(o[..., :V], u8[st].astype(np.float32) * np.float32(bridge.DECODE))
            o = o[..., V:]
        out['states'].append(st.reshape(-1, T + 1)); out['actions'].append(ac.reshape(-1, T))
        out['obs'].append(o.reshape(S * B, T + 1, o.shape[-1])); out['act'].append(act.cpu().numpy().reshape(S * B, T, act.shape[-1]))
        out['label'].append(lab.cpu().numpy().reshape(-1, T))
    src.close()
    return {k: np.concatenate(v) for k, v in out.items()}, lay


def column_tests(world, lay, data):
    """p-values (or exact checks) of every non-view column against its channel."""
    res = {}
    st, ac = data['states'], data['actions'].astype(np.int64)
    j = 0
    for col in lay.obs:
        if col.kind == 'u8':
            continue
        x = data['obs'][..., j:j + col.width]
        j += col.width
        ch = world.channels[col.name]
        if col.kind == 'float':
            mean = (ch.mean()[st] + col.offset).astype(np.float32)
            if ch.sigma == 0:
                assert np.array_equal(x, mean), col.name
            else:
                for k, p in gauss_ps(x - mean, ch.sigma).items():
                    res[f'{col.name}:{k}'] = p
        else:
            assert np.all(x.sum(-1) == 1)
            res[f'{col.name}|state'] = grouped_p(st, x.argmax(-1), ch.P)[0]
    j = 0
    for col in lay.act:
        x = data['act'][..., j:j + col.width]
        j += col.width
        if col.kind in ('bit', 'onehot'):
            C = world.action_channels[col.name].C
            sym = x[..., 0].astype(np.int64) if col.kind == 'bit' else x.argmax(-1)
            res[f'{col.name}|action'] = grouped_p(ac, sym, C)[0]
        elif col.kind == 'hd_block':
            P_ = world.channels['hd'].P
            blocks, inv = np.unique(lay.hd_table, axis=0, return_inverse=True)
            agg = np.zeros((world.N, len(blocks)))
            for cls in range(P_.shape[1]):
                agg[:, inv.ravel()[cls]] += P_[:, cls]
            sym = np.array([np.flatnonzero((blocks == r).all(1))[0] for r in x.reshape(-1, 4)]).reshape(x.shape[:-1]) \
                if len(blocks) > 1 else np.zeros(x.shape[:-1], np.int64)
            res['hd|state'] = grouped_p(st[:, :-1], sym, agg)[0]
        else:
            ch = world.channels['hd']
            mean = ch.mean()[st[:, :-1]].astype(np.float32)
            if ch.sigma == 0:
                assert np.array_equal(x, mean)
            else:
                for k, p in gauss_ps(x - mean, ch.sigma).items():
                    res[f'hd:{k}'] = p
    lab = bridge.label_of(world, 'room')[st[:, :-1]]
    assert np.array_equal(data['label'], lab)
    return res


# ---------------------------------------------------------------- 2. distribution, per family
@pytest.mark.parametrize('name', [*WORLDS, 'toy_slip'])
def test_device_sampler_matches_tables(name):
    world, pol = get_world(name)
    data, lay = collect(world, pol)
    n_steps = data['actions'].size
    assert n_steps >= 10 ** 6
    probs = gs.policy_probs(world, pol)
    res = path_tests(world, probs, data['states'], data['actions'])
    res.update(column_tests(world, lay, data))
    print(name, f'N={world.N} steps={n_steps}', {k: f'{v:.3g}' for k, v in res.items()})
    bad = {k: v for k, v in res.items() if v < ALPHA}
    assert not bad, f'{name}: {bad}'


# ---------------------------------------------------------------- 3. the tests on ground truth
def cpu_paths(world, n, pol, seed=0):
    if gs.policy_name(pol) == 'random_walk':
        return bridge.paths(world, n, T, (seed,))
    from project7_retention.pomdp.symmetry_worlds import Shuttle, TurningBias
    obj = TurningBias(pol['bias']) if pol['name'] == 'turning_bias' else Shuttle(world, pol.get('eps', 0.05))
    return world.sample_paths(obj, n, T, seed)


@pytest.mark.parametrize('name', ['rooms', 'lagged_refractory', 'senses_odour', 'senses_path_integration',
                                  'track_loop_shuttle', 'mirror_turning_bias', 'toy_slip'])
def test_cpu_sampler_passes_the_same_tests(name):
    """Known positive: the reference sampler passes (5,000 paths; 1,000 for the scripted policies)."""
    world, pol = get_world(name)
    n = 5000 if gs.policy_name(pol) == 'random_walk' else 1000
    st, ac = cpu_paths(world, n, pol)
    st, ac = st.astype(np.int64), ac.astype(np.int64)
    res = path_tests(world, gs.policy_probs(world, pol), st, ac)
    lay = bridge.layout(world)
    parts = []
    for i in range(0, n, 500):
        p_ = bridge.encode(world, lay, st[i:i + 500], ac[i:i + 500], 0, i // 500)
        p_['u8'] = None                       # the view is noise-free and checked in test 1
        parts.append(p_)
    obs = (np.concatenate([p['extra'] for p in parts]) if parts[0]['extra'] is not None
           else np.zeros((n, T + 1, 0), np.float32))
    data = dict(states=st, actions=ac, obs=obs, act=np.concatenate([p['act'] for p in parts]),
                label=np.concatenate([p['label'] for p in parts]).astype(np.int64))
    res.update(column_tests(world, lay, data))
    bad = {k: v for k, v in res.items() if v < ALPHA}
    assert not bad, f'{name}: {bad}'


def _perturbed_source(world, pol, how):
    src = gs.GpuSource({'w': world}, [('w', s) for s in range(S)], B, T, DEV, policies={'w': pol}, workers=0)
    tab = src.tab
    if how == 'walk':                         # forward 0.60 -> 0.57, stop takes the rest
        p = gs.policy_probs(world, pol).copy()
        p[:, 2] -= 0.03
        p[:, 3] += 0.03
        src.pol_thr = torch.tensor(gs._thresholds(p), dtype=torch.float64, device=DEV)
    elif how == 'successor':                  # action 'left' of one state goes to a wrong state
        s = int(np.flatnonzero(world.pose[:, 0] == world.pose[:, 0].min())[0])
        tab.nxt[(0 * tab.Ntot + s) * tab.K] = (s + 5) % tab.Ntot
    elif how == 'slip':                       # slip 0.30 -> 0.28 on every forward row
        tab.tr_thr = tab.tr_thr.clone()
        rows = slice(2 * tab.Ntot, 3 * tab.Ntot)
        tab.tr_thr[rows] = torch.where(tab.tr_thr[rows] < 1.5, tab.tr_thr[rows] + 0.02 * torch.sign(0.5 - tab.tr_thr[rows]),
                                       tab.tr_thr[rows])
    elif how == 'sigma':                      # Gaussian view noise x 1.02
        c = next(c for c in tab.obs_cols if c['kind'] == 'float')
        c['sigma'] = c['sigma'] * 1.02
    elif how == 'start':                      # start mass x 1.2 on the first half of the states
        p0 = world.start * np.where(np.arange(world.N) < world.N // 2, 1.2, 1.0)
        c = np.cumsum(p0 / p0.sum())
        c[-1] = 1.0
        tab.start_cdf = torch.tensor(c, dtype=torch.float64, device=DEV)
    elif how == 'categorical':                # bell rows mixed 5% toward uniform
        c = next(c for c in tab.obs_cols if c['kind'] == 'onehot')
        Pb = world.channels['bell'].P
        c['thr'] = torch.tensor(gs._thresholds(0.95 * Pb + 0.05 / Pb.shape[1]), dtype=torch.float64, device=DEV)
    return src


WALK_MARGINAL = pytest.mark.xfail(strict=True, reason='measured p = 0.178 at 10^6 steps (20 November 2026): '
                                   'the per-step marginal does not see forward 0.60 -> 0.57 in the rooms')

START_MARGINAL = pytest.mark.xfail(strict=True, reason='measured p = 9.3e-4 at 10^6 steps (20 November 2026): '
                                   'the marginal test misses start mass x 1.2 on half the rooms states')


@pytest.mark.parametrize('how, name, key', [('walk', 'rooms', 'action|state'),
                                            pytest.param('walk', 'rooms', 'marginal', marks=WALK_MARGINAL),
                                            pytest.param('start', 'rooms', 'marginal', marks=START_MARGINAL),
                                            ('start', 'rooms', 'start'), ('successor', 'rooms', None), ('slip', 'toy_slip', 'next|state,action'),
                                            ('sigma', 'toy_slip', 'view:var'), ('categorical', 'toy_slip', 'bell|state')])
def test_perturbed_tables_fail(how, name, key):
    """Known negatives: each perturbation is detected at n = 10^6 steps."""
    world, pol = get_world(name)
    src = _perturbed_source(world, pol, how)
    st, ac, ob, at, lb = [], [], [], [], []
    for b in range(NB):
        obs, act, lab = src.get(b, 'cpu')
        st.append(src.states[:, b % src.G].cpu().numpy().reshape(-1, T + 1))
        ac.append(src.actions[:, b % src.G].cpu().numpy().reshape(-1, T))
        V = src.tab.lay.obs[0].width if src.tab.lay.obs[0].kind == 'u8' else 0
        o = obs.cpu().numpy()[..., V:]
        ob.append(o.reshape(S * B, T + 1, o.shape[-1]))
        at.append(act.cpu().numpy().reshape(S * B, T, act.shape[-1])); lb.append(lab.cpu().numpy().reshape(-1, T))
    st, ac = np.concatenate(st), np.concatenate(ac)
    probs = gs.policy_probs(world, pol)
    if how == 'successor':
        with pytest.raises(AssertionError, match='deterministic step wrong'):
            path_tests(world, probs, st, ac)
        return
    res = path_tests(world, probs, st, ac)
    if key in ('view:var', 'bell|state'):
        res.update(column_tests(world, src.tab.lay, dict(states=st, actions=ac, obs=np.concatenate(ob),
                                                         act=np.concatenate(at), label=np.concatenate(lb))))
    print(how, name, key, res[key])
    assert res[key] < ALPHA


# ---------------------------------------------------------------- 1. encoding against the CPU sampler
@pytest.mark.parametrize('name', ['rooms', 'lagged_refractory', 'contrast', 'hex_arena', 'senses_odour',
                                  'arena_hd_noise', 'graded_lag'])
def test_encoding_equals_cpu_sampler_on_its_paths(name):
    world, pol = get_world(name)
    nets = [('w', 3), ('w', 7)]
    gpu = gs.GpuSource({'w': world}, nets, B, T, DEV, cpu_paths=True, workers=0, chunk=4)
    cpu = OnlineSource({'w': world}, nets, B, T, workers=0)
    lay = gpu.tab.lay
    free_obs = np.concatenate([np.full(c.width, c.kind == 'u8' or (c.kind == 'float' and world.channels[c.name].sigma == 0)
                                       or (c.kind == 'onehot' and gs._onehot_free(world.channels[c.name].P)))
                               for c in lay.obs])
    free_act = np.concatenate([np.full(c.width, (c.kind == 'bit' and gs._onehot_free(world.action_channels['speed'].C))
                                       or (c.kind == 'hd_block' and gs._onehot_free(world.channels['hd'].P))
                                       or (c.kind == 'float' and world.channels['hd'].sigma == 0)
                                       or (c.kind == 'onehot' and gs._onehot_free(world.action_channels[c.name].C)))
                               for c in lay.act])
    for b in (0, 1, 5):
        go, ga, gl = gpu.get(b, 'cpu')
        co, ca, cl = cpu.get(b, 'cpu')
        assert np.array_equal(go.cpu().numpy()[..., free_obs], co.cpu().numpy()[..., free_obs])
        assert np.array_equal(ga.cpu().numpy()[..., free_act], ca.cpu().numpy()[..., free_act])
        assert np.array_equal(gl.cpu().numpy(), cl.cpu().numpy())
        assert np.array_equal(gpu.last_cues, cpu.last_cues)
    assert free_obs.any() and free_act.any()
    cpu.close()
    gpu.close()


# ---------------------------------------------------------------- 4. policies
def test_rodent_paths_are_the_cpu_samplers():
    from project7_retention import rodent
    world, _ = get_world('rooms')
    nets = [('w', 2), ('w', 9)]
    src = gs.GpuSource({'w': world}, nets, B, T, DEV, policies={'w': 'rodent'}, workers=0, chunk=2)
    for b in (0, 1, 2):
        src.get(b, 'cpu')
        for i, (_, s) in enumerate(nets):
            st, ac = rodent.policy_paths(world, B, T, (bridge.ONLINE_STREAM, s, b), 'rodent')
            assert np.array_equal(src.states[i, b % 2].cpu().numpy(), st)
            assert np.array_equal(src.actions[i, b % 2].cpu().numpy(), ac)


def test_common_random_numbers_and_resume():
    """Networks with the same seed see the same paths; a batch is a function of (seed, b, chunk)."""
    world, pol = get_world('rooms')
    nets = [('w', 4), ('w', 4), ('w', 5)]
    a = gs.GpuSource({'w': world}, nets, B, T, DEV, workers=0)
    a.get(0, 'cpu')
    o1, _, _ = a.get(37, 'cpu')
    assert np.array_equal(a.states[0, 37 % 16].cpu().numpy(), a.states[1, 37 % 16].cpu().numpy())
    assert not np.array_equal(a.states[0, 37 % 16].cpu().numpy(), a.states[2, 37 % 16].cpu().numpy())
    b = gs.GpuSource({'w': world}, nets, B, T, DEV, workers=0)
    o2, _, _ = b.get(37, 'cpu')
    assert torch.equal(o1, o2)


def test_mixed_worlds_in_one_ensemble():
    """Several worlds of one input shape in one source: each network's paths stay in its world."""
    w1, _ = entry('M7', 'contrast_corrected_c5')
    w2, _ = entry('M7', 'rooms_translation')
    src = gs.GpuSource({'a': w1, 'b': w2}, [('a', 0), ('b', 0), ('a', 1)], B, T, DEV, workers=0)
    src.get(0, 'cpu')
    st = src.states[:, 0]
    o = src.tab.offset
    assert (st[0] < w1.N).all() and (st[2] < w1.N).all()
    assert ((st[1] >= o[1]) & (st[1] < o[1] + w2.N)).all()


# ---------------------------------------------------------------- 5. staged head direction
def test_staged_hd_noise_follows_the_schedule():
    world, _ = entry('L4', 'l4_arena_s4_hd_staged')
    sched = bridge.training_blocks(f'{P}L4.json', ['l4_arena_s4_hd_staged'])['l4_arena_s4_hd_staged']['hd_sigma_schedule']
    src = gs.GpuSource({'w': world}, [('w', s) for s in range(S)], B, T, DEV, schedules={'w': sched}, workers=0)
    lay = src.tab.lay
    j = sum(c.width for c in lay.act[:[c.name for c in lay.act].index('hd')])
    for b in (1, 40_000, 79_999, 80_000):
        _, act, _ = src.get(b, 'cpu')
        st = src.states[:, b % src.G, :, :T].cpu().numpy()
        x = act.cpu().numpy()[..., j:j + 2] - world.channels['hd'].mean()[st]
        sig = gs.hd_sigma_at(sched, b)
        if sig == 0:
            assert np.abs(x).max() < 1e-6
        else:
            ps = gauss_ps(x.reshape(-1, T, 2), sig)
            assert min(ps.values()) > ALPHA, (b, sig, ps)
