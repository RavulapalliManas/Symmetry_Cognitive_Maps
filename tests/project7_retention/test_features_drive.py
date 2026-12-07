"""Known answers for analysis/features/drive.py and unimodal.py (section 40, workstream F, planted checks): run before any
trained network is scored. Uses the real held-out paths and emission tables of y3_odour_n1_r1 and synthetic units.

Units (one fake network): 0 to 3 driven by the odour reading only (leaky filter, different leaks); 4 to 7 by position only
(Gaussian fields); 8 to 11 by both; 12 to 15 by nothing (noise); 16 to 19 by the reading with a sign that depends on the
heading (state-dependent effect: the linear drive may miss it, the resampling drive must not)."""
from __future__ import annotations

import types

import numpy as np
import pytest

from project7_retention.analysis.features import common as C
from project7_retention.analysis.features import drive as D
from project7_retention.training import bridge

CFG = dict(world='y3_odour_n1_r1', k=5, seed=0, hidden=20, policy='random_walk',
           world_params=dict(family='arena', symmetry='s4', hd='const', hd_noise=0.0, vision_sigma=0.0, seed=0, odour_pattern='patch',
                             odour_confusion=0.1, odour_p_sniff=0.6, odour_target=True),
           spec_hash='90db1356')
LEAK = (0.0, 0.5, 0.7, 0.8)


def _world():
    p = dict(CFG['world_params'])
    from project7_retention.pomdp import layouts
    return layouts.make(p.pop('family'), **p)


class Fake:
    """Synthetic network: hidden state a fixed function of the odour reading (input column 147), the state and noise."""

    def __init__(self, I):
        import torch
        self.I = I
        self.rnn = types.SimpleNamespace(cell=types.SimpleNamespace(hidden_size=20), hidden_init_sigma=0.0)
        self.torch = torch
        self.rng = np.random.default_rng(7)
        self.noise = self.rng.standard_normal((I.n, I.T, 20)).astype(np.float32)
        self.pos = I.w.pose[:, :2].astype(float)
        self.centre = self.rng.uniform(3, 16, (4, 2))
        self.hd = I.w.pose[:, 2]

    def state_dict(self):
        return {}

    def _forward_main_trajectory(self, obs, act, state=None):
        m, T = obs.shape[0], obs.shape[1]
        lo = self._lo
        r = obs[:, :, 147].numpy().astype(float)
        out = np.zeros((m, T, 20))
        st = self.I.st[lo:lo + m, :T]
        for u, a in enumerate(LEAK):
            h = np.zeros(m)
            for t in range(T):
                h = a * h + r[:, t]
                out[:, t, u] = h
                out[:, t, 16 + u] = h * np.where(self.hd[st[:, t]] < 2, 1.0, -1.0)
        xy = self.pos[st]
        for j in range(4):
            g = np.exp(-((xy - self.centre[j]) ** 2).sum(-1) / 8.0)
            out[:, :, 4 + j] = g
            out[:, :, 8 + j] = g + 0.5 * out[:, :, 3]
        out[:, :, 12:16] = 0.0
        out += 0.02 * self.noise[lo:lo + m, :T]
        out[:, :, 12:16] += self.noise[lo:lo + m, :T, 12:16]
        return self.torch.from_numpy(out.astype(np.float32))


@pytest.fixture(scope='module')
def fit(request):
    w = _world()
    cfg = dict(CFG, layout=bridge.layout(w).describe())
    I = C.Inputs(cfg, w, 400, 200)
    core = Fake(I)

    def hidden(channel=None, **kw):
        out = []
        for lo, b in I.batches():
            core._lo = lo
            x, act = I.encode(lo, b)
            if channel:
                x2, _ = I.encode(lo, b, seed=I.bridge.HELDOUT_STREAM + C.RESAMPLE_OFFSET)
                x[..., I.slices[channel]] = x2[..., I.slices[channel]]
            out.append(core._forward_main_trajectory(_t(x[:, :I.T]), _t(act)).numpy()[:, :I.read])
        return np.concatenate(out)
    H = hidden()
    st = I.st[:, :I.read]
    dr = D.Drive(H, st, w.pose, I.n)
    e = np.concatenate([I.residual('odour', I.encode(lo, b)[0][:, :I.read], I.st[lo:lo + C.BATCH, :I.read]) for lo, b in I.batches()])[..., :-1]
    raw = np.concatenate([I.encode(lo, b)[0][:, :I.read, I.slices['odour']] for lo, b in I.batches()])[..., :-1]
    res = dr.drive(e.astype(np.float32), raw, 20, seed=0)
    return dict(I=I, w=w, H=H, dr=dr, e=e, res=res, hidden=hidden)


def _t(x):
    import torch
    return torch.from_numpy(x)


def labels(res):
    ch = (res['raw_all'] > res['thr']) & (res['unit_all'] > D.MIN_DRIVE)
    s = res['unique_state'] > D.MIN_STATE
    return ch, s


def test_labels(fit):
    ch, s = labels(fit['res'])
    assert ch[:4].all() and not s[:4].any(), (ch[:4], fit['res']['unique_state'][:4])
    assert not ch[4:8].any() and s[4:8].all(), (fit['res']['unit_all'][4:8], fit['res']['unique_state'][4:8])
    assert ch[8:12].all() and s[8:12].all()
    assert not ch[12:16].any() and not s[12:16].any()


def test_position_only_reads_zero(fit):
    assert np.abs(fit['res']['unit_all'][4:8]).max() < 0.001
    assert np.abs(fit['res']['unit_all'][12:16]).max() < 0.001


def test_drive_matches_analytic_share(fit):
    """Leaky filter of the reading: Var of its noise part = sum_l a^(2l) E[Var(r | s)], l = 0 .. T - 1 (geometric)."""
    P = fit['w'].channels['odour'].P
    I, H = fit['I'], fit['H']
    occ = np.bincount(I.st[:, :I.read].ravel(), minlength=I.w.N) / (I.n * I.read)
    ev = float((occ * P[:, 0] * (1 - P[:, 0])).sum())
    for u, a in enumerate(LEAK):
        want = ev / (1 - a ** 2) / H[:, D.T_MIN:, u].var()
        assert abs(fit['res']['unit_all'][u] - want) < 0.15 * want, (u, fit['res']['unit_all'][u], want)


def test_resampling_matches_and_catches_state_dependent(fit):
    H, hid = fit['H'], fit['hidden']
    Hr = hid('odour')
    dd = Hr[:, D.T_MIN:] - H[:, D.T_MIN:]
    ex = 0.5 * (dd ** 2).mean((0, 1)) / H[:, D.T_MIN:].reshape(-1, 20).var(0)
    P = fit['w'].channels['odour'].P
    I = fit['I']
    occ = np.bincount(I.st[:, :I.read].ravel(), minlength=I.w.N) / (I.n * I.read)
    ev = float((occ * P[:, 0] * (1 - P[:, 0])).sum())
    for u, a in enumerate(LEAK):
        want = ev / (1 - a ** 2) / H[:, D.T_MIN:, u].var()
        assert abs(ex[u] - want) < 0.1 * want
    assert np.abs(ex[4:8]).max() < 1e-6
    assert np.abs(ex[12:16]).max() < 1e-6
    # unit 16 has the same reading with a heading-dependent sign: full resampling share, small linear drive
    assert ex[16:20].min() > 0.5 * ex[:4].min()
    # (the fake network is deterministic given the inputs and the fixed noise, so ex[12:16] is exactly 0)


def test_deterministic_channel_not_identifiable(fit):
    idn = fit['I'].identifiability()
    assert not idn['vision']['identifiable'] and idn['vision']['reason']
    assert idn['odour']['identifiable'] and idn['odour']['noise_share'] > 0.1
    e = np.concatenate([fit['I'].residual('vision', fit['I'].encode(lo, b)[0], fit['I'].st[lo:lo + C.BATCH]) for lo, b in fit['I'].batches()][:1])
    assert np.abs(e).max() < 1e-6


def test_within_state_shuffle_keeps_state(fit):
    s = fit['dr'].st.ravel()
    e = np.stack([s.reshape(fit['dr'].st.shape).astype(np.float32)], -1)
    sh = fit['dr'].shuffled(e, np.random.default_rng(0))
    assert (sh[..., 0] == s.reshape(fit['dr'].st.shape)).all()


def test_statistics():
    r = C.paired_test(np.array([0.3, 0.2, 0.4, 0.25, 0.35]))
    assert r['n'] == 5 and r['n_pos'] == 5 and r['p_t'] < 0.01 and r['lo'] > 0
    assert np.allclose(C.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    rng = np.random.default_rng(0)
    hit = np.mean([C.paired_test(rng.normal(0, 1, 8))['p_t'] < 0.05 for _ in range(2000)])
    assert 0.03 < hit < 0.07


def test_replacement():
    from project7_retention.analysis.features import unimodal as U
    st = np.random.default_rng(0).integers(0, 4, (12, 21))
    R = U.Replace(st, 20)
    X = np.random.default_rng(1).random((12, 21, 3)).astype(np.float32)
    A = np.random.default_rng(2).random((12, 20, 2)).astype(np.float32)
    ch = dict(a=('obs', slice(0, 1)), b=('obs', slice(1, 3)), s=('act', slice(0, 2)))
    X2, A2 = R.apply(X, A, ch, ['a', 's'], 'other')
    assert (X2[0, :, :1] == X[7, :, :1]).all() and (X2[..., 1:] == X[..., 1:]).all() and (A2[0] == A[7]).all()
    X3, A3 = R.apply(X, A, ch, ['a'], 'time')
    assert np.allclose(np.sort(X3[..., 0], 1), np.sort(X[..., 0], 1)) and not np.allclose(X3[..., 0], X[..., 0])
    # within-state permutation of a function of the state is the identity
    Xf = st[..., None].astype(np.float32).repeat(3, -1)
    X4, _ = R.apply(Xf, A, ch, ['a'], 'state')
    assert (X4 == Xf).all()
