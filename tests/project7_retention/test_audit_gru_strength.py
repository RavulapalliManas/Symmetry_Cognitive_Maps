"""Known-answer tests of audit/gru_strength.py (written before any GRU network is scored)."""
import glob
import math

import numpy as np
import pytest

from project7_retention.analysis.audit import gru_strength as gs
from project7_retention.analysis.audit import timing as tm
from project7_retention.analysis.audit import timing_floor as tf

DELAY = {w: d for w, d in zip(gs.WORLDS, (16.8, 17.3, 20.9, 24.6, 35.7, 0.0, 12.6, 21.3))}


def rows(monkey, effect, cell_shift=0.0, n_above=5, seed=0):
    monkey.setattr(tm, 'predictors', lambda: {w: dict(delay=d) for w, d in DELAY.items()})
    rng = np.random.default_rng(seed)
    out = {'gru': [], 'tanh': []}
    for cell in ('gru', 'tanh'):
        for w in gs.WORLDS:
            x = math.log2(1 + DELAY[w])
            for s in gs.SEEDS:
                y = -2.0 - 0.1 * x + ((cell_shift + effect * x) if cell == 'gru' else 0.0) + rng.normal(0, 0.02)
                ab = s - 20 < n_above
                real = dict(S=10 ** y, L=10 ** (y - 0.5) if ab else 10 ** (y + 0.5), S_star=10 ** y if ab else 10 ** (y + 0.5),
                            below_limit=not ab)
                planted = {str(k): dict(S_star=k * 10 ** (-0.05 * x)) for k in tf.STRENGTHS}
                out[cell].append(dict(world=w, seed=s, real=real, planted=planted))
    return out['gru'], out['tanh']


def test_interaction_is_recovered(monkeypatch):
    g, t = rows(monkeypatch, 0.2)
    r = gs.primary(g, t)
    assert r['n_worlds'] == 8 and abs(r['slope'] - 0.2) < 0.02 and r['ci95'][0] > 0
    g, t = rows(monkeypatch, 0.0, cell_shift=0.3)
    r = gs.primary(g, t)
    assert abs(r['slope']) < 0.03 and r['ci95'][0] < 0 < r['ci95'][1] and r['verdict'].startswith('counts against')


def test_too_few_above_limit_networks_is_not_computable(monkeypatch):
    g, t = rows(monkeypatch, 0.2, n_above=1)
    assert gs.primary(g, t)['verdict'].startswith('not computable')


def test_planted_bias_reads_the_slope_at_the_matched_strength(monkeypatch):
    g, _ = rows(monkeypatch, 0.0)
    pb = gs.planted_bias(g)
    assert all(abs(b - (-0.05)) < 1e-9 for b in pb['slopes']) and abs(pb['bias'] - (-0.05)) < 1e-9


def test_loader_builds_the_gru_cell_and_keeps_the_tanh_path():
    from project7_retention.analysis.audit import repchange as rc
    gru = sorted(glob.glob('/home/manasvenkatasairavulapalli/symm/results/project7/gpu_mirror_61781410/runs/T_gru_control/Y3/867d6c22f894676c/seed_20'))
    tanh = '/home/manasvenkatasairavulapalli/symm/results/project7/gpu_mirror_61665755/runs/Y3/054a9afd6f04de86/seed_20'
    if not gru:
        pytest.skip('GRU runs not on this host')
    core, sd, cfg = gs.load_core_any(gru[0], 0)
    assert cfg['cell'] == 'layernorm_gru' and any(k.startswith('rnn.cell.gate_') for k in sd)
    _, sd_t, _ = gs.load_core_any(tanh, 0)
    _, sd_o, _ = rc.load_core(tanh, 0)
    assert all(np.array_equal(sd_t[k].numpy(), sd_o[k].numpy()) for k in sd_o)
    for k in ('rnn.cell.weight_ih', 'rnn.cell.weight_hh', 'rnn.cell.bias'):      # registered: same init as the tanh seed
        assert np.array_equal(sd[k].numpy(), sd_o[k].numpy()), k
