"""Known-answer tests of pomdp/y3_variants.py (written before any variant world was measured)."""
import json
from pathlib import Path

import numpy as np

from project7_retention.pomdp import y3_variants as yv

PRED = Path(__file__).resolve().parents[2] / 'project7_retention' / 'predictions' / 'Y3.json'
TAGS = {'wall': 'y3_wall_n1_r1', 'odour': 'y3_odour_n1_r1'}


def params(tag):
    p = dict(json.load(open(PRED))['entries'][tag]['document']['params'])
    p.pop('family')
    return p


def cue(w, sense):
    return np.asarray(w.channels[sense].mean()).reshape(w.N, -1)


def discriminating(w, sense):
    """(N,) bool: the state's cue emission differs from some state of its quarter-turn class."""
    E, base = cue(w, sense), np.asarray(w.latents['quarter_turn'].base)
    out = np.zeros(w.N, bool)
    for b in np.unique(base):
        idx = np.flatnonzero(base == b)
        diff = np.abs(E[idx][:, None, :] - E[idx][None, :, :]).max(-1) > 1e-12
        out[idx] = diff.any(1)
    return out


def test_original_rebuilds_the_y3_worlds_exactly():
    for sense, tag in TAGS.items():
        doc = json.load(open(PRED))['entries'][tag]['document']
        assert yv.make_y3_variant('original', **params(tag)).spec_hash() == doc['spec_hash']


def test_variants_change_only_what_the_cue_emits_at_the_same_states():
    for sense, tag in TAGS.items():
        o, c, i = (yv.make_y3_variant(v, **params(tag)) for v in ('original', 'C', 'I'))
        assert o.N == c.N or sense == 'odour'
        d_o, d_c, d_i = discriminating(o, sense), discriminating(c, sense), discriminating(i, sense)
        if sense == 'wall':
            assert np.array_equal(d_o, d_c) and np.array_equal(d_o, d_i) and d_o.any()
        else:                                      # lifted state sets differ; compare the cells where it happens
            cells = lambda w, d: {tuple(x) for x in w.pose[d][:, :2]}      # noqa: E731
            assert cells(o, d_o) == cells(c, d_c) == cells(i, d_i)
        for name in o.channels:
            if name != sense:
                assert name in c.channels and name in i.channels


def test_C_pairs_opposite_copies_and_I_separates_all_four():
    for sense, tag in TAGS.items():
        c, i = yv.make_y3_variant('C', **params(tag)), yv.make_y3_variant('I', **params(tag))
        assert c.latents['quarter_parity'].values == ('even', 'odd')
        Ec, lab, base = cue(c, sense), np.asarray(c.latents['quarter_turn'].label), np.asarray(c.latents['quarter_turn'].base)
        n_pairs = n_diff_odd = 0
        for b in np.unique(base):
            idx = np.flatnonzero(base == b)
            for x in idx:
                for y in idx:
                    if (lab[x] - lab[y]) % 4 == 2:
                        n_pairs += 1
                        assert np.abs(Ec[x] - Ec[y]).max() < 1e-12
                    if (lab[x] - lab[y]) % 2 == 1 and np.abs(Ec[x] - Ec[y]).max() > 1e-12:
                        n_diff_odd += 1
        assert n_pairs > 0 and n_diff_odd > 0
        Ei, labi, basei = cue(i, sense), np.asarray(i.latents['quarter_turn'].label), np.asarray(i.latents['quarter_turn'].base)
        d = discriminating(i, sense)
        for b in np.unique(basei[d]):
            idx = np.flatnonzero(basei == b)
            rows = {tuple(np.round(Ei[x], 12)) for x in idx}
            assert len(rows) == len(idx)            # every copy emits differently where the cue is
