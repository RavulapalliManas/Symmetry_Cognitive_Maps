"""Planted tests of project7_retention/analysis/geometry_followup/texture_fields.py (ledger section 43).

Planted autocorrelation lengths at fixed geometry: a Gaussian random field with Gaussian smoothing sigma over an
18 x 18 grid has autocorrelation exp(-r^2 / (4 sigma^2)), so its 1/e length is 2 sigma. The measure must recover that
length and its order. Null: rate maps whose field size does not depend on the planted length must give no
positive area-against-length reading; maps whose field size follows the length must give one.
"""
import zlib

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from project7_retention.analysis.geometry_followup import measures as ms
from project7_retention.analysis.geometry_followup import texture_fields as tf

SIDE, D = 18, 60


def planted_views(sigma, seed=0, headings=4):
    """(N, D) views on an SIDE x SIDE grid x headings: D independent smoothed Gaussian fields (periodic wrap so the
    correlation is stationary), the same field for every heading. Returns V, xy, hd in the order of
    pose = (col, row, heading)."""
    rng = np.random.default_rng(seed)
    F = np.stack([gaussian_filter(rng.standard_normal((SIDE, SIDE)), sigma, mode='wrap') for _ in range(D)], -1)
    cols, rows, hds = np.meshgrid(np.arange(SIDE), np.arange(SIDE), np.arange(headings), indexing='ij')
    xy = np.stack([cols.ravel() + 1, rows.ravel() + 1], -1)
    return F[rows.ravel(), cols.ravel()], xy, hds.ravel()


@pytest.mark.parametrize('sigma', [1.0, 1.5, 2.0])
def test_static_length_recovers_planted_length(sigma):
    V, xy, hd = planted_views(sigma)
    got = tf.static_autocorr_length(V, xy, hd)['length_cells']
    assert abs(got - 2 * sigma) < 0.3 * 2 * sigma, (got, 2 * sigma)


def test_static_length_orders_planted_lengths():
    got = [tf.static_autocorr_length(*planted_views(s))['length_cells'] for s in (1.0, 1.5, 2.0, 2.5)]
    assert all(b > a for a, b in zip(got, got[1:])), got


def test_white_field_has_length_below_one_bin():
    """No spatial structure: the first bin already falls below 1/e, the length is the first bin (0 or 1), not a long length."""
    V, xy, hd = planted_views(0.01)
    assert tf.static_autocorr_length(V, xy, hd)['length_cells'] <= 1.0


def test_static_equals_path_code_on_all_pairs():
    """measures.autocorr_length on 'paths' that are all ordered pairs of states gives the static length (the two
    functions share one definition; every state appears equally often so mu and var agree)."""
    V, xy, hd = planted_views(1.5)
    N = len(V)
    i, j = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
    i, j = i.ravel(), j.ravel()
    Vp = np.stack([V[i], V[j]], 1).astype(np.float32)
    got = ms.autocorr_length(Vp, np.stack([xy[i], xy[j]], 1), np.stack([hd[i], hd[j]], 1), lags=[1], r_max=60)
    ref = tf.static_autocorr_length(V, xy, hd)
    assert got['length_cells'] == pytest.approx(ref['length_cells'], abs=1e-3)


def test_path_length_orders_planted_lengths():
    """A random walk on the grid: the G4 measure orders the planted lengths."""
    rng = np.random.default_rng(1)
    out = []
    for s in (1.0, 2.0, 3.0):
        V, xy, hd = planted_views(s, seed=2)
        idx = lambda c, r, h: ((c - 1) * SIDE + (r - 1)) * 4 + h
        P, T = 200, 200
        st = np.empty((P, T), int)
        for p in range(P):
            c, r, h = rng.integers(1, SIDE + 1), rng.integers(1, SIDE + 1), rng.integers(0, 4)
            for t in range(T):
                st[p, t] = idx(c, r, h)
                h = (h + rng.integers(-1, 2)) % 4
                dc, dr = ((1, 0), (0, 1), (-1, 0), (0, -1))[h]
                c, r = min(max(c + dc, 1), SIDE), min(max(r + dr, 1), SIDE)
        out.append(ms.autocorr_length(V[st].astype(np.float32), xy[st], hd[st])['length_cells'])
    assert out[0] < out[1] < out[2], out


def test_void_rule():
    assert tf.void_rule(dict(a=10.0, b=10.5, c=10.2, d=10.9))['void']                 # spread 0.09
    assert not tf.void_rule(dict(a=10.0, b=11.5, c=10.2, d=10.9))['void']              # spread 0.15
    assert not tf.void_rule(dict(a=10.0, b=11.0))['void']                              # exactly 10% is not below 10%
    assert tf.void_rule(dict(a=10.0, b=float('nan'), c=float('nan')))['void']          # one defined length
    d = tf.void_rule(dict(a=5.0, b=20.0))
    assert d['arm_max'] == 'b' and d['arm_min'] == 'a' and d['spread'] == pytest.approx(3.0)


def test_parse_tag():
    assert tf.parse_tag('n1_arena_s4_natural_rodent') == ('arena_full', 'natural', 'rodent')
    assert tf.parse_tag('n1b_arena_s4_const_random_cells') == ('arena_const', 'random_cells', 'random_walk')
    assert tf.parse_tag('n1_rooms_white') == ('rooms', 'white', 'random_walk')
    with pytest.raises(ValueError):
        tf.parse_tag('n1_rooms_plain_extra')


def test_first_crossing():
    assert tf.first_crossing([0, 1, 2], [1.0, 0.5, 0.2]) == pytest.approx(1 + (0.5 - 1 / np.e) / (0.5 - 0.2))
    assert np.isnan(tf.first_crossing([0, 1], [1.0, 0.9]))


# ------------------------------------------------------------------ area against length
def planted_area_rows(map_sigma_of_length, lengths, seeds, n_units=60, size=24):
    """Rate maps of n_units units; field size set by map_sigma_of_length(length). Positive maps (exp of smoothed
    noise); field area measured by geometry_g3.field_measures (the G4 measure) at uniform occupancy."""
    from project7_retention.analysis import geometry_g3 as g3
    area = {}
    for arm, L in lengths.items():
        for s in seeds:
            rng = np.random.default_rng([s, zlib.crc32(arm.encode())])
            sg = map_sigma_of_length(L)
            z = np.stack([gaussian_filter(rng.standard_normal((size, size)), sg, mode='wrap') for _ in range(n_units)])
            maps = np.exp(1.5 * z / z.std(axis=(1, 2), keepdims=True))
            area[(arm, s)] = g3.field_measures(maps, np.ones((size, size)))['median_field_area']
    return area


LENGTHS = dict(plain=4.0, random_cells=6.0, white=8.0, natural=11.0)


def test_planted_dependence_gives_positive_reading():
    seeds = list(range(20, 25))
    area = planted_area_rows(lambda L: 0.5 * L, LENGTHS, seeds)
    r = tf.rho_by_seed(area, LENGTHS, seeds)
    assert r['seed_interval']['lo'] > 0, r
    assert r['arm_means']['rho'] >= 0.8, r


def test_null_no_dependence_gives_no_positive_reading():
    """Field size fixed while the planted length varies: the seed interval must not lie above 0 in more than 3 of 20
    replicates (a 95% interval gives about 1 in 40 on the positive side)."""
    positive = 0
    for rep in range(20):
        seeds = [100 * rep + k for k in range(5)]
        area = planted_area_rows(lambda L: 2.0, LENGTHS, seeds, n_units=40)
        r = tf.rho_by_seed(area, LENGTHS, seeds)
        positive += int(r['seed_interval']['lo'] > 0)
    assert positive <= 3, positive


def test_rho_by_seed_exact_values():
    length = dict(a=1.0, b=2.0, c=3.0, d=4.0)
    area = {(arm, s): 10.0 * length[arm] + s for arm in length for s in (0, 1)}
    r = tf.rho_by_seed(area, length, [0, 1])
    assert r['per_seed'] == [1.0, 1.0]
    assert r['arm_means']['rho'] == 1.0 and r['arm_means']['p'] == pytest.approx(1 / 24)
    rev = {(arm, s): -length[arm] for arm in length for s in (0, 1)}
    assert tf.rho_by_seed(rev, length, [0, 1])['per_seed'] == [-1.0, -1.0]


def test_view_properties_counts_distinct_views():
    V = np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    p = tf.view_properties(V)
    assert p['n_distinct_mean_views'] == 3 and p['n_states'] == 4
    assert p['mean_level'] == pytest.approx(0.625)


def _fake_run(tmp_path, area_of):
    """A fake out-dir: lengths.json, frozen.json and parts for 6 families x 4 arms x 5 seeds x 2 steps, with
    field area area_of(family_index, arm_length, step, seed) and constant field count and tuned-unit count."""
    import json
    arms = tf.ARMS
    rows, fams, parts = [], {}, []
    lens_by = {'rooms': 10.0, 'arena_full': 4.0, 'arena_const': 4.0}
    for gi, g in enumerate(tf.GEOMS):
        for pi, pol in enumerate(tf.POLICIES):
            lens = {a: lens_by[g] * (1 + 0.5 * k) if not (pi == 0 and g == 'rooms') else lens_by[g] * (1 + 0.01 * k)
                    for k, a in enumerate(arms)}
            fams[f'{g}__{pol}'] = dict(tf.void_rule(lens), lengths=lens)
            for a in arms:
                prop = dict(contrast_between_states=lens[a] / 50, view_variance=1.0, mean_level=0.4, n_distinct_mean_views=300,
                            realised_distinct_fraction=1.0, realised_minus_mean_sd=0.0)
                blk = dict(length_cells=lens[a])
                rows.append(dict(tag=f'{g}_{a}_{pol}', geometry=g, arm=a, policy=pol, mean_view_policy_paths=blk,
                                 realised_view_policy_paths=blk, static_mean_map=blk, static_one_draw_map=blk, properties=prop))
                for seed in range(20, 25):
                    for step in ('0', 'final'):
                        parts.append(dict(id=f'{g}_{a}_{pol}_{seed}_{step}', geometry=g, arm=a, policy=pol, seed=seed, step=step,
                                          fields=dict(median_field_area=area_of(gi * 2 + pi, lens[a], step, seed),
                                                      mean_fields=2.0, n_tuned=100)))
    (tmp_path / 'parts').mkdir()
    (tmp_path / 'lengths.json').write_text(json.dumps(dict(n_conditions=len(rows), rows=rows)))
    (tmp_path / 'frozen.json').write_text(json.dumps(dict(families=fams)))
    for i, p in enumerate(parts):
        (tmp_path / 'parts' / f'{i}.json').write_text(json.dumps(p))
    return fams


def test_aggregate_reads_planted_dependence_and_void(tmp_path):
    import argparse
    import json
    rng = np.random.default_rng(0)
    fams = _fake_run(tmp_path, lambda f, L, step, seed: (3.0 * L if step == 'final' else 10.0) + rng.normal(0, 0.5))
    tf.job_aggregate(argparse.Namespace(out=str(tmp_path)))
    r = json.loads((tmp_path / 'summary.json').read_text())
    assert r['n_parts'] == 240 and r['n_errors'] == 0
    for key, d in fams.items():
        f = r['families'][key]
        if d['void']:
            assert f['reading'].startswith('void')                       # rooms, random_walk: lengths within 3%
        else:
            assert f['reading'] == 'follows scene correlation', (key, f['reading'])
            assert f['area_against_length']['primary']['0']['seed_interval']['mean'] < 1.0   # step 0 is flat
            assert f['trained_minus_step0']['natural']['median_field_area']['n'] == 5
    assert r['families']['rooms__random_walk']['void'] and not r['families']['arena_full__rodent']['void']


def test_aggregate_reads_equal_areas_as_arena_size(tmp_path):
    import argparse
    import json
    rng = np.random.default_rng(1)
    _fake_run(tmp_path, lambda f, L, step, seed: 40.0 + rng.normal(0, 3.0))
    tf.job_aggregate(argparse.Namespace(out=str(tmp_path)))
    r = json.loads((tmp_path / 'summary.json').read_text())
    reads = {k: v['reading'] for k, v in r['families'].items() if not v['void']}
    # three arm contrasts per family make 'mixed' possible under noise; a null must never read as scene correlation
    assert reads and not any(v == 'follows scene correlation' for v in reads.values()), reads
    assert sum(v.startswith('follows arena size') for v in reads.values()) >= len(reads) / 2, reads
