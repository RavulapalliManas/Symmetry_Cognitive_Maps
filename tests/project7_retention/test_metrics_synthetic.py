"""X0.2: every Part 2.3 metric recovers a known answer on synthetic data.

Each test imports the existing metric from its current code path and does not change it.
Each metric gets a positive case (the effect is built into the input) and a negative case
(the effect is absent). Run with ``-s`` to print the measured values (lines start ``METRIC``).

Code paths under test
    PAA            project5_symmetry/experiments/run_hd_ablation.py::compute_PAA_gain, and
                   ::compute_PAA_gain_corrected (turn about the arena centre; owner decision 2026-11-19)
    RA             project5_symmetry/analysis/isotypic.py (RA = (P0 - P2) / sum P)
                   project5_symmetry/legacy/full_analysis_part1.py::compute_ra, and
                   ::compute_ra_corrected (binning fixed; added by owner decision, 2026-11-19)
    SCI            project5_symmetry/evaluation/metrics.py::sci
                   project5_symmetry/legacy/full_analysis_part1.py::compute_sci
    C2-Contrast    project5_symmetry/legacy/full_analysis_part1.py::compute_c2_contrast
    DTG            project5_symmetry/evaluation/metrics.py::dtg_curve over metrics.srsa
    geodesic sRSA  project5_symmetry/analysis/run_tda.py::metric_fidelity (BFS shortest paths
                   on the 4-connected arena graph; BFS equals Dijkstra on unit edge weights)
    persistence    project5_symmetry/analysis/tda.py::betti1 (ripser, Z_47, shuffle floor)
    PR             project5_symmetry/analysis/stage2_subspace.py::participation_ratio
    decoders       project5_symmetry/analysis/run_compartments.py::decode_room (room gen,
                   room seen, within-room position R^2)
                   project5_symmetry/analysis/stage2_retention.py::path_predictions, score,
                   half_lag (the retention room decoder and the half-lag)
    replay         project5_symmetry/analysis/run_replay.py::path_stats

The legacy module runs analysis code at import time (it reads ``results2/`` and creates a
directory), and run_hd_ablation imports tensorboard through training.train, so those four
functions are read from the file's syntax tree and executed alone.
The function text is the file's text; nothing is copied or edited.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
LEGACY = REPO / 'project5_symmetry' / 'legacy' / 'full_analysis_part1.py'
HD_ABLATION = REPO / 'project5_symmetry' / 'experiments' / 'run_hd_ablation.py'
RUNPOD_411B7A58 = REPO / 'project7_retention' / 'reproduction' / 'old_sources' / 'runpod_runner_411b7a58.py'

N = 18                      # arena side used by RA, SCI, C2-Contrast, DTG
UNITS = 120


@pytest.fixture(autouse=True)
def _keep_grad_mode():
    """stage2_subspace.py calls torch.set_grad_enabled(False) at import; restore the mode after every
    test so that later tests in the same session keep gradients."""
    import torch
    enabled = torch.is_grad_enabled()
    yield
    torch.set_grad_enabled(enabled)


def _report(name, **values):
    text = ' '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}'
                    for k, v in values.items())
    print(f'METRIC {name} {text}')


def _functions(path, names, **extra):
    """Execute only the named top-level functions of a module file."""
    if not path.exists():
        pytest.skip(f'{path.relative_to(REPO)} is not in this copy of the repository')
    tree = ast.parse(path.read_text())
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in keep} == set(names)
    from scipy.ndimage import rotate as ndimage_rotate
    from scipy.spatial.distance import pdist, squareform
    from scipy.stats import spearmanr
    ns = dict(np=np, pdist=pdist, squareform=squareform, spearmanr=spearmanr,
              ndimage_rotate=ndimage_rotate, **extra)
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), 'exec'), ns)
    return [ns[n] for n in names]


def _legacy(*names):
    return _functions(LEGACY, names)


# --------------------------------------------------------------------------- codes
def grid(n=N):
    """(n*n, 2) positions as (col, row), 1-indexed."""
    return np.array([(c, r) for r in range(1, n + 1) for c in range(1, n + 1)], dtype=int)


def rot90(pos, n=N):
    c, r = pos[:, 0], pos[:, 1]
    return np.stack([n + 1 - r, c], axis=1)


def orbit_key(pos, order, n=N):
    """Coordinates of the smallest-index member of each position's C_order orbit."""
    def index(p):
        return (p[:, 1] - 1) * n + (p[:, 0] - 1)
    step = (lambda p: rot90(p, n)) if order == 4 else (lambda p: rot90(rot90(p, n), n))
    cur, best = pos.copy(), index(pos)
    for _ in range(order - 1):
        cur = step(cur)
        best = np.minimum(best, index(cur))
    return np.stack([best % n, best // n], axis=1).astype(float) + 1


def place_code(key, seed, units=UNITS, width=3.0, n=N):
    rng = np.random.default_rng(seed)
    centres = rng.uniform(1, n, size=(units, 2))
    d2 = ((key[:, None, :] - centres[None]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * width ** 2))


def codes(seed=0):
    pos = grid()
    return pos, {
        'disambiguated': place_code(pos.astype(float), seed),
        'c2_collapse': place_code(orbit_key(pos, 2), seed),
        'c4_collapse': place_code(orbit_key(pos, 4), seed),
        'random': np.random.default_rng(seed + 99).normal(size=(len(pos), UNITS)),
    }


# --------------------------------------------------------------------------- PAA
def _paa():
    # run_hd_ablation imports training.train, which needs tensorboard at import time; the
    # function itself needs only metrics.srsa, so it is read from the file's syntax tree.
    from project5_symmetry.evaluation.metrics import srsa
    (compute_PAA_gain,) = _functions(HD_ABLATION, ('compute_PAA_gain',), srsa=srsa)
    pos = np.array([(x, y) for x in range(1, N - 1) for y in range(1, N - 1)], dtype=float)
    inv = np.stack([pos[:, 1], N - 1 - pos[:, 0]], axis=1)      # rho^-1 of (N-1-y, x)
    return compute_PAA_gain, pos, inv


def _anisotropic_code(key, seed, units=UNITS, width_x=1.5, width_y=6.0):
    rng = np.random.default_rng(seed)
    c = rng.uniform(1, N, size=(units, 2))
    return np.exp(-((key[:, None, 0] - c[None, :, 0]) ** 2 / (2 * width_x ** 2)
                    + (key[:, None, 1] - c[None, :, 1]) ** 2 / (2 * width_y ** 2)))


def test_paa_detects_rotated_seed_of_an_anisotropic_code():
    paa, pos, inv = _paa()
    h1 = _anisotropic_code(pos, seed=1)
    rotated = paa(h1, _anisotropic_code(inv, seed=1), arena_size=N)   # seed 2 = seed 1 turned 90 deg
    aligned = paa(h1, _anisotropic_code(pos, seed=2), arena_size=N)   # independent seed, same frame
    _report('PAA_anisotropic', rotated_seed=rotated, aligned_seed=aligned, bar=0.05)
    assert rotated > 0.05            # orientations diverge: aligning by rotation helps
    assert aligned < 0.05            # no divergence: the published "PAA < 0.05" reading


@pytest.mark.xfail(strict=True, reason='X0.2 finding: PAA compares RSA matrices, and a 90-degree '
                   'turn of an isotropic place code keeps its distance matrix, so the turn is '
                   'not detected (measured 0.033 against the 0.05 bar). Not fixable by a metric: '
                   'see test_paa_isotropic_turn_is_indistinguishable_from_an_independent_seed')
def test_paa_detects_rotated_seed_of_an_isotropic_place_code():
    paa, pos, inv = _paa()
    h1 = place_code(pos, seed=1)
    rotated = paa(h1, place_code(inv, seed=1), arena_size=N)
    aligned = paa(h1, place_code(pos, seed=2), arena_size=N)
    _report('PAA_isotropic', rotated_seed=rotated, aligned_seed=aligned, bar=0.05)
    assert aligned < 0.05
    assert rotated > 0.05


def test_paa_isotropic_turn_is_indistinguishable_from_an_independent_seed():
    """Why no corrected PAA exists for this case. Two seeds share no unit correspondence, so the
    turned seed is a place code with turned centres. When the centre distribution is (nearly)
    invariant under the turn, (seed 1, turned seed 2) and (seed 1, aligned seed 2) have (nearly)
    the same joint distribution, and so does every statistic of the pair. Measured here: the two
    PAA distributions overlap. A code with an orientation (the anisotropic code) separates them."""
    paa, pos, inv = _paa()
    def draws(make):
        rot = [paa(make(pos, 100 + s), make(inv, 200 + s), arena_size=N) for s in range(20)]
        ali = [paa(make(pos, 100 + s), make(pos, 200 + s), arena_size=N) for s in range(20)]
        return np.array(rot), np.array(ali)
    iso_r, iso_a = draws(lambda k, s: place_code(k, seed=s))
    ani_r, ani_a = draws(lambda k, s: _anisotropic_code(k, seed=s))
    _report('PAA_independent_seeds', iso_rotated=float(iso_r.mean()), iso_rotated_sd=float(iso_r.std()),
            iso_aligned=float(iso_a.mean()), iso_aligned_sd=float(iso_a.std()),
            aniso_rotated=float(ani_r.mean()), aniso_aligned=float(ani_a.mean()), draws=20)
    pooled = np.sqrt((iso_r.var() + iso_a.var()) / 2)
    assert abs(iso_r.mean() - iso_a.mean()) < 2 * pooled        # isotropic: no separation
    assert ani_r.min() > 0.05 > ani_a.max()                       # anisotropic: complete separation


def test_paa_corrected_equals_original_on_its_grid_and_detects_a_turn_on_the_18_cell_arena():
    from project5_symmetry.evaluation.metrics import srsa
    (orig, corr) = _functions(HD_ABLATION, ('compute_PAA_gain', 'compute_PAA_gain_corrected'), srsa=srsa)
    paa, pos16, inv16 = _paa()
    h1, h2 = _anisotropic_code(pos16, seed=1), _anisotropic_code(inv16, seed=1)
    same = (orig(h1, h2, arena_size=N), corr(h1, h2, pos16))
    pos = np.array([(x, y) for x in range(1, N + 1) for y in range(1, N + 1)], dtype=float)
    inv = np.stack([pos[:, 1], N + 1 - pos[:, 0]], axis=1)         # turn about 9.5, inverse
    rotated = corr(_anisotropic_code(pos, seed=1), _anisotropic_code(inv, seed=1), pos)
    aligned = corr(_anisotropic_code(pos, seed=1), _anisotropic_code(pos, seed=2), pos)
    iso = corr(place_code(pos, seed=1), place_code(inv, seed=1), pos)
    _report('PAA_corrected', original_16=same[0], corrected_16=same[1], rotated_18=rotated,
            aligned_18=aligned, isotropic_rotated_18=iso, bar=0.05)
    assert same[0] == pytest.approx(same[1], abs=1e-12)
    assert rotated > 0.05 > aligned


# --------------------------------------------------------------------------- RA
def test_ra_isotypic_detects_c4_aliasing_not_disambiguated_code():
    from project5_symmetry.analysis.isotypic import isotypic_spectrum, ra_from_spectrum
    pos, c = codes()
    ra = {k: ra_from_spectrum(isotypic_spectrum(h, pos)) for k, h in c.items()}
    _report('RA_isotypic', **ra)
    assert ra['c4_collapse'] > 0.8
    assert abs(ra['disambiguated']) < 0.2
    assert abs(ra['random']) < 0.2


def test_ra_corrected_detects_c4_aliasing_not_disambiguated_code():
    (compute_ra_corrected,) = _legacy('compute_ra_corrected')
    pos, c = codes()
    ra = {k: compute_ra_corrected(h, pos.astype(float), symmetry_order=4) for k, h in c.items()}
    _report('RA_legacy_corrected', **ra)
    assert ra['c4_collapse'] > 0.8
    assert abs(ra['disambiguated']) < 0.2
    assert abs(ra['random']) < 0.2


@pytest.mark.xfail(strict=True, reason='X0.2 finding: compute_ra bins positions with '
                   '(p - min) / (max - min + 1e-8) and a floor, so on an integer grid the first two '
                   'cells share bin 0 and the last bin stays empty; the 90-degree rotation about '
                   'the array centre is then misaligned (C4-invariant code reads 0.566)')
def test_ra_legacy_detects_c4_aliasing_not_disambiguated_code():
    (compute_ra,) = _legacy('compute_ra')
    pos, c = codes()
    ra = {k: compute_ra(h, pos.astype(float), symmetry_order=4, grid_size=N) for k, h in c.items()}
    _report('RA_legacy', **ra)
    assert ra['c4_collapse'] > 0.8
    assert abs(ra['disambiguated']) < 0.2
    assert abs(ra['random']) < 0.2


def test_ra_published_code_detects_c4_aliasing_not_disambiguated_code():
    """The RA that produced the published values: runpod_runner.py at git 411b7a58 (deleted from the tree;
    a verbatim copy of the blob is in project7_retention/reproduction/old_sources/), function
    _compute_ra_from_position_hidden. It reproduces the published RA on the published networks' stored
    evaluation.pkl (0.0980 / 0.1163 / 0.2234 against 0.0981 / 0.1161 / 0.2232).
    Adapter: the function takes position means (one row per cell), positions as (col, row) and a per-unit
    EVS array, and keeps units with EVS > 0.10. The synthetic codes are already one row per cell. EVS is
    computed as evaluation.pkl computes it, evaluation/metrics.py::_spatial_evs_exact on the exact tuning
    maps of the same rows; with one row per cell every unit with any variance gets EVS = 1, so the
    filter keeps every unit."""
    from project5_symmetry.evaluation.metrics import _exact_tuning_maps, _spatial_evs_exact
    _, ra_published = _functions(RUNPOD_411B7A58, ('_as_position_grid', '_compute_ra_from_position_hidden'),
                                 EVS_THRESHOLD=0.10)
    pos, c = codes()
    ra, kept = {}, {}
    for k, h in c.items():
        maps, _ = _exact_tuning_maps(h, pos.astype(float), N)
        evs = _spatial_evs_exact(h, pos.astype(float), maps)
        ra[k], per_unit = ra_published(h, pos.astype(float), evs)
        kept[k] = int(np.isfinite(per_unit).sum())
    _report('RA_published_411b7a58', **ra, units_kept_c4=kept['c4_collapse'], units=UNITS)
    assert ra['c4_collapse'] > 0.8
    assert abs(ra['disambiguated']) < 0.2
    assert abs(ra['random']) < 0.2


def _c4_symmetrized_code(pos, seed=0):
    """C4-invariant code with every unit tuned: the mean of one place code over the 4 quarter turns.
    (The orbit-key code of codes() leaves units whose centre lies outside the canonical region untuned.)"""
    turns, cur = [], pos
    for _ in range(4):
        turns.append(place_code(cur.astype(float), seed))
        cur = rot90(cur)
    return np.mean(turns, axis=0)


def _noisy_states(code, pos, visits=20, noise=0.1, seed=31):
    """Raw states: every cell visited `visits` times, each visit = the cell's code + N(0, noise), in random order."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(np.repeat(np.arange(len(pos)), visits))
    return code[idx] + rng.normal(0, noise, (len(idx), code.shape[1])), pos[idx]


def _published_ra_on_states(hidden, positions):
    """Published RA (411b7a58) as evaluation.pkl fed it: position means, EVS from the exact tuning maps."""
    from project5_symmetry.evaluation.metrics import _exact_tuning_maps, _spatial_evs_exact
    _, ra_published = _functions(RUNPOD_411B7A58, ('_as_position_grid', '_compute_ra_from_position_hidden'),
                                 EVS_THRESHOLD=0.10)
    keys, inv = np.unique(positions, axis=0, return_inverse=True)
    means = np.zeros((len(keys), hidden.shape[1]))
    np.add.at(means, inv.ravel(), hidden)
    means /= np.bincount(inv.ravel())[:, None]
    maps, _ = _exact_tuning_maps(hidden, positions.astype(float), N)
    evs = _spatial_evs_exact(hidden, positions.astype(float), maps)
    return ra_published(means, keys.astype(float), evs)[0], means, keys, int((evs > 0.10).sum())


def test_published_and_isotypic_ra_separate_on_noisy_states():
    """Separates the two R2 versions. isotypic.rate_maps writes maps[:, row, col] = hidden.T, so given raw
    states (as run_spectrum.py passes them) each cell keeps its LAST state, not its mean. With per-visit
    noise the C4-folded code then reads far below 1, although its rate maps are exactly C4-invariant
    (known answer 1). The published code averages states per cell first and recovers the fold.
    The codes keep every unit above the EVS > 0.10 filter (as on the trained networks: 496 of 500), so
    the input is the only difference: the published value then equals isotypic RA on position means."""
    from project5_symmetry.analysis.isotypic import isotypic_spectrum, ra_from_spectrum
    pos = grid()
    c = {'c4_collapse': _c4_symmetrized_code(pos), 'disambiguated': place_code(pos.astype(float), 0)}
    out = {}
    for k in ('c4_collapse', 'disambiguated'):
        hidden, p = _noisy_states(c[k], pos)
        pub, means, keys, kept = _published_ra_on_states(hidden, p)
        raw = ra_from_spectrum(isotypic_spectrum(hidden, p))
        last = {tuple(q): i for i, q in enumerate(p)}                  # index of the last visit per cell
        rows = np.array([last[tuple(q)] for q in keys])
        out[k] = dict(units_kept=kept, published=pub, isotypic_means=ra_from_spectrum(isotypic_spectrum(means, keys)),
                      isotypic_raw=raw, isotypic_last_visit=ra_from_spectrum(isotypic_spectrum(hidden[rows], keys)))
    _report('RA_noisy_states', **{f'{k}_{m}': v for k, d in out.items() for m, v in d.items()}, visits=20, noise=0.1)
    assert out['c4_collapse']['published'] > 0.8 and abs(out['disambiguated']['published']) < 0.2
    for d in out.values():                                              # all units kept: same statistic
        assert d['units_kept'] == UNITS
        assert d['published'] == pytest.approx(d['isotypic_means'], abs=1e-9)
    # isotypic.rate_maps averages repeated visits since 2026-11-20 (it kept the LAST visit before;
    # EXPERIMENT_LEDGER.md section 25). Raw states now give the per-cell-mean value; one noisy visit
    # per cell, the old behaviour, still misses the fold.
    for d in out.values():
        assert d['isotypic_raw'] == pytest.approx(d['isotypic_means'], abs=1e-9)
    assert out['c4_collapse']['isotypic_raw'] > 0.8
    assert out['c4_collapse']['isotypic_last_visit'] < 0.8


@pytest.mark.xfail(strict=True, reason='known property, project5_symmetry/README.md: RA is a '
                   '90-degree statistic and reads about 0 for a C2-folded code')
def test_ra_detects_c2_aliasing():
    from project5_symmetry.analysis.isotypic import isotypic_spectrum, ra_from_spectrum
    pos, c = codes()
    ra = ra_from_spectrum(isotypic_spectrum(c['c2_collapse'], pos))
    _report('RA_isotypic_c2', c2_collapse=ra)
    assert ra > 0.5


# --------------------------------------------------------------------------- SCI
def c4_pairs(pos, n=N):
    """Pairs in the format of SymmetryArena.precompute_symmetry_pairs: (p, R^j p), j = 1..3."""
    out = []
    for p in map(tuple, pos):
        q = p
        for _ in range(3):
            q = (n + 1 - q[1], q[0])
            if q != p:
                out.append((p, q))
    return out


def test_sci_metrics_ratio_low_under_collapse_near_one_without():
    from project5_symmetry.evaluation.metrics import sci
    pos, c = codes()
    pairs = c4_pairs(pos)
    v = {k: sci(h, pos, pairs) for k, h in c.items()}
    _report('SCI_metrics', **v)
    assert v['c4_collapse'] < 0.05          # all symmetry partners share a state
    assert v['disambiguated'] > 0.8
    assert 0.9 < v['random'] < 1.1           # no structure: partners look like random pairs
    assert v['c4_collapse'] < v['c2_collapse'] < v['disambiguated']


def test_sci_legacy_high_under_collapse_near_zero_without():
    (compute_sci,) = _legacy('compute_sci')
    pos, c = codes()
    v = {k: compute_sci(h, pos.astype(float), symmetry_order=4) for k, h in c.items()}
    _report('SCI_legacy_order4', **v)
    assert v['c4_collapse'] > 0.9            # legacy sign: 1 - ratio, so collapse -> 1
    assert abs(v['disambiguated']) < 0.3
    assert abs(v['random']) < 0.1


# --------------------------------------------------------------------------- C2 contrast
def test_c2_contrast_negative_only_under_c2_collapse():
    (compute_c2_contrast,) = _legacy('compute_c2_contrast')
    from scipy.spatial.distance import pdist
    pos, c = codes()
    v = {k: compute_c2_contrast(h, pos.astype(float)) for k, h in c.items()}
    scale = {k: float(pdist(h - h.mean(0)).mean()) for k, h in c.items()}
    rel = {k: v[k] / scale[k] for k in c}
    _report('C2_contrast_relative', **rel)
    assert rel['c2_collapse'] < -0.3         # 180-deg partners closer than 90-deg partners
    assert abs(rel['disambiguated']) < 0.1
    assert abs(rel['random']) < 0.05
    # Known property (validate_metrics_synthetic.py): a full C4 fold also reads about 0, so
    # C2-Contrast must be read with SCI. Recorded, not asserted as a failure.
    assert abs(rel['c4_collapse']) < 0.1


# --------------------------------------------------------------------------- DTG
def _euclid_code(pos, seed=3, features=2000, bandwidth=12.0):
    rng = np.random.default_rng(seed)
    w = rng.normal(scale=1.0 / bandwidth, size=(2, features))
    b = rng.uniform(0, 2 * np.pi, features)
    return np.cos(pos @ w + b)


def _cityblock_code(pos, n=N):
    """Balanced thermometer code: cosine distance is exactly proportional to city-block."""
    ticks = np.arange(1, n + 1) + 0.5
    x = np.where(pos[:, :1] < ticks[None], 1.0, -1.0)
    y = np.where(pos[:, 1:] < ticks[None], 1.0, -1.0)
    return np.concatenate([x, y], axis=1)


def test_dtg_sign_follows_the_metric_built_into_the_code():
    from project5_symmetry.evaluation.metrics import dtg_curve, srsa
    pos = grid().astype(float)

    def dtg(h):
        e = srsa(h, pos, space_metric='euclidean')
        c = srsa(h, pos, space_metric='cityblock')
        return float(dtg_curve([e], [c])[0]), e, c

    euc, e1, c1 = dtg(_euclid_code(pos))
    city, e2, c2 = dtg(_cityblock_code(pos))
    rnd, e3, c3 = dtg(np.random.default_rng(5).normal(size=(len(pos), UNITS)))
    _report('DTG', euclid_code=euc, cityblock_code=city, random_code=rnd,
            euclid_code_srsa=e1, cityblock_code_srsa_city=c2, random_srsa=e3)
    assert e1 > 0.9 and c2 > 0.99
    assert euc > 0.01
    assert city < -0.01
    assert abs(rnd) < 0.01


# --------------------------------------------------------------------------- geodesic sRSA
def test_geodesic_srsa_prefers_a_code_that_follows_walls():
    from project5_symmetry.analysis.run_tda import geodesic_matrix, metric_fidelity
    layout = 'annulus'
    cells, D = geodesic_matrix(layout)
    geo_code = np.asarray(D, float)                       # row i: distances from cell i
    # 200 features: metric_fidelity builds an (n, n, units) difference array, 292 x 292 x 200 x 8 B = 136 MB
    # (2,000 features needed 1.4 GB and broke the 2 GB per-job limit)
    euc_code = _euclid_code(cells[:, ::-1].astype(float), features=200, bandwidth=4.0)
    rnd_code = np.random.default_rng(7).normal(size=(len(cells), UNITS))
    v = dict(geodesic_code=metric_fidelity(geo_code, cells, layout),
             euclid_code=metric_fidelity(euc_code, cells, layout),
             random_code=metric_fidelity(rnd_code, cells, layout))
    _report('geodesic_sRSA', **v)
    assert v['geodesic_code'] > 0.95
    assert v['geodesic_code'] > v['euclid_code']
    assert abs(v['random_code']) < 0.05


def test_geodesic_matrix_matches_scipy_dijkstra():
    from scipy.sparse import lil_matrix
    from scipy.sparse.csgraph import shortest_path
    from project5_symmetry.analysis.run_tda import geodesic_matrix
    cells, D = geodesic_matrix('figure8')
    idx = {tuple(c): i for i, c in enumerate(cells)}
    A = lil_matrix((len(cells), len(cells)))
    for (r, c), i in idx.items():
        for nb in ((r + 1, c), (r, c + 1)):
            j = idx.get(nb)
            if j is not None:
                A[i, j] = A[j, i] = 1
    ref = shortest_path(A.tocsr(), method='D', directed=False)
    _report('geodesic_vs_dijkstra', max_abs_diff=float(np.abs(ref - D).max()), n_cells=len(cells))
    assert np.array_equal(ref, D)


# --------------------------------------------------------------------------- persistence
def test_persistent_homology_counts_one_loop_in_a_ring_and_none_in_a_disk():
    from project5_symmetry.analysis.tda import betti1
    rng = np.random.default_rng(11)
    t = rng.uniform(0, 2 * np.pi, 300)
    ring = np.stack([np.cos(t), np.sin(t)], 1) + rng.normal(0, 0.03, (300, 2))
    r = np.sqrt(rng.uniform(0, 1, 300))
    disk = np.stack([r * np.cos(t), r * np.sin(t)], 1)
    lift = np.random.default_rng(12).normal(size=(2, 6))      # embed both in 6 dimensions
    b_ring, conf_ring = betti1(ring @ lift)
    b_disk, conf_disk = betti1(disk @ lift)
    _report('persistence', ring_b1=b_ring, ring_conf=conf_ring, disk_b1=b_disk,
            disk_conf=conf_disk)
    assert b_ring == 1
    assert b_disk == 0


# --------------------------------------------------------------------------- PR
def test_participation_ratio_counts_equal_variance_dimensions():
    from project5_symmetry.analysis.stage2_subspace import participation_ratio
    rng = np.random.default_rng(13)
    X = rng.normal(size=(20000, 3)) @ np.linalg.qr(rng.normal(size=(50, 3)))[0].T
    lam = np.linalg.eigvalsh(np.cov(X.T))[::-1]
    v = dict(flat10=participation_ratio(np.ones(10)),
             one_dim=participation_ratio(np.r_[1.0, np.zeros(9)]),
             sampled_3d=participation_ratio(np.clip(lam, 0, None)))
    _report('participation_ratio', **v)
    assert v['flat10'] == pytest.approx(10.0)
    assert v['one_dim'] == pytest.approx(1.0)
    assert v['sampled_3d'] == pytest.approx(3.0, abs=0.05)


# --------------------------------------------------------------------------- decoders
def _rooms(kind, seed=17, n=4000, units=60):
    from project5_symmetry.environments.compartment_arenas import SIZE
    rng = np.random.default_rng(seed)
    loc = rng.integers(0, SIZE, size=(n, 2))
    room = rng.integers(0, 2, size=n)
    centres = rng.uniform(0, SIZE - 1, size=(2, units, 2))
    def bumps(which):
        return np.exp(-((loc[:, None, :] - centres[which][None]) ** 2).sum(-1) / 2.0)
    if kind == 'fold':
        H = bumps(0)
    elif kind == 'rate_remap':
        H = bumps(0) + 0.5 * room[:, None] * rng.uniform(0.5, 1.5, units)[None]
    elif kind == 'global_remap':
        H = np.where(room[:, None] == 0, bumps(0), bumps(1))
    elif kind == 'noise':
        H = np.zeros((n, units))
    H = H + rng.normal(0, 0.05, H.shape)
    return H, room, loc


def test_room_and_position_decoders_separate_fold_rate_and_global_remap():
    from project5_symmetry.analysis.run_compartments import decode_room
    out = {k: decode_room(*_rooms(k)) for k in ('fold', 'rate_remap', 'global_remap', 'noise')}
    for k, (gen, seen, r2) in out.items():
        _report(f'decode_room_{k}', room_gen=gen, room_seen=seen, within_r2=r2)
    assert abs(out['fold'][0] - 0.5) < 0.05 and abs(out['fold'][1] - 0.5) < 0.05
    assert out['rate_remap'][0] > 0.95 and out['rate_remap'][1] > 0.95
    assert out['global_remap'][1] > 0.95 and out['global_remap'][0] < 0.75
    assert out['fold'][2] > 0.8                # position known in a folded code
    assert out['noise'][2] < 0.05              # position absent


def test_retention_room_decoder_reads_room_only_when_present():
    from project5_symmetry.analysis.stage2_retention import logit, path_predictions, score
    rng = np.random.default_rng(19)
    n, paths = 6000, 60
    tid = np.repeat(np.arange(paths), n // paths)
    room = rng.integers(0, 2, size=n)
    cells = rng.integers(0, 36, size=n)
    with_room = rng.normal(size=(n, 20)); with_room[:, 0] += 2.0 * (2 * room - 1)
    without = rng.normal(size=(n, 20))
    eligible = np.ones(n, bool)
    pred = path_predictions({'with': (with_room, logit), 'without': (without, logit)},
                            room, cells, tid, eligible, seed=0)
    acc, n_scored, _ = score(pred, room, cells, eligible, np.random.default_rng(0))
    _report('retention_decoder', with_room=acc['with'], without_room=acc['without'],
            n_scored=n_scored)
    assert acc['with'] > 0.95
    assert abs(acc['without'] - 0.5) < 0.05


def test_half_lag_recovers_a_planted_half_life():
    from project5_symmetry.analysis.stage2_retention import half_lag
    lag = np.arange(0, 41, dtype=float)
    planted = 14.6
    rho = np.exp(-lag * np.log(2) / planted)
    v = dict(planted=planted, recovered=half_lag(lag, rho),
             never_falls=half_lag(lag, np.full_like(lag, 0.95)),
             starts_below=half_lag(lag, np.full_like(lag, 0.2)))
    _report('half_lag', **v)
    assert v['recovered'] == pytest.approx(planted, abs=0.05)
    assert v['never_falls'] == np.inf
    assert np.isnan(v['starts_below'])


# --------------------------------------------------------------------------- replay
def test_replay_detector_separates_continuous_paths_from_shuffled_positions():
    from project5_symmetry.analysis.run_replay import path_stats
    rng = np.random.default_rng(23)
    p = np.array([9.0, 9.0]); walk = [p.copy()]
    moves = np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [0, 0]], float)
    for _ in range(199):
        p = np.clip(p + moves[rng.integers(5)], 1, N)
        walk.append(p.copy())
    walk = np.array(walk)
    shuffled = rng.uniform(1, N, size=(200, 2))
    w, s = path_stats(walk), path_stats(shuffled)
    _report('replay', walk_cont=w['continuity'], walk_step=w['step'], walk_cov=w['coverage'],
            shuffle_cont=s['continuity'], shuffle_step=s['step'], shuffle_cov=s['coverage'])
    assert w['continuity'] == 1.0 and w['step'] <= 1.0
    assert s['continuity'] < 0.2 and s['step'] > 4.0
    assert s['coverage'] > w['coverage']
