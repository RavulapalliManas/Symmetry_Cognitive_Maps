"""matched2_score.extended: readings on planted rho tables."""
from project7_retention.analysis.weights import matched2_score as m2


def table(w80, w160, w320, o80, o160, o320):
    v = {'y3_wall_n1_r1': (w80, w160, w320), 'y3_odour_n1_r1': (o80, o160, o320)}
    return {(w, s, c): v[w][i] + 0.01 * (s - 21) * (i + 1) for w in v for s in m2.SEEDS for i, c in enumerate(m2.STEPS)}


def test_plateau_by_level_and_by_monotone_rise():
    r = m2.extended(table(0.25, 0.55, 0.64, 0.04, 0.26, 0.19))
    assert r['readings']['finite_training_plateau'] and not r['monotone']['y3_odour_n1_r1'] and r['delta_6']['ci95'][0] > 0
    r = m2.extended(table(0.05, 0.1, 0.2, 0.02, 0.08, 0.15))
    assert r['readings']['finite_training_plateau'] and all(r['monotone'].values())


def test_floor_and_falling():
    r = m2.extended(table(0.1, 0.1, 0.101, 0.1, 0.1, 0.099))
    assert r['readings'] == dict(finite_training_plateau=False, equilibrium_floor=True, falling=False)
    r = m2.extended(table(0.2, 0.15, 0.1, 0.2, 0.15, 0.1))
    assert r['readings']['falling'] and not r['readings']['equilibrium_floor']
