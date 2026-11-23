"""Known-answer tests of audit/repchange.py: the distinction measure must say "no change" when only the readout
changes and "large change" when the distinction subspace is rebuilt at fixed global variance; global CKA alone
must fail the second case (the reason the distinction measure exists)."""
import numpy as np
import pytest

from project7_retention.analysis.audit import repchange as rc

U, G, PATHS, PER = 200, 40, 60, 40          # units, look-alike groups (2 twins each), paths, samples per path


def world(seed=0):
    rng = np.random.default_rng(seed)
    n = PATHS * PER
    grp = rng.integers(0, G, n)
    lab = rng.integers(0, 2, n)
    cls = grp * 2 + lab
    path = np.repeat(np.arange(PATHS), PER)
    basis = np.linalg.qr(rng.standard_normal((U, U)))[0]
    A, B = basis[:, :10], basis[:, 10:20]               # two orthogonal 10-d subspaces
    pos = rng.standard_normal((G, U)) * 3.0             # high-variance position code, per group
    u = rng.standard_normal((G, 10))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    sign = np.where(lab == 1, 1.0, -1.0)[:, None]
    dA = sign * (u[grp] @ A.T) * 3.0                    # twin code in subspace A (decodable: SNR set so acc > 0.9)
    dB = sign * (u[grp] @ B.T) * 3.0                    # the same pattern, rebuilt in subspace B
    return dict(rng=rng, grp=grp, cls=cls, path=path, pos=pos, dA=dA, dB=dB, n=n,
                grp_of_cls=np.repeat(np.arange(G), 2), n_cls=2 * G)


def noise(w):
    return w['rng'].standard_normal((w['n'], U)) * 1.0


def measure(w, X0, XT):
    return rc.distinction_measures(X0, XT, w['cls'], w['grp_of_cls'], w['path'], w['n_cls'])


def test_readout_only_is_no_change():
    w = world()
    base = w['pos'][w['grp']] + w['dA']
    X0, XT = base + noise(w), base + noise(w)            # same hidden map, independent noise
    m = measure(w, X0, XT)
    assert abs(m['cos_dist'] - 1) < 0.1
    assert abs(m['gain_dist'] - 1) < 0.1
    assert m['acc_TT'] > 0.9 and abs(m['acc_T0'] - m['acc_TT']) < 0.05
    assert rc.linear_cka(X0, XT) > 0.95


def test_subspace_rebuild_at_fixed_global_variance_is_large_change():
    w = world(1)
    X0 = w['pos'][w['grp']] + w['dA'] + noise(w)
    XT = w['pos'][w['grp']] + w['dB'] + noise(w)
    assert abs(XT.var(0).sum() / X0.var(0).sum() - 1) < 0.02
    m = measure(w, X0, XT)
    assert abs(m['cos_dist']) < 0.15
    assert abs(m['gain_dist'] - 1) < 0.15
    assert m['acc_TT'] > 0.9 and abs(m['acc_T0'] - m['chance']) < 0.06
    assert m['acc_00'] > 0.9                             # the distinction was already decodable at step 0
    assert rc.linear_cka(X0, XT) > 0.9                   # global CKA misses the rebuild


def test_emergence_is_large_gain():
    w = world(2)
    X0 = w['pos'][w['grp']] + noise(w)
    XT = w['pos'][w['grp']] + w['dA'] + noise(w)
    m = measure(w, X0, XT)
    assert not (m['gain_dist'] < 5)                      # nan (no step-0 code) or a large gain
    assert abs(m['acc_00'] - m['chance']) < 0.06


def test_global_change_with_distinction_kept():
    w = world(3)
    X0 = w['pos'][w['grp']] + w['dA'] + noise(w)
    pos2 = w['rng'].standard_normal(w['pos'].shape) * 3.0
    XT = pos2[w['grp']] + w['dA'] + noise(w)
    m = measure(w, X0, XT)
    assert abs(m['cos_dist'] - 1) < 0.1
    # global CKA falls when the high-variance code changes, even though the distinction is kept; it stays
    # higher when only the distinction is rebuilt (the opposite of what a map-change measure needs)
    Xr = w['pos'][w['grp']] + w['dB'] + noise(w)
    assert rc.linear_cka(X0, XT) < rc.linear_cka(X0, Xr) - 0.1


def test_sign_flip_is_negative():
    w = world(4)
    X0 = w['pos'][w['grp']] + w['dA'] + noise(w)
    XT = w['pos'][w['grp']] - w['dA'] + noise(w)
    m = measure(w, X0, XT)
    assert m['cos_dist'] < -0.9
    assert m['acc_TT'] > 0.9 and m['acc_T0'] < 0.1


def test_weight_change():
    torch = pytest.importorskip('torch')
    a = {'W': torch.ones(3, 3), 'W_out': torch.ones(2, 3)}
    b = {'W': torch.ones(3, 3), 'W_out': 2 * torch.ones(2, 3)}
    out = rc.weight_change(a, b)
    assert out['rel_W'] == 0 and abs(out['rel_W_out'] - 1) < 1e-12


def test_jackknife_interval_covers_and_shrinks_with_signal():
    w = world(5)
    X0 = w['pos'][w['grp']] + w['dA'] + noise(w)
    XT = w['pos'][w['grp']] + w['dA'] + noise(w)
    m = measure(w, X0, XT)
    lo, hi = m['cos_dist_ci']
    assert lo <= 1 <= hi + 0.05 and m['n_jack'] == 10
    Xr = w['pos'][w['grp']] + w['dB'] + noise(w)
    r = measure(w, X0, Xr)
    assert r['cos_dist_ci'][1] < m['cos_dist_ci'][0]     # rebuild separated from no change


def test_jackknife_survives_rare_classes():
    """Class 0 lives on paths 0 and 1 only (both in jackknife block 0): dropping block 0 empties it in both halves.
    The first jackknife version skipped that replicate and every other one that lost a class."""
    w = world(6)
    X0 = w['pos'][w['grp']] + w['dA'] + noise(w)
    XT = w['pos'][w['grp']] + w['dB'] + noise(w)
    cls = w['cls'].copy()
    cls[cls == 0] = 1                                    # class 0 removed everywhere ...
    for p in (0, 1):                                     # ... then placed on 10 samples of paths 0 and 1
        cls[np.flatnonzero(w['path'] == p)[:10]] = 0
    m = rc.distinction_measures(X0, XT, cls, w['grp_of_cls'], w['path'], w['n_cls'])
    assert m['n_jack'] == 10 and np.isfinite(m['cos_dist_se']) and m['detect_T']


def test_global_latent_pools_multi_label_groups():
    class L:
        K = 3
        label = np.array([0, 1, 0, 1, 2])
        base = np.array([0, 0, 1, 1, 2])
    class W:
        latents = {'last_room': L}
    cls, g, nc = rc.latent_arrays(W, 'last_room:global', np.arange(5))
    assert list(cls) == [0, 1, 0, 1, 5] and nc == 6 and list(g[cls]) == [0, 0, 0, 0, 1]
