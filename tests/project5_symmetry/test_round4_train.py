"""Round 4 arms (program/DESIGN_round4_cue_20261006.md; experiments/run_round4_train.py): 'cue' and 'cue_hdwalk'
differ only in the training heading, and the cue is applied identically to both."""
import argparse

import numpy as np
import pytest
import torch

from project5_symmetry.analysis.run_compartments import label_rooms
from project5_symmetry.experiments import run_round3_train as r3
from project5_symmetry.experiments import run_round4_train as r4
from project5_symmetry.training.float_tint_store import room_b_mask
from utils.Architectures import prnn_state_dict

from tests.project5_symmetry.test_round3_train import write_store


@pytest.fixture(scope='module')
def root(tmp_path_factory):
    d = tmp_path_factory.mktemp('data')
    write_store(d / 'compartment/rotation', 8, 200, 1)
    return d


def test_arms_differ_only_in_hdwalk():
    diff = {k for k in r4.ARMS['cue'] if r4.ARMS['cue'][k] != r4.ARMS['cue_hdwalk'][k]}
    assert diff == {'hdwalk'} and r4.ARMS['cue_hdwalk']['hdwalk'] and not r4.ARMS['cue']['hdwalk']
    assert r4.ARMS['cue'].keys() == r4.ARMS['cue_hdwalk'].keys()


def test_tint_is_8bit_exact_and_effective_dprime_at_least_6():
    assert r4.effective_tint(r4.TINT) == r4.TINT
    assert r4.d_prime(r4.effective_tint(r4.TINT)) >= 6.0
    assert r4.d_prime(r4.effective_tint(r4.TINT_NOMINAL)) < 6.0            # why the nominal tint is not used
    assert abs(r4.d_prime(r4.TINT_NOMINAL) - 6.0) < 1e-12


def test_settings_are_round3_rotation_baseline():
    for arm in r4.ARMS:
        for k in ('mode', 'store', 'trunc', 'anchors', 'room_weight'):
            assert r4.ARMS[arm][k] == r3.ARMS['base_rot'][k], (arm, k)
    assert r4.KEEP_CKPTS == (0, 2000, 8000, 32000)


def test_both_arms_start_from_j3_comp_rotation_init():
    for s in (20, 25):
        ref = prnn_state_dict(r3.build('base_rot', s).core)
        for arm in r4.ARMS:
            sd = prnn_state_dict(r4.build(arm, s).core)
            assert all(torch.equal(ref[k], sd[k]) for k in ref), (arm, s)


def test_room_b_mask_matches_label_rooms_and_float_tint_store(root):
    st = r4.CueStore(root / 'compartment/rotation')
    z = np.load(root / 'compartment/rotation/traj_00000.npz')
    lab = label_rooms(z['pos'].astype(np.int64), 'rotation')[0]
    assert torch.equal(st.in_b[0], torch.from_numpy(lab == 1))
    assert torch.equal(st.in_b[0], torch.from_numpy(room_b_mask(z['pos'].astype(int))))
    assert torch.equal(st.room[0], torch.from_numpy(lab[:-1]))
    assert st.in_b.any() and (~st.in_b).any()


def test_cue_is_the_declared_formula(root):
    st = r4.CueStore(root / 'compartment/rotation')
    obs, _, _ = st.batch(4, r4.TINT, r4.SIGMA, torch.Generator().manual_seed(3))
    g = torch.Generator().manual_seed(3)
    idx = torch.randint(st.n, (4,), generator=g)
    noise = torch.randn(obs.shape, generator=g)
    base = st.obs_u8[idx].float().mul(1.0 / 255.0)
    ref = base + r4.TINT * st.in_b[idx].unsqueeze(-1).float() + r4.SIGMA * noise
    assert torch.allclose(obs, ref, atol=1e-6, rtol=0)                    # float32 summation order only
    resid = obs - base - r4.SIGMA * noise
    assert torch.allclose(resid[st.in_b[idx]], torch.full_like(resid[st.in_b[idx]], r4.TINT), atol=1e-6)
    assert resid[~st.in_b[idx]].abs().max() < 1e-6


def test_paired_arms_get_identical_views_and_differ_only_in_heading(root):
    st = r4.CueStore(root / 'compartment/rotation')
    spec = r4.parse_ensemble(['cue:20-21', 'cue_hdwalk:20-21'])
    gd, gw = r4.make_generators(spec, 'cpu')
    assert gw[0] is None and gw[1] is None and gw[2] is not None and gw[3] is not None
    for _ in range(3):                                      # stays paired over successive steps
        obs, act, room = r4.ensemble_batch(spec, st, 4, gd, gw)
        for i, j in ((0, 2), (1, 3)):                       # cue s vs cue_hdwalk s
            assert torch.equal(obs[i], obs[j]) and torch.equal(room[i], room[j])
            assert torch.equal(act[i][..., 0], act[j][..., 0])                     # speed kept
            assert not torch.equal(act[i][..., 1:], act[j][..., 1:])               # heading replaced
            assert torch.equal(act[j][..., 1:].sum(-1), torch.ones_like(act[j][..., 0]))
        assert not torch.equal(obs[0], obs[1])                                     # seeds differ


def test_hdwalk_heading_is_the_donor_path_heading(root):
    st = r4.CueStore(root / 'compartment/rotation')
    o1, a1, r1 = st.batch(4, r4.TINT, r4.SIGMA, torch.Generator().manual_seed(5))
    o2, a2, r2 = st.batch(4, r4.TINT, r4.SIGMA, torch.Generator().manual_seed(5), torch.Generator().manual_seed(9))
    donor = torch.randint(st.n, (4,), generator=torch.Generator().manual_seed(9))
    assert torch.equal(o1, o2) and torch.equal(r1, r2)
    assert torch.equal(a2[..., 1:], st.act[donor].float()[..., 1:]) and torch.equal(a2[..., 0], a1[..., 0])


def test_refuses_tinted_or_noisy_base(tmp_path):
    d = tmp_path / 'compartment/rotation'
    write_store(d, 2, 20, 4)
    z = dict(np.load(d / 'traj_00000.npz'))
    z['obs'] = z['obs'] + 0.0123
    np.savez_compressed(d / 'traj_00000.npz', **z)
    with pytest.raises(ValueError):
        r4.CueStore(d)


def test_ensemble_smoke_cpu(root, tmp_path):
    a = argparse.Namespace(ensemble=['cue:20-20', 'cue_hdwalk:20-20'], out=str(tmp_path / 'runs'),
                           data_root=str(root), device='cpu', n_steps=2, n_paths=None, batch_size=2, threads=2,
                           log_every=1, compile='none')
    r4.train_ensemble(a)
    from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
    for arm in r4.ARMS:
        d = tmp_path / 'runs' / arm / 'seed_20'
        ck = torch.load(d / 'ckpt_final.pt', weights_only=False)
        m = ck['meta']
        assert m['tint'] == r4.TINT and m['sigma'] == r4.SIGMA and m['hdwalk'] == (arm == 'cue_hdwalk')
        assert m['store'] == 'compartment/rotation' and m['mode'] == 'rotation'
        model_from_checkpoint(ck, torch.device('cpu'))
        assert all(torch.isfinite(v).all() for v in ck['model'].values())
        ck0 = torch.load(d / 'ckpt_0.pt', weights_only=False)
        assert not all(torch.equal(ck0['model'][k], ck['model'][k]) for k in ck['model'])   # it trained
    with pytest.raises(FileExistsError):
        r4.train_ensemble(a)
