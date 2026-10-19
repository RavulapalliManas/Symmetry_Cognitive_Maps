"""Torus study contracts: worlds, banks, prior integration, analysis and job denominator."""
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from map_dynamics.legacy import LegacyModules
from map_dynamics.torus_study import (PRIOR_CHANNELS, PriorPredictor, analyze, build_world, jobs,
                                      make_bank, policy, ring_loop_cells, train_epoch)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = yaml.safe_load((ROOT / 'configs/protocols/torus_anchoring_A10G.yaml').read_text())


@pytest.fixture(scope='module')
def legacy():
    return LegacyModules(ROOT / 'legacy_reference')


@pytest.fixture(scope='module')
def worlds(legacy):
    return {name: build_world(legacy, name) for name in ('open', 'ring', 'sham_ring', 'cut_ring')}


def test_transitions_stay_on_passable_cells_and_enter_sham_cells(worlds):
    for world in worlds.values():
        cells = set(world.cells)
        targets = world.states[world.next.ravel(), :2]
        assert all(tuple(c) in cells for c in targets)
    sham = worlds['sham_ring']
    assert any(sham.sham[x, y] for x, y in sham.cells)


def test_sham_and_cut_views_match_off_the_sham_cells(worlds):
    sham, cut = worlds['sham_ring'], worlds['cut_ring']
    off = ~sham.sham[sham.states[:, 0], sham.states[:, 1]]
    assert np.array_equal(sham.states[off], cut.states)
    assert np.array_equal(sham.views[off], cut.views)


def test_bank_follows_the_legacy_policy_and_motion_is_consistent(legacy, worlds):
    world = worlds['open']
    bank = make_bank(world, policy(legacy), 0, frames=64)
    assert np.allclose(policy(legacy), [0.15 / 1.0, 0.15, 0.60, 0.10])
    actions = bank['motion'][:, 1:, 5:9].argmax(-1)
    assert np.array_equal(bank['motion'][:, 1:, 5:9].sum(-1), np.ones(actions.shape))
    frequency = np.bincount(actions.ravel(), minlength=4) / actions.size
    assert np.allclose(frequency, policy(legacy), atol=0.01)
    step = np.abs(np.diff(world.states[bank['states'], :2], axis=1)).sum(-1)
    assert np.array_equal(step, bank['motion'][:, 1:, 0])
    assert np.array_equal(bank['motion'][..., 1:5].argmax(-1), world.states[bank['states'], 2])


def test_torus_phase_is_exact_path_integration(legacy, worlds):
    world = worlds['open']
    bank = make_bank(world, policy(legacy), 1, frames=64, starts=np.arange(32))
    model = PriorPredictor(legacy, 'torus', 16, 0)
    obs, motion = torch.from_numpy(bank['obs']), torch.from_numpy(bank['motion'])
    _, phase = model.prior_state(obs, motion)
    displacement = (world.states[bank['states'], :2] - world.states[bank['states'][:, :1], :2]).astype(np.float32)
    expected = (phase[:, :1].detach().numpy() + displacement @ model.velocity[0].detach().numpy().T) % 1
    difference = (phase.detach().numpy() - expected + 0.5) % 1 - 0.5
    assert np.abs(difference).max() < 1e-4


def test_none_prior_is_zero_and_parameter_counts_match(legacy, worlds):
    world = worlds['open']
    bank = make_bank(world, policy(legacy), 2, frames=64, starts=np.arange(8))
    obs, motion = torch.from_numpy(bank['obs']), torch.from_numpy(bank['motion'])
    channels, phase = PriorPredictor(legacy, 'none', 16, 0).prior_state(obs, motion)
    assert phase is None and channels.shape[-1] == PRIOR_CHANNELS and not channels.any()
    counts = {p: sum(x.numel() for x in PriorPredictor(legacy, p, 16, 0).parameters())
              for p in ('none', 'plane', 'torus', 'torus2')}
    assert len(set(counts.values())) == 1


def test_forecast_shape_and_one_training_epoch_is_finite(legacy, worlds):
    world = worlds['ring']
    bank = make_bank(world, policy(legacy), 3, frames=64, starts=np.arange(64))
    model = PriorPredictor(legacy, 'torus2', 16, 0)
    obs, motion = torch.from_numpy(bank['obs']), torch.from_numpy(bank['motion'])
    assert model.forecast(obs, motion, (15, 23)).shape == (64, 2, 5, 147)
    loss = train_epoch(model, torch.optim.Adam(model.parameters(), lr=1e-3), bank, 32, (15, 23), 0)
    assert np.isfinite(loss)


def test_analysis_recovers_planted_anchoring_and_zero_winding(legacy, worlds):
    world = worlds['sham_ring']
    bank = make_bank(world, policy(legacy), 4, frames=64)
    L = np.array([[1 / 6.0, 0.02], [-0.01, 1 / 7.0]])
    position = world.states[bank['states'], :2].astype(float)
    phase = (position @ L.T + [0.3, 0.6]) % 1
    rng = np.random.default_rng(0)
    activity = rng.random((*bank['states'].shape, 8)).astype(np.float16)
    recording = {'activity': activity, 'states': bank['states'], 'loss': 0.0, 'phase': phase}
    summary, maps = analyze(world, recording, rng, place_shuffles=5, min_shift=16)
    fit = summary['anchoring'][0]
    assert fit['residual'] < 1e-3 and np.allclose(fit['L'], L, atol=1e-3)
    assert np.allclose(fit['winding'], 0, atol=1e-9)
    assert maps.shape == (len(world.cells), 8)
    assert len(ring_loop_cells(world)) == 52


def test_job_denominator_and_parent_order():
    planned = jobs(PROTOCOL)
    assert len(planned) == 156 and len({j['id'] for j in planned}) == 156
    seen = set()
    for job in planned:
        assert job['parent'] is None or job['parent'] in seen
        seen.add(job['id'])


PROTOCOL_V2 = yaml.safe_load((ROOT / 'configs/protocols/torus_anchoring_v2_A10G.yaml').read_text())


def test_mask_hides_the_declared_fraction_and_keeps_frame_zero(legacy, worlds):
    bank = make_bank(worlds['open'], policy(legacy), 5, frames=64, mask=0.8)
    assert bank['visible'][:, 0].all()
    assert abs(1 - bank['visible'][:, 1:].mean() - 0.8) < 0.01
    model = PriorPredictor(legacy, 'torus', 16, 0)
    loss = train_epoch(model, torch.optim.Adam(model.parameters(), lr=1e-3),
                       {k: v[:64] for k, v in bank.items()}, 32, (15, 23), 0)
    assert np.isfinite(loss)


def test_hidden_frames_reach_the_model_as_zero_views(legacy, worlds):
    from map_dynamics.torus_study import forecast_loss
    bank = make_bank(worlds['open'], policy(legacy), 6, frames=64, starts=np.arange(4), mask=1.0)
    model = PriorPredictor(legacy, 'none', 16, 0)
    obs, motion = torch.from_numpy(bank['obs']), torch.from_numpy(bank['motion'])
    visible = torch.from_numpy(bank['visible'].astype(np.float32))
    blank = obs.clone()
    blank[:, 1:] = 0
    with torch.no_grad():
        assert torch.allclose(forecast_loss(model, obs, motion, (15,), visible),
                              forecast_loss(model, blank, motion, (15,), None) * 0 +
                              (model.forecast(blank, motion, (15,)) -
                               torch.stack([obs[:, 16:21]], 1)).square().mean())


def test_object_free_arena_is_more_ambiguous(legacy):
    from map_dynamics.topology_arenas import single_view_entropy
    rich = build_world(legacy, 'open', 'topology', 's1')
    empty = build_world(legacy, 'open', 'topology', 'none')
    assert single_view_entropy(empty.views).mean() > single_view_entropy(rich.views).mean() + 1.0


def test_v2_job_denominator_and_parent_order():
    planned = jobs(PROTOCOL_V2)
    assert len(planned) == 4 * 6 * 3 * 5 and len({j['id'] for j in planned}) == len(planned)
    seen = set()
    for job in planned:
        assert job['parent'] is None or job['parent'] in seen
        seen.add(job['id'])


def test_geodesic_null_sees_the_cut_and_euclidean_null_does_not(worlds):
    from map_dynamics.population_topology import persistence_summary
    from map_dynamics.torus_study import smooth_field_population
    common = worlds['cut_ring'].cells

    def h1(world, metric, seed):
        fields = smooth_field_population(world, 120, 4.0, np.random.default_rng(seed), metric, keep_cells=common)
        z = (fields - fields.mean(0)) / fields.std(0)
        return persistence_summary(z, {'max_points': 512, 'n_shuffles': 1})['h1']['longest_lifetime']

    geo = {n: np.mean([h1(worlds[n], 'geodesic', s) for s in range(3)]) for n in ('sham_ring', 'cut_ring')}
    euc = {n: np.mean([h1(worlds[n], 'euclidean', s) for s in range(3)]) for n in ('sham_ring', 'cut_ring')}
    assert geo['sham_ring'] - geo['cut_ring'] > 0.2
    assert euc['sham_ring'] == euc['cut_ring']


def test_given_future_rollout_feeds_each_step_its_own_movement_and_is_causal(legacy, worlds):
    """Step k receives a zero view plus the signals of frame anchor + k, and nothing later."""
    world = worlds['open']
    bank = make_bank(world, policy(legacy), 5, frames=24, starts=np.arange(6))
    obs, motion = torch.from_numpy(bank['obs']), torch.from_numpy(bank['motion'])
    model = PriorPredictor(legacy, 'none', 32, 0, horizon=3, future='given').eval()
    anchors = [4, 9]
    with torch.no_grad():
        given = model.forecast(obs, motion, anchors)
        activity, _ = model.forward_states(obs, motion)
        manual = torch.empty_like(given)
        for a, t in enumerate(anchors):
            hidden = activity[:, t]
            for k in range(3):
                x = torch.cat([torch.zeros_like(obs[:, 0]), motion[:, t + k + 1],
                               torch.zeros(len(obs), PRIOR_CHANNELS)], dim=-1)
                hidden, _ = model.native.rnn.cell(x, torch.zeros_like(hidden), (hidden, 0))
                manual[:, a, k] = model.native.outlayer(hidden)
        assert torch.allclose(given, manual, atol=1e-5)
        changed = motion.clone()
        changed[:, anchors[0] + 2, 5:9] = changed[:, anchors[0] + 2, 5:9].roll(1, dims=-1)
        moved = model.forecast(obs, changed, anchors)
        assert torch.allclose(moved[:, 0, 0], given[:, 0, 0])            # step 1 precedes the change
        assert not torch.allclose(moved[:, 0, 1], given[:, 0, 1])        # step 2 receives it
        model.future = 'withheld'
        withheld = model.forecast(obs, motion, anchors)
        # Frame anchors[0] + 2 lies after anchor 4 but inside the observed history of anchor 9.
        assert torch.allclose(withheld[:, 0], model.forecast(obs, changed, anchors)[:, 0])


PROTOCOL_V4 = yaml.safe_load((ROOT / 'configs/protocols/fidelity_v4_L4.yaml').read_text())


def test_v4_jobs_carry_future_and_train_in_their_tags():
    planned = jobs(PROTOCOL_V4)
    assert len(planned) == 8 * 3 and len({j['id'] for j in planned}) == 24
    assert all(j['parent'] is None for j in planned)
    tags = {j['tag'] for j in planned}
    assert tags == {'none-m00-given', 'card-m00-given', 's1-m00-given', 'none-m00-withheld', 's1-m00-withheld',
                    'none-m00-given-echo', 'card-m00-given-echo', 's1-m00-given-echo'}
    assert {(j['future'], j['train']) for j in planned} == {('given', 'full'), ('withheld', 'full'), ('given', 'echo')}
    assert jobs(PROTOCOL_V2)[0]['future'] == 'withheld' and jobs(PROTOCOL_V2)[0]['train'] == 'full'


def test_run_job_records_the_built_future_mode_and_echo_trains_the_readout_only(legacy, tmp_path):
    import time
    from map_dynamics.torus_study import run_job
    config = {**PROTOCOL_V4, 'width': 16, 'checkpoint_epochs': [0, 1],
              'training': {**PROTOCOL_V4['training'], 'source_epochs': 1},
              'evaluation': {**PROTOCOL_V4['evaluation'], 'trajectories': 8}}
    worlds = {('none', 'open'): build_world(legacy, 'open', 'topology', 'none')}
    planned = [j for j in jobs(config) if j['seed'] == 201 and j['objects'] == 'none' and j['future'] == 'given']
    assert [j['train'] for j in planned] == ['full', 'echo']
    for job in planned:
        result = run_job(legacy, config, job, worlds, tmp_path, 'cpu', time.time() + 600)
        assert result['status'] == 'completed'
        folder = tmp_path / 'jobs' / job['id']
        import json
        written = json.loads((folder / 'job.json').read_text())
        assert written['future'] == 'given' and written['train'] == job['train']
        before = torch.load(folder / 'weights_000.pt')
        after = torch.load(folder / 'weights_001.pt')
        cell_moved = any(not torch.equal(before[k], after[k]) for k in before if k.startswith('native.rnn.'))
        readout_moved = not torch.equal(before['native.outlayer.0.weight'], after['native.outlayer.0.weight'])
        assert readout_moved
        assert cell_moved == (job['train'] == 'full')
