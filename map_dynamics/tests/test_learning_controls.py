"""Control timing must not change movement, labels, or available input fields."""
import os
from pathlib import Path

import numpy as np
import pytest
import yaml


@pytest.fixture(scope="module")
def world():
    from map_dynamics.diagnostics import C2World
    from map_dynamics.legacy import LegacyModules
    return C2World(LegacyModules(Path(os.environ["MAP_DYNAMICS_LEGACY_ROOT"])))


def test_cue_age_changes_only_cue_pixels_on_fixed_horizon_routes(world):
    from map_dynamics.series_tasks import FixedHorizonCueTask
    brief = FixedHorizonCueTask(world, horizon=24, visibility="brief", cue_reliability=1.)
    visible = FixedHorizonCueTask(world, horizon=24, visibility="continuous", cue_reliability=1.)
    reference = brief.batch(6, 24, 42)
    for age in (0, 2, 8, 24):
        batch = brief.batch(6, age, 42)
        assert batch.agent.obs.shape == (24, 25, 147)
        np.testing.assert_array_equal(batch.analyst.state_ids, reference.analyst.state_ids)
        np.testing.assert_array_equal(batch.agent.motion, reference.agent.motion)
        np.testing.assert_array_equal(batch.agent.obs[:, :, 3:], reference.agent.obs[:, :, 3:])
        np.testing.assert_array_equal(batch.analyst.target, reference.analyst.target)
        assert brief.cue_step == 24-age
        beliefs = brief.context_beliefs(batch.agent)
        assert np.all(beliefs[:, :24-age] == .5)
        assert np.all(beliefs[:, 24-age:].max(-1) == 1)
        symbol = (batch.agent.obs[:, 24-age, 0] > batch.agent.obs[:, 24-age, 1]).astype(int)
        np.testing.assert_array_equal(symbol, batch.analyst.context)
        assert not set(batch.agent.__dataclass_fields__) & {"context", "cue_age", "target"}
    batch = visible.batch(6, 24, 42)
    np.testing.assert_array_equal(batch.agent.motion, reference.agent.motion)
    np.testing.assert_array_equal(batch.analyst.state_ids, reference.analyst.state_ids)
    np.testing.assert_array_equal(batch.agent.obs[:, :, 3:], reference.agent.obs[:, :, 3:])
    np.testing.assert_array_equal(batch.agent.obs[:, :, :2], np.repeat(batch.agent.obs[:, :1, :2], 25, axis=1))
    assert np.all(visible.context_beliefs(batch.agent).max(-1) == 1)
    null = FixedHorizonCueTask(world, horizon=24, visibility="brief", cue_reliability=1., cue_contrast=0.)
    assert np.all(null.context_beliefs(null.batch(6, 0, 42).agent) == .5)
    with pytest.raises(ValueError, match="age"):
        brief.batch(6, 25, 42)


def test_short_navigation_control_has_a_reachable_reward_and_preserves_symmetry(world):
    from map_dynamics.series_tasks import ActiveArena
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root/"configs/protocols/learning_controls_CPU.yaml").read_text())
    env = ActiveArena(world, **config["navigation_environment"])
    for context in (0, 1):
        observation, _ = env.reset(seed=19, context=context)
        assert observation.motion.shape == (14,)
        _, reward, terminal, truncated, _ = env.step(2)
        assert not terminal and not truncated and reward < 0
        _, reward, terminal, truncated, _ = env.step(6)
        assert terminal and not truncated and reward > 0
