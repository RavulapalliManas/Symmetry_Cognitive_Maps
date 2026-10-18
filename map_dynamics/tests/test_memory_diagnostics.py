"""Matched schedules and stationary cue-first inputs for the diagnostic run."""
import importlib.util
import os
from pathlib import Path

import numpy as np


def runner():
    path = Path(__file__).resolve().parents[1]/"scripts/run_memory_diagnostics.py"
    assert path.exists(), "Memory diagnostic runner is not present"
    spec = importlib.util.spec_from_file_location("memory_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_schedules_preserve_exposures_without_using_evaluation_data():
    module = runner()
    ages = [0, 2, 4, 8, 16, 24]
    sequential = module.training_ages("sequential", ages, 200)
    mixed = module.training_ages("mixed", ages, 200)
    assert len(sequential) == len(mixed) == 1200
    assert sorted(sequential) == sorted(mixed)
    assert sequential != mixed
    assert mixed == module.training_ages("mixed", ages, 200)
    assert module.training_ages("direct", ages, 200) == [24]*1200


def test_stationary_task_holds_cue_and_background_fixed_and_varies_only_wait():
    from map_dynamics.diagnostics import C2World
    from map_dynamics.legacy import LegacyModules
    module = runner()
    world = C2World(LegacyModules(Path(os.environ["MAP_DYNAMICS_LEGACY_ROOT"])))
    task = module.StationaryCueTask(world, horizon=24, cue_reliability=1.)
    reference = task.batch(4, 24, 73)
    for age in (0, 2, 4, 8, 16, 24):
        batch = task.batch(4, age, 73)
        assert batch.agent.obs.shape[1] == age+1
        np.testing.assert_array_equal(batch.agent.obs[:, 0, :3], reference.agent.obs[:, 0, :3])
        np.testing.assert_array_equal(batch.agent.obs[:, :, 6:],
            np.repeat(reference.agent.obs[:, :1, 6:], age+1, axis=1))
        np.testing.assert_array_equal(batch.analyst.target, reference.analyst.target)
        np.testing.assert_array_equal(batch.analyst.state_ids,
            np.repeat(reference.analyst.state_ids[:, :1], age+1, axis=1))
        assert np.all(batch.agent.motion[:, :, 0] == 0)
        assert np.all(batch.agent.motion[:, :, 9] == 0)
        assert task.cue_step == 0
        assert np.all(task.context_beliefs(batch.agent).max(-1) == 1)


def test_cli_relative_root_records_manifest_before_training(tmp_path, monkeypatch):
    import json
    import sys
    module = runner()
    package = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(package)
    monkeypatch.setattr(sys, "argv", ["run_memory_diagnostics", "--root", ".", "--config",
        "configs/protocols/memory_diagnostics_CPU.yaml", "--output", str(tmp_path/"run")])
    monkeypatch.setattr(module, "arm", lambda *args: {"status": "test_stub_no_training"})
    module.main()
    manifest = json.loads((tmp_path/"run/manifest.json").read_text())
    assert "scripts/run_memory_diagnostics.py" in manifest["source_hashes"]
