"""Manifest, matching, and dependency contracts for the new bounded program."""
import importlib
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def api():
    name = "map_dynamics.full_program"
    assert importlib.util.find_spec(name) is not None, "Full program implementation is missing"
    return importlib.import_module(name)


def config():
    return api().load_config(ROOT / "configs/protocols/X0_X5_campaign.yaml")


def test_manifest_preserves_every_registered_case_and_dependency():
    module = api()
    rows = module.cases(config())
    identifiers = [row["id"] for row in rows]
    assert len(set(identifiers)) == len(rows)
    assert {row["stage"] for row in rows} == {"X0", "X1", "X2", "X3", "X4", "X5"}
    assert all(row["status"] == "notstarted" for row in rows)
    positions = {identity: index for index, identity in enumerate(identifiers)}
    assert all(dependency in positions and positions[dependency] < index
               for index, row in enumerate(rows) for dependency in row["dependencies"])
    for stage in ("X1", "X2", "X3", "X4", "X5"):
        assert {row["seed"] for row in rows if row["stage"] == stage} == {61, 62, 63}
    x1 = {row["id"] for row in rows if row["stage"] == "X1"}
    assert len(x1) == 7 * 3
    assert all(row["dependencies"][0] in x1 for row in rows if row["stage"] == "X2")


def test_rearing_schedules_have_identical_experience_multisets():
    module = api()
    schedules = {name: module.experience_schedule(name, 5)
                 for name in ("AB", "BA", "interleaved")}
    expected = sorted((regime, index) for regime in ("A", "B") for index in range(5))
    assert all(sorted((row["regime"], row["bank_index"]) for row in rows) == expected
               for rows in schedules.values())
    assert [row["regime"] for row in schedules["AB"]] == ["A"] * 5 + ["B"] * 5
    assert [row["regime"] for row in schedules["BA"]] == ["B"] * 5 + ["A"] * 5
    assert [row["regime"] for row in schedules["interleaved"]] == ["A", "B"] * 5
    with pytest.raises(ValueError):
        module.experience_schedule("unregistered", 5)


def test_failed_dependency_blocks_descendants_but_not_independent_work():
    module = api()
    parent = {"id": "parent", "dependencies": []}
    child = {"id": "child", "dependencies": ["parent"]}
    assert module.dependency_state(parent, {"parent": "failed"}) == "ready"
    assert module.dependency_state(child, {"parent": "failed"}) == "blocked"
    assert module.dependency_state(child, {"parent": "censored"}) == "blocked"
    assert module.dependency_state(child, {"parent": "running"}) == "waiting"
    assert module.dependency_state(child, {"parent": "complete"}) == "ready"


def test_new_protocol_retains_fixed_endpoints_and_separate_scale_axes():
    values = config()
    assert values["campaign"]["budget_usd"] == 50
    assert values["campaign"]["max_wall_seconds"] <= 16 * 3600
    assert values["task"]["cue_age_steps"] == [4, 8, 16, 32, 64]
    assert values["model"]["hidden_size"] == 500
    assert values["learning"]["rollout_updates"] == 1200
    assert values["learning"]["checkpoints_at_updates"] == [0, 300, 600, 1200]
    assert values["randomness_and_splits"]["root_seed"] == 2026101801
    scales = values["X5"]["scale_axes"]
    assert scales == {"extent": [18, 36, 72], "rooms": [2, 4, 8], "cell_size": [1., .5, .25]}
    assert values["X5"]["heldout_layout_families"] >= 2
    assert values["X5"]["development_layout_families"] >= 4
