"""Physical scale, room count, and lattice resolution are separate factors."""
import importlib

import numpy as np
import pytest


def world(**kwargs):
    assert importlib.util.find_spec("map_dynamics.physical_rooms") is not None, "Physical room world is missing"
    return importlib.import_module("map_dynamics.physical_rooms").PhysicalRooms(**kwargs)


def test_physical_room_axes_change_only_the_declared_quantities():
    base = world().describe()
    extent = world(room_length=24.).describe()
    rooms = world(rooms=8).describe()
    fine = world(cell_size=.25).describe()
    assert base["room_length"] == 18. and base["rooms"] == 2 and base["cell_size"] == 1.
    assert extent["rooms"] == base["rooms"] and extent["cell_size"] == base["cell_size"]
    assert rooms["room_length"] == base["room_length"] and rooms["cell_size"] == base["cell_size"]
    assert fine["room_length"] == base["room_length"] and fine["rooms"] == base["rooms"]
    for description in (base, extent, rooms, fine):
        assert description["dt"] == description["movement_distance"] == description["sensor_spacing"] == 1.
        assert description["cue_radius"] == 1. and description["portal_width"] == 2.
        assert description["landmark_count_per_room"] == 2
        assert description["sensor_shape"] == [7, 7, 3]
        assert description["occlusion"] == "none"
        assert description["information_benchmark"] == "exact_uniform_room_translation_prior"
    assert fine["lattice_shape"][0] == base["lattice_shape"][0]*4


def test_resolution_preserves_physical_trajectories_and_sensor_samples_exactly():
    reference_world = world(layout_seed=71)
    reference = reference_world.generate(nfamilies=3, steps=40, seed=31, role="testing")
    for cell_size in (.5, .25):
        arena = world(cell_size=cell_size, layout_seed=71)
        assert arena.describe()["landmark_centers"] == reference_world.describe()["landmark_centers"]
        actual = arena.generate(nfamilies=3, steps=40, seed=31, role="testing")
        assert set(actual) == set(reference)
        for key in reference:
            np.testing.assert_array_equal(actual[key], reference[key])


def test_layout_seed_changes_landmark_fields_without_changing_transitions():
    first, second = world(layout_seed=17), world(layout_seed=23)
    assert first.describe()["landmark_centers"] != second.describe()["landmark_centers"]
    position = np.asarray(first.describe()["landmark_centers"][0])
    assert not np.array_equal(first.render(position, 0), second.render(position, 0))
    original = first.generate(nfamilies=2, steps=20, seed=9, role="validation")
    changed = second.generate(nfamilies=2, steps=20, seed=9, role="validation")
    for key in ("signals", "positions", "context", "family", "query", "target"):
        np.testing.assert_array_equal(original[key], changed[key])
    assert not np.array_equal(original["obs"], changed["obs"])


def test_room_shift_twins_have_identical_inputs_without_the_transient_cue():
    arena = world(rooms=4)
    batch = arena.generate(nfamilies=3, steps=20, seed=41, role="validation", cue=False)
    assert batch["obs"].shape == (24, 21, 147)
    assert batch["signals"].shape == (24, 21, 10)
    assert batch["obs"].dtype == batch["signals"].dtype == np.float32
    assert np.isfinite(batch["obs"]).all() and np.all((batch["obs"] >= 0) & (batch["obs"] <= 1))
    for family in np.unique(batch["family"]):
        indices = np.flatnonzero(batch["family"] == family)
        assert sorted(zip(batch["context"][indices, 0], batch["query"][indices])) == [
            (room, query) for room in range(4) for query in (0, 1)]
        for query in (0, 1):
            twins = indices[batch["query"][indices] == query]
            for index in twins[1:]:
                np.testing.assert_array_equal(batch["obs"][index], batch["obs"][twins[0]])
                np.testing.assert_array_equal(batch["signals"][index], batch["signals"][twins[0]])
    np.testing.assert_array_equal(batch["target"], batch["query"] ^ (batch["context"][:, -1] % 2))
    assert set(batch) == {"obs", "signals", "context", "positions", "family", "query", "target"}


def test_transient_cue_and_query_have_declared_timing_and_replay_is_deterministic():
    arena = world(rooms=8)
    batch = arena.generate(nfamilies=2, steps=12, seed=51, role="training")
    repeat = arena.generate(nfamilies=2, steps=12, seed=51, role="training")
    for key in batch:
        np.testing.assert_array_equal(batch[key], repeat[key])
    expected = batch["context"][:, 0]/7.
    np.testing.assert_allclose(batch["obs"][:, 0, 0], expected)
    np.testing.assert_allclose(batch["obs"][:, 0, 1], 1-expected)
    assert np.all(batch["obs"][:, 0, 2] == 1)
    assert np.all(batch["obs"][:, 1:, :3] == 0)
    assert np.all(batch["obs"][:, :-1, 3:6] == 0)
    np.testing.assert_array_equal(batch["obs"][:, -1, 3], batch["query"])
    np.testing.assert_array_equal(batch["obs"][:, -1, 4], 1-batch["query"])
    assert np.all(batch["obs"][:, -1, 5] == 1)
    assert not np.array_equal(batch["signals"],
        arena.generate(nfamilies=2, steps=12, seed=51, role="testing")["signals"])


def test_physical_walls_and_portals_control_motion():
    arena = world(rooms=4)
    position, heading = arena.transition(np.array([17.5, 9.]), 0, 2)
    np.testing.assert_array_equal(position, [18.5, 9.])
    assert heading == 0
    blocked, _ = arena.transition(np.array([17.5, 5.]), 0, 2)
    np.testing.assert_array_equal(blocked, [17.5, 5.])
    wrapped, _ = arena.transition(np.array([71.5, 9.]), 0, 2)
    np.testing.assert_array_equal(wrapped, [.5, 9.])
    blocked, _ = arena.transition(np.array([5.5, 1.]), 3, 2)
    np.testing.assert_array_equal(blocked, [5.5, 1.])
    turned, heading = arena.transition(np.array([5.5, 5.]), 0, 0)
    np.testing.assert_array_equal(turned, [5.5, 5.])
    assert heading == 3
    on_portal = world(room_length=24.)
    blocked, _ = on_portal.transition(np.array([24., 12.]), 1, 2)
    np.testing.assert_array_equal(blocked, [24., 12.])


def test_physical_world_rejects_invalid_axes_and_checks_memory_before_allocation():
    for kwargs in ({"rooms": 3}, {"cell_size": .3}, {"room_length": 3.}, {"room_length": np.nan}):
        with pytest.raises(ValueError):
            world(**kwargs)
    arena = world()
    for kwargs in ({"nfamilies": 97}, {"steps": 65}, {"role": "unregistered"}):
        with pytest.raises(ValueError):
            arena.generate(**kwargs)
    with pytest.raises(MemoryError):
        arena.generate(nfamilies=1, steps=2, max_mem_bytes=1)


def test_history_observer_stays_uniform_without_the_cue():
    arena = world(rooms=4)
    batch = arena.generate(nfamilies=2, steps=32, seed=81, role="testing", cue=False)
    posterior = arena.context_beliefs(batch["obs"], batch["signals"], cue=False)
    assert posterior.shape == (16, 33, 4)
    np.testing.assert_array_equal(posterior, np.full((16, 33, 4), .25))
    # The observer never receives context, coordinates, family IDs, or labels.
    assert np.isfinite(posterior).all()


def test_history_observer_tracks_cued_current_room_after_portal_crossings():
    arena = world(rooms=4)
    episodes, frames = 8, 33
    obs = np.empty((episodes, frames, 147), dtype=np.float32)
    signals = np.zeros((episodes, frames, 10), dtype=np.float32)
    current_rooms = np.empty((episodes, frames), dtype=np.int64)
    for room in range(4):
        for query in (0, 1):
            index = room*2+query
            position, heading = np.array([4.5+room*18., 9.]), 0
            for time in range(frames):
                if time:
                    position, heading = arena.transition(position, heading, 2)
                    signals[index, time, 0] = 1.
                    signals[index, time, 7] = 1.
                signals[index, time, 1] = 1.
                obs[index, time] = arena.render(position, heading)
                current_rooms[index, time] = int(position[0]//18.)
            obs[index, 0, :3] = [room/3., 1-room/3., 1.]
            obs[index, -1, 3:6] = [query, 1-query, 1.]
    assert np.any(current_rooms[:, -1] != current_rooms[:, 0])
    posterior = arena.context_beliefs(obs, signals)
    np.testing.assert_array_equal(posterior.argmax(-1), current_rooms)
    np.testing.assert_array_equal(posterior.max(-1), np.ones((episodes, frames)))


def test_history_observer_rejects_impossible_observations_and_undeclared_channels():
    arena = world()
    batch = arena.generate(nfamilies=1, steps=2, seed=91, role="testing")
    impossible = batch["obs"].copy()
    impossible[0, 1, 10] += .1
    with pytest.raises(ValueError, match="observation"):
        arena.context_beliefs(impossible, batch["signals"])
    impossible_signal = batch["signals"].copy()
    impossible_signal[0, 1, 9] = 1.
    with pytest.raises(ValueError, match="signal"):
        arena.context_beliefs(batch["obs"], impossible_signal)
    with pytest.raises(MemoryError):
        arena.context_beliefs(batch["obs"], batch["signals"], max_mem_bytes=1)
