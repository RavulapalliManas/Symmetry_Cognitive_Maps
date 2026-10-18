"""Planted topology and path-held-out population assay contracts."""
import importlib
import json

import numpy as np
import pytest


def api():
    assert importlib.util.find_spec("map_dynamics.population_topology") is not None, "Population assay is missing"
    return importlib.import_module("map_dynamics.population_topology")


def example():
    # Every path appears in both rooms, but no path crosses the fitting boundary.
    paths, rooms, states = 8, 2, 16
    path_id = np.repeat(np.arange(paths), rooms)
    room = np.repeat(np.tile(np.arange(rooms), paths)[:, None], states, axis=1)
    angle = np.arange(states) * 2 * np.pi / states
    local = np.stack([np.arange(states) // 4, np.arange(states) % 4], axis=1)
    rc = np.broadcast_to(local, (paths * rooms, states, 2)).copy()
    hidden = np.stack([np.broadcast_to(np.sin(angle), room.shape),
                       np.broadcast_to(np.cos(angle), room.shape), room.astype(float)], axis=-1)
    data = {"room": room, "local_rc": rc, "heading": np.zeros_like(room),
            "path_id": path_id, "split": np.where(path_id < 4, "train", "test")}
    return hidden, data


def config(**kwargs):
    return {"max_points": 64, "max_fit_points": 128, "max_map_points": 128,
            "n_shuffles": 2, "sample_seed": 7, "start_t": 0, **kwargs}


def test_planted_circle_disk_line_do_not_force_a_loop():
    assay = api()
    angle = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    circle = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    grid = np.linspace(-1, 1, 13)
    disk = np.array([(a, b) for a in grid for b in grid if a*a+b*b <= 1])
    line = np.stack([np.linspace(-1, 1, 96), np.zeros(96)], axis=1)
    results = [assay.persistence_summary(x, config(max_points=256)) for x in (circle, disk, line)]
    assert results[0]["h1"]["longest_lifetime"] > 4 * results[1]["h1"]["longest_lifetime"]
    assert results[2]["h1"]["longest_lifetime"] == 0
    assert "betti1" not in results[0]
    assert len(results[0]["null"]["longest_h1"]) == 2
    assert results[0]["null"]["rank_resolution"] == pytest.approx(1/3)


def test_duplicate_contexts_do_not_create_a_second_loop():
    assay = api()
    angle = np.linspace(0, 2*np.pi, 64, endpoint=False)
    circle = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    base = assay.persistence_summary(circle, config(max_points=256))
    duplicate = assay.persistence_summary(np.concatenate([circle, circle]), config(max_points=256))
    assert base["h1"]["longest_lifetime"] == pytest.approx(duplicate["h1"]["longest_lifetime"])
    separate = assay.persistence_summary(np.concatenate([circle-3, circle+3]), config(max_points=256))
    assert separate["h0"]["components_at_scales"]["0.25"] == 2


def test_shuffle_preserves_each_coordinate_marginal():
    x = np.arange(60).reshape(20, 3)
    shuffled = api().shuffle_coordinates(x, np.random.default_rng(2))
    np.testing.assert_array_equal(np.sort(x, axis=0), np.sort(shuffled, axis=0))
    assert not np.array_equal(shuffled, x)


def test_heldout_assay_saves_provenance_maps_and_exact_indices(tmp_path):
    hidden, data = example()
    result = api().analyze_population(hidden, data, config(output_dir=str(tmp_path)))
    assert result["replicate_unit"] == "network_seed"
    assert result["sampling"]["n_test_paths"] == 4
    assert result["sampling"]["room_counts"] == {"0": 32, "1": 32}
    assert result["decoding"]["room"]["balanced_accuracy"] == 1
    assert result["paired_room_separation"]["normalized_distance"] > 0
    assert result["paired_room_separation"]["n_matched_states"] == 16
    assert len(result["rate_maps"]["per_unit_twin_correlation"]) == 3
    assert (tmp_path / "population_arrays.npz").is_file()
    saved = json.loads((tmp_path / "population_topology.json").read_text())
    assert saved["topology"]["n_points"] == 64
    arrays = np.load(tmp_path / "population_arrays.npz")
    assert arrays["sample_indices"].shape == (64, 2)
    assert arrays["rate_maps"].shape == (32, 3)
    assert arrays["null_0_h1"].shape[1] == 2


def test_training_preprocessing_does_not_fit_heldout_data():
    hidden, data = example()
    first = api().analyze_population(hidden, data, config(pca_components=2))
    changed = hidden.copy()
    changed[data["split"] == "test"] *= 100
    second = api().analyze_population(changed, data, config(pca_components=2))
    assert first["preprocessing"] == second["preprocessing"]
    assert first["topology"]["rms_radius"] == second["topology"]["rms_radius"]
    assert first["sampling"]["test_indices"] == second["sampling"]["test_indices"]


def test_collapsed_rooms_have_zero_paired_separation():
    hidden, data = example()
    hidden[:, :, 2] = 0
    result = api().analyze_population(hidden, data, config())
    assert result["paired_room_separation"]["normalized_distance"] == 0
    assert result["decoding"]["room"]["balanced_accuracy"] == .5


def test_refuses_path_leakage_and_unbounded_topology():
    hidden, data = example()
    data["path_id"][-1] = 0
    with pytest.raises(ValueError, match="path"):
        api().analyze_population(hidden, data, config())
    with pytest.raises(ValueError, match="512"):
        api().persistence_summary(np.ones((513, 2)), config(max_points=513))
    with pytest.raises(ValueError, match="H2"):
        api().persistence_summary(np.ones((300, 2)), config(max_points=512, maxdim=2))
