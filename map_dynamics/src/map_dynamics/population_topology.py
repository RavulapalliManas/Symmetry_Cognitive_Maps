"""Bounded population assays for artificial recurrent units, not biological spikes.

Analyze one checkpoint at a time under a 2 GiB process limit. The distance matrix
uses at most 512 x 512 x 8 = 2,097,152 bytes. Working activity arrays use at most
(3 x max_fit_points + 3 x max_map_points + 4 x max_points) x units x 8 bytes;
the input recording and a conservative eigensolver workspace are counted below.
Ripser's combinatorial workspace still requires an external process/time limit.

This is Euclidean Vietoris--Rips persistence, not a Gardner et al. replication.
Gardner (2022), doi:10.1038/s41586-021-04268-7, analyzes a fuzzy representation
of PCA activity. Their final UMAP visualization is not their persistence input.
The legacy tda.py records a forced-gap false positive on disks. Here the output
contains continuous lifetimes and shuffle references, never a certified Betti
number, an attractor claim, or an assumption that neural topology equals a maze.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


def shuffle_coordinates(points, rng):
    """Permute each unit independently across samples, preserving its marginal."""
    points = np.asarray(points)
    return np.column_stack([rng.permutation(column) for column in points.T])


def _diagram_json(diagram):
    return [[float(birth), float(death) if np.isfinite(death) else None]
            for birth, death in diagram]


def _diagram_array(diagram):
    return np.asarray([[b, np.inf if d is None else d] for b, d in diagram], dtype=float).reshape(-1, 2)


def persistence_summary(points, config, null_clouds=None):
    """Return diagrams and continuous statistics, without selecting a loop count.

    Population analysis supplies a training-fitted ``distance_scale``. Without
    a split, synthetic controls use their own centered RMS radius. Null clouds
    use that same radius. H0 scales are relative Euclidean distances,
    not a claim about connectivity at all scales. ``null_clouds`` can provide
    unit-shuffled activity projected through an already fitted training PCA.
    """
    points = np.asarray(points, dtype=np.float64)
    n, dimension = points.shape
    max_points = int(config.get("max_points", 512))
    if not 4 <= max_points <= 512 or n > max_points:
        raise ValueError("Topology requires 4 <= max_points <= 512 and a preselected bounded cloud")
    maxdim = int(config.get("maxdim", 1))
    if maxdim not in (1, 2) or (maxdim == 2 and n > 192):
        raise ValueError("H2 requires at most 192 points; primary analysis uses H0/H1")
    if n < 4 or dimension < 1 or not np.isfinite(points).all():
        raise ValueError("Topology needs at least four finite activity vectors")
    n_shuffles = int(config.get("n_shuffles", 5))
    if not 1 <= n_shuffles <= 99:
        raise ValueError("n_shuffles must be between 1 and 99; a null cannot be disabled")
    scales = np.asarray(config.get("h0_scales", [.25, .5, 1.]), dtype=float)
    if scales.ndim != 1 or not len(scales) or not np.isfinite(scales).all() or np.any(scales < 0):
        raise ValueError("h0_scales must be finite nonnegative relative distances")
    coeff = int(config.get("coeff", 2))
    if coeff < 2 or any(coeff % p == 0 for p in range(2, int(coeff**.5)+1)):
        raise ValueError("Persistence coefficient must be prime")
    try:
        from ripser import ripser
    except ImportError as exc:
        raise ImportError("Population topology requires the pinned ripser dependency") from exc
    center = points.mean(axis=0)
    radius = float(config.get("distance_scale", np.sqrt(np.mean(np.sum((points-center)**2, axis=1)))))
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("distance_scale must be finite and nonnegative")
    denominator = radius if radius > 0 else 1.

    def diagrams(cloud):
        cloud = np.asarray(cloud, dtype=float)
        if cloud.shape != points.shape or not np.isfinite(cloud).all():
            raise ValueError("Null cloud shape or finiteness differs from observed activity")
        return ripser(cloud/denominator, maxdim=maxdim, coeff=coeff,
                      metric="euclidean")["dgms"]

    def top(diagram):
        finite = diagram[np.isfinite(diagram[:, 1])]
        lives = np.sort(finite[:, 1]-finite[:, 0])[::-1]
        return float(lives[0]) if len(lives) else 0., lives

    observed = diagrams(points)
    longest, lives = top(observed[1])
    rng = np.random.default_rng(int(config.get("sample_seed", 0)) + 7001)
    if null_clouds is None:
        null_clouds = (shuffle_coordinates(points, rng) for _ in range(n_shuffles))
    null_diagrams, null_tops = [], []
    for cloud in null_clouds:
        null = diagrams(cloud)
        null_diagrams.append([_diagram_json(d) for d in null])
        null_tops.append(top(null[1])[0])
    if len(null_tops) != n_shuffles:
        raise ValueError("Exactly n_shuffles null clouds are required")
    return {
        "n_points": n, "n_dimensions": dimension, "metric": "euclidean", "coeff": coeff,
        "maxdim": maxdim, "distance_matrix_bytes": n*n*8,
        "distance_normalizer": "training_centered_rms_radius" if "distance_scale" in config else "input_cloud_centered_rms_radius",
        "rms_radius": radius,
        "diagrams": [_diagram_json(d) for d in observed],
        "h0": {"components_at_scales": {
            str(float(scale)): int(np.sum((observed[0][:, 0] <= scale) & (observed[0][:, 1] > scale)))
            for scale in scales},
            "largest_finite_merge_distance": top(observed[0])[0]},
        "h1": {"longest_lifetime": longest, "finite_lifetimes": lives.tolist(),
               "sum_finite_lifetimes": float(lives.sum())},
        "null": {"method": "independent_unit_permutation_before_fitted_projection",
                 "longest_h1": null_tops, "diagrams": null_diagrams,
                 "upper_tail_rank": float((1+np.count_nonzero(np.asarray(null_tops) >= longest))/(n_shuffles+1)),
                 "rank_resolution": 1/(n_shuffles+1),
                 "interpretation": "conditional shuffle reference, not network-level inference"},
    }


def _balanced_indices(eligible, room, keys, budget, seed):
    """Equal room quotas, then round-robin local-state/heading strata.

    Selection depends on metadata, never on activity or a fitted embedding.
    Unused quota is discarded, so sparse rooms cannot change the balance.
    """
    rng = np.random.default_rng(seed)
    selected = []
    rooms = np.unique(room[eligible])
    quota = min(int(budget)//len(rooms), min(int(np.sum(room[eligible] == r)) for r in rooms))
    if quota < 1:
        raise ValueError("Insufficient budget or room support for balanced sampling")
    for r in rooms:
        grouped = {}
        for index in eligible[room[eligible] == r]:
            grouped.setdefault(tuple(keys[index]), []).append(int(index))
        groups = list(grouped.values())
        rng.shuffle(groups)
        for group in groups:
            rng.shuffle(group)
        count = 0
        while count < quota:
            for group in groups:
                if group:
                    selected.append(group.pop())
                    count += 1
                    if count == quota:
                        break
    return np.asarray(selected, dtype=np.int64)


def _participation_ratio(points):
    eigenvalues = np.linalg.svd(points-points.mean(0), compute_uv=False)**2
    denominator = float(np.sum(eigenvalues**2))
    return float(eigenvalues.sum()**2/denominator) if denominator else 0.


def _maps_and_separation(activity, room, rc, heading, paths, min_count):
    """Occupancy-normalized activation maps and matched room comparisons."""
    cells, inverse = np.unique(np.column_stack([room, rc]), axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    maps = np.zeros((len(cells), activity.shape[1]), dtype=float)
    np.add.at(maps, inverse, activity)
    maps /= counts[:, None]
    rooms = np.unique(room)
    map_index = {tuple(cell): i for i, cell in enumerate(cells)}
    correlations = [[] for _ in range(activity.shape[1])]
    map_pairs = []
    for a, b in combinations(rooms, 2):
        shared = [(i, map_index[(b, row, col)]) for i, (r, row, col) in enumerate(cells)
                  if r == a and (b, row, col) in map_index
                  and counts[i] >= min_count and counts[map_index[(b, row, col)]] >= min_count]
        map_pairs.append({"rooms": [int(a), int(b)], "n_common_cells": len(shared)})
        if len(shared) >= 4:
            left, right = maps[np.array(shared)[:, 0]], maps[np.array(shared)[:, 1]]
            for unit in range(activity.shape[1]):
                if np.std(left[:, unit]) > 0 and np.std(right[:, unit]) > 0:
                    correlations[unit].append(float(np.corrcoef(left[:, unit], right[:, unit])[0, 1]))

    # Match local position and heading. This does not equate histories or cue age.
    groups = {}
    for i, key in enumerate(zip(room, rc[:, 0], rc[:, 1], heading)):
        groups.setdefault(key, []).append(i)
    path_order = np.unique(paths)
    half_a = set(path_order[::2])
    differences, cross_validated, support = [], [], []
    for a, b in combinations(rooms, 2):
        common = 0
        for (r, row, col, angle), first in groups.items():
            if r != a:
                continue
            second = groups.get((b, row, col, angle), [])
            if len(first) < min_count or len(second) < min_count:
                continue
            first, second = np.array(first), np.array(second)
            delta = activity[first].mean(0)-activity[second].mean(0)
            differences.append(float(delta @ delta))
            common += 1
            halves = []
            for members in (first, second):
                mask = np.array([paths[i] in half_a for i in members])
                halves.append((members[mask], members[~mask]))
            if all(len(part) for pair in halves for part in pair):
                d0 = activity[halves[0][0]].mean(0)-activity[halves[1][0]].mean(0)
                d1 = activity[halves[0][1]].mean(0)-activity[halves[1][1]].mean(0)
                cross_validated.append(float(d0 @ d1))
        support.append({"rooms": [int(a), int(b)], "n_matched_states": common})
    spread = float(np.mean(np.sum((activity-activity.mean(0))**2, axis=1)))
    separation = {
        "normalized_distance": float(np.sqrt(np.mean(differences)/spread)) if differences and spread > 0 else None,
        "cross_validated_normalized_squared_distance": float(np.mean(cross_validated)/spread) if cross_validated and spread > 0 else None,
        "n_matched_states": len(differences), "n_cross_validated_states": len(cross_validated),
        "counting_unit": "local_position_heading_room_pair, not independent replicates",
        "room_pair_support": support, "min_samples_per_room_state": min_count,
        "normalizer": "mean_squared_heldout_population_distance_to_grand_mean",
        "conditioning": "local_row_column_and_heading; history_and_cue_age_not_matched",
        "bias": "ordinary distance is biased upward; cross-validated signed energy is not clipped",
    }
    rate_maps = {"cells": cells.tolist(), "occupancy": counts.tolist(),
                 "space": "training_standardized_full_activity",
                 "per_unit_twin_correlation": [float(np.mean(c)) if c else None for c in correlations],
                 "room_pair_support": map_pairs,
                 "interpretation": "signed artificial-unit activation means, not spike rate or cell-type classification"}
    return rate_maps, separation, maps


def _decode(train, test, train_room, test_room, train_rc, test_rc, train_paths, n_null, seed):
    alpha = 1.
    classes = np.unique(train_room)
    if len(classes) < 2 or not np.array_equal(classes, np.unique(test_room)):
        raise ValueError("Room decoding requires the same multiple rooms on fitting and testing paths")
    classifier = RidgeClassifier(alpha=alpha, solver="svd").fit(train, train_room)
    accuracy = float(balanced_accuracy_score(test_room, classifier.predict(test)))
    regressor = Ridge(alpha=alpha, solver="svd").fit(train, train_rc)
    prediction = regressor.predict(test)
    baseline = np.broadcast_to(train_rc.mean(0), test_rc.shape)
    rng = np.random.default_rng(seed+9001)
    null_scores = []
    for _ in range(n_null):
        labels = train_room.copy()
        for path in np.unique(train_paths):
            mask = train_paths == path
            permutation = dict(zip(classes, rng.permutation(classes)))
            labels[mask] = [permutation[label] for label in train_room[mask]]
        null_classifier = RidgeClassifier(alpha=alpha, solver="svd").fit(train, labels)
        null_scores.append(float(balanced_accuracy_score(test_room, null_classifier.predict(test))))
    return {
        "estimator": "fixed Ridge/RidgeClassifier alpha=1 solver=svd, no test tuning",
        "feature_space": "training-standardized full activity; topology PCA is not used",
        "room": {"balanced_accuracy": accuracy, "constant_baseline_balanced_accuracy": 1/len(classes),
                 "path_block_label_null_accuracy": null_scores,
                 "null_method": "independent room-label permutation per fitting path; twins share mapping"},
        "local_position": {"mse": float(mean_squared_error(test_rc, prediction)),
                           "training_mean_baseline_mse": float(mean_squared_error(test_rc, baseline)),
                           "r2": float(r2_score(test_rc, prediction, force_finite=False))},
    }


def analyze_population(hidden: np.ndarray, data: dict, config: dict) -> dict:
    """Analyze one population recording, returning a JSON-serializable result.

    ``hidden`` is [episode,time,unit]. Required metadata: room[episode,time],
    local_rc[episode,time,2], heading[episode,time], path_id[episode], and
    split[episode] with 'train'/'test' or numeric 0/1. Train/test paths must be
    disjoint, including room twins. obs/actions are deliberately never read.

    Config: max_points<=512, max_fit_points<=8192, max_map_points<=16384,
    start_t (default1), sample_seed (same across arms), n_shuffles (default5),
    optional pca_components (training-only, unwhitened; full activity default),
    min_state_count(default2), max_memory_bytes<=2GiB, optional output_dir.
    The caller supplies an external memory/time limit and streams checkpoints.
    """
    hidden = np.asarray(hidden)
    if hidden.ndim != 3 or hidden.shape[2] < 1:
        raise ValueError("hidden must have shape [episode,time,unit]")
    episodes, steps, units = hidden.shape
    room = np.asarray(data["room"])
    rc = np.asarray(data["local_rc"])
    heading = np.asarray(data["heading"])
    paths = np.asarray(data["path_id"])
    split = np.asarray(data["split"])
    if room.shape != (episodes, steps) or rc.shape != (episodes, steps, 2) or heading.shape != room.shape:
        raise ValueError("Room, coordinates, and heading must align with activity")
    if paths.shape != (episodes,) or split.shape != (episodes,):
        raise ValueError("path_id and split must have one value per episode")
    train_ep = split == ("train" if split.dtype.kind in "USO" else 0)
    test_ep = split == ("test" if split.dtype.kind in "USO" else 1)
    if not train_ep.any() or not test_ep.any() or not np.all(train_ep | test_ep):
        raise ValueError("split must specify train/test or numeric 0/1")
    if set(paths[train_ep]) & set(paths[test_ep]):
        raise ValueError("A path crosses the train/test boundary")
    max_points = int(config.get("max_points", 512))
    max_fit = int(config.get("max_fit_points", 4096))
    max_map = int(config.get("max_map_points", 16384))
    if not 4 <= max_points <= 512 or not 4 <= max_fit <= 8192 or not 4 <= max_map <= 16384:
        raise ValueError("Sample caps require topology<=512, fitting<=8192, maps<=16384")
    # The conservative array estimate is separate from Ripser's runtime cap.
    estimated = hidden.nbytes + (3*max_fit+3*max_map+4*max_points)*units*8 + 8*units*units*8 + max_points**2*8
    memory_cap = int(config.get("max_memory_bytes", 2*1024**3))
    if memory_cap > 2*1024**3 or estimated > memory_cap:
        raise ValueError("Population array estimate exceeds the declared memory cap")
    start = int(config.get("start_t", 1))
    if not 0 <= start < steps:
        raise ValueError("start_t excludes every timestep")
    seed = int(config.get("sample_seed", 0))
    valid = np.broadcast_to(np.arange(steps) >= start, (episodes, steps))
    flat_room, flat_rc, flat_heading = room.ravel(), rc.reshape(-1, 2), heading.ravel()
    keys = np.column_stack([flat_rc, flat_heading])
    train_eligible = np.flatnonzero((train_ep[:, None] & valid).ravel())
    test_eligible = np.flatnonzero((test_ep[:, None] & valid).ravel())
    fit_ids = _balanced_indices(train_eligible, flat_room, keys, max_fit, seed)
    test_ids = _balanced_indices(test_eligible, flat_room, keys, max_points, seed+1)
    map_ids = _balanced_indices(test_eligible, flat_room, keys, max_map, seed+2)
    flat = hidden.reshape(-1, units)
    fit = np.asarray(flat[fit_ids], dtype=float)
    test = np.asarray(flat[test_ids], dtype=float)
    mapped = np.asarray(flat[map_ids], dtype=float)
    if not all(np.isfinite(x).all() for x in (fit, test, mapped)):
        raise ValueError("Sampled activity is not finite")
    scaler = StandardScaler().fit(fit)
    z_fit, z_test, z_map = (scaler.transform(x) for x in (fit, test, mapped))
    pca = None
    components = config.get("pca_components")
    if components is not None:
        components = int(components)
        if not 1 <= components <= min(z_fit.shape):
            raise ValueError("pca_components exceeds training sample or unit support")
        if np.sum(np.var(z_fit, axis=0)) == 0:
            raise ValueError("PCA has no training variance; use full activity for a collapsed population")
        pca = PCA(n_components=components, whiten=False, svd_solver="full").fit(z_fit)
    cloud = pca.transform(z_test) if pca is not None else z_test
    training_cloud = pca.transform(z_fit) if pca is not None else z_fit
    distance_scale = float(np.sqrt(np.mean(np.sum((training_cloud-training_cloud.mean(0))**2, axis=1))))
    null_rng = np.random.default_rng(seed+7001)
    n_null = int(config.get("n_shuffles", 5))

    def null_clouds():
        for _ in range(n_null):
            shuffled = shuffle_coordinates(z_test, null_rng)
            yield pca.transform(shuffled) if pca is not None else shuffled

    topology = persistence_summary(cloud, {**config, "distance_scale": distance_scale}, null_clouds())
    provenance = {"fitted_on": "training paths only", "mean": scaler.mean_.tolist(),
                  "scale": scaler.scale_.tolist(), "pca_whiten": False,
                  "pca_components": pca.components_.tolist() if pca is not None else None,
                  "pca_mean": pca.mean_.tolist() if pca is not None else None,
                  "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist() if pca is not None else None,
                  "topology_distance_scale": distance_scale,
                  "space": "training_standardized_PCA" if pca is not None else "training_standardized_full_activity"}
    provenance["sha256"] = hashlib.sha256(json.dumps(provenance, sort_keys=True, allow_nan=False).encode()).hexdigest()
    flat_paths = np.repeat(paths, steps)
    rate_maps, separation, maps = _maps_and_separation(
        z_map, flat_room[map_ids], flat_rc[map_ids], flat_heading[map_ids],
        flat_paths[map_ids], int(config.get("min_state_count", 2)))
    decode = _decode(z_fit, z_test, flat_room[fit_ids], flat_room[test_ids],
                     flat_rc[fit_ids], flat_rc[test_ids], flat_paths[fit_ids], n_null, seed)
    result = {
        "schema": "population_topology.v1", "replicate_unit": "network_seed",
        "seed": config.get("model_seed", config.get("seed")), "preprocessing": provenance,
        "source_metadata": config.get("source_metadata", {}),
        "sampling": {"method": "equal room quotas, round-robin local position and heading; no activity selection",
                     "sample_seed": seed, "start_t": start,
                     "n_train_paths": int(len(np.unique(paths[train_ep]))),
                     "n_test_paths": int(len(np.unique(paths[test_ep]))),
                     "n_train_points": len(fit_ids), "n_test_points": len(test_ids), "n_map_points": len(map_ids),
                     "room_counts": {str(r): int(np.sum(flat_room[test_ids] == r)) for r in np.unique(flat_room[test_ids])},
                     "fit_indices": np.column_stack(np.unravel_index(fit_ids, (episodes, steps))).tolist(),
                     "test_indices": np.column_stack(np.unravel_index(test_ids, (episodes, steps))).tolist(),
                     "map_indices": np.column_stack(np.unravel_index(map_ids, (episodes, steps))).tolist()},
        "resource_bound": {"estimated_array_bytes": estimated, "memory_cap_bytes": memory_cap,
                           "external_process_time_and_memory_limits_required": True},
        "topology": topology, "decoding": decode, "rate_maps": rate_maps,
        "paired_room_separation": separation,
        "participation_ratio": {"raw_activity": _participation_ratio(test),
                                "training_standardized_activity": _participation_ratio(z_test)},
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scikit-learn", "ripser")},
        "limitations": ["Frames are dependent observations; use independent network seeds for inference.",
                        "Persistence does not identify attractors, grid cells, or equality with arena topology.",
                        "Refitted linear decoding is an accessibility lower bound, not information absence.",
                        "Marginal shuffles destroy temporal and cross-unit structure, not a complete biological null.",
                        "Sequence position can generate activity topology; spatial interpretation needs time-matched route controls.",
                        "Room decoding and paired separation do not establish behavioral use."],
    }
    # Nonfinite R2 is undefined for constant position; do not replace it with a score.
    if not np.isfinite(result["decoding"]["local_position"]["r2"]):
        result["decoding"]["local_position"]["r2"] = None
    if config.get("output_dir"):
        out = Path(config["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        arrays = {"sample_indices": np.asarray(result["sampling"]["test_indices"]),
                  "sample_activity": z_test, "topology_cloud": cloud,
                  "rate_maps": maps, "map_cells": np.asarray(rate_maps["cells"]),
                  "map_occupancy": np.asarray(rate_maps["occupancy"])}
        for dim, diagram in enumerate(topology["diagrams"]):
            arrays[f"observed_h{dim}"] = _diagram_array(diagram)
        for shuffle, diagrams in enumerate(topology["null"]["diagrams"]):
            for dim, diagram in enumerate(diagrams):
                arrays[f"null_{shuffle}_h{dim}"] = _diagram_array(diagram)
        np.savez_compressed(out / "population_arrays.npz", **arrays)
        (out / "population_topology.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return result
