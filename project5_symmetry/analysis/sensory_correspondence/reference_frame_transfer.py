"""Source-only goal transfer in the visual and odor reference frames (ledger §163).

Load one five-bank feature file at a time. The five 324-by-128 float64
banks take 1.6 MiB. The retained point predictions for all 16 blocks take
about 23 MiB in float64. Read the archived banks without changing them.
"""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np

GOAL_KEY = 163683271
SEEDS = tuple(range(981, 989))
ARMS = ("conflict_view", "conflict_joint", "aligned_view", "aligned_joint",
        "aligned_now", "reservoir_conflict")
CHECKPOINTS = (250, 1000)


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fresh_fields(xy, mirror, exclusions, key):
    delta = xy[:, None, :] - xy[None, :, :]
    distance = np.square(delta).sum(axis=-1)
    templates = np.exp(-distance / (2 * 2.8**2))
    candidates = np.column_stack(np.where(np.triu(distance >= 16, k=1)))
    used = {tuple(sorted(pair)) for pair in exclusions}
    rng = np.random.default_rng(key)
    fields, pairs = [], []
    for i, j in candidates[rng.permutation(len(candidates))]:
        pair = (int(i), int(j))
        partner = tuple(sorted((int(mirror[i]), int(mirror[j]))))
        if pair == partner or pair in used or partner in used:
            continue
        weight = rng.uniform(.35, .65)
        field = weight * templates[i] + (1 - weight) * templates[j]
        if np.corrcoef(field, field[mirror])[0, 1] > .65:
            continue
        fields.extend((field, field[mirror]))
        pairs.extend((pair, partner))
        used.update((pair, partner))
        if len(fields) == 48:
            break
    if len(fields) != 48:
        raise ValueError("Insufficient disjoint mirror-paired fields")
    matrix = np.column_stack(fields)
    np.testing.assert_array_equal(matrix[:, 1::2], matrix[mirror, ::2])
    assert not (set(pairs) & set(exclusions)) and len(set(pairs)) == 48
    return matrix, np.asarray(pairs)


def family_targets(source, mirror, phases):
    """Physical symmetry defines both target fields; source labels are shared."""
    visual = np.repeat(source[:, None, :], phases, axis=1)
    odor = visual.copy()
    odor[:, 1::2] = source[mirror, None, :]
    return visual, odor


def readouts(root):
    sys.path.insert(0, str(root))
    analysis = root / "project5_symmetry" / "analysis"
    for folder in ("correspondence_objective", "pca_copy_transfer", "novel_goal_transfer", "checkpoint_manifold"):
        sys.path.insert(0, str(analysis / folder))
    from correspondence_replication import fixed_fit
    from correspondence_score import transfer
    return fixed_fit, transfer


def check_instrument(fit, transfer):
    """Exact aligned and reflected codes must exchange the winning frame."""
    axis = np.arange(24, dtype=float)
    mirror = np.arange(len(axis))[::-1]
    ids = np.arange(4 * len(axis)).reshape(len(axis), 4)
    blocks = np.arange(len(axis)).reshape(4, 6).T
    folds = np.array([np.roll(blocks, i, axis=0).ravel() for i in range(6)])
    goals = (axis[:, None] - 9) * np.linspace(.3, 2, 48)
    spec = dict(ids=ids, goal=goals, mirror=mirror, splits=folds,
                cuts=np.repeat([[16, 20]], len(folds), axis=0))
    visual, odor = family_targets(goals, mirror, 4)
    np.testing.assert_array_equal(visual[:, ::2], odor[:, ::2])
    np.testing.assert_array_equal(visual[mirror, 1::2], odor[:, 1::2])
    aligned = np.repeat(axis, 4)[:, None]
    reflected = aligned.copy()
    reflected[ids[:, 1::2], 0] = axis[mirror, None]
    fitted = {name: fit((code, code, code), spec)
              for name, code in (("aligned", aligned), ("reflected", reflected))}
    np.testing.assert_array_equal(fitted["aligned"]["pred"][:, :, ::2],
                                  fitted["reflected"]["pred"][:, :, ::2])
    for row in transfer("s4", 0, 0, spec, fitted, pooled=True):
        assert row["eligible"] and row["source"] < .001
        if row["phase"] % 2:
            favored, wrong = (("target", "mirror_error") if row["arm"] == "aligned"
                              else ("mirror_error", "target"))
            assert row[favored] < .001 and row[wrong] > .5
        else:
            assert row["target"] < .001
    # A second condition with identical predictions contributes no interaction.
    placebo = transfer("s4", 0, 0, spec, dict(a=fitted["aligned"], b=fitted["aligned"]), pooled=True)
    midpoint = len(placebo) // 2
    for first, second in zip(placebo[:midpoint], placebo[midpoint:], strict=True):
        assert first["arm"] == "a" and second["arm"] == "b"
        assert first["target"] == second["target"] and first["mirror_error"] == second["mirror_error"]
    return True


def run(repo, out):
    fit, transfer = readouts(repo)
    check_instrument(fit, transfer)
    evidence = repo / "outputs" / "environment_memory"
    scoring = evidence / "sensory_correspondence" / "scoring"
    prior = [scoring / "s4_design.npz"]
    prior += [evidence / "correspondence_objective" / folder / "s4_design.npz"
              for folder in ("scores", "replication")]
    with np.load(prior[0], allow_pickle=False) as base:
        spec = {k: base[k] for k in ("ids", "xy", "mirror", "splits", "cuts")}
    excluded = set()
    source_hashes = {str(p.relative_to(repo)): checksum(p) for p in prior}
    for path in prior:
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["ids"], spec["ids"])
            excluded.update(tuple(sorted(pair)) for pair in archive["pairs"].tolist())
    spec["goal"], spec["pairs"] = fresh_fields(spec["xy"], spec["mirror"], excluded, GOAL_KEY)

    def load_state(seed, step, arm):
        mark = 1000 if arm == "reservoir_conflict" else step
        path = scoring / f"s4_{seed}_{arm}_{mark}.npz"
        source_hashes[str(path.relative_to(repo))] = checksum(path)
        with np.load(path, allow_pickle=False) as archive:
            return archive["arrays"][1:4]

    score_banks(out, spec, load_state, fit, transfer, seeds=SEEDS, steps=CHECKPOINTS,
                arms=ARMS, goal_key=GOAL_KEY, source_hashes=source_hashes)


def score_banks(out, spec, load_state, fit, transfer, *, seeds, steps, arms, goal_key, source_hashes):
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "design.npz", **spec, goal_key=goal_key)
    goals = spec["goal"]
    _, odor_truth = family_targets(goals, spec["mirror"], 4)
    variance = goals.var(axis=0)
    held = [np.split(split, cuts)[2] for split, cuts in zip(spec["splits"], spec["cuts"], strict=True)]

    witness = np.empty((len(seeds), len(steps), len(arms),
                        sum(map(len, held)), 4, goals.shape[1]), dtype=np.float64)
    calibration = np.empty((len(seeds), len(steps), len(arms),
                            len(held), 3, goals.shape[1]), dtype=np.float64)
    with (out / "raw_scores.csv").open("x", newline="") as stream:
        writer = None
        for seed_index, seed in enumerate(seeds):
            for step_index, step in enumerate(steps):
                models, odor_raw = {}, {}
                for arm_index, arm in enumerate(arms):
                    states = load_state(seed, step, arm)
                    assert states.shape == (3, 324, 128) and np.isfinite(states).all()
                    models[arm] = fit(states.astype(np.float64), spec)
                    pred = models[arm]["pred"]
                    assert np.isfinite(pred).all()
                    witness[seed_index, step_index, arm_index] = np.concatenate(
                        [pred[fold, test] for fold, test in enumerate(held)])
                    calibration[seed_index, step_index, arm_index] = models[arm]["loss"]
                    odor_raw[arm] = np.stack([
                        np.square(pred[i, test] - odor_truth[test])
                        .mean(axis=0) / variance
                        for i, test in enumerate(held)
                    ])
                    del states
                for row in transfer("s4", seed, step, spec, models, pooled=True):
                    row["visual_nmse"] = row["target"]
                    row["odor_nmse_raw"] = odor_raw[row["arm"]][row["repeat"], row["phase"], row["goal"]]
                    row["odor_nmse"] = row["mirror_error"] if row["phase"] % 2 else row["target"]
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
    np.savez_compressed(out / "heldout_predictions.npz", raw=witness, source_calibration=calibration,
                        seed=seeds, step=steps, arm=arms,
                        held_cells=np.concatenate(held), fold_ends=np.cumsum([len(x) for x in held]))
    (out / "source_manifest.json").write_text(json.dumps(
        dict(goal_key=goal_key, input_hashes=source_hashes,
             diagnostic_sha256=checksum(Path(__file__)), known_answers=True), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        assert check_instrument(*readouts(args.repository))
        print("Aligned, reflected and no-interaction plants passed.")
    else:
        if args.out is None:
            parser.error("--out is required")
        run(args.repository, args.out)
