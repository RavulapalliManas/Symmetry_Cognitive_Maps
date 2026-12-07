"""Reconstruct the frozen seed contrasts from the emitted goal-fold rows."""
from collections import defaultdict
import csv
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np


def risk_terms(pred, visual, odor, variance):
    midpoint = (visual + odor) / 2
    difference = (visual - odor) / 2
    residual = pred - midpoint
    common = np.mean(residual**2 / variance, axis=0)
    split = np.mean(difference**2 / variance, axis=0)
    alignment = np.mean(residual * difference / variance, axis=0)
    return common, split, alignment


def check_decomposition():
    visual = np.array([1., -1.])
    odor = -visual
    view = risk_terms(visual, visual, odor, 1.)
    joint = risk_terms(odor, visual, odor, 1.)
    burden = risk_terms(odor + 3., visual, odor, 1.)
    np.testing.assert_array_equal(view, (1., 1., 1.))
    np.testing.assert_array_equal(joint, (1., 1., -1.))
    np.testing.assert_array_equal(burden, (10., 1., -1.))
    for arm, visual_cost, odor_gain in ((joint, 4., 4.), (burden, 13., -5.), (view, 0., 0.)):
        change_common = arm[0] - view[0]
        change_alignment = arm[2] - view[2]
        assert change_common - 2 * change_alignment == visual_cost
        assert -change_common - 2 * change_alignment == odor_gain
    np.testing.assert_array_equal(risk_terms(odor, visual, visual, 1.), (4., 0., 0.))


def matching_gain(coefs, target):
    square, cross, null = map(float, coefs)
    if null <= target:
        return 0.
    # The first crossing between zero and one is independently bracketed
    # because loss(0) > target and the pooled target is at least loss(1).
    lo, hi = 0., 1.
    assert square - 2 * cross + null <= target + 1e-12
    for _ in range(60):
        mid = (lo + hi) / 2
        if square * mid**2 - 2 * cross * mid + null > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def rebuild_predictions(folder, seeds, steps, arms):
    with np.load(folder / "design.npz", allow_pickle=False) as file:
        goals, mirror, splits, cuts = (file[k] for k in ("goal", "mirror", "splits", "cuts"))
    visual = np.repeat(goals[:, None, :], 4, axis=1)
    odor = visual.copy()
    odor[:, 1::2] = goals[mirror, None, :]
    variance = goals.var(axis=0)
    assert np.all(variance > 0)
    cells = [np.split(row, split) for row, split in zip(splits, cuts, strict=True)]
    held = np.concatenate([test for _, _, test in cells])
    ends = np.cumsum([len(test) for _, _, test in cells])
    slices = [slice(start, end) for start, end in zip([0, *ends[:-1]], ends, strict=True)]
    with np.load(folder / "heldout_predictions.npz", allow_pickle=False) as f:
        for key, intended in (("seed", list(seeds)), ("step", steps), ("arm", arms),
                              ("held_cells", held), ("fold_ends", ends)):
            np.testing.assert_array_equal(f[key], intended)
        raw, source = f["raw"], f["source_calibration"]
    assert raw.shape == (len(seeds), len(steps), len(arms), len(held), 4, 48)
    assert source.shape == (len(seeds), len(steps), len(arms), len(cells), 3, 48)
    assert np.isfinite(raw).all() and np.isfinite(source).all()
    verified = {}
    for i, seed in enumerate(seeds):
        for j, step in enumerate(steps):
            coefs = source[i, j, :, :, :, 24:].mean(axis=(1, 3))
            square, cross, null = coefs.T
            target = float(np.max(square - 2 * cross + null))
            eligible = 0 <= target <= .70 and target <= min(null)
            for k, arm in enumerate(arms):
                gain = matching_gain(coefs[k], target) if eligible else None
                for fold, ((train, _, test), use) in enumerate(zip(cells, slices, strict=True)):
                    p = raw[i, j, k, use]
                    a, b = visual[test], odor[test]
                    raw_v = np.mean((p - a)**2 / variance, axis=0)
                    raw_o = np.mean((p - b)**2 / variance, axis=0)
                    row = dict(eligible=eligible, gain=gain, raw_visual=raw_v, raw_odor=raw_o)
                    if eligible:
                        intercept = goals[train].mean(axis=0)
                        matched = intercept + gain * (p - intercept)
                        common, split, align = risk_terms(matched, a, b, variance)
                        row.update(common=common, split=split, alignment=align,
                                   visual=common + split - 2 * align, odor=common + split + 2 * align)
                    verified[seed, step, arm, fold] = row
    return verified


check_decomposition()
if sys.argv[1:] == ["--check"]:
    print("Reference-frame risk decomposition fixtures passed.")
    raise SystemExit(0)

confirmation = sys.argv[1:] and sys.argv[1] == "--confirmation"
if confirmation:
    from reference_frame_confirmation import ARMS as arms, SEEDS as seeds, STEPS as steps
    folder = Path(sys.argv[2])
else:
    folder = Path(sys.argv[1])
    arms = ("conflict_view", "conflict_joint", "aligned_view", "aligned_joint",
            "aligned_now", "reservoir_conflict")
    seeds = range(981, 989)
    steps = (250, 1000)
expected = set(product(seeds, steps, arms, range(10), range(48), range(1, 4)))
witness = rebuild_predictions(folder, seeds, steps, arms)
scores = defaultdict(list)
keys = set()
with (folder / "raw_scores.csv").open() as stream:
    for row in csv.DictReader(stream):
        seed, step, fold, goal, phase = (int(row[k]) for k in ("seed", "step", "repeat", "goal", "phase"))
        arm = row["arm"]
        key = (seed, step, arm, fold, goal, phase)
        assert row["world"] == "s4" and key in expected and key not in keys
        keys.add(key)
        assert (row["eval"] == "True") == (goal >= 24)
        raw_visual = float(row["target_raw"])
        raw_odor = float(row["odor_nmse_raw"])
        assert isfinite(raw_visual) and isfinite(raw_odor)
        if phase == 2:
            assert abs(raw_visual - raw_odor) < 1e-12
        independent = witness[seed, step, arm, fold]
        assert isclose(raw_visual, independent["raw_visual"][phase, goal], abs_tol=2e-10, rel_tol=0), key
        assert isclose(raw_odor, independent["raw_odor"][phase, goal], abs_tol=2e-10, rel_tol=0), key
        valid = row["eligible"] == "True"
        assert valid == independent["eligible"]
        common = alignment = None
        if valid:
            source, visual, odor, calibration = (float(row[k]) for k in
                                                 ("source", "visual_nmse", "odor_nmse", "cal_target"))
            assert all(map(isfinite, (source, visual, odor, calibration)))
            assert .0 <= calibration <= .70
            assert visual == float(row["target"])
            assert odor == (visual if phase == 2 else float(row["mirror_error"]))
            independent_values = (independent["gain"], independent["visual"][0, goal],
                                  independent["visual"][phase, goal], independent["odor"][phase, goal])
            assert all(isclose(a, b, abs_tol=2e-8, rel_tol=0) for a, b in zip(
                (float(row["gain"]), source, visual, odor), independent_values, strict=True)), key
            common = independent["common"][phase, goal]
            alignment = independent["alignment"][phase, goal]
        else:
            source = visual = odor = None
        if goal >= 24:
            scores[seed, step, arm, phase].append(
                (valid, source, visual, odor, raw_visual, raw_odor, common, alignment))
assert keys == expected, f"Missing {len(expected - keys)} rows"
result, gates = [], []
for seed, step in product(seeds, steps):
    by_arm = {}
    for arm in arms:
        cells = {p: scores[seed, step, arm, p] for p in (1, 2, 3)}
        assert all(len(v) == 240 for v in cells.values())
        assert [[r[0:2] for r in cells[p]] for p in (2, 3)] == [
            [r[0:2] for r in cells[1]]
        ] * 2
        fully_eligible = all(r[0] for r in cells[1])
        source = mean(r[1] for r in cells[1]) if fully_eligible else None
        by_arm[arm] = source
        for group, selection in (("odd", (1, 3)), ("even", (2,)), ("phase1", (1,)), ("phase3", (3,))):
            subset = [item for p in selection for item in cells[p]]
            result.append(dict(seed=seed, step=step, arm=arm, phase=group, source=source,
                               cases=len(subset), eligible_cases=sum(r[0] for r in subset),
                               visual=mean(r[2] for r in subset) if fully_eligible else None,
                               odor=mean(r[3] for r in subset) if fully_eligible else None,
                               raw_visual=mean(r[4] for r in subset), raw_odor=mean(r[5] for r in subset),
                               common_risk=float(mean(r[6] for r in subset)) if fully_eligible else None,
                               frame_alignment=float(mean(r[7] for r in subset)) if fully_eligible else None))
    fitted = [v for v in by_arm.values() if v is not None]
    maximum = max(fitted) if fitted else None
    gap = max(fitted)-min(fitted) if len(fitted) == len(arms) else None
    gates.append(dict(seed=seed, step=step, passed=gap is not None and maximum <= .75 and gap <= .08,
                      maximum=maximum, gap=gap, by_arm=by_arm))

indexed = {(r["seed"],r["step"],r["arm"],r["phase"]): r for r in result}
contrasts = []
for seed, step, phase in product(seeds, steps, ("odd", "even")):
    joint = indexed[seed, step, "conflict_joint", phase]
    view = indexed[seed, step, "conflict_view", phase]
    visual_cost = odor_gain = interaction = change_common = change_alignment = None
    if joint["visual"] is not None and view["visual"] is not None:
        visual_cost = joint["visual"] - view["visual"]
        odor_gain = view["odor"] - joint["odor"]
        interaction = visual_cost + odor_gain
        change_common = joint["common_risk"] - view["common_risk"]
        change_alignment = joint["frame_alignment"] - view["frame_alignment"]
        np.testing.assert_allclose([visual_cost, odor_gain],
                                   [change_common - 2 * change_alignment, -change_common - 2 * change_alignment],
                                   atol=2e-8, rtol=0)
        if phase == "even":
            assert interaction == 0.
    contrasts.append(dict(seed=seed, step=step, phase=phase, visual_cost=visual_cost,
                          odor_gain=odor_gain, interaction=interaction, change_common_risk=change_common,
                          change_frame_alignment=change_alignment))

def phase_summary(step, phase):
    rows = [r for r in contrasts if r["step"] == step and r["phase"] == phase]
    summary = {}
    for field in ("visual_cost", "odor_gain", "interaction"):
        eligible = [r[field] for r in rows if r[field] is not None]
        summary[field] = dict(n=len(eligible), favorable=sum(v > 0 for v in eligible),
                              median=median(eligible) if eligible else None)
    return summary

primary = phase_summary(1000, "odd")
passes_source = all(r["passed"] for r in gates if r["step"] == 1000)
advance = passes_source and all(primary[k]["n"] == 8 and primary[k]["favorable"] >= 7 and
                               primary[k]["median"] >= .05 for k in ("visual_cost", "odor_gain"))
output = dict(total_rows=len(keys), heldout_prediction_reconstruction=True, passed_primary_source=passes_source,
              primary=primary, late_even=phase_summary(1000, "even"), gate_by_seed=gates, contrasts=contrasts,
              endpoint_arms=result)
if confirmation:
    def effect(left_arm, left_goal, right_arm, right_goal):
        values = []
        for seed in seeds:
            left = indexed[seed, 1000, left_arm, "odd"][left_goal]
            right = indexed[seed, 1000, right_arm, "odd"][right_goal]
            values.append(None if left is None or right is None else left-right)
        eligible = [v for v in values if v is not None]
        return dict(n=len(eligible), favorable=sum(v > 0. for v in eligible),
                    median=median(eligible) if eligible else None, seed_values=values)

    contrasts_fresh = {
        "future_odor_advantage_over_current_odor": effect("conflict_now", "odor", "conflict_joint", "odor"),
        "joint_model_odor_preference": effect("conflict_joint", "visual", "conflict_joint", "odor"),
        "joint_odor_advantage_over_reservoir": effect("reservoir_conflict", "odor", "conflict_joint", "odor"),
    }
    def passes(row):
        return passes_source and row["n"] == 12 and row["favorable"] >= 10 and row["median"] >= .05

    relative = all(passes(primary[k]) for k in ("visual_cost", "odor_gain"))
    components = {name: passes(row) for name, row in contrasts_fresh.items()}
    output.update(fresh_contrasts=contrasts_fresh, confirm_relative_tradeoff=relative,
                  passed_component_thresholds=components,
                  support_forecast_specific_odor_preference=relative and all(components.values()))
else:
    output.update(advance_to_fresh_lineages=advance, early_odd=phase_summary(250, "odd"))
(folder / "recount.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
print(json.dumps({k: v for k, v in output.items() if k not in ("gate_by_seed", "contrasts", "endpoint_arms")}, indent=2))
