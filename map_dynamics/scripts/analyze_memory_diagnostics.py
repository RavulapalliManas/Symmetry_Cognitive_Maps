"""Frozen linear readouts across cue ages, with family-held-out predictions.

Peak plan: 512 MiB process reserve + one 96*25*32*4-byte recording +
six 96*32*4-byte endpoint arrays and their fitting copies < 2 GiB.
No model parameters change. Run on the fleet with MemoryMax=2G.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_decoder(features, labels, roles):
    """Fit every transformation on fitting families alone."""
    features, labels, roles = map(np.asarray, (features, labels, roles))
    if (features.ndim != 2 or len(features) != len(labels) or
            len(roles) != len(labels) or not np.isfinite(features).all()):
        raise ValueError("Invalid decoder arrays")
    fitting = roles == "fitting"
    if not fitting.any() or len(np.unique(labels[fitting])) != 2:
        raise ValueError("Decoder requires both fitting classes")
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000, random_state=0))
    model.fit(features[fitting], labels[fitting])
    return model


def validate_banks(banks):
    """All matched trials retain their labels and whole-family split across ages."""
    reference = next(iter(banks.values()))
    for bank in banks.values():
        n = len(bank["family"])
        if not n or n > 96:
            raise ValueError("Bank exceeds the declared 96-trial memory cap")
        for key in ("roles", "family", "target", "context"):
            if np.asarray(bank[key]).shape != (n,):
                raise ValueError(f"Invalid {key} shape")
        if not set(np.unique(bank["roles"])) <= {"fitting", "validation", "testing"}:
            raise ValueError("Unknown family split role")
        for family in np.unique(bank["family"]):
            if len(np.unique(bank["roles"][bank["family"] == family])) != 1:
                raise ValueError("A family crosses split roles")
        if not np.any(bank["roles"] == "fitting") or not np.any(bank["roles"] == "testing"):
            raise ValueError("Fitting and testing families are required")
        for key in ("roles", "family", "target", "context"):
            if not np.array_equal(bank[key], reference[key]):
                raise ValueError(f"Matched {key} differs across cue ages")


def shuffled_labels(labels, families, seed=0):
    """One fixed permutation within each family preserves its class counts."""
    rng = np.random.default_rng(seed)
    result = np.asarray(labels).copy()
    for family in np.unique(families):
        indices = np.flatnonzero(families == family)
        result[indices] = rng.permutation(result[indices])
    return result


def prediction_rows(features, banks, arm, endpoint, targetkind):
    """Yield predictions, never fitting a transformation on a held-out family."""
    validate_banks(banks)
    ages = sorted(features)
    if set(ages) != set(banks):
        raise ValueError("Feature and bank ages differ")
    target_key = "target" if targetkind == "response" else "context"
    reference = banks[ages[0]]
    labels, roles = reference[target_key], reference["roles"]
    family = reference["family"]
    for age in ages:
        x = features[age]
        if x.shape[0] != len(labels) or x.ndim != 2 or x.shape[1] > 32 or not np.isfinite(x).all():
            raise ValueError("Invalid or oversized endpoint features")

    def score(model, testage, trainage, kind, truth=labels):
        indices = np.flatnonzero(roles == "testing")
        predictions = model.predict(features[testage][indices])
        converged = int(model[-1].n_iter_.max()) < model[-1].max_iter
        for index, prediction in zip(indices, predictions):
            yield {"arm": arm, "endpoint": endpoint, "targetkind": targetkind,
                "trainage": trainage, "testage": testage, "kind": kind,
                "trial": int(index), "family": int(family[index]),
                "truth": int(truth[index]), "original_truth": int(labels[index]),
                "prediction": int(prediction), "converged": converged}

    for trainage in ages:
        model = fit_decoder(features[trainage], labels, roles)
        for testage in ages:
            yield from score(model, testage, trainage, "cross_age")
        del model
    pooled = np.concatenate([features[age] for age in ages])
    model = fit_decoder(pooled, np.tile(labels, len(ages)), np.tile(roles, len(ages)))
    for age in ages:
        yield from score(model, age, ages, "pooled")
    del model, pooled
    if len(ages) > 1:
        for held_age in ages:
            training_ages = [age for age in ages if age != held_age]
            model = fit_decoder(np.concatenate([features[age] for age in training_ages]),
                np.tile(labels, len(training_ages)), np.tile(roles, len(training_ages)))
            yield from score(model, held_age, training_ages, "leave_age_out")
            del model
    null_labels = shuffled_labels(labels, family)
    for age in ages:
        model = fit_decoder(features[age], null_labels, roles)
        yield from score(model, age, age, "label_shuffle", null_labels)
        del model


def aggregate(rows):
    """Recompute every reported accuracy from its saved prediction rows."""
    counts = {}
    for row in rows:
        key = json.dumps([row[k] for k in ("arm", "endpoint", "targetkind", "kind", "trainage", "testage")])
        if key not in counts:
            counts[key] = {k: row[k] for k in ("arm", "endpoint", "targetkind", "kind", "trainage", "testage")}
            counts[key].update(correct=0, n=0, families=set(), converged=True)
        group = counts[key]
        group["correct"] += int(row["prediction"] == row["truth"])
        group["n"] += 1
        group["families"].add(row["family"])
        group["converged"] &= row["converged"]
    for group in counts.values():
        group["accuracy"] = group["correct"]/group["n"]
        group["families"] = len(group["families"])
    return list(counts.values())


def decoder_controls(include_rows=False):
    """Known answers for stable, absent, and sign-flipping linear codes."""
    labels = np.tile([0, 1, 0, 1], 8)
    families = np.repeat(np.arange(8), 4)
    roles = np.where(families < 4, "fitting", "testing")
    bank = {"target": labels, "context": labels.copy(), "family": families, "roles": roles}
    sign = (2*labels-1).astype(np.float32)[:, None]
    controls, all_rows = {}, []
    for name, features in (("constant", {0: np.zeros_like(sign), 2: np.zeros_like(sign)}),
                           ("shared", {0: sign, 2: sign.copy()}),
                           ("sign_flipping", {0: sign, 2: -sign})):
        rows = list(prediction_rows(features, {0: bank, 2: bank}, "synthetic_"+name, "planted", "response"))
        groups = aggregate(rows)
        matrix = [[next(g["accuracy"] for g in groups if g["kind"] == "cross_age" and
                   g["trainage"] == source and g["testage"] == target) for target in (0, 2)] for source in (0, 2)]
        pooled = [r for r in rows if r["kind"] == "pooled"]
        controls[name] = {"cross_age": matrix,
            "pooled": sum(r["truth"] == r["prediction"] for r in pooled)/len(pooled),
            "leave_age_out": [g["accuracy"] for g in groups if g["kind"] == "leave_age_out"]}
        all_rows.extend(rows)
    shuffled = shuffled_labels(labels, families)
    controls["label_shuffle"] = {"seed": 0, "repetitions": 1,
        "family_balance_preserved": all(np.array_equal(np.sort(labels[families == family]),
                 np.sort(shuffled[families == family])) for family in np.unique(families)),
        "boundary": "One null draw is a calibration, not a significance test."}
    if include_rows:
        controls["prediction_rows"] = all_rows
    return controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-wall-seconds", type=int, default=180)
    args = parser.parse_args()
    if not 0 < args.max_wall_seconds <= 180:
        parser.error("Wall limit must be in (0, 180] seconds")
    if not (args.root/"src/map_dynamics").is_dir():
        parser.error("Root must be the map_dynamics package directory")
    started = time.monotonic()

    def stop(signum, frame):
        raise TimeoutError("Frozen readout wall-time limit reached")

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(args.max_wall_seconds)
    source = json.loads((args.calibration/"summary.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    controls = decoder_controls(include_rows=True)
    control_rows = controls.pop("prediction_rows")
    if (controls["shared"]["pooled"] != 1. or controls["constant"]["pooled"] != .5 or
            controls["sign_flipping"]["cross_age"] != [[1., 0.], [0., 1.]]):
        raise ValueError("Planted decoder controls failed")
    (args.output/"controls.json").write_text(json.dumps(controls, indent=2, allow_nan=False)+"\n")
    summaries, unavailable, prediction_count = [], [], 0
    with (args.output/"predictions.jsonl").open("x") as stream:
        for row in control_rows:
            stream.write(json.dumps(row, allow_nan=False)+"\n")
            prediction_count += 1
        for arm in ("visible", "direct_delay", "curriculum"):
            run = next(row for row in source["rows"] if row["arm"] == arm)
            if run["status"] != "complete":
                unavailable.append({"arm": arm, "status": run["status"]})
                continue
            for endpoint in ("initial", "final"):
                features, banks = {}, {}
                expected = [0] if arm == "visible" else source["config"]["cue_ages"]
                if sorted(row["cue_age"] for row in run[endpoint]) != sorted(expected):
                    raise ValueError(f"Missing or duplicated cue ages: {arm}/{endpoint}")
                for report in run[endpoint]:
                    age = report["cue_age"]
                    path = args.calibration/arm
                    with np.load(path/f"bank_age_{age}.npz", allow_pickle=False) as bank:
                        banks[age] = {key: bank[key] for key in ("roles", "family", "target", "context")}
                    with np.load(path/f"{report['checkpoint']}_age_{age}_population.npz", allow_pickle=False) as recording:
                        activity = recording["activity"]
                        if activity.ndim != 3 or activity.shape[0] > 96 or activity.shape[1] > 25 or activity.shape[2] > 32:
                            raise ValueError("Recording exceeds declared shape cap")
                        features[age] = activity[:, -1].copy()
                        del activity
                for targetkind in ("response", "context"):
                    rows = list(prediction_rows(features, banks, arm, endpoint, targetkind))
                    summaries.extend(aggregate(rows))
                    for row in rows:
                        stream.write(json.dumps(row, allow_nan=False)+"\n")
                        prediction_count += 1
                    stream.flush()
                    del rows
                if arm == "visible":
                    unavailable.append({"arm": arm, "endpoint": endpoint,
                        "analysis": "leave_age_out", "reason": "Continuous-cue source has one recorded age."})
                del features, banks
        stream.flush()
    result = {"status": "complete", "analysis": "exploratory_frozen_linear_readouts",
        "rows": summaries, "unavailable": unavailable, "prediction_rows": prediction_count,
        "wall_seconds": time.monotonic()-started,
        "controls": controls, "decoder": {"C": 1, "max_iter": 1000, "random_state": 0,
            "preprocessing": "StandardScaler fitted on fitting families only"},
        "boundary": "Cue age also changes cue location and preceding history. One initialization per arm. A failed linear decoder does not establish absent information."}
    (args.output/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    signal.alarm(0)
    print(json.dumps({"status": result["status"], "prediction_rows": prediction_count,
                      "wall_seconds": result["wall_seconds"]}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
