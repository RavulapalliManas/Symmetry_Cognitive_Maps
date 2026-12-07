import argparse
import csv
import hashlib
import json
import math
import resource
from pathlib import Path
from statistics import mean


def unique_index(rows, fields):
    index = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in index:
            raise ValueError(f"Duplicate source key: {key}")
        index[key] = row
    return index


def number(raw):
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def mean_present(values):
    present = [value for value in values if value is not None]
    return mean(present) if present else None


def summary(values):
    return {
        "n_finite": sum(value is not None for value in values),
        "n_missing": sum(value is None for value in values),
        "mean": mean_present(values),
        "positive": sum(value is not None and value > 0 for value in values),
        "negative": sum(value is not None and value < 0 for value in values),
    }


def exact_orbit_floor(order):
    # A frozen representation shared across all copies permits a single output.
    target = [1.0] + [0.0] * (order - 1)
    shared_output = mean(target)
    return mean((value - shared_output) ** 2 for value in target) / mean(
        value * value for value in target
    )


def count_difference(first, second):
    return sorted(set(first) - set(second), key=int)


def score(data):
    manifest = {}

    def read(filename):
        source = data / filename
        manifest[filename] = hashlib.sha256(source.read_bytes()).hexdigest()
        with source.open(newline="") as stream:
            return list(csv.DictReader(stream))

    groups = {"s2": ("c2", 2, 0.80), "s4": ("c4", 4, 0.75)}
    signals = ("full", "parity", "axis", "const")
    goal = unique_index(
        (
            row for row in read("goal_transfer.csv")
            if row["condition"] in groups
            and row["group"] == groups[row["condition"]][0]
            and row["hd_mode"] in signals
        ),
        ("condition", "hd_mode", "seed"),
    )
    phase_source = [row for row in read("phase_block_fresh.csv") if row["condition"] == "s2"]
    phase_source += [dict(row, condition="s4") for row in read("phase_s4_c4_block.csv")]
    phase = unique_index(phase_source, ("condition", "hd_mode", "seed"))
    conditions, pair_contrasts = {}, {}
    for arena, (_, order, phase_minimum) in groups.items():
        conditions[arena] = {}
        for signal in signals:
            per_seed = {}
            for key, row in sorted(goal.items()):
                if key[:2] != (arena, signal):
                    continue
                phase_row = phase.get(key, {})
                per_seed[key[2]] = {
                    "phase": number(phase_row.get("phase_acc")),
                    "within_copy_r2": number(row["transfer_0"]),
                    "copy_spillover": {str(i): number(row[f"leak_{i}"]) for i in range(1, order)},
                }
            conditions[arena][signal] = {
                "n_goal_rows": len(per_seed),
                "readability_exceptions": [
                    seed for seed, row in per_seed.items()
                    if row["phase"] is None or row["phase"] < phase_minimum
                ],
                "phase": summary([row["phase"] for row in per_seed.values()]),
                "within_copy_r2": summary([row["within_copy_r2"] for row in per_seed.values()]),
                "within_copy_r2_at_least_0.70": sum(
                    row["within_copy_r2"] is not None and row["within_copy_r2"] >= 0.70
                    for row in per_seed.values()
                ),
                "phase_only_seeds": sorted(
                    key[2] for key in phase if key[:2] == (arena, signal) and key not in goal
                ),
                "copy_spillover": {
                    str(i): summary([row["copy_spillover"][str(i)] for row in per_seed.values()])
                    for i in range(1, order)
                },
                "per_seed": per_seed,
            }
        full = conditions[arena]["full"]["per_seed"]
        parity = conditions[arena]["parity"]["per_seed"]
        pair_contrasts[arena] = {
            "full_only_seeds": count_difference(full, parity),
            "parity_only_seeds": count_difference(parity, full),
            "copies": {},
        }
        for i in range(1, order):
            index = str(i)
            differences = {}
            for seed in sorted(set(full) & set(parity)):
                a = parity[seed]["copy_spillover"][index]
                b = full[seed]["copy_spillover"][index]
                differences[seed] = a - b if a is not None and b is not None else None
            pair_contrasts[arena]["copies"][index] = summary(list(differences.values())) | {
                "per_seed": differences
            }

    s4 = conditions["s4"]
    amplitudes = {
        signal: [row["mean"] for row in s4[signal]["copy_spillover"].values()]
        for signal in ("const", "axis", "full")
    }
    gate_a = (
        all(value is not None for values in amplitudes.values() for value in values)
        and min(amplitudes["const"]) >= 0.8
        and amplitudes["axis"][1] >= 0.8
        and abs(amplitudes["axis"][0]) < 0.30
        and abs(amplitudes["axis"][2]) < 0.30
        and max(map(abs, amplitudes["full"])) < 0.10
    )

    fits = unique_index(
        (
            row for row in read("kernel_theory_fits.csv")
            if row["kind"] == "trained" and row["hd"] == "full"
            and row["arena"] in groups and row["group"] == groups[row["arena"]][0]
        ),
        ("arena", "seed", "target", "lam_rel", "sym"),
    )
    kernel = {}
    gate_b = True
    for arena, (_, order, _) in groups.items():
        expected = exact_orbit_floor(order)
        assert abs(expected - (order - 1) / order) < 1e-12
        kernel[arena] = {}
        for ridge in ("0.001", "1e-05"):
            kernel[arena][ridge] = {}
            for target in ("inv", "spec"):
                native, averaged = {}, {}
                for (w, seed, task, reg, sym), row in fits.items():
                    if (w, task, reg) == (arena, target, ridge):
                        if sym not in {"0", "1"}:
                            raise ValueError(f"Unexpected averaging flag: {sym}")
                        (native if sym == "0" else averaged)[seed] = row
                if set(native) != set(averaged) or not native:
                    raise ValueError(f"Incomplete {arena} {ridge} {target}: {native.keys()} vs {averaged.keys()}")
                floor = 0.0 if target == "inv" else expected
                differences, native_errors, averaged_errors = {}, [], []
                for seed in sorted(native):
                    a = number(native[seed]["Emeas_P16"])
                    b = number(averaged[seed]["Emeas_P16"])
                    measured_floor = number(averaged[seed]["floor_G"])
                    gate_b &= measured_floor is not None and abs(measured_floor - floor) < 1e-6
                    native_errors.append(a)
                    averaged_errors.append(b)
                    differences[seed] = b - a if a is not None and b is not None else None
                kernel[arena][ridge][target] = {
                    "average_minus_native": summary(list(differences.values())),
                    "native": summary(native_errors),
                    "averaged": summary(averaged_errors),
                    "per_seed_difference": differences,
                }

    return {
        "source_sha256": manifest,
        "gates": {"recorded_copy_convention": gate_a, "exact_target_floor": gate_b},
        "readout_by_condition": conditions,
        "parity_minus_full": pair_contrasts,
        "kernel_P16": kernel,
        "peak_rss_bytes_macos": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


parser = argparse.ArgumentParser()
parser.add_argument("data", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
result = score(args.data)
args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
print("Gates", result["gates"])
for arena, conditions in result["readout_by_condition"].items():
    for signal, rows in conditions.items():
        print(arena, signal, "n", rows["n_goal_rows"], "phase", rows["phase"],
              "low-phase seeds", rows["readability_exceptions"], "within-gate count",
              rows["within_copy_r2_at_least_0.70"], "spillover",
              [(k, v["mean"]) for k, v in rows["copy_spillover"].items()])
    for copy, row in result["parity_minus_full"][arena]["copies"].items():
        print(arena, "parity-full copy", copy, {k: v for k, v in row.items() if k != "per_seed"})
    for ridge, targets in result["kernel_P16"][arena].items():
        for target, rows in targets.items():
            print(arena, "ridge", ridge, target, "native", rows["native"]["mean"],
                  "averaged", rows["averaged"]["mean"], "delta", rows["average_minus_native"])
if not all(result["gates"].values()):
    raise SystemExit(2)
