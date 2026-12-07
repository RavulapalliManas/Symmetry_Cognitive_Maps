"""Campaign configuration validation, case manifest, and dependency scheduling."""

from __future__ import annotations

from pathlib import Path

import yaml


def load_config(path):
    config = yaml.safe_load(Path(path).read_text())
    if (config["experiment_id"] != "X0-X5-new-exploratory-program"
            or config["campaign"]["budget_usd"] != 50
            or not 0 < config["campaign"]["max_wall_seconds"] <= 57600
            or config["design"]["initialization_seeds"] != [61, 62, 63]):
        raise ValueError("This runner requires the new fixed USD50 protocol")
    return config


def experience_schedule(name, updates_per_regime):
    if name not in {"AB", "BA", "interleaved"} or not 1 <= updates_per_regime <= 300:
        raise ValueError("Invalid matched experience schedule")
    blocks = {regime: [{"regime": regime, "bank_index": i}
                       for i in range(updates_per_regime)] for regime in "AB"}
    return ([item for pair in zip(blocks["A"], blocks["B"]) for item in pair]
            if name == "interleaved" else blocks[name[0]] + blocks[name[1]])


def cases(config):
    rows = []

    def add(stage, identity, seed=None, dependencies=(), **values):
        rows.append({"id": identity, "stage": stage, "seed": seed,
                     "dependencies": list(dependencies), "status": "notstarted", **values})

    add("X0", "X0_reference")
    seeds = config["design"]["initialization_seeds"]
    for seed in seeds:
        for arm in config["design"]["arms"]:
            identity = f"X1_{arm['id']}_s{seed}"
            add("X1", identity, seed, arm=arm)
    for parent in [row for row in rows if row["stage"] == "X1"]:
        add("X2", parent["id"].replace("X1_", "X2_"), parent["seed"],
            [parent["id"]], arm=parent["arm"])
    for seed in seeds:
        for mode in config["X3"]["modes"]:
            for distance in config["X3"]["cue_positions"]:
                for evidence in config["X3"]["reliabilities"]:
                    add("X3", f"X3_{mode}_{distance}_{evidence}_s{seed}", seed,
                        mode=mode, distance=distance, evidence=evidence)
    for seed in seeds:
        for schedule in config["X4"]["schedules"]:
            parent = f"X4_{schedule}_pretrain_s{seed}"
            add("X4", parent, seed, phase="pretrain", schedule=schedule)
            for objective_mode in config["X4"]["objectives"]:
                for optimizer in config["X4"]["optimizer_modes"]:
                    add("X4", f"X4_{schedule}_{objective_mode}_{optimizer}_s{seed}", seed,
                        [parent], phase="common", schedule=schedule,
                        objective=objective_mode, optimizer_mode=optimizer)
    x5 = config["X5"]
    development = range(x5["development_layout_families"])
    heldout = range(x5["development_layout_families"],
                    x5["development_layout_families"] + x5["heldout_layout_families"])
    for seed in seeds:
        for parent in x5["parents"]:
            source = f"X1_{parent}_s{seed}"
            dev_ids = []
            for family in development:
                for mode in x5["modes"]:
                    identity = f"X5_{parent}_{mode}_layout{family}_s{seed}"
                    dev_ids.append(identity)
                    add("X5", identity, seed, [source], phase="development", parent=parent,
                        mode=mode, layout_family=family, scale=dict(x5["baseline"]))
            predictor = f"X5_{parent}_prospective_s{seed}"
            add("X5", predictor, seed, dev_ids, phase="prospective", parent=parent)
            for family in heldout:
                for mode in x5["modes"]:
                    add("X5", f"X5_{parent}_{mode}_layout{family}_s{seed}", seed,
                        [source, predictor], phase="untouched", parent=parent, mode=mode,
                        layout_family=family, scale=dict(x5["baseline"]))
            for axis, values in x5["scale_axes"].items():
                for value in values:
                    if value == x5["baseline"][axis]:
                        continue
                    scale = dict(x5["baseline"], **{axis: value})
                    for mode in x5["modes"]:
                        add("X5", f"X5_{parent}_{mode}_{axis}{value}_s{seed}", seed,
                            [source], phase="scale", parent=parent, mode=mode,
                            layout_family="scale", scale=scale, axis=axis)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate output owners in the campaign")
    return rows


def dependency_state(case, statuses):
    states = [statuses.get(identity, "notstarted") for identity in case["dependencies"]]
    if any(value in {"failed", "censored", "blocked"} for value in states):
        return "blocked"
    return "ready" if all(value == "complete" for value in states) else "waiting"
