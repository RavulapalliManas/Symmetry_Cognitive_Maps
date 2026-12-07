"""X4 stage: matched experience schedules and common-phase training."""

from __future__ import annotations

import time

from map_dynamics import objective_comparison as objective
from map_dynamics.preparation import file_hash
from map_dynamics.replay import write_json

from ..manifest import experience_schedule
from ..support import _arm, _load_parent, _new_learner, _write_line


def _x4(legacy, world, config, case, output, all_output, device):
    from map_dynamics.series_tasks import FixedHorizonCueTask
    values = config["X4"]
    schedule = experience_schedule(case["schedule"], values["pretrain_updates_per_regime"])
    write_json(output/"schedule.json", schedule)
    arm = dict(_arm(config, "predictive")) if case["phase"] == "pretrain" else {
        "id": "common", "mode": case["objective"], "rule": "context_specific_rule"}
    learner = _new_learner(legacy, world, config, arm, case["seed"], device)
    tasks = {regime: FixedHorizonCueTask(world, horizon=config["task"]["horizon_transitions"],
        cue_reliability=reliability, cue_contrast=config["task"]["cue_contrast"],
        heading=config["task"]["heading"], rule=arm["rule"])
        for regime, reliability in values["regimes"].items()}
    write_json(output/"regime_contracts.json", {key: task.contract() for key, task in tasks.items()})
    if case["phase"] == "common":
        parent = all_output/case["dependencies"][0]
        _load_parent(learner, parent/"checkpoint_final.pt", optimizer=case["optimizer_mode"] == "continued")
    learner.save(output/"checkpoint_0.pt")
    before = objective.probe(learner, config, arm, case["seed"], output/"validation_0", final=False, recording="endpoints")
    validation = [{"update": 0, "rows": before["rows"]}]
    updates = len(schedule) if case["phase"] == "pretrain" else values["common_updates"]
    with (output/"training.jsonl").open("x") as stream:
        for position in range(updates):
            if case["phase"] == "pretrain":
                entry = schedule[position]
                learner.task = tasks[entry["regime"]]
                # Key all data/noise/action streams by the same regime-bank ID,
                # rather than position, preserving the multiset across schedules.
                learner.updates = entry["bank_index"] + (0 if entry["regime"] == "A" else len(schedule)//2)
            tick = time.perf_counter()
            row = objective.step(learner, config, arm, case["seed"])
            if case["phase"] == "pretrain":
                row.update(schedule_position=position, **entry)
                learner.updates = position+1
            _write_line(stream, row, duration=time.perf_counter()-tick,
                        transitions=4*config["learning"]["batch_families"]*config["task"]["frames"])
            if (position+1) % values["validation_every"] == 0 or position+1 == updates:
                current_task = learner.task
                learner.task = tasks["A"]
                measured = objective.probe(learner, config, arm, case["seed"],
                    output/f"validation_{position+1}", final=False, recording="endpoints")
                learner.task = current_task
                validation.append({"update": position+1, "rows": measured["rows"]})
    learner.save(output/"checkpoint_final.pt")
    learner.task = tasks["A"]
    result = objective.probe(learner, config, arm, case["seed"], output/"final", final=True, recording="endpoints")
    criterion_updates = [point["update"] for point in validation if all(
        row.get("original_actor", 0.) >= values["criterion"] for row in point["rows"])]
    result.update(schedule_sha256=file_hash(output/"schedule.json"),
                  optimizer_mode=case.get("optimizer_mode"), phase=case["phase"],
                  validation_curve=validation, time_to_criterion=criterion_updates[0] if criterion_updates else None,
                  criterion_censored=not bool(criterion_updates),
                  old_prediction_before=[row["raw_RGB_MSE"] for row in before["rows"]],
                  old_prediction_after=[row["raw_RGB_MSE"] for row in validation[-1]["rows"]])
    write_json(output/"results.json", result)
    return result
