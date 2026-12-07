"""X1 stage: supervised training of the X1 arms."""

from __future__ import annotations

import time

from map_dynamics import objective_comparison as objective
from map_dynamics.replay import write_json

from ..support import _new_learner, _write_line


def _x1(legacy, world, config, case, output, device):
    learner = _new_learner(legacy, world, config, case["arm"], case["seed"], device)
    learner.save(output/"checkpoint_0.pt")
    with (output/"training.jsonl").open("x") as stream:
        for _ in range(config["learning"]["rollout_updates"]):
            tick = time.perf_counter()
            row = objective.step(learner, config, case["arm"], case["seed"])
            _write_line(stream, row, duration=time.perf_counter()-tick,
                        transitions=4*config["learning"]["batch_families"]*config["task"]["frames"])
            if learner.updates in config["learning"]["checkpoints_at_updates"]:
                learner.save(output/f"checkpoint_{learner.updates}.pt")
                objective.probe(learner, config, case["arm"], case["seed"],
                                output/f"validation_{learner.updates}", final=False, recording="endpoints")
    result = objective.probe(learner, config, case["arm"], case["seed"], output/"final", final=True, recording="endpoints")
    criterion = .9
    actor = "supervised_context_actor" if case["arm"]["mode"] == "context_supervision_only" else "original_actor"
    result["task_learning"] = ("not_applicable_predictive_only" if actor not in result["rows"][0]
                               else "criterion_passed" if all(row[actor] >= criterion for row in result["rows"])
                               else "criterion_failed")
    write_json(output/"results.json", result)
    return result
