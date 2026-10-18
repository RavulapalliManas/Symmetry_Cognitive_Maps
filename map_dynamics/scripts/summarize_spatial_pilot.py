"""Recompute held-out policy accuracy, one saved network at a time on cpu-angad.

Memory: one checkpoint plus one population file, at most 384*17*(147+64)*4
bytes of numeric recordings, below 6 MiB, plus a 512 MiB Python/Torch reserve.
Run under MemoryMax=2G with one BLAS thread. No cross-network arrays accumulate.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


root = Path(sys.argv[1])
summary = json.loads((root / "summary.json").read_text())
config = json.loads((root / "manifest.json").read_text())["config"]
rows = []
for run in summary["runs"]:
    row = {"arm_id": run["arm_id"], "seed": run["seed"], "status": run["status"],
           "updates": run.get("updates", 0), "policy_accuracy": None,
           "initial_policy_accuracy": None, "n_testing_trials": None, "n_testing_families": None,
           "bayes_decision_accuracy": None, "diagnostic_update": None, "criterion_met": None}
    directory = root / run["arm_id"]
    diagnostics = directory / "diagnostics.jsonl"
    if diagnostics.exists():
        records = [json.loads(line) for line in diagnostics.read_text().splitlines()]
        with np.load(directory / "bank.npz") as bank:
            target, roles, families = bank["target"], bank["roles"], bank["family"]
        testing = roles == "testing"
        row["n_testing_trials"] = int(testing.sum())
        row["n_testing_families"] = len(np.unique(families[testing]))
        for index in sorted({0, len(records)-1}):
            record = records[index]
            update = record["update"]
            checkpoint = torch.load(directory / f"checkpoint_{update:06d}.pt", map_location="cpu", weights_only=True)
            with np.load(directory / "population" / f"update_{update:06d}.npz") as population:
                states = torch.from_numpy(population["activity"][:, -1].copy())
            weights = checkpoint["model"]
            choices = F.linear(states, weights["actor.weight"], weights["actor.bias"]).argmax(-1).numpy()
            accuracy = float(np.mean(choices[testing] == target[testing]))
            if accuracy != record["policy_accuracy"]:
                raise ValueError(f"CPU recomputation disagrees with saved CUDA accuracy: {run['arm_id']} update {update}")
            if index == 0:
                row["initial_policy_accuracy"] = accuracy
            if index == len(records)-1:
                task = checkpoint["contract"]["task"]
                q = task["effective_cue_reliability"] if task["cue_contrast"] and task["cue_duration"] else .5
                row.update(policy_accuracy=accuracy, diagnostic_update=update,
                           bayes_decision_accuracy=max(q, 1-q))
            del checkpoint, weights, states, choices
        if (run["arm"]["id"] == "near_immediate" and run["status"] == "complete_pilot_arm"
                and row["diagnostic_update"] == config["updates"]):
            row["criterion_met"] = row["policy_accuracy"] >= config["immediate_recognition_criterion"]
    rows.append(row)

with (root / "policy_summary.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
report = {"pilot_status": summary["status"], "declared_runs": len(rows),
          "attempted_runs": sum(row["status"] != "not_started" for row in rows),
          "completed_runs": sum(row["status"] == "complete_pilot_arm" for row in rows),
          "independent_seeds": sorted({row["seed"] for row in rows}),
          "recognition_eligible_runs": sum(row["criterion_met"] is not None for row in rows),
          "recognition_passed_runs": sum(row["criterion_met"] is True for row in rows),
          "rows": rows, "scientific_hypotheses_supported": False,
          "recomputation": "CPU_linear_policy_from_recorded_state_and_checkpoint_verified_equal_to_CUDA_diagnostics"}
(root / "policy_summary.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
