"""Recompute saved series endpoints on the CPU fleet, never retrain a network.

Read one bank/checkpoint/episode at a time. Peak plan: 512 MiB runtime reserve
+ 96*65*(147+14+64)*8 bytes, below a 2 GiB managed-process cap. One writer owns
the new analysis directory. Preserve every declared row, including failures.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    summary = json.loads((args.pilot/"summary.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    table = []
    for run in summary["runs"]:
        source = args.pilot/run["arm_id"]
        row = {"arm_id": run["arm_id"], "experiment": run["experiment"], "seed": run["seed"],
               "kind": run["arm"]["kind"], "status": run["status"], "updates": run.get("updates", 0),
               "parent": run["arm"].get("parent"), "parent_training_updates": run.get("parent_training_updates"),
               "initial_accuracy": None, "final_accuracy": None, "test_trials": None, "test_families": None,
               "initial_mean_return": None, "final_greedy_return": None, "final_sampled_return": None,
               "final_mean_checks": None, "terminated_greedy": None, "truncated_greedy": None}
        if run["status"] == "complete" and row["kind"] != "active":
            with np.load(source/"bank.npz") as bank:
                testing = bank["roles"] == "testing"
                target = bank["target"][testing]
                row["test_trials"] = int(testing.sum())
                row["test_families"] = len(np.unique(bank["family"][testing]))
            for endpoint in ("initial", "final"):
                checkpoint = torch.load(source/f"checkpoint_{endpoint}.pt", map_location="cpu", weights_only=True)
                with np.load(source/f"{endpoint}_population.npz") as population:
                    state = torch.from_numpy(population["activity"][testing, -1])
                logits = linear(state, checkpoint["model"]["actor.weight"], checkpoint["model"]["actor.bias"])
                accuracy = float(np.mean(logits.argmax(-1).numpy() == target))
                reported = run[f"{endpoint}_diagnostics"]["policy_accuracy"]
                if accuracy != reported:
                    raise ValueError(f"Saved-state accuracy disagrees with reported endpoint: {run['arm_id']} {endpoint}")
                row[f"{endpoint}_accuracy"] = accuracy
                del checkpoint, state, logits
        elif run["status"] == "complete":
            for directory, key in (("initial", "initial_mean_return"), ("greedy", "final_greedy_return"),
                                   ("sampled", "final_sampled_return")):
                returns, checks, terminated, truncated = [], [], 0, 0
                reported = run["initial_behavior" if directory == "initial" else f"final_{directory}"]
                for episode in reported["episodes"]:
                    with np.load(source/directory/f"episode_{episode['episode']:03d}.npz") as data:
                        returns.append(math.fsum(data["rewards"].tolist()))
                        checks.append(int(np.sum(data["obs"][0, :, 2] == 1)))
                    terminated += int(episode["terminated"])
                    truncated += int(episode["truncated"])
                row[key] = float(np.mean(returns))
                if directory == "greedy":
                    row["final_mean_checks"] = float(np.mean(checks))
                    row["terminated_greedy"], row["truncated_greedy"] = terminated, truncated
        table.append(row)
    report = {"source_status": summary["status"], "declared_rows": len(table),
        "status_counts": dict(Counter(row["status"] for row in table)),
        "network_initialization_seeds": sorted({row["seed"] for row in table}),
        "rows": table, "scientific_hypotheses_supported": False,
        "boundary": "Matched seed comparisons; frozen-parent probes are not independent networks. No confirmatory inference."}
    (args.output/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    with (args.output/"endpoints.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(json.dumps({key: report[key] for key in ("source_status", "declared_rows", "status_counts", "network_initialization_seeds")}))


if __name__ == "__main__":
    main()
