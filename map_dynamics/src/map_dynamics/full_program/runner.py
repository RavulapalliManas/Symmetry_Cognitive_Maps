"""Single-writer exploratory X0--X5 execution on one authorized AWS host.

Peak plan per training network: 512 MiB reserve + 64*N*T*(H+157)*4
graph bytes + 32*parameter_bytes. N<=64, T<=65, H<=500. Enforce
2 GiB in CPU profiling and 8 GiB host/CUDA campaign caps externally.
One network/bank is live at a time. All scientific statuses remain exploratory.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import resource
import signal
import time
import traceback

import torch

from map_dynamics.diagnostics import C2World
from map_dynamics.legacy import LegacyModules
from map_dynamics.preparation import file_hash
from map_dynamics.replay import write_json

from .manifest import cases, dependency_state, load_config
from .stages.x0 import _x0
from .stages.x1 import _x1
from .stages.x2 import _x2
from .stages.x3 import _x3
from .stages.x4 import _x4
from .stages.x5 import _x5
from .support import _profile_config


def run(root, config, output, *, device, stop_epoch, profile=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.is_relative_to(root):
        raise ValueError("Results must live outside the source checkout")
    started = time.time()
    if not 0 < stop_epoch-started <= config["campaign"]["max_wall_seconds"]:
        raise ValueError("A new bounded absolute stop epoch is required")
    if profile:
        if device != "cpu":
            raise ValueError("The engineering profile is CPU-only")
        stop_epoch = min(stop_epoch, started+120)
    elif device != "cuda" or not torch.cuda.is_available():
        raise ValueError("The full campaign requires the authorized CUDA host")
    output.mkdir(parents=True, exist_ok=False)
    manifest = cases(config)
    write_json(output/"manifest.json", manifest)
    for row in manifest:
        (output/row["id"]).mkdir()
        write_json(output/row["id"]/"status.json", row)
    write_json(output/"config.json", config)
    source = {str(path.relative_to(root)): file_hash(path) for directory in ("src", "configs", "legacy_reference")
              for path in sorted((root/directory).rglob("*")) if path.is_file() and "__pycache__" not in path.parts}
    write_json(output/"source_manifest.json", source)
    config = _profile_config(config) if profile else config
    write_json(output/"effective_config.json", config)
    torch.set_num_threads(1 if profile else config["campaign"]["CPU_threads"])
    if device == "cuda":
        properties = torch.cuda.get_device_properties(0)
        torch.cuda.set_per_process_memory_fraction(min(1., config["campaign"]["cuda_memory_GiB"]*2**30/properties.total_memory))
    legacy = LegacyModules(root/"legacy_reference")
    world = C2World(legacy)
    selected = None
    if profile:
        selected = {"X0_reference", "X1_predictive_s61", "X2_predictive_s61",
                    "X3_joint_near_informative_s61", "X4_AB_pretrain_s61",
                    "X4_AB_response_supervision_only_reset_s61", "X5_predictive_full_layout0_s61"}
    statuses = {row["id"]: "notstarted" for row in manifest}
    results = []
    previous_handler = signal.getsignal(signal.SIGALRM)

    def expired(signum, frame):
        raise TimeoutError("Fixed campaign or per-case execution deadline")

    signal.signal(signal.SIGALRM, expired)
    try:
        for row in manifest:
            if selected is not None and row["id"] not in selected:
                continue
            if time.time() >= stop_epoch:
                break
            dependency = dependency_state(row, statuses)
            if row["stage"] == "X2" and (output/row["dependencies"][0]).is_dir():
                if any((output/row["dependencies"][0]).glob("checkpoint_*.pt")):
                    dependency = "ready"
            if dependency != "ready":
                statuses[row["id"]] = "blocked"
                blocked = {**row, "status": "blocked", "reason": "Required parent execution did not complete",
                           "parent_statuses": {key: statuses[key] for key in row["dependencies"]}}
                results.append(blocked)
                write_json(output/row["id"]/"status.json", blocked)
                continue
            destination = output/row["id"]
            status = {**row, "status": "running", "started_epoch": time.time()}
            write_json(destination/"status.json", status)
            statuses[row["id"]] = "running"
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            seconds = min(config["campaign"]["max_case_seconds"][row["stage"]], stop_epoch-time.time())
            signal.setitimer(signal.ITIMER_REAL, max(.001, seconds))
            try:
                if row["stage"] == "X0":
                    value = _x0(root, config, destination, legacy, world)
                elif row["stage"] == "X1":
                    value = _x1(legacy, world, config, row, destination, device)
                elif row["stage"] == "X2":
                    value = _x2(legacy, world, config, row, destination, output, device)
                elif row["stage"] == "X3":
                    value = _x3(legacy, world, config, row, destination, device)
                elif row["stage"] == "X4":
                    value = _x4(legacy, world, config, row, destination, output, device)
                else:
                    value = _x5(legacy, world, config, row, destination, output, device)
                status.update(status="complete", scientific_status="exploratory", result=value)
            except TimeoutError as error:
                status.update(status="censored", error=str(error))
            except FileNotFoundError as error:
                status.update(status="blocked", error=str(error))
            except Exception as error:
                status.update(status="failed", error=repr(error), traceback=traceback.format_exc())
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            status["finished_epoch"] = time.time()
            durations = []
            for path in destination.rglob("training.jsonl"):
                for line in path.read_text().splitlines():
                    metric = json.loads(line)
                    if "training_seconds" in metric:
                        durations.append(metric["training_seconds"])
            performance = {"elapsed_seconds": status["finished_epoch"]-status["started_epoch"],
                "measured_training_updates": len(durations), "training_seconds": float(sum(durations)),
                "training_updates_per_second": len(durations)/sum(durations) if sum(durations) else None,
                "process_RSS_highwater_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
            if device == "cuda":
                performance.update(CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                   CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved())
            write_json(destination/"performance.json", performance)
            write_json(destination/"status.json", status)
            statuses[row["id"]] = status["status"]
            results.append(status)
            summary = {"engineering_only": profile, "stop_epoch": stop_epoch,
                       "registered": len(manifest), "status_counts": {name: list(statuses.values()).count(name)
                           for name in ("notstarted", "running", "complete", "failed", "censored", "blocked")},
                       "rows": results, "hypotheses_supported": False}
            write_json(output/"campaign_status.json", summary)
            print(json.dumps({"case": row["id"], "status": status["status"], "counts": summary["status_counts"]}), flush=True)
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
    summary = {"engineering_only": profile, "stop_epoch": stop_epoch, "registered": len(manifest),
               "status_counts": {name: list(statuses.values()).count(name)
                                 for name in ("notstarted", "running", "complete", "failed", "censored", "blocked")},
               "rows": results, "hypotheses_supported": False, "execution_finished": True,
               "expected_profile_cases": sorted(selected) if selected is not None else [],
               "profile_complete": all(statuses[key] == "complete" for key in selected) if selected is not None else None,
               "full_program_scientifically_complete": False}
    write_json(output/"campaign_status.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="full_program.py")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
    parser.add_argument("--stop-epoch", type=float, required=True)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    path = args.config if args.config.is_absolute() else args.root/args.config
    result = run(args.root, load_config(path), args.out, device=args.device,
                 stop_epoch=args.stop_epoch, profile=args.profile)
    if args.profile and not result["profile_complete"]:
        raise SystemExit(1)
