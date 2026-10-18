"""Run the X1 comparison or one CPU engineering profile; no provisioning."""
import argparse
from datetime import datetime
from pathlib import Path
import json

import yaml

from map_dynamics.objective_comparison import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-wall-seconds", type=int, default=120)
    parser.add_argument("--archive-root")
    parser.add_argument("--allocation-deadline-utc", help="Actual VM allocation expiry in ISO8601 UTC")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    deadline = (datetime.fromisoformat(args.allocation_deadline_utc.replace("Z", "+00:00")).timestamp()
                if args.allocation_deadline_utc else None)
    result = run(args.root, config, args.output, profile=args.profile, device=args.device,
        max_wall_seconds=args.max_wall_seconds, archive_root=args.archive_root, allocation_deadline=deadline)
    print(json.dumps({"status": result["status"], "engineering_only": result["engineering_only"],
        "networks": len(result["rows"]), "wall_seconds": result["wall_seconds"],
        "final_testing_opened": result["final_testing_opened"]}), flush=True)


if __name__ == "__main__":
    main()
