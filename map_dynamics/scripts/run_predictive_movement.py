"""Run the frozen predictive-only movement pilot on the authorized AWS worker."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import yaml
from map_dynamics.predictive_movement import run

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--root', type=Path, required=True)
p.add_argument('--config', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--device', choices=['cpu','cuda'], required=True)
p.add_argument('--deadline-utc', required=True)
p.add_argument('--archive-root')
p.add_argument('--profile', action='store_true')
a = p.parse_args()
c = yaml.safe_load(a.config.read_text())
result = run(a.root, c, a.output, device=a.device,
    deadline=datetime.fromisoformat(a.deadline_utc.replace('Z','+00:00')).timestamp(),
    archive=a.archive_root, profile=a.profile)
print(json.dumps({'status':result['status'], 'jobs':len(result['rows'])}), flush=True)
