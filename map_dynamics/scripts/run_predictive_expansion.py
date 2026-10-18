"""Run the separately authorized expanded predictive study on AWS."""
import argparse
from datetime import datetime
from pathlib import Path
import yaml
from map_dynamics.predictive_expansion import run

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,required=True)
p.add_argument('--config',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--deadline-utc',required=True)
p.add_argument('--archive-root',required=True)
p.add_argument('--prepare',action='store_true')
p.add_argument('--preparation',type=Path)
a=p.parse_args()
deadline=datetime.fromisoformat(a.deadline_utc.replace('Z','+00:00')).timestamp()
result=run(a.root,yaml.safe_load(a.config.read_text()),a.output,deadline=deadline,
           archive=a.archive_root,preparation=a.preparation,prepare=a.prepare)
if result is not None and result['status']!='complete':
    raise SystemExit(2)
