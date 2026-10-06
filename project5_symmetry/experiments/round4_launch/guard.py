#!/usr/bin/env python3
"""Independent termination guard for the round-4 GPU instance, run on cpu-angad (no AWS credentials here).

  guard.py --receive          payload JSON on stdin (from make_guard_payload.py); stored mode 0600 under
                              ~/symm/round4_train/guard/<instance id>/; starts tmux 'round4-guard-<id>'. URLs never printed.
  guard.py --check --id I     read-only: prints the instance state (DescribeInstances via the pre-signed URL).
  (internal) --run --id I     sleep to the deadline; describe; if the instance still exists, carries the tag
                              Project=symmetry-round4 and is not terminated, call TerminateInstances for that id only.
Own memory < 30 MB."""
import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path.home() / 'symm/round4_train/guard'


def get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read().decode()


def state(p):
    xml = get(p['describe_url'])
    if p['instance_id'] not in xml:
        return 'not-found-with-tag'
    m = re.search(r'<instanceState>\s*<code>\d+</code>\s*<name>([a-z-]+)</name>', xml)
    return m.group(1) if m else 'unknown'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--receive', action='store_true'); ap.add_argument('--check', action='store_true')
    ap.add_argument('--run', action='store_true'); ap.add_argument('--id')
    a = ap.parse_args()
    if a.receive:
        p = json.load(sys.stdin)
        assert re.fullmatch(r'i-[0-9a-f]{8,17}', p['instance_id'])
        d = ROOT / p['instance_id']; d.mkdir(parents=True, exist_ok=False)
        with os.fdopen(os.open(d / 'payload.json', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as f:
            json.dump(p, f)
        print(p['instance_id'], 'deadline', p['deadline'], 'state now', state(p), flush=True)
        subprocess.run(['tmux', 'new-session', '-d', '-s', f"round4-guard-{p['instance_id']}",
                        f"python3 -I {__file__} --run --id {p['instance_id']} >> {d}/guard.log 2>&1"], check=True)
        print('GUARD STARTED', flush=True)
        return
    p = json.loads((ROOT / a.id / 'payload.json').read_text())
    if a.check:
        print(p['instance_id'], 'deadline', p['deadline'], 'state', state(p)); return
    deadline = dt.datetime.fromisoformat(p['deadline']).timestamp()
    while time.time() < deadline:
        time.sleep(min(60, max(1, deadline - time.time())))
    for attempt in range(20):
        try:
            s = state(p)
            print(dt.datetime.utcnow().isoformat(), 'state at deadline', s, flush=True)
            if s in ('terminated', 'shutting-down', 'not-found-with-tag'):
                print('NOTHING TO DO', flush=True); return
            get(p['terminate_url'])
            print('TERMINATE REQUEST ACCEPTED', flush=True); return
        except Exception as e:  # noqa: BLE001
            print(type(e).__name__, flush=True); time.sleep(30)
    raise SystemExit('TERMINATE FAILED')


if __name__ == '__main__':
    main()
