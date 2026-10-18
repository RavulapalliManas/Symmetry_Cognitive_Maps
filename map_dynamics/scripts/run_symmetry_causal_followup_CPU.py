"""Run the authorized follow-up serially on the existing AWS CPU host.

The systemd service enforces 2 GiB and two CPUs for this process and its child.
One model is live at a time. Tar uploads stream from disk without loading the
archive into memory. Never terminate this shared host or allocate another host.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from urllib.request import Request, urlopen

import yaml


def write(path, value):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--transport', type=Path, required=True)
    parser.add_argument('--deadline-epoch', type=int, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    source = root/'source'
    protocol_file = source/'map_dynamics/configs/protocols/symmetry_causal_followup_CPU.yaml'
    protocol = yaml.safe_load(protocol_file.read_text())
    deadline = min(args.deadline_epoch, protocol['resources']['original_absolute_stop_epoch'],
                   int(time.time())+protocol['resources']['managed_runtime_seconds'])
    if deadline <= time.time()+300:
        raise TimeoutError('Insufficient authorized time; no extension')
    transport = json.loads(args.transport.read_text())
    output = root/'results'
    output.mkdir(exist_ok=False)
    p = protocol['native_output']
    base = [sys.executable]
    stages = [
        ('native', source, base+['-m', 'project5_symmetry.analysis.native_future_intervention',
         '--manifest', str(root/'prepared/native.json'), '--out', str(output/'native'),
         '--bank-seed', str(p['bank_seed']), '--n-paths', str(p['paths']), '--steps', str(p['frames']),
         '--n-fit', str(p['fitting_paths']), '--n-states', str(p['state_cap']),
         '--max-pairs', str(p['pair_cap']), '--min-match-window', str(p['minimum_matched_recent_inputs']),
         '--max-mem-mib', '512']),
        ('transfer', source/'map_dynamics', base+['-m', 'map_dynamics.transfer_followup',
         '--source', str(root/'inputs/expansion'), '--output', str(output/'transfer'),
         '--legacy-root', str(source/'map_dynamics/legacy_reference'), '--deadline-epoch', str(deadline)]),
        ('withdrawal', source, base+['-m', 'project5_symmetry.experiments.train_room_withdrawal',
         '--protocol', str(root/'prepared/withdrawal.json'), '--out', str(output/'withdrawal'),
         '--updates', str(protocol['withdrawal']['updates']), '--batch-size', str(protocol['withdrawal']['batch']),
         '--threads', '2', '--max-mem-gb', '2', '--stop-epoch', str(deadline), '--save-every', '100']),
    ]
    status = {'protocol_sha256': hashlib.sha256(protocol_file.read_bytes()).hexdigest(),
              'deadline_epoch': deadline, 'started_epoch': time.time(), 'new_instances': 0,
              'archive_exits': [], 'stages': {name: {'status': 'notstarted'} for name, _, _ in stages}}
    status_path = output/'campaign_status.json'
    write(status_path, status)

    def archive(final=False):
        destination = root/'snapshot.tmp.tgz'
        with tarfile.open(destination, 'w:gz') as tar:
            for folder in (output, root/'prepared'):
                for path in sorted(folder.rglob('*')):
                    if path.is_file() and path.suffix not in ('.tmp', '.partial'):
                        tar.add(path, arcname=str(path.relative_to(root)), recursive=False)
            for path in sorted(root.glob('*.log')):
                tar.add(path, arcname=path.name)
            for path in sorted(root.glob('*.err')):
                tar.add(path, arcname=path.name)
        if destination.stat().st_size > protocol['resources']['storage_GiB']*1024**3:
            raise RuntimeError('Archive exceeds the fixed storage cap')
        key = 'final' if final else 'progress'
        with destination.open('rb') as body:
            request = Request(transport[key], data=body, method='PUT',
                              headers={'Content-Length': str(destination.stat().st_size),
                                       'Content-Type': 'application/gzip'})
            with urlopen(request, timeout=90) as response:
                code = response.status
        if code != 200:
            raise RuntimeError('S3 archive did not return HTTP200')
        status['archive_exits'].append({'epoch': time.time(), 'kind': key, 'HTTP': code,
                                       'bytes': destination.stat().st_size})
        write(status_path, status)

    try:
        for name, cwd, command in stages:
            if time.time() >= deadline-300:
                status['stages'][name]['status'] = 'notstarted_deadline'
                continue
            row = status['stages'][name]
            row.update(status='running', command=command, started_epoch=time.time())
            write(status_path, status)
            env = os.environ.copy()
            env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
            env['PYTHONPATH'] = str(source) if name != 'transfer' else str(source/'map_dynamics/src')
            env['MAP_DYNAMICS_LEGACY_ROOT'] = str(source/'map_dynamics/legacy_reference')
            with (output/f'{name}.log').open('w') as log:
                process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
                archived_at = time.monotonic()
                while process.poll() is None:
                    if time.time() >= deadline-120:
                        process.terminate()
                        try:
                            process.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                        row['status'] = 'censored_deadline'
                        break
                    if time.monotonic()-archived_at >= protocol['resources']['stream_archive_seconds']:
                        archive()
                        archived_at = time.monotonic()
                    time.sleep(5)
            row.update(exit_code=process.returncode, finished_epoch=time.time())
            if row['status'] == 'running':
                row['status'] = 'finished' if process.returncode == 0 else 'failed'
            write(status_path, status)
            archive()
            # A failure blocks its own inference; independent experiment branches continue.
    finally:
        status['finished_epoch'] = time.time()
        write(status_path, status)
        archive(final=True)
    return int(any(row.get('exit_code', 1) != 0 for row in status['stages'].values()))


if __name__ == '__main__':
    raise SystemExit(main())
