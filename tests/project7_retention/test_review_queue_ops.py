"""Independent review of the GPU queue, the pull script and the idle watchdog (20 November 2026).

Tests marked xfail(strict=True) document a confirmed defect: they assert the safe behaviour and fail on the
current code. Shell tests run the real scripts with stand-in commands (ssh, rsync, nvidia-smi, vastai) on a
temporary folder in place of /workspace; nothing contacts a host. They need GNU bash, find and stat (Linux).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from project7_retention.training import gpu_queue as gq
from project7_retention.training import launch

REPO = Path(__file__).resolve().parents[2]
M7 = 'project7_retention/predictions/M7.json'
linux = pytest.mark.skipif(sys.platform != 'linux', reason='GNU find -printf and stat -c')

# /workspace/watchdog/watchdog.sh as installed on 61130084 (sha256 b2473096..., the same file as the trainer's
# bundle/watchdog.sh.src that watchdog_install.sh copies to every pool instance with its id and idle hours).
# It is not in the repository, so the review keeps a verbatim copy here.
WATCHDOG = r'''#!/bin/bash
# Idle rule (owner, 19 Nov 2026): destroy this instance after 12 idle hours, but only after every output
# file is copied to cpu-angad. Runs from cron every 15 minutes. Disable: touch /workspace/watchdog/HOLD.
# Busy = a CUDA compute process exists, or GPU utilisation above 5 %.
# Pulled = /workspace/watchdog/PULLED is newer than the newest output file (the puller touches it after a
# successful copy). If outputs are not pulled, the instance is never destroyed (costs money, loses nothing).
set -u
export PATH=/opt/instance-tools/bin:/usr/local/bin:/usr/bin:/bin
W=/workspace/watchdog; ID=61130084; IDLE_H=12
now=$(date +%s); ts=$(date -u +%FT%TZ)
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
[ -f $W/last_busy ] || echo $now > $W/last_busy
if [ "${apps:-0}" -gt 0 ] || [ "${util:-0}" -gt 5 ]; then echo $now > $W/last_busy; fi
idle_s=$(( now - $(cat $W/last_busy) ))
newest=$(find /workspace/phase1 /workspace/x0 /workspace/runs /workspace/training_length -type f -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
pulled=$(stat -c %Y $W/PULLED 2>/dev/null || echo 0)
echo "$ts apps=$apps util=$util idle_h=$(( idle_s / 3600 )) newest=${newest:-0} pulled=$pulled hold=$([ -f $W/HOLD ] && echo 1 || echo 0)"
if [ -f $W/HOLD ] || [ -f $W/DESTROY_REQUESTED ]; then exit 0; fi
if [ $idle_s -ge $(( IDLE_H * 3600 )) ] && [ "$pulled" -gt "${newest:-0}" ]; then
  echo "$ts idle ${idle_s}s >= ${IDLE_H}h and outputs pulled: destroying instance $ID" | tee $W/DESTROY_REQUESTED
  vastai destroy instance $ID >> $W/DESTROY_REQUESTED 2>&1
fi
'''
WATCHDOG_SHA = 'b2473096338cee81b3bd5309f454cca9f8dee04be82a0171d2dc2e697db3d192'


def test_watchdog_copy_is_the_installed_file():
    assert hashlib.sha256(WATCHDOG.encode()).hexdigest() == WATCHDOG_SHA


# ---------------------------------------------------------------- stand-ins
def _shims(d: Path, nvidia_hang=False):
    d.mkdir(parents=True, exist_ok=True)
    files = {
        # ssh: "cpu-angad" runs its command here; an instance runs it on $FAKE_WS in place of /workspace;
        # with FAIL_TEST_D set, the instance's "test -d" call fails as a dropped connection does (exit 255).
        'ssh': '#!/bin/bash\ncmd="${@: -1}"\nfor a in "$@"; do [ "$a" = cpu-angad ] && exec bash -c "$cmd"; done\n'
               'cmd="${cmd//\\/workspace/$FAKE_WS}"\n'
               'case "$cmd" in *"test -d"*) [ -n "${FAIL_TEST_D:-}" ] && { echo "ssh: connect: Connection timed out" >&2; '
               'exit 255; };; esac\nexec bash -c "$cmd"\n',
        'rsync': '#!/bin/bash\necho "$*" >> "$RSYNC_LOG"\n',
        'nvidia-smi': '#!/bin/bash\nsleep 1000\n' if nvidia_hang else
                      '#!/bin/bash\ncase "$*" in *compute-apps*) ;; *) echo 0;; esac\n',
        'vastai': '#!/bin/bash\necho "$*" >> "$VAST_LOG"\nexit ${VAST_RC:-0}\n',
    }
    for name, text in files.items():
        (d / name).write_text(text)
        (d / name).chmod(0o755)


def _workspace(tmp: Path, idle_s=7200, output_age=3600):
    ws = tmp / 'ws'
    for sub in ('watchdog', 'runs/M1/abc/seed_00', 'queue/pending', 'queue/running'):
        (ws / sub).mkdir(parents=True, exist_ok=True)
    out = ws / 'runs/M1/abc/seed_00/ckpt_final.pt'
    out.write_text('weights')
    t = time.time() - output_age
    os.utime(out, (t, t))
    (ws / 'watchdog/last_busy').write_text(f'{int(time.time()) - idle_s}\n')
    return ws


def _watchdog(tmp: Path, ws: Path, shim: Path, idle_h=1):
    # The watchdog that is deployed: project7_retention/training/watchdog.sh (review fixes of 20 November 2026);
    # WATCHDOG above stays the verbatim record of the version installed on 61130084.
    deployed = (REPO / 'project7_retention/training/watchdog.sh').read_text()
    text = (deployed.replace('export PATH=/opt/instance-tools/bin', f'export PATH={shim}:/opt/instance-tools/bin')
            .replace('ID=61130084; IDLE_H=12', f'ID=61130084; IDLE_H={idle_h}').replace('/workspace', str(ws)))
    f = tmp / 'watchdog.sh'
    f.write_text(text)
    f.chmod(0o755)
    return f


def _env(tmp, ws, shim, **kw):
    return dict(os.environ, PATH=f'{shim}:{os.environ["PATH"]}', HOME=str(tmp / 'home'), FAKE_WS=str(ws),
                RSYNC_LOG=str(tmp / 'rsync.log'), VAST_LOG=str(tmp / 'vast.log'), **kw)


# ---------------------------------------------------------------- pull, then watchdog
@linux
def test_instance_is_not_destroyed_when_the_pull_skipped_runs(tmp_path):
    shim = tmp_path / 'bin'
    _shims(shim)
    ws = _workspace(tmp_path)
    (tmp_path / 'home').mkdir()
    env = _env(tmp_path, ws, shim, FAIL_TEST_D='1')
    pull = subprocess.run(['bash', str(REPO / 'project7_retention/training/pull_gpu.sh')], env=env,
                          capture_output=True, text=True, timeout=60)
    log = (tmp_path / 'rsync.log').read_text() if (tmp_path / 'rsync.log').exists() else ''
    runs_copied = '/runs/' in log
    wd = subprocess.run(['bash', str(_watchdog(tmp_path, ws, shim))], env=env, capture_output=True, text=True,
                        timeout=60)
    destroyed = (tmp_path / 'vast.log').exists() and 'destroy' in (tmp_path / 'vast.log').read_text()
    print('pull exit', pull.returncode, 'PULLED', (ws / 'watchdog/PULLED').exists(), 'runs copied', runs_copied,
          'watchdog:', wd.stdout.strip())
    assert runs_copied or not destroyed


@linux
def test_pull_then_watchdog_destroys_only_after_a_full_copy(tmp_path):
    """Control for the test above: with no ssh failure, runs/ is copied, PULLED is set, and the idle instance
    is destroyed (the intended path), so the stand-ins reproduce the normal sequence."""
    shim = tmp_path / 'bin'
    _shims(shim)
    ws = _workspace(tmp_path)
    (tmp_path / 'home').mkdir()
    env = _env(tmp_path, ws, shim)
    pull = subprocess.run(['bash', str(REPO / 'project7_retention/training/pull_gpu.sh')], env=env,
                          capture_output=True, text=True, timeout=60)
    assert pull.returncode == 0 and '/workspace/runs/' in (tmp_path / 'rsync.log').read_text()
    assert (ws / 'watchdog/PULLED').exists()
    subprocess.run(['bash', str(_watchdog(tmp_path, ws, shim))], env=env, capture_output=True, timeout=60)
    assert 'destroy instance 61130084' in (tmp_path / 'vast.log').read_text()


@linux
def test_watchdog_keeps_an_unpulled_instance(tmp_path):
    """Control: an output newer than PULLED keeps the idle instance (no destroy call)."""
    shim = tmp_path / 'bin'
    _shims(shim)
    ws = _workspace(tmp_path, output_age=10)
    p = ws / 'watchdog/PULLED'
    p.write_text('')
    t = time.time() - 600
    os.utime(p, (t, t))
    subprocess.run(['bash', str(_watchdog(tmp_path, ws, shim))], env=_env(tmp_path, ws, shim), timeout=60)
    assert not (tmp_path / 'vast.log').exists()


def _empty_workspace(tmp: Path, idle_s=7200):
    ws = _workspace(tmp, idle_s=idle_s)
    (ws / 'runs/M1/abc/seed_00/ckpt_final.pt').unlink()          # folders stay, no file anywhere
    return ws


@linux
def test_watchdog_destroys_an_idle_instance_that_never_produced_an_output(tmp_path):
    """Parent approval (20 Nov 2026): no output file at all, no running job, idle past IDLE_H, PULLED absent:
    the instance counts as pulled and is destroyed."""
    shim = tmp_path / 'bin'
    _shims(shim)
    ws = _empty_workspace(tmp_path)
    assert not (ws / 'watchdog/PULLED').exists()
    wd = subprocess.run(['bash', str(_watchdog(tmp_path, ws, shim))], env=_env(tmp_path, ws, shim),
                        capture_output=True, text=True, timeout=60)
    assert 'never_used=1' in wd.stdout and 'no output ever produced' in wd.stdout
    assert 'destroy instance 61130084' in (tmp_path / 'vast.log').read_text()


@linux
def test_watchdog_keeps_a_never_used_instance_with_a_running_job(tmp_path):
    """Guard: a job in queue/running keeps the instance even with no output file yet."""
    shim = tmp_path / 'bin'
    _shims(shim)
    ws = _empty_workspace(tmp_path)
    (ws / 'queue/running/20261120T000000_M1.json').write_text('{}')
    wd = subprocess.run(['bash', str(_watchdog(tmp_path, ws, shim))], env=_env(tmp_path, ws, shim),
                        capture_output=True, text=True, timeout=60)
    assert 'never_used=0' in wd.stdout
    assert not (tmp_path / 'vast.log').exists()


@linux
def test_watchdog_keeps_an_instance_with_an_output_and_no_pull(tmp_path):
    """Guard: one output file (old, never pulled: no PULLED file) keeps the idle instance."""
    shim = tmp_path / 'bin'
    _shims(shim)
    ws = _workspace(tmp_path, output_age=86400)
    wd = subprocess.run(['bash', str(_watchdog(tmp_path, ws, shim))], env=_env(tmp_path, ws, shim),
                        capture_output=True, text=True, timeout=60)
    assert 'never_used=0' in wd.stdout
    assert not (tmp_path / 'vast.log').exists()


@linux
def test_watchdog_retries_a_failed_destroy(tmp_path):
    shim = tmp_path / 'bin'
    _shims(shim)
    ws = _workspace(tmp_path)
    p = ws / 'watchdog/PULLED'
    p.write_text('')                                         # pulled now: newer than the output
    wd = _watchdog(tmp_path, ws, shim)
    subprocess.run(['bash', str(wd)], env=_env(tmp_path, ws, shim, VAST_RC='1'), timeout=60)
    assert (ws / 'watchdog/DESTROY_REQUESTED').exists()      # first destroy attempted, failed
    first = (tmp_path / 'vast.log').read_text().count('destroy')
    subprocess.run(['bash', str(wd)], env=_env(tmp_path, ws, shim, VAST_RC='0'), timeout=60)
    assert (tmp_path / 'vast.log').read_text().count('destroy') == first + 1


@linux
def test_watchdog_finishes_when_nvidia_smi_hangs(tmp_path):
    shim = tmp_path / 'bin'
    _shims(shim, nvidia_hang=True)
    ws = _workspace(tmp_path)
    p = subprocess.Popen(['bash', str(_watchdog(tmp_path, ws, shim))], env=_env(tmp_path, ws, shim),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        p.wait(timeout=20)
        finished = True
    except subprocess.TimeoutExpired:
        finished = False
    finally:
        if p.poll() is None:
            os.killpg(p.pid, 9)
            p.wait()
    assert finished


# ---------------------------------------------------------------- launcher and queue
def test_launcher_exit_code_reports_a_failed_ensemble(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, 'argv', ['launch', '--experiment', 'M7', '--predictions', M7, '--run', '--runs',
                                      str(tmp_path)])
    monkeypatch.setattr(launch, 'plan', lambda *a, **k: [])
    monkeypatch.setattr(launch, 'record_code', lambda *a, **k: None)
    monkeypatch.setattr(launch, 'execute', lambda *a, **k: 'failed')
    with pytest.raises(SystemExit) as e:
        launch.main()
    assert e.value.code not in (0, None)


def test_queue_job_with_a_failed_ensemble_lands_in_failed(tmp_path):
    code = ('import sys; from project7_retention.training import launch; '
            'launch.plan = lambda *a, **k: []; launch.record_code = lambda *a, **k: None; '
            'launch.execute = lambda *a, **k: "failed"; '
            f'sys.argv = ["launch", "--experiment", "M7", "--predictions", "{M7}", "--run", "--runs", "{tmp_path}/r"]; '
            'launch.main()')
    root = tmp_path / 'q'
    (root / 'pending').mkdir(parents=True)
    json.dump(dict(experiment='M7', argv=[sys.executable, '-c', code], hours=0.1), open(root / 'pending/1_m7.json', 'w'))
    a = argparse.Namespace(root=str(root), code=str(REPO), hb=str(tmp_path / 'hb/w.hb'), tick=0.05,
                           runs=str(tmp_path / 'runs'), exit_when_empty=True)
    gq.cmd_worker(a)
    assert (root / 'failed/1_m7.json').exists()


def test_worker_waits_for_a_job_file_that_is_still_being_written(tmp_path):
    """20 Nov 2026: a worker read a job file while scp was still writing it (empty) and died on the JSON error,
    leaving the job in running/. The worker must wait until the file parses, then run it."""
    import threading
    root = tmp_path / 'q'
    (root / 'pending').mkdir(parents=True)
    f = root / 'pending/1_x.json'
    f.write_text('')                                              # the copy has started, nothing written yet
    job = json.dumps(dict(experiment='X', argv=[sys.executable, '-c', 'pass'], hours=0.0))
    threading.Timer(0.3, lambda: f.write_text(job)).start()
    a = argparse.Namespace(root=str(root), code=str(REPO), hb=str(tmp_path / 'hb/w.hb'), tick=0.05,
                           runs=str(tmp_path / 'runs'), exit_when_empty=True)
    gq.cmd_worker(a)
    assert (root / 'done/1_x.json').exists() and not list((root / 'running').glob('*'))


def test_assign_twice_does_not_queue_an_ensemble_twice(tmp_path):
    pool = ['a', 'b', 'c']
    first, _ = gq.assign('M7', M7, pool, {i: 0.0 for i in pool})
    queued = set()
    for i, jobs in first.items():
        if jobs:
            (tmp_path / i).mkdir()
            json.dump(gq.job_file('M7', M7, jobs, []), open(tmp_path / i / 'x_M7.json', 'w'))
            queued |= {j['id'] for j in jobs}
    second, _ = gq.assign('M7', M7, pool, {i: gq.queued_hours(tmp_path / i) for i in pool})
    again = {j['id'] for js in second.values() for j in js} & queued
    assert not again, f'{len(again)} ensembles queued twice'
