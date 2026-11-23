"""project7_retention/analysis/guarded_run.sh records a killed job as FAILED (21 November 2026).

Each case runs a real job under systemd-run and GNU time, as the lanes do. Needs systemd-run (cpu-angad)."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / 'project7_retention' / 'analysis' / 'guarded_run.sh'
pytestmark = pytest.mark.skipif(shutil.which('systemd-run') is None or shutil.which('/usr/bin/time') is None,
                                reason='needs systemd-run and GNU time')


def run(tmp, name, code, marker=True, mem='300M', background=False):
    mk = str(tmp / f'{name}.done') if marker else '-'
    cmd = ['bash', str(SCRIPT), name, str(tmp / f'{name}.log'), str(tmp / 'status.txt'), mk, '--',
           sys.executable, '-c', code]
    env = {**os.environ, 'GUARD_MEM': mem, 'GUARD_BEAT': '1'}
    if background:
        return subprocess.Popen(cmd, env=env)
    return subprocess.run(cmd, env=env).returncode


def status(tmp, name):
    return [line for line in (tmp / 'status.txt').read_text().splitlines() if f' {name} ' in line][-1]


def test_a_clean_job_is_ok(tmp_path):
    rc = run(tmp_path, 'clean', f"open('{tmp_path}/clean.done', 'w').write('done')")
    assert rc == 0 and ' ok ' in status(tmp_path, 'clean')


def test_a_job_killed_by_signal_9_is_failed(tmp_path):
    rc = run(tmp_path, 'sigkill', "import os, signal; os.kill(os.getpid(), signal.SIGKILL)")
    line = status(tmp_path, 'sigkill')
    assert rc == 1 and ' FAILED ' in line and 'terminated by signal 9' in line


def test_a_job_the_memory_cap_kills_is_failed(tmp_path):
    rc = run(tmp_path, 'oom', f"import numpy as np; a = np.ones(int(6e8 / 8)); open('{tmp_path}/oom.done', 'w')",
             mem='100M')
    line = status(tmp_path, 'oom')
    assert rc == 1 and ' FAILED ' in line and 'marker=no' in line


def test_a_job_stopped_from_outside_with_sigterm_is_failed(tmp_path):
    p = run(tmp_path, 'term', f"import time; time.sleep(60); open('{tmp_path}/term.done', 'w')", background=True)
    pattern = '^' + re.escape(sys.executable) + ' -c ' + re.escape(f"import time; time.sleep(60); open('{tmp_path}")
    for _ in range(100):                                    # the python process itself, not its time/nice wrappers
        out = subprocess.run(['pgrep', '-u', str(os.getuid()), '-f', pattern], capture_output=True, text=True).stdout.split()
        if out:
            break
        time.sleep(0.1)
    subprocess.run(['kill', '-TERM', out[0]])
    assert p.wait(timeout=60) == 1
    line = status(tmp_path, 'term')
    assert ' FAILED ' in line and 'terminated by signal 15' in line


def test_exit_zero_without_the_completion_marker_is_failed(tmp_path):
    rc = run(tmp_path, 'nomarker', "print('exits 0 but never writes its marker')")
    line = status(tmp_path, 'nomarker')
    assert rc == 1 and ' FAILED ' in line and 'rc=0' in line and 'marker=no' in line
