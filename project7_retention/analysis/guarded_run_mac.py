"""Run one exploratory analysis job on the Mac under a memory cap, a slot limit and nice 19.

    python3 project7_retention/analysis/guarded_run_mac.py NAME LOG STATUS -- command args...

Owner permission (22 Nov 2026): the Mac may run exploratory analyses with RAM limits. Registered scoring stays on
cpu-angad, so its environment stays the one of record (cpu-angad torch 2.14.1, Mac torch 2.6.0).
The Mac has 16 GB shared with the desktop and the agents, hence one slot by default. macOS has no cgroups, so a psutil watchdog enforces the cap:
it sums the RSS of the job's whole process tree every 2 s and kills the tree if the sum exceeds P7_MAC_MEM_MB
(default 2000). At most P7_MAC_SLOTS jobs (default 1) run at once, through lock files in ~/.p7_mac_slots. A job does
not start while the Mac's available memory is below P7_MAC_MIN_FREE_MB (default 2500); it waits. BLAS/OMP threads are
set to 4. One line per job is appended to STATUS: "<utc> NAME ok|FAILED rc=<rc> killed=<reason or none> peak_mb=<n>".
"""
import fcntl, os, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

import psutil

CAP = int(os.environ.get('P7_MAC_MEM_MB', 2000))
SLOTS = int(os.environ.get('P7_MAC_SLOTS', 1))
MIN_FREE = int(os.environ.get('P7_MAC_MIN_FREE_MB', 2500))
SLOT_DIR = Path.home() / '.p7_mac_slots'


def now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def take_slot():
    SLOT_DIR.mkdir(exist_ok=True)
    while True:
        if psutil.virtual_memory().available / 2**20 >= MIN_FREE:
            for i in range(SLOTS):
                fh = open(SLOT_DIR / f'slot{i}', 'w')
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return fh
                except BlockingIOError:
                    fh.close()
        time.sleep(15)


def tree_rss_mb(proc):
    total = 0
    for p in [proc] + proc.children(recursive=True):
        try:
            total += p.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total / 2**20


def main():
    name, log, status = sys.argv[1:4]
    cmd = sys.argv[5:] if sys.argv[4] == '--' else sys.argv[4:]
    slot = take_slot()
    env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
               VECLIB_MAXIMUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')
    with open(log, 'w') as out:
        p = subprocess.Popen(['nice', '-n', '19'] + cmd, stdout=out, stderr=subprocess.STDOUT, env=env)
        proc, peak, killed = psutil.Process(p.pid), 0.0, 'none'
        while p.poll() is None:
            rss = tree_rss_mb(proc)
            peak = max(peak, rss)
            if rss > CAP:
                killed = f'memory {rss:.0f}MB>{CAP}MB'
                for c in proc.children(recursive=True) + [proc]:
                    try:
                        c.kill()
                    except psutil.NoSuchProcess:
                        pass
                break
            time.sleep(2)
        rc = p.wait()
    slot.close()
    verdict = 'ok' if rc == 0 and killed == 'none' else 'FAILED'
    with open(status, 'a') as s:
        s.write(f'{now()} {name} {verdict} rc={rc} killed={killed} peak_mb={peak:.0f}\n')
    sys.exit(0 if verdict == 'ok' else 1)


if __name__ == '__main__':
    main()
