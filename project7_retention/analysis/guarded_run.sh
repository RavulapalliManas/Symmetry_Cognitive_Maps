#!/bin/bash
# Run one job under the 1,900 MB cgroup cap and GNU time, and record whether it really succeeded.
#
#   guarded_run.sh NAME LOG STATUS MARKER -- command args...
#
# A job counts as ok only when all three hold:
#   1. the shell's own exit code ($?) of the systemd-run / time pipeline is 0;
#   2. LOG has no "Command terminated by signal" line (GNU time prints its "Exit status" and %x as 0 for a
#      signal death, so neither of those is trusted);
#   3. MARKER exists after the job (a file the Python job writes as its last act), when MARKER is not "-".
# One line per job is appended to STATUS: "<utc> <NAME> ok|FAILED rc=<$?> signal=<line or none> marker=<yes|no|->".
# The script exits 0 for ok and 1 for FAILED. A heartbeat file STATUS.heartbeat is rewritten every 60 s while the
# job runs. Added 21 November 2026, after a lane logged "exit 0" for a job the cap killed (signal 9).
set -u
NAME=$1; LOG=$2; STATUS=$3; MARKER=$4; shift 4
[ "$1" = "--" ] && shift
MEM=${GUARD_MEM:-1900M}
systemd-run --user --scope -q -p MemoryMax=$MEM /usr/bin/time -v nice -n 19 "$@" > "$LOG" 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
  echo "$(date -u +%FT%TZ) $NAME running (pid $pid)" > "$STATUS.heartbeat"
  sleep ${GUARD_BEAT:-60} & wait $! 2>/dev/null
done
wait $pid
rc=$?
sig=$(grep -m1 "Command terminated by signal" "$LOG" || true)
if [ "$MARKER" = "-" ]; then mk=-; elif [ -e "$MARKER" ]; then mk=yes; else mk=no; fi
if [ $rc -eq 0 ] && [ -z "$sig" ] && [ "$mk" != "no" ]; then verdict=ok; else verdict=FAILED; fi
echo "$(date -u +%FT%TZ) $NAME $verdict rc=$rc signal=${sig:-none} marker=$mk" >> "$STATUS"
echo "$(date -u +%FT%TZ) $NAME finished: $verdict" > "$STATUS.heartbeat"
[ "$verdict" = ok ]
