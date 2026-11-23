#!/bin/bash
# Idle rule (owner, 19 Nov 2026; pool 1 hour, 20 Nov): destroy this instance after IDLE_H idle hours, but only after
# every output file is copied to cpu-angad. Runs from cron every 15 minutes. Disable: touch /workspace/watchdog/HOLD.
# Busy = a CUDA compute process exists, GPU utilisation above 5 %, or nvidia-smi does not answer in 15 s.
# Pulled = /workspace/watchdog/PULLED is newer than the newest output file (the puller touches it after a
# successful copy). If outputs are not pulled, the instance is never destroyed (costs money, loses nothing).
# Review fixes (20 Nov 2026), from the version installed on 61130084:
#   - nvidia-smi runs in the background with a 15 s deadline and is abandoned if it does not answer (a process in
#     state D cannot be killed, so a plain timeout could block): counted busy, ALERT in the log.
#   - Never-used instance (parent approval, 20 Nov 2026): when no output file exists at all (runs/ and the other
#     output folders hold no file) and no job is in queue/running, the instance counts as pulled, so an idle
#     instance that never produced anything is destroyed after IDLE_H. Any output file keeps the PULLED rule.
#   - DESTROYED is written only when "vastai destroy" exits 0. A failed destroy is logged with an ALERT in
#     DESTROY_REQUESTED and the log, and the next run tries again.
# watchdog_install.sh substitutes the ID and IDLE_H of the line below.
set -u -o pipefail
export PATH=/opt/instance-tools/bin:/usr/local/bin:/usr/bin:/bin
W=/workspace/watchdog; ID=61130084; IDLE_H=12
now=$(date +%s); ts=$(date -u +%FT%TZ)
smi() {  # nvidia-smi with a deadline; prints its output, or TIMEOUT
  local f; f=$(mktemp)
  ( nvidia-smi "$@" > "$f" 2>/dev/null; echo $? > "$f.rc" ) < /dev/null > /dev/null 2>&1 &   # off the $(...) pipe
  for _ in $(seq 30); do [ -f "$f.rc" ] && break; sleep 0.5; done
  if [ -f "$f.rc" ]; then cat "$f"; rm -f "$f" "$f.rc"; else echo TIMEOUT; fi
}
apps_out=$(smi --query-compute-apps=pid --format=csv,noheader)
if [ "$apps_out" = TIMEOUT ]; then
  apps=TIMEOUT; util=TIMEOUT
  echo "$ts ALERT nvidia-smi did not answer in 15 s: counted busy"
else
  apps=$(printf '%s\n' "$apps_out" | grep -c .)
  util=$(smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' ')
  [ "$util" = TIMEOUT ] && echo "$ts ALERT nvidia-smi did not answer in 15 s: counted busy"
fi
[ -f $W/last_busy ] || echo $now > $W/last_busy
if [ "$apps" = TIMEOUT ] || [ "$util" = TIMEOUT ] || [ "${apps:-0}" -gt 0 ] || [ "${util:-0}" -gt 5 ]; then echo $now > $W/last_busy; fi
idle_s=$(( now - $(cat $W/last_busy) ))
newest=$(find /workspace/phase1 /workspace/x0 /workspace/runs /workspace/training_length -type f -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
pulled=$(stat -c %Y $W/PULLED 2>/dev/null || echo 0)
runfiles=$(find /workspace/runs -type f 2>/dev/null | head -1 | wc -l | tr -d ' ')
running=$(ls /workspace/queue/running 2>/dev/null | wc -l | tr -d ' ')
never=0; [ -z "${newest:-}" ] && [ "$runfiles" = 0 ] && [ "$running" = 0 ] && never=1   # never produced an output
echo "$ts apps=$apps util=$util idle_h=$(( idle_s / 3600 )) newest=${newest:-0} pulled=$pulled never_used=$never hold=$([ -f $W/HOLD ] && echo 1 || echo 0)"
if [ -f $W/HOLD ] || [ -f $W/DESTROYED ]; then exit 0; fi
if [ $idle_s -ge $(( IDLE_H * 3600 )) ] && { [ "$pulled" -gt "${newest:-0}" ] || [ $never = 1 ]; }; then
  why="outputs pulled"; [ $never = 1 ] && why="no output ever produced"
  echo "$ts idle ${idle_s}s >= ${IDLE_H}h and $why: destroying instance $ID" | tee -a $W/DESTROY_REQUESTED
  if vastai destroy instance $ID >> $W/DESTROY_REQUESTED 2>&1; then
    echo "$ts destroy accepted" | tee -a $W/DESTROY_REQUESTED > $W/DESTROYED
  else
    echo "$ts ALERT vastai destroy failed (exit $?): retry on the next run" | tee -a $W/DESTROY_REQUESTED
  fi
fi
