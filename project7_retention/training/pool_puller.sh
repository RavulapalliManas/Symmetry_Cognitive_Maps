#!/bin/bash
# Automatic pulls for the GPU pool (owner rule, 20 November 2026: pool instances are destroyed after 1 idle hour,
# only after every output is pulled). Runs on the Mac (the only host holding the Vast key in ssh-agent; the pull
# route is Mac -> cpu-angad (ssh -A) -> instance, as pull_gpu.sh). Every TICK seconds, for each line
# "<id> <host> <port>" of POOL_FILE: read the instance's queue folders (file counts only) and the newest output
# time; run project7_retention/training/pull_gpu_<id>.sh when the queue is empty (pending = running = 0) and an
# output is newer than PULLED, or when the last pull is older than EVERY seconds while work runs. An instance
# with a job in failed/ is never treated as empty: HOLD is set on it (no destroy) and the heartbeat says so.
# Also pulls when the done/ count grows (a job finished: its ckpt_final.pt files reach cpu-angad within one TICK).
# Heartbeat: HB (time and the last state of every instance). Stops nothing; never destroys anything.
#   (nohup bash project7_retention/training/pool_puller.sh > /tmp/pool_puller.out 2>&1 < /dev/null &)   (repo root; macOS has no setsid)
# Needs the Mac awake and ssh-agent loaded; if the Mac sleeps, no pull happens and no instance can be destroyed.
set -u -o pipefail
POOL_FILE=${POOL_FILE:-project7_retention/training/pool_instances.txt}
HB=${HB:-$HOME/.cache/p7_pool_puller.hb}
TICK=${TICK:-600}; EVERY=${EVERY:-7200}
mkdir -p "$(dirname "$HB")"
LP=$HOME/.cache/p7_lastpull                      # one file per instance: time of the last good pull (bash 3.2: no maps)
mkdir -p "$LP"
while true; do
  state=""
  while read -r id host port; do
    [ -z "${id:-}" ] || [ "${id:0:1}" = "#" ] && continue
    info=$(ssh -n -o ConnectTimeout=20 -o BatchMode=yes -i "$HOME/.ssh/id_ed25519" -p "$port" "root@$host" \
      'q=/workspace/queue; echo $(ls $q/pending 2>/dev/null | wc -l) $(ls $q/running 2>/dev/null | wc -l) $(ls $q/failed 2>/dev/null | wc -l) $(ls $q/done 2>/dev/null | wc -l) \
       $(find /workspace/runs -type f -printf "%T@\n" 2>/dev/null | sort -n | tail -1 | cut -d. -f1) \
       $(stat -c %Y /workspace/watchdog/PULLED 2>/dev/null || echo 0)' 2>/dev/null | tail -1)
    if [ -z "$info" ]; then state="$state | $id unreachable"; continue; fi
    read -r pend run failed done newest pulled <<< "$info"
    now=$(date +%s); since=$(( now - $(cat "$LP/$id" 2>/dev/null || echo 0) ))
    why=""; note=""
    if [ "${failed:-0}" -gt 0 ]; then   # a failed job: never "empty"; HOLD keeps the watchdog from destroying it
      ssh -n -o ConnectTimeout=20 -o BatchMode=yes -i "$HOME/.ssh/id_ed25519" -p "$port" "root@$host" \
        'touch /workspace/watchdog/HOLD' > /dev/null 2>&1 && note=" FAILED JOBS=$failed: HOLD set, needs a person" \
        || note=" FAILED JOBS=$failed: HOLD NOT SET"
      [ "${newest:-0}" -gt "${pulled:-0}" ] && why="failed job, outputs newer than PULLED"
    elif [ "$pend" = 0 ] && [ "$run" = 0 ] && [ "${newest:-0}" -gt "${pulled:-0}" ]; then why="queue empty, outputs newer than PULLED"; fi
    if [ -z "$why" ] && [ "${done:-0}" -gt "$(cat "$LP/$id.done" 2>/dev/null || echo 0)" ]; then why="a job finished"; fi
    if [ -z "$why" ] && [ $(( pend + run )) -gt 0 ] && [ $since -ge $EVERY ]; then why="periodic pull while running"; fi
    pulled_ok=0
    if [ -n "$why" ]; then
      if bash "project7_retention/training/pull_gpu_$id.sh" < /dev/null > "$HOME/.cache/p7_pull_$id.log" 2>&1; then
        echo $now > "$LP/$id"; echo "${done:-0}" > "$LP/$id.done"; state="$state | $id pulled ($why)$note"; pulled_ok=1
      else
        state="$state | $id PULL FAILED ($why; see ~/.cache/p7_pull_$id.log)$note"
      fi
    else
      state="$state | $id pending=$pend running=$run done=$done failed=$failed newest=$newest pulled=$pulled$note"
      [ "${newest:-0}" -le "${pulled:-0}" ] && pulled_ok=1
    fi
    # Cohort rule (parent, 21 Nov 2026): HOLD keeps an instance until its queue is done; release it when at least one
    # job finished, nothing is pending, running or failed, and every output is pulled. The 1-hour watchdog then acts.
    if [ "$pulled_ok" = 1 ] && [ "$pend" = 0 ] && [ "$run" = 0 ] && [ "${failed:-0}" = 0 ] && [ "${done:-0}" -gt 0 ] && [ "$id" != 61654242 ] && [ "$id" != 61130084 ]; then
      ssh -n -o ConnectTimeout=20 -o BatchMode=yes -i "$HOME/.ssh/id_ed25519" -p "$port" "root@$host" \
        '[ -f /workspace/queue/STOP_RELEASE ] || { [ -f /workspace/watchdog/HOLD ] && rm -f /workspace/watchdog/HOLD && echo released; }' 2>/dev/null \
        | grep -q released && state="$state HOLD released (queue done and pulled)"
    fi
  done < "$POOL_FILE"
  echo "$(date -u +%FT%TZ) pid $$$state" > "$HB.tmp" && mv "$HB.tmp" "$HB"
  sleep "$TICK"
done
