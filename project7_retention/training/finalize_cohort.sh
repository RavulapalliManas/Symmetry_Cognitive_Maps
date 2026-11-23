#!/bin/bash
# Cohort A instance finalizer (parent's overnight rule, 21 Nov 2026; owner rule of 20 Nov: destroy only after every
# output is pulled). Runs on the Mac. Every TICK seconds, for each instance line "<id> <host> <port> <puller>" of
# FIN_FILE (puller = dedicated for 61781421's own loop, pool for pool_puller.sh), destroy it only when ALL hold:
#   1. pending, running and failed are empty in queue/ and in queue2/ (a second worker's queue, when present)
#      (61781421: 008_L4_contrast_a is in done/);
#   2. the last complete pull ended after the newest output file was written
#      (dedicated: the last "full pull ok" line of ~/.cache/p7_pull_61781421_dedicated.log;
#       pool: ~/.cache/p7_lastpull/<id>, written by pool_puller.sh after a successful pull);
#   3. the file lists (find . -type f -printf '%P %s\n' | sort) of /workspace/runs and of cpu-angad's
#      gpu_mirror_<id>/runs are identical: diff output empty;
#   4. the instance label starts with p7-cohortA;
#   5. no /workspace/watchdog/HOLD_REASON on the instance (a reasoned hold, set by a decision, blocks the destroy);
#   6. before the file-list comparison: no rsync on cpu-angad writes that instance's mirror (pgrep -af '[r]sync' lines
#      that name gpu_mirror_<id>/; parent rule, 22 Nov 2026). A stopped Mac-side ssh can leave its rsync running
#      there. When one runs, the finalizer logs the pids and waits for the next tick; it stops nothing.
# Then: vastai destroy -y; for 61781421 stop the dedicated pull loop (pid from ~/.cache/p7_pull_61781421_dedicated.pid);
# remove the pool line from pool_instances.txt.
# A failed check destroys nothing: it is logged (first occurrence per reason) and HOLD stays. Never pulls itself
# (one writer per mirror). Log: ~/.cache/p7_finalize.log; heartbeat ~/.cache/p7_finalize.hb.
#   (nohup bash project7_retention/training/finalize_cohort.sh > /tmp/finalize.out 2>&1 < /dev/null &)   (repo root)
set -u -o pipefail
FIN_FILE=${FIN_FILE:-project7_retention/training/finalize_instances.txt}
POOL_FILE=project7_retention/training/pool_instances.txt
LOG=${LOG:-$HOME/.cache/p7_finalize.log}; HB=$HOME/.cache/p7_finalize.hb; TICK=${TICK:-600}
DRY=${DRY:-0}; ONCE=${ONCE:-0}     # DRY=1: run every check, destroy nothing; ONCE=1: one pass
W=$HOME/.cache/p7_finalize; mkdir -p "$W"
O="-n -o ConnectTimeout=20 -o BatchMode=yes -i $HOME/.ssh/id_ed25519"
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
once() { [ "$(cat "$W/$1.last" 2>/dev/null)" = "$2" ] || { say "$1: $2"; echo "$2" > "$W/$1.last"; }; }
mirror_busy() {  # $1 instance id; prints the rsync lines on cpu-angad that name gpu_mirror_$1/ (empty: none)
  # '[r]sync' matches rsync processes but not this command's own shell, whose text holds '[r]sync'
  ssh -n cpu-angad "pgrep -af '[r]sync' | grep -F 'gpu_mirror_$1/' || true" 2>/dev/null
}
iso2epoch() { python3 -c "import datetime,sys; print(int(datetime.datetime.strptime(sys.argv[1], '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=datetime.timezone.utc).timestamp()))" "$1"; }
while true; do
  left=0; state=""
  while read -r id host port kind; do
    [ -z "${id:-}" ] || [ "${id:0:1}" = "#" ] && continue
    [ -f "$W/$id.destroyed" ] && continue
    left=$((left + 1))
    info=$(ssh $O -p "$port" "root@$host" 'q="/workspace/queue /workspace/queue2"; c() { n=0; for r in $q; do [ -d $r/$1 ] && n=$((n + $(ls $r/$1 | wc -l))); done; echo $n; }; echo $(c pending) $(c running) $(c failed) $(ls /workspace/queue/done | grep -c 008_L4_contrast_a) $(find /workspace/runs -type f -printf "%T@\n" | sort -n | tail -1 | cut -d. -f1)' 2>/dev/null | tail -1)
    if [ -z "$info" ]; then once "$id" "unreachable"; state="$state | $id unreachable"; continue; fi
    read -r pend run failed c8 newest <<< "$info"
    reason=$(ssh $O -p "$port" "root@$host" 'cat /workspace/watchdog/HOLD_REASON 2>/dev/null' 2>/dev/null | grep -v -E "Welcome|Have fun|AI agents" | head -1)
    if [ -n "$reason" ]; then once "$id" "held by HOLD_REASON: $reason"; state="$state | $id held ($reason)"; continue; fi
    if [ "$pend" != 0 ] || [ "$run" != 0 ]; then state="$state | $id working (pending $pend running $run)"; continue; fi
    if [ "$failed" != 0 ]; then once "$id" "NOT DESTROYED: $failed job(s) in queue/failed; HOLD stays"; state="$state | $id failed jobs"; continue; fi
    if [ "$id" = 61781421 ] && [ "$c8" = 0 ]; then once "$id" "NOT DESTROYED: 008_L4_contrast_a not in done/"; state="$state | $id 008 not done"; continue; fi
    if [ "$kind" = dedicated ]; then
      t=$(grep "full pull ok" "$HOME/.cache/p7_pull_61781421_dedicated.log" 2>/dev/null | tail -1 | cut -d' ' -f1)
      pulled=$([ -n "$t" ] && iso2epoch "$t" || echo 0)
    else
      pulled=$(cat "$HOME/.cache/p7_lastpull/$id" 2>/dev/null || echo 0)
    fi
    if [ "${pulled:-0}" -le "${newest:-0}" ]; then state="$state | $id waiting for a pull after the last output"; continue; fi
    busy=$(mirror_busy "$id")
    if [ -n "$busy" ]; then
      once "$id" "waiting: rsync writing gpu_mirror_$id on cpu-angad (pids $(echo "$busy" | awk '{print $1}' | tr '\n' ' ')); nothing stopped"
      state="$state | $id waiting for an rsync into its mirror"; continue
    fi
    ssh $O -p "$port" "root@$host" "cd /workspace/runs && find . -type f -printf '%P %s\n' | sort" 2>/dev/null \
      | grep -v -E "Welcome|Have fun|AI agents" > "$W/$id.instance.txt"
    ssh -n cpu-angad "cd ~/symm/results/project7/gpu_mirror_$id/runs && find . -type f -printf '%P %s\n' | sort" > "$W/$id.mirror.txt" 2>/dev/null
    ni=$(wc -l < "$W/$id.instance.txt" | tr -d ' '); nm=$(wc -l < "$W/$id.mirror.txt" | tr -d ' ')
    if [ "$ni" = 0 ] || ! diff "$W/$id.instance.txt" "$W/$id.mirror.txt" > "$W/$id.diff"; then
      once "$id" "NOT DESTROYED: file lists differ (instance $ni files, mirror $nm files, $(wc -l < "$W/$id.diff" | tr -d ' ') diff lines in $W/$id.diff); HOLD stays"
      state="$state | $id lists differ ($ni vs $nm)"; continue
    fi
    label=$(vastai show instance "$id" --raw 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin).get('label'))" 2>/dev/null)
    case "$label" in p7-cohortA-*) ;; *) once "$id" "NOT DESTROYED: label check failed ($label)"; continue;; esac
    if [ "$DRY" = 1 ]; then say "$id DRY: all checks pass ($ni files both sides); would destroy"; continue; fi
    if vastai destroy instance "$id" -y >> "$LOG" 2>&1; then
      touch "$W/$id.destroyed"
      credit=$(vastai show user --raw 2>/dev/null | python3 -c "import json,sys; print(round(json.load(sys.stdin)['credit'], 2))")
      say "$id DESTROYED ($label): instance $ni files, mirror $nm files, diff empty; pulled at $(date -u -r "$pulled" +%FT%TZ) after newest output $(date -u -r "$newest" +%FT%TZ); credit \$$credit"
      if [ "$kind" = dedicated ]; then
        # stop by the PID file only, after checking the PID still runs the loop (no pattern kills: parent rule, 21 Nov)
        p=$(cat "$HOME/.cache/p7_pull_61781421_dedicated.pid" 2>/dev/null)
        if [ -n "$p" ] && ps -o command= -p "$p" 2>/dev/null | grep -q p7_pull_61781421_dedicated.log; then
          kill "$p" && say "stopped dedicated pull loop pid $p (PID file)"
        else
          say "dedicated pull loop: PID file empty or pid ${p:-none} is not the loop; nothing stopped"
        fi
      else
        grep -v "^$id " "$POOL_FILE" > "$POOL_FILE.tmp" && mv "$POOL_FILE.tmp" "$POOL_FILE" && say "$id removed from pool_instances.txt"
      fi
      left=$((left - 1))
    else
      once "$id" "destroy call failed (see log); retry next tick"
    fi
  done < "$FIN_FILE"
  echo "$(date -u +%FT%TZ) pid $$ left $left$state" > "$HB"
  [ "$left" = 0 ] && { say "all instances finalized; exiting"; exit 0; }
  [ "$ONCE" = 1 ] && exit 0
  sleep "$TICK"
done
