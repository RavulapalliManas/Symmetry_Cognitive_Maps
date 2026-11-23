#!/bin/bash
# Vast credit watch (parent rule, 20 Nov 2026; billing is credit-only, no automatic card charge). Runs on the Mac
# (the only host with the Vast key). Every TICK s: read credit (vastai show user), log it, and log one ALERT line
# when credit first falls below $25 and below $12. Below $12, while L4d runs, tier-3 jobs stop starting: every 0c_
# file in each pool instance's pending/ moves to queue/deferred/ (reversible); instances left with no work go idle,
# the puller pulls them and their 1-hour watchdog destroys them. 61654242 (L4d) and 61130084 (L4) are never touched.
#   (nohup bash project7_retention/training/credit_watch.sh > /tmp/credit_watch.out 2>&1 < /dev/null &)
set -u -o pipefail
POOL_FILE=${POOL_FILE:-project7_retention/training/pool_instances.txt}
LOG=${LOG:-$HOME/.cache/p7_credit.log}; HB=${HB:-$HOME/.cache/p7_credit_watch.hb}; TICK=${TICK:-600}
mkdir -p "$(dirname "$LOG")"
while true; do
  ts=$(date -u +%FT%TZ)
  c=$(vastai show user --raw 2>/dev/null | python3 -c 'import json,sys; print(round(float(json.load(sys.stdin)["credit"]), 2))' 2>/dev/null)
  if [ -z "$c" ]; then echo "$ts credit UNREADABLE" >> "$LOG"; sleep "$TICK"; continue; fi
  echo "$ts credit \$$c" >> "$LOG"; echo "$ts pid $$ credit \$$c" > "$HB"
  # Alerts re-arm when credit is back above the threshold (a top-up), so every crossing is logged once.
  for th in 25 12; do
    if python3 -c "import sys; sys.exit(0 if $c >= $th else 1)"; then rm -f "$LOG.below$th"; fi
  done
  if python3 -c "import sys; sys.exit(0 if $c < 25 else 1)" && [ ! -f "$LOG.below25" ]; then echo "$ts ALERT below 25: credit \$$c" >> "$LOG"; touch "$LOG.below25"; fi
  if python3 -c "import sys; sys.exit(0 if $c < 12 else 1)"; then
    [ -f "$LOG.below12" ] || { echo "$ts ALERT below 12: credit \$$c: deferring tier-3 (0c_) jobs on the pool" >> "$LOG"; touch "$LOG.below12"; }
    while read -r id host port; do
      [ -z "${id:-}" ] || [ "${id:0:1}" = "#" ] && continue
      [ "$id" = 61654242 ] || [ "$id" = 61130084 ] && continue
      n=$(ssh -n -o ConnectTimeout=20 -o BatchMode=yes -i "$HOME/.ssh/id_ed25519" -p "$port" "root@$host" \
        'cd /workspace/queue && mkdir -p deferred && n=0; for f in pending/0c_*.json; do [ -f "$f" ] && mv "$f" deferred/ && n=$((n+1)); done; echo $n' 2>/dev/null | tail -1)
      [ -n "$n" ] && [ "$n" != 0 ] && echo "$ts $id: $n tier-3 jobs deferred" >> "$LOG"
    done < "$POOL_FILE"
  fi
  sleep "$TICK"
done
