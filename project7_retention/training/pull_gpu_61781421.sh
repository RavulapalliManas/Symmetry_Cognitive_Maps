#!/bin/bash
# Copy every GPU output from Vast.ai instance 61781421 to cpu-angad, then mark it as pulled for the idle watchdog.
#
#   bash project7_retention/training/pull_gpu.sh            # from the Mac; needs the Vast key in ssh-agent
#
# Route: Mac -> cpu-angad (ssh -A) -> instance. No key is stored on cpu-angad or on the instance.
# Destination (one writer, this script only): cpu-angad:~/symm/results/project7/gpu_mirror_61781421/
# The watchdog (/workspace/watchdog/watchdog.sh, cron every 15 min) destroys the instance after 12 idle hours,
# and only when /workspace/watchdog/PULLED is newer than the newest output file. PULLED takes the time at
# which this copy STARTED, so a file written during the copy keeps the instance alive until the next pull.
# One ssh lists the folders; any non-zero ssh or rsync exit stops the pull with PULLED not moved (review fix,
# 20 November 2026: a dropped connection had read as "folder absent" and let PULLED move without the copy).
set -euo pipefail
# Proxy route (22 Nov 2026): the direct route (root@47.55.78.238 -p 15231) fell to about 50 KB/s; one 3.2 MB
# checkpoint took 64.8 s direct and 4.0 s through the Vast proxy.
HOST=root@ssh9.vast.ai; PORT=22762
DEST='~/symm/results/project7/gpu_mirror_61781421'
ssh -A cpu-angad "set -eu; mkdir -p $DEST
  dirs=\$(ssh -o BatchMode=yes -p $PORT $HOST 'for d in phase1 x0 runs training_length; do test -d /workspace/\$d && echo \$d; done; echo LISTED')
  case \"\$dirs\" in *LISTED*) ;; *) echo 'listing failed: PULLED not moved' >&2; exit 1;; esac
  ssh -o BatchMode=yes -p $PORT $HOST 'touch /workspace/watchdog/PULLED.pending'
  for d in \$dirs; do
    [ \"\$d\" = LISTED ] && continue
    rsync -a -e 'ssh -o BatchMode=yes -p $PORT' $HOST:/workspace/\$d/ $DEST/\$d/
  done
  ssh -o BatchMode=yes -p $PORT $HOST 'mv /workspace/watchdog/PULLED.pending /workspace/watchdog/PULLED'
  echo pulled \$(date -u +%FT%TZ) into $DEST; du -sh $DEST"
