#!/bin/bash
# Mac side, transport only: stream one finished L40S job to cpu-angad, verify, start its analyses.
#   usage: fetch_job.sh <job>       (j1_main j4_a2 j5_d1 j5_d3 j2_learned j3_comp)
# The L40S accepts SSH only from this Mac's IP, so the bytes pass through here; nothing is stored.
set -u
JOB=$1
GPU="ssh -o BatchMode=yes -o ConnectTimeout=60 -o ServerAliveInterval=15 -i $HOME/.ssh/symm_aws_ed25519 ubuntu@18.227.13.55"
CPU="ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=15 -i $HOME/.ssh/google_compute_engine manasvenkatasairavulapalli@34.44.183.8"

# An unreachable L40S is an error, not "not finished": the Mac's IP can change (it did at ~13:40 UTC
# on 2026-10-02) and the security group admits listed IPs only.
$GPU true 2>/dev/null || { echo "$JOB: L40S unreachable (IP now $(curl -s --max-time 10 https://checkip.amazonaws.com))"; exit 4; }

# Each job's END line lives in its own lane's log. q2.log also holds a stale "END j5_d1 exit 1" from
# the 12:12 OOM, so j5_d1 must be read from lane1.log only.
case $JOB in j1_main|j5_d1|j3_comp) LOG=lane1.log ;; *) LOG=q2.log ;; esac
done_line=$($GPU "grep -h '=== END $JOB exit' ~/symm/runs/$LOG 2>/dev/null | tail -1")
echo "$JOB: ${done_line:-not finished}"
case "$done_line" in *"exit 0"*) ;; *) exit 1 ;; esac

n_gpu=$($GPU "find ~/symm/runs/$JOB -name ckpt_final.pt | wc -l")
$GPU "tar -C ~/symm/runs -cf - $JOB $JOB.log" | $CPU "mkdir -p ~/symm/runs_l40s && tar -C ~/symm/runs_l40s -xf -" || exit 2
n_cpu=$($CPU "find ~/symm/runs_l40s/$JOB -name ckpt_final.pt | wc -l")
echo "$JOB: ckpt_final.pt on L40S $n_gpu, on cpu-angad $n_cpu"
[ "$n_gpu" -gt 0 ] && [ "$n_gpu" = "$n_cpu" ] || exit 3

$CPU "tmux has-session -t pp_$JOB 2>/dev/null || tmux new-session -d -s pp_$JOB ~/symm/repo/project5_symmetry/experiments/post_training_pipeline.sh $JOB"
echo "$JOB: analyses started on cpu-angad (tmux pp_$JOB) $(date -u +%H:%M:%S)"
