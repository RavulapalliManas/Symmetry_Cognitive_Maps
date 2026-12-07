#!/bin/bash
# Run on the Mac (it has the AWS CLI). NOT run by Claude; the user launches.
# 1. stage the package from cpu-angad, 2. upload to a NEW S3 prefix, 3. one on-demand g6e.xlarge in us-east-2.
set -euo pipefail
P=s3://pythia-fork-experiments-434457397267/capstate/acq/round3
HUB="ssh -i $HOME/.ssh/google_compute_engine manasvenkatasairavulapalli@34.44.183.8"
T=$(mktemp -d)
for f in source.tar data.tar run.sh user-data.sh; do
  scp -i $HOME/.ssh/google_compute_engine manasvenkatasairavulapalli@34.44.183.8:symm/round3_train/launch/$f $T/
done
(cd $T && $HUB 'cat ~/symm/round3_train/launch/SHA256SUMS' | shasum -a 256 -c -)
if aws s3 ls $P/ --region us-east-1 | grep -q .; then echo "prefix $P not empty; refusing" >&2; exit 1; fi
for f in source.tar data.tar run.sh; do aws s3 cp $T/$f $P/$f --region us-east-1 --only-show-errors; done
aws ec2 run-instances --region us-east-2 \
  --image-id ami-032b37e4db407994d \
  --instance-type g6e.xlarge \
  --count 1 \
  --key-name symm-l40s \
  --security-group-ids sg-067aede54b020adbf \
  --iam-instance-profile Name=acq-stageA-profile \
  --instance-initiated-shutdown-behavior terminate \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=60,VolumeType=gp3,DeleteOnTermination=true}' \
  --user-data file://$T/user-data.sh \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=symm-round3-l40s},{Key=Project,Value=symmetry-round3},{Key=BudgetUSD,Value=30},{Key=Owner,Value=manas}]' 'ResourceType=volume,Tags=[{Key=Project,Value=symmetry-round3},{Key=BudgetUSD,Value=30}]' \
  --query 'Instances[0].InstanceId' --output text > $T/instance_id
ID=$(cat $T/instance_id); echo "launched $ID"
# Independent guard on cpu-angad: terminate THIS instance at LaunchTime + 8.25 h unless it is already gone.
scp -q -i $HOME/.ssh/google_compute_engine manasvenkatasairavulapalli@34.44.183.8:symm/round3_train/launch/make_guard_payload.py $T/
python3 $T/make_guard_payload.py --instance-id $ID | $HUB "python3 ~/symm/round3_train/launch/guard.py --receive"
rm -rf $T
