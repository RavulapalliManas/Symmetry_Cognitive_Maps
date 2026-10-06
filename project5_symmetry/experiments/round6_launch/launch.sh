#!/bin/bash
# Run on the Mac (it has the AWS CLI). NOT run by Claude; the coordinator launches.
# 1. stage the package from cpu-angad and verify checksums, 2. upload to a NEW S3 prefix (refuses a non-empty one),
# 3. one on-demand g6e.xlarge in us-east-2, trying zones c, b, a, 4. start the independent guard on cpu-angad.
set -euo pipefail
P=s3://pythia-fork-experiments-434457397267/capstate/acq/round6
KEY=$HOME/.ssh/google_compute_engine
HOST=manasvenkatasairavulapalli@34.44.183.8
T=$(mktemp -d)
for f in source.tar data.tar run.sh user-data.sh make_guard_payload.py SHA256SUMS; do
  scp -q -i $KEY $HOST:symm/round6_train/launch/$f $T/
done
(cd $T && shasum -a 256 -c SHA256SUMS)
if aws s3 ls $P/ --region us-east-1 | grep -q .; then echo "prefix $P not empty; refusing" >&2; exit 1; fi
for f in source.tar data.tar run.sh; do aws s3 cp $T/$f $P/$f --region us-east-1 --only-show-errors; done
ID=
for z in c b a; do
  if ID=$(aws ec2 run-instances --region us-east-2 \
      --placement AvailabilityZone=us-east-2$z \
      --image-id ami-032b37e4db407994d \
      --instance-type g6e.xlarge \
      --count 1 \
      --key-name symm-l40s \
      --security-group-ids sg-067aede54b020adbf \
      --iam-instance-profile Name=acq-stageA-profile \
      --instance-initiated-shutdown-behavior terminate \
      --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=60,VolumeType=gp3,DeleteOnTermination=true}' \
      --user-data file://$T/user-data.sh \
      --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=symm-round6-l40s},{Key=Project,Value=symmetry-round6},{Key=BudgetUSD,Value=20},{Key=Owner,Value=manas}]' 'ResourceType=volume,Tags=[{Key=Project,Value=symmetry-round6},{Key=BudgetUSD,Value=20}]' \
      --query 'Instances[0].InstanceId' --output text 2> $T/err_$z); then
    echo "launched $ID in us-east-2$z"; break
  fi
  cat $T/err_$z >&2
  grep -q -E 'InsufficientInstanceCapacity|Unsupported' $T/err_$z || { echo "launch failed (not a capacity error); stopping" >&2; exit 1; }
  ID=
done
[ -n "$ID" ] || { echo "no capacity in us-east-2c, b, a" >&2; exit 1; }
# Independent guard on cpu-angad: terminate THIS instance at LaunchTime + 5.25 h unless it is already gone.
python3 $T/make_guard_payload.py --instance-id $ID | ssh -i $KEY $HOST "python3 ~/symm/round6_train/launch/guard.py --receive"
rm -rf $T
