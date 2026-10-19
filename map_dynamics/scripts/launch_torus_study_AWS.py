"""One USD20 torus-anchoring allocation on one g5.xlarge (A10G). Mac transport only.

Forked from launch_cue_relocation_AWS.py: same account, AMI, price check,
dedicated security group, independent termination schedule and budget record.
The bootstrap runs setup, focused tests, a profile, the study, the summary and
the archive, then shuts the instance down (terminate on shutdown). Five hours at
a verified rate <= USD1.50/h reserves USD7.50 compute; 75GiB gp3 and <=40GiB
S3 output reserve USD2; USD10.50 margin. No replacement, retry or extension.
"""
import argparse
import base64
from datetime import datetime, timedelta, timezone
import ipaddress
import json
import os
from pathlib import Path
import shlex
import subprocess
import tarfile
import tempfile
import uuid

SECONDS = 18000
SUBNETS = ['subnet-0c9de258f49defd6e', 'subnet-0aee7b5bb95b13ab5', 'subnet-05702a0e006064b84',   # us-east-1a, b, c
           'subnet-0d5acc69bda30e1ba', 'subnet-0358a06ed2d08fed6']                               # us-east-1d, f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subnet-id', nargs='+', default=SUBNETS,
                        help='subnets tried in order; the next is tried only on InsufficientInstanceCapacity')
    parser.add_argument('--workers', type=int, default=1, help='jobs trained at once on the GPU')
    parser.add_argument('--ensemble', type=int, default=0, help='jobs batched into one ensemble (0: off)')
    parser.add_argument('--profile-args', default='--profile-workers 1 2 4 6',
                        help='extra arguments for the profile step, e.g. --profile-ensemble 6 12 24')
    parser.add_argument('--profile-only', action='store_true', help='run tests and the profile, then archive')
    parser.add_argument('--dry-run', action='store_true', help='Build the bundle and user data; launch nothing')
    parser.add_argument('--protocol', default='configs/protocols/torus_anchoring_A10G.yaml')
    parser.add_argument('--conditions', nargs='*', default=[])
    parser.add_argument('--summarize-archive', default='', help='Earlier run archive whose analyses are summarized here')
    parser.add_argument('--instance-type', default='g5.xlarge', help='g5.xlarge (A10G) or g6.xlarge (L4)')
    parser.add_argument('--allocation-seconds', type=int, default=SECONDS)
    parser.add_argument('--price-cap', type=float, default=1.5, help='Maximum verified on-demand USD per hour')
    parser.add_argument('--prior-spend-usd', type=float, default=3.7, help='Estimated spend before this launch')
    args = parser.parse_args()
    os.environ.update(AWS_DEFAULT_REGION='us-east-1', AWS_MAX_ATTEMPTS='1')

    def aws(*args):
        result = subprocess.run(['aws', *args, '--output', 'json', '--no-cli-pager',
            '--cli-connect-timeout', '10', '--cli-read-timeout', '30'],
            check=True, capture_output=True, text=True, timeout=120)
        return json.loads(result.stdout or '{}')

    if aws('sts', 'get-caller-identity')['Account'] != '434457397267':
        raise ValueError('Wrong AWS account')
    image = aws('ec2', 'describe-images', '--image-ids', 'ami-09f41a8027b4bc5dd')['Images'][0]
    if image['State'] != 'available' or image.get('ProductCodes'):
        raise ValueError('Requires available AMI without a billed software product')
    prices = aws('pricing', 'get-products', '--service-code', 'AmazonEC2', '--filters',
        'Type=TERM_MATCH,Field=instanceType,Value=' + args.instance_type,
        'Type=TERM_MATCH,Field=location,Value=US East (N. Virginia)',
        'Type=TERM_MATCH,Field=operatingSystem,Value=Linux',
        'Type=TERM_MATCH,Field=tenancy,Value=Shared',
        'Type=TERM_MATCH,Field=preInstalledSw,Value=NA',
        'Type=TERM_MATCH,Field=capacitystatus,Value=Used')
    rates = [float(d['pricePerUnit']['USD']) for p in map(json.loads, prices['PriceList'])
        for t in p['terms']['OnDemand'].values() for d in t['priceDimensions'].values() if d['unit'] == 'Hrs']
    if len(rates) != 1 or rates[0] > args.price_cap:
        raise ValueError('Instance price exceeds the compute reservation')
    seconds = args.allocation_seconds
    compute_reservation = round(rates[0] * seconds / 3600, 2)
    identifier = uuid.uuid4().hex[:12]
    root = Path(__file__).resolve().parents[1]
    if not (root / args.protocol).is_file():
        raise ValueError(f'Protocol not found: {args.protocol}')
    stem = Path(args.protocol).stem.replace('_A10G', '').replace('_L4', '')
    today = datetime.now(timezone.utc).strftime('%Y%m%d')
    archive = f's3://pythia-fork-experiments-434457397267/capstate/acq/map_dynamics/{stem}_{today}_' + identifier
    deadline = datetime.now(timezone.utc) + timedelta(seconds=seconds)
    stamp = deadline.strftime('%Y-%m-%dT%H:%M:%SZ')
    bootstrap = r'''set -Eeuo pipefail
export PATH=/root/.local/bin:/usr/local/bin:$PATH
export AWS_DEFAULT_REGION=us-east-1 AWS_MAX_ATTEMPTS=1
records=/var/lib/map-dynamics-torus
out=/data/torus
mkdir -p "$records" /opt/map-dynamics-torus "$out"
exec > >(tee -a "$records/bootstrap.log") 2>&1
deadline_epoch=$(date -d "$ALLOCATION_DEADLINE_UTC" +%s)
systemd-run --unit=map-dynamics-torus-budget --on-active="$(( deadline_epoch - $(date +%s) - 45 ))s" /sbin/shutdown -h now
( while sleep 300; do df -h / | tail -1 >> "$records/disk.log"; done ) &
finish() {
  aws s3 cp "$records/bootstrap.log" "$MAP_DYNAMICS_ARCHIVE/bootstrap.log" --only-show-errors || true
  aws s3 sync "$out" "$MAP_DYNAMICS_ARCHIVE/output" --only-show-errors || true
  shutdown -h now
}
trap finish EXIT
aws s3 cp "$MAP_DYNAMICS_ARCHIVE/source.tar.gz" "$records/source.tar.gz" --only-show-errors
tar -xzf "$records/source.tar.gz" -C /opt/map-dynamics-torus
cd /opt/map-dynamics-torus
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3-venv
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --locked --extra science-gpu --no-install-project
export PYTHONPATH=/opt/map-dynamics-torus/src
py=/opt/map-dynamics-torus/.venv/bin/python
nvidia-smi
date -u +%FT%TZ > "$records/setup.ready"
aws s3 cp "$records/setup.ready" "$MAP_DYNAMICS_ARCHIVE/setup.ready" --only-show-errors
( while sleep 600; do
    aws s3 cp "$out/status.jsonl" "$MAP_DYNAMICS_ARCHIVE/progress/status.jsonl" --only-show-errors || true
    aws s3 cp "$records/bootstrap.log" "$MAP_DYNAMICS_ARCHIVE/progress/bootstrap.log" --only-show-errors || true
  done ) &
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"$py" -m pytest -q tests/test_ensemble_training.py tests/test_observer_bounds.py tests/test_torus_study.py tests/test_torus_anchoring.py tests/test_place_criteria.py tests/test_topology_arenas.py 2>&1 | tee "$out/focused_tests.log"
"$py" scripts/run_torus_study.py --protocol "$PROTOCOL" --output "$out/profile" --deadline-epoch "$deadline_epoch" --profile $PROFILE_ARGS
if [ "$PROFILE_ONLY" = 1 ]; then date -u +%FT%TZ > "$out/finished"; exit 0; fi
"$py" scripts/run_torus_study.py --protocol "$PROTOCOL" --output "$out" --deadline-epoch "$deadline_epoch" --train-stop-seconds 2400 --workers "$WORKERS" --ensemble "$ENSEMBLE" $CONDITIONS || echo "study exit $?" >> "$out/exit.log"
printf '%s\n' "$POST_COMMANDS" > "$records/post.sh"
if [ -s "$records/post.sh" ]; then py="$py" out="$out" bash -x "$records/post.sh" || echo "post exit $?" >> "$out/exit.log"; fi
"$py" scripts/summarize_torus_study.py --output "$out" --protocol "$PROTOCOL" || echo "summary exit $?" >> "$out/exit.log"
if [ -n "$SUMMARIZE_ARCHIVE" ]; then
  mkdir -p "$out/earlier"
  aws s3 sync "$SUMMARIZE_ARCHIVE/output/analysis" "$out/earlier/analysis" --only-show-errors
  aws s3 cp "$SUMMARIZE_ARCHIVE/output/status.jsonl" "$out/earlier/status.jsonl" --only-show-errors
  "$py" scripts/summarize_torus_study.py --output "$out/earlier" --protocol "$PROTOCOL" --logged-only || echo "earlier summary exit $?" >> "$out/exit.log"
fi
df -h / > "$out/disk_final.txt"
date -u +%FT%TZ > "$out/finished"
'''
    import yaml
    # post_analysis: shell lines run on the instance after training; $py and $out are set.
    post = '\n'.join(yaml.safe_load((root / args.protocol).read_text()).get('post_analysis', []))
    conditions = ('--conditions ' + ' '.join(shlex.quote(c) for c in args.conditions)) if args.conditions else ''
    user_data = ('#!/usr/bin/env bash\nexport PROTOCOL=' + shlex.quote(args.protocol) +
                 '\nexport CONDITIONS=' + shlex.quote(conditions) +
                 '\nexport WORKERS=' + str(args.workers) +
                 '\nexport ENSEMBLE=' + str(args.ensemble) +
                 '\nexport PROFILE_ARGS=' + shlex.quote(args.profile_args) +
                 '\nexport PROFILE_ONLY=' + ('1' if args.profile_only else '0') +
                 '\nexport POST_COMMANDS=' + shlex.quote(post) +
                 '\nexport SUMMARIZE_ARCHIVE=' + shlex.quote(args.summarize_archive) +
                 '\nexport MAP_DYNAMICS_ARCHIVE=' + shlex.quote(archive) +
                 '\nexport ALLOCATION_DEADLINE_UTC=' + shlex.quote(stamp) + '\n' + bootstrap)
    with tempfile.TemporaryDirectory(prefix='mapd-torus-source-') as temporary:
        staging = Path(temporary)
        with tarfile.open(staging / 'source.tar.gz', 'w:gz') as bundle:
            for path in sorted(root.rglob('*')):
                if path.is_file() and not {'.venv', '__pycache__', '.git', '.pytest_cache'} & set(path.relative_to(root).parts) \
                        and path.name != '.DS_Store':
                    bundle.add(path, arcname=str(path.relative_to(root)), recursive=False)
        if args.dry_run:
            print(json.dumps({'archive': archive, 'deadline_UTC': stamp, 'rate_USD_per_hour': rates[0],
                              'bundle_bytes': (staging / 'source.tar.gz').stat().st_size,
                              'user_data_bytes': len(user_data)}))
            return

        def upload(value, name):
            path = staging / name
            path.write_text(json.dumps(value, indent=2, default=str) + '\n')
            aws('s3', 'cp', str(path), archive + '/' + name, '--only-show-errors')

        aws('s3', 'cp', str(staging / 'source.tar.gz'), archive + '/source.tar.gz', '--only-show-errors')
        upload(prices, 'price-snapshot.json')
        ip = subprocess.run(['curl', '-fsS', 'https://checkip.amazonaws.com'], check=True,
            capture_output=True, text=True, timeout=20).stdout.strip()
        ipaddress.IPv4Address(ip)
        instance = group = None
        # Groups of earlier launches outlive their self-terminated instances; delete the unused ones.
        for stale in aws('ec2', 'describe-security-groups', '--filters',
                         'Name=group-name,Values=map-dynamics-torus-*')['SecurityGroups']:
            try:
                aws('ec2', 'delete-security-group', '--group-id', stale['GroupId'])
            except subprocess.CalledProcessError:
                pass                                           # still attached to a running instance
        try:
            group = aws('ec2', 'create-security-group', '--group-name', 'map-dynamics-torus-' + identifier,
                '--description', 'Dedicated torus anchoring SSH', '--vpc-id', 'vpc-0d40637a6bff5b7b4')['GroupId']
            aws('ec2', 'authorize-security-group-ingress', '--group-id', group, '--protocol', 'tcp', '--port', '22',
                '--cidr', ip + '/32')
            tags = [{'Key': 'Project', 'Value': 'map-dynamics-torus-anchoring'}, {'Key': 'Owner', 'Value': 'manas'}]
            request = dict(ClientToken='torus-' + identifier, ImageId=image['ImageId'], InstanceType=args.instance_type,
                MinCount=1, MaxCount=1, KeyName='symm-l40s', SubnetId=args.subnet_id[0],
                SecurityGroupIds=[group], IamInstanceProfile={'Name': 'acq-stageA-profile'},
                InstanceInitiatedShutdownBehavior='terminate', MetadataOptions={'HttpTokens': 'required'},
                BlockDeviceMappings=[{'DeviceName': '/dev/sda1', 'Ebs': {'VolumeSize': 200, 'VolumeType': 'gp3',
                                                                         'DeleteOnTermination': True}}],
                UserData=base64.b64encode(user_data.encode()).decode(),
                TagSpecifications=[{'ResourceType': r, 'Tags': tags} for r in ('instance', 'volume')])
            attempts = []
            for subnet in args.subnet_id:
                request.update(SubnetId=subnet, ClientToken=f'torus-{identifier}-{subnet[-6:]}')
                upload(request, 'launch-request.json')
                try:
                    launch = aws('ec2', 'run-instances', '--cli-input-json', 'file://' + str(staging / 'launch-request.json'))
                    break
                except subprocess.CalledProcessError as exc:
                    attempts.append({'subnet': subnet, 'stderr': exc.stderr})
                    if 'InsufficientInstanceCapacity' not in (exc.stderr or '') or subnet == args.subnet_id[-1]:
                        raise
            upload(attempts, 'capacity-attempts.json')
            instance = launch['Instances'][0]['InstanceId']
            target = {'Arn': 'arn:aws:scheduler:::aws-sdk:ec2:terminateInstances',
                      'RoleArn': 'arn:aws:iam::434457397267:role/map-dynamics-budget-20261018',
                      'Input': json.dumps({'InstanceIds': [instance]}),
                      'RetryPolicy': {'MaximumEventAgeInSeconds': 60, 'MaximumRetryAttempts': 0}}
            (staging / 'target.json').write_text(json.dumps(target))
            schedule = 'map-dynamics-torus-stop-' + identifier
            aws('scheduler', 'create-schedule', '--name', schedule,
                '--schedule-expression', 'at(' + (deadline - timedelta(seconds=90)).strftime('%Y-%m-%dT%H:%M:%S') + ')',
                '--schedule-expression-timezone', 'UTC', '--flexible-time-window', '{"Mode":"OFF"}',
                '--action-after-completion', 'DELETE', '--target', 'file://' + str(staging / 'target.json'))
            record = dict(instance_id=instance, archive=archive, protocol=args.protocol, conditions=args.conditions,
                          summarize_archive=args.summarize_archive, prior_spend_USD_estimate=args.prior_spend_usd,
                          deadline_UTC=stamp, allocation_seconds=seconds,
                          authorization_USD=20, hourly_instance_USD=rates[0], instance_type=args.instance_type,
                          security_group=group, schedule=schedule, launch=launch,
                          reservations_USD={'compute': compute_reservation, 'disk_archive_transfer': 2,
                                            'margin': round(20 - args.prior_spend_usd - compute_reservation - 2, 2)})
            upload(record, 'budget-armed.json')
            print(json.dumps({k: record[k] for k in ('instance_id', 'archive', 'deadline_UTC', 'security_group',
                                                     'schedule', 'hourly_instance_USD')}), flush=True)
        except BaseException as exc:
            upload({'status': 'launch_failed', 'instance_id': instance, 'error': str(exc),
                    'stderr': getattr(exc, 'stderr', None)}, 'launch-failure.json')
            if instance:
                aws('ec2', 'terminate-instances', '--instance-ids', instance)
            elif group:
                aws('ec2', 'delete-security-group', '--group-id', group)
            raise


if __name__ == '__main__':
    main()
