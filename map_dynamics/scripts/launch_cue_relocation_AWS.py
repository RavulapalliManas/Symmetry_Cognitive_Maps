"""One USD20 cue-relocation allocation. Source/metadata transport on the Mac.

Reuse the established EC2/profile/scheduler pattern. No replacement or retry.
Two hours at a verified rate <= USD1.50/h, no paid AMI product, 75GiB gp3,
and <=1GiB output reserve USD5 compute, USD5 storage/transport, USD10 margin.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subnet-id', default='subnet-0c9de258f49defd6e')
    parser.add_argument('--deadline-utc')
    args = parser.parse_args()
    os.environ.update(AWS_DEFAULT_REGION='us-east-1', AWS_MAX_ATTEMPTS='1')
    def aws(*args):
        result = subprocess.run(['aws', *args, '--output', 'json', '--no-cli-pager',
            '--cli-connect-timeout', '10', '--cli-read-timeout', '30'],
            check=True, capture_output=True, text=True, timeout=90)
        return json.loads(result.stdout or '{}')
    if aws('sts', 'get-caller-identity')['Account'] != '434457397267':
        raise ValueError('Wrong AWS account')
    image = aws('ec2', 'describe-images', '--image-ids', 'ami-09f41a8027b4bc5dd')['Images'][0]
    if image['State'] != 'available' or image.get('ProductCodes'):
        raise ValueError('Requires available AMI without a billed software product')
    prices = aws('pricing', 'get-products', '--service-code', 'AmazonEC2', '--filters',
        'Type=TERM_MATCH,Field=instanceType,Value=g5.xlarge',
        'Type=TERM_MATCH,Field=location,Value=US East (N. Virginia)',
        'Type=TERM_MATCH,Field=operatingSystem,Value=Linux',
        'Type=TERM_MATCH,Field=tenancy,Value=Shared',
        'Type=TERM_MATCH,Field=preInstalledSw,Value=NA',
        'Type=TERM_MATCH,Field=capacitystatus,Value=Used')
    rates = [float(d['pricePerUnit']['USD']) for p in map(json.loads, prices['PriceList'])
        for t in p['terms']['OnDemand'].values() for d in t['priceDimensions'].values() if d['unit']=='Hrs']
    if len(rates) != 1 or rates[0] > 1.5:
        raise ValueError('Instance price exceeds the compute reservation')
    identifier = uuid.uuid4().hex[:12]
    archive = 's3://pythia-fork-experiments-434457397267/capstate/acq/map_dynamics/cue_relocation_20261018_'+identifier
    root = Path(__file__).resolve().parents[1]
    ip = subprocess.run(['curl', '-fsS', 'https://checkip.amazonaws.com'], check=True,
        capture_output=True, text=True, timeout=20).stdout.strip()
    ipaddress.IPv4Address(ip)
    deadline = (datetime.fromisoformat(args.deadline_utc.replace('Z', '+00:00')) if args.deadline_utc
                else datetime.now(timezone.utc) + timedelta(seconds=7200))
    if not 300 < (deadline-datetime.now(timezone.utc)).total_seconds() <= 7200:
        raise ValueError('Deadline must fit the original two-hour allocation')
    stamp = deadline.strftime('%Y-%m-%dT%H:%M:%SZ')
    instance = group = None
    with tempfile.TemporaryDirectory(prefix='mapd-cue-source-') as temporary:
        staging = Path(temporary)
        def upload(value, name):
            path = staging/name
            path.write_text(json.dumps(value, indent=2, default=str)+'\n')
            aws('s3', 'cp', str(path), archive+'/'+name, '--only-show-errors')
        with tarfile.open(staging/'source.tar.gz', 'w:gz') as bundle:
            for path in sorted(root.rglob('*')):
                if path.is_file() and not {'.venv','__pycache__','.git'} & set(path.relative_to(root).parts) and path.name!='.DS_Store':
                    bundle.add(path, arcname=str(path.relative_to(root)), recursive=False)
        aws('s3', 'cp', str(staging/'source.tar.gz'), archive+'/source.tar.gz', '--only-show-errors')
        upload(prices, 'price-snapshot.json')
        bootstrap = r'''set -Eeuo pipefail
export PATH=/root/.local/bin:/usr/local/bin:$PATH
export AWS_DEFAULT_REGION=us-east-1 AWS_MAX_ATTEMPTS=1
records=/var/lib/map-dynamics-cue
mkdir -p "$records" /opt/map-dynamics-cue
exec > >(tee -a "$records/bootstrap.log") 2>&1
remaining=$(( $(date -d "$ALLOCATION_DEADLINE_UTC" +%s) - $(date +%s) - 45 ))
systemd-run --unit=map-dynamics-cue-budget --on-active="${remaining}s" /sbin/shutdown -h now
printf 'MAP_DYNAMICS_ARCHIVE=%s\nALLOCATION_DEADLINE_UTC=%s\n' "$MAP_DYNAMICS_ARCHIVE" "$ALLOCATION_DEADLINE_UTC" > "$records/deployment.env"
trap 'aws s3 cp "$records/bootstrap.log" "$MAP_DYNAMICS_ARCHIVE/bootstrap.log" --only-show-errors' EXIT
aws s3 cp "$MAP_DYNAMICS_ARCHIVE/source.tar.gz" "$records/source.tar.gz" --only-show-errors
tar -xzf "$records/source.tar.gz" -C /opt/map-dynamics-cue
cd /opt/map-dynamics-cue
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3-venv
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --locked --extra science-gpu --no-install-project
nvidia-smi
date -u +%FT%TZ > "$records/setup.ready"
aws s3 cp "$records/setup.ready" "$MAP_DYNAMICS_ARCHIVE/setup.ready" --only-show-errors
'''
        user_data = '#!/usr/bin/env bash\nexport MAP_DYNAMICS_ARCHIVE='+shlex.quote(archive)+'\nexport ALLOCATION_DEADLINE_UTC='+shlex.quote(stamp)+'\n'+bootstrap
        try:
            group = aws('ec2', 'create-security-group', '--group-name', 'map-dynamics-cue-'+identifier,
                '--description', 'Dedicated cue relocation SSH', '--vpc-id', 'vpc-0d40637a6bff5b7b4')['GroupId']
            aws('ec2', 'authorize-security-group-ingress', '--group-id', group, '--protocol', 'tcp', '--port', '22', '--cidr', ip+'/32')
            tags = [{'Key':'Project','Value':'map-dynamics-cue-relocation'}, {'Key':'Owner','Value':'manas'}]
            request = dict(ClientToken='cue-'+identifier, ImageId=image['ImageId'], InstanceType='g5.xlarge',
                MinCount=1, MaxCount=1, KeyName='symm-l40s', SubnetId=args.subnet_id,
                SecurityGroupIds=[group], IamInstanceProfile={'Name':'acq-stageA-profile'},
                InstanceInitiatedShutdownBehavior='terminate', MetadataOptions={'HttpTokens':'required'},
                BlockDeviceMappings=[{'DeviceName':'/dev/sda1','Ebs':{'VolumeSize':75,'VolumeType':'gp3','DeleteOnTermination':True}}],
                UserData=base64.b64encode(user_data.encode()).decode(),
                TagSpecifications=[{'ResourceType':r,'Tags':tags} for r in ('instance','volume')])
            upload(request, 'launch-request.json')
            launch = aws('ec2', 'run-instances', '--cli-input-json', 'file://'+str(staging/'launch-request.json'))
            instance = launch['Instances'][0]['InstanceId']
            target = {'Arn':'arn:aws:scheduler:::aws-sdk:ec2:terminateInstances',
                'RoleArn':'arn:aws:iam::434457397267:role/map-dynamics-budget-20261018',
                'Input':json.dumps({'InstanceIds':[instance]}),
                'RetryPolicy':{'MaximumEventAgeInSeconds':60,'MaximumRetryAttempts':0}}
            (staging/'target.json').write_text(json.dumps(target))
            schedule = 'map-dynamics-cue-stop-'+identifier
            aws('scheduler', 'create-schedule', '--name', schedule,
                '--schedule-expression', 'at('+(deadline-timedelta(seconds=90)).strftime('%Y-%m-%dT%H:%M:%S')+')',
                '--schedule-expression-timezone', 'UTC', '--flexible-time-window', '{"Mode":"OFF"}',
                '--action-after-completion', 'DELETE', '--target', 'file://'+str(staging/'target.json'))
            record = dict(instance_id=instance, archive=archive, deadline_UTC=stamp, allocation_seconds=7200,
                authorization_USD=20, hourly_instance_USD=rates[0], instance_type='g5.xlarge', security_group=group,
                schedule=schedule, launch=launch, reservations_USD={'compute':5,'disk_archive_transfer':5,'margin':10})
            upload(record, 'budget-armed.json')
            print(json.dumps({k:record[k] for k in ('instance_id','archive','deadline_UTC','security_group','schedule')}), flush=True)
        except BaseException as exc:
            upload({'status':'launch_failed','instance_id':instance,
                    'error':str(exc),'stderr':getattr(exc,'stderr',None)}, 'launch-failure.json')
            if instance:
                aws('ec2', 'terminate-instances', '--instance-ids', instance)
            elif group:
                aws('ec2', 'delete-security-group', '--group-id', group)
            raise


if __name__ == '__main__':
    main()
