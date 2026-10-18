"""Allocate one A10G development/pilot worker under the owner's USD50 limit.

The Mac stages source and deployment metadata only. One eight-hour allocation,
75GiB boot disk, capped outputs, and independent termination bound exposure.
No automatic retry, replacement, IAM change or provider fallback.
"""
import base64
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import tarfile
import tempfile
import uuid


def main():
    os.environ.update(AWS_DEFAULT_REGION='us-east-1', AWS_MAX_ATTEMPTS='1')
    def aws(*args):
        return json.loads(subprocess.run(['aws', *args, '--output', 'json', '--no-cli-pager'],
            check=True, capture_output=True, text=True, timeout=120).stdout or '{}')
    if aws('sts', 'get-caller-identity')['Account'] != '434457397267':
        raise ValueError('Wrong AWS account')
    identifier = uuid.uuid4().hex[:12]
    archive = 's3://pythia-fork-experiments-434457397267/capstate/acq/map_dynamics/predictive_expansion_20261018_'+identifier
    root = Path(__file__).resolve().parents[1]
    ip = subprocess.run(['curl', '-fsS', 'https://checkip.amazonaws.com'], check=True,
        capture_output=True, text=True, timeout=20).stdout.strip()
    import ipaddress
    ipaddress.IPv4Address(ip)
    deadline = datetime.now(timezone.utc)+timedelta(hours=8)
    deadline_text = deadline.strftime('%Y-%m-%dT%H:%M:%SZ')
    instance = group = None
    with tempfile.TemporaryDirectory(prefix='map-dynamics-expansion-source-') as tmp:
        staging = Path(tmp)
        def upload(value, name):
            path = staging/name
            path.write_text(json.dumps(value, indent=2, default=str)+'\n')
            aws('s3', 'cp', str(path), archive+'/'+name, '--only-show-errors')
        prices = aws('pricing', 'get-products', '--service-code', 'AmazonEC2', '--filters',
            'Type=TERM_MATCH,Field=instanceType,Value=g5.xlarge',
            'Type=TERM_MATCH,Field=location,Value=US East (N. Virginia)',
            'Type=TERM_MATCH,Field=operatingSystem,Value=Linux',
            'Type=TERM_MATCH,Field=tenancy,Value=Shared',
            'Type=TERM_MATCH,Field=preInstalledSw,Value=NA',
            'Type=TERM_MATCH,Field=capacitystatus,Value=Used')
        rates = [float(d['pricePerUnit']['USD']) for p in map(json.loads, prices['PriceList'])
            for t in p['terms']['OnDemand'].values() for d in t['priceDimensions'].values() if d['unit']=='Hrs']
        if len(rates)!=1 or rates[0] > 1.5:
            raise ValueError('Instance price exceeds the fixed compute reservation')
        upload(prices, 'price-snapshot.json')
        with tarfile.open(staging/'source.tar.gz', 'w:gz') as bundle:
            for path in sorted(root.rglob('*')):
                if path.is_file() and not {'.venv', '__pycache__', '.git'} & set(path.relative_to(root).parts) and path.name!='.DS_Store':
                    bundle.add(path, arcname=str(path.relative_to(root)), recursive=False)
        aws('s3', 'cp', str(staging/'source.tar.gz'), archive+'/source.tar.gz', '--only-show-errors')
        try:
            group = aws('ec2', 'create-security-group', '--group-name', 'map-dynamics-expansion-'+identifier,
                '--description', 'Temporary predictive pilot SSH from owner IP', '--vpc-id', 'vpc-0d40637a6bff5b7b4')['GroupId']
            aws('ec2', 'authorize-security-group-ingress', '--group-id', group, '--protocol', 'tcp', '--port', '22', '--cidr', ip+'/32')
            userdata = '#!/usr/bin/env bash\n'+''.join('export '+k+'='+shlex.quote(v)+'\n' for k,v in
                {'MAP_DYNAMICS_ARCHIVE':archive, 'ALLOCATION_DEADLINE_UTC':deadline_text}.items())+(root/'scripts/start_predictive_expansion_AWS.sh').read_text()
            tags = [{'Key':'Project','Value':'map-dynamics-objective-20261018'}, {'Key':'Owner','Value':'manas'}, {'Key':'Experiment','Value':'predictive-expansion'}]
            request = dict(ClientToken='expansion-'+identifier, ImageId='ami-09f41a8027b4bc5dd', InstanceType='g5.xlarge',
                MinCount=1, MaxCount=1, KeyName='symm-l40s', SubnetId='subnet-0c9de258f49defd6e', SecurityGroupIds=[group],
                IamInstanceProfile={'Name':'acq-stageA-profile'}, InstanceInitiatedShutdownBehavior='terminate',
                MetadataOptions={'HttpTokens':'required'},
                BlockDeviceMappings=[{'DeviceName':'/dev/sda1','Ebs':{'VolumeSize':75,'VolumeType':'gp3','DeleteOnTermination':True}}],
                UserData=base64.b64encode(userdata.encode()).decode(),
                TagSpecifications=[{'ResourceType':r,'Tags':tags} for r in ('instance','volume')])
            upload(request, 'launch-request.json')
            launch = aws('ec2', 'run-instances', '--cli-input-json', 'file://'+str(staging/'launch-request.json'))
            instance = launch['Instances'][0]['InstanceId']
            target = {'Arn':'arn:aws:scheduler:::aws-sdk:ec2:terminateInstances',
                'RoleArn':'arn:aws:iam::434457397267:role/map-dynamics-budget-20261018',
                'Input':json.dumps({'InstanceIds':[instance]}),
                'RetryPolicy':{'MaximumEventAgeInSeconds':60,'MaximumRetryAttempts':0}}
            (staging/'target.json').write_text(json.dumps(target))
            schedule = 'map-dynamics-stop-'+identifier
            aws('scheduler', 'create-schedule', '--name', schedule,
                '--schedule-expression', 'at('+(deadline-timedelta(seconds=90)).strftime('%Y-%m-%dT%H:%M:%S')+')',
                '--schedule-expression-timezone', 'UTC', '--flexible-time-window', '{"Mode":"OFF"}',
                '--action-after-completion', 'DELETE', '--target', 'file://'+str(staging/'target.json'))
            record = dict(instance_id=instance, archive=archive, deadline_UTC=deadline_text, allocation_seconds=28800,
                authorization_USD=50, instance_type='g5.xlarge', security_group=group, ssh_key='symm-l40s',
                reservations_USD={'compute_including_AMI':24,'disk_IP_archive_transfer':6,'contingency':20},
                output_cap_GiB=4, schedule=aws('scheduler', 'get-schedule', '--name', schedule), launch=launch)
            upload(record, 'budget-armed.json')
            print(json.dumps({k:record[k] for k in ('instance_id','archive','deadline_UTC','security_group')}))
        except BaseException:
            if instance:
                aws('ec2', 'terminate-instances', '--instance-ids', instance)
            elif group:
                aws('ec2', 'delete-security-group', '--group-id', group)
            raise


if __name__=='__main__':
    main()
