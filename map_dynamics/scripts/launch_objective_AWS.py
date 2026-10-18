"""Launch one authorized AWS pilot, then arm independent termination.

Runs on the orchestration Mac; temporary files contain source/launch metadata only.
No model computation, datasets, credentials, retry loop or provider fallback.
The existing research instance profile and dedicated budget role must exist.
"""
import argparse
import base64
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import tarfile
import tempfile
from urllib.parse import urlsplit
import uuid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root', required=True)
    parser.add_argument('--subnet-id', required=True)
    parser.add_argument('--max-wall-seconds', type=int, default=6915)
    args = parser.parse_args()
    if not 180 < args.max_wall_seconds <= 6915:
        parser.error('Wall time must fit the remaining approved allocation: at most6915 seconds')
    uri = urlsplit(args.archive_root)
    if uri.scheme != 's3' or not uri.netloc or not uri.path.strip('/') or any(c.isspace() for c in args.archive_root):
        parser.error('An AWS S3 bucket and unique run prefix are required')
    archive = args.archive_root.rstrip('/')
    root = Path(__file__).resolve().parents[1]
    os.environ.update(AWS_DEFAULT_REGION='us-east-1', AWS_RETRY_MODE='standard', AWS_MAX_ATTEMPTS='1')

    def aws(*arguments):
        return subprocess.run(['aws', *arguments, '--no-cli-pager', '--output', 'json'],
            check=True, capture_output=True, text=True, timeout=120).stdout

    if json.loads(aws('sts', 'get-caller-identity'))['Account'] != '434457397267':
        parser.error('The approved AWS account is required')
    count = json.loads(aws('s3api', 'list-objects-v2', '--bucket', uri.netloc,
        '--prefix', uri.path.lstrip('/').rstrip('/')+'/', '--max-keys', '1', '--query', 'KeyCount'))
    if count:
        parser.error('The run prefix is occupied; refusing a second writer')
    identifier = uuid.uuid4().hex[:16]
    project = 'map-dynamics-objective-20261018'
    instance = None
    with tempfile.TemporaryDirectory(prefix='map-dynamics-source-') as temporary:
        staging = Path(temporary)
        source = staging/'source.tar.gz'
        with tarfile.open(source, 'w:gz') as bundle:
            for path in sorted(root.rglob('*')):
                if path.is_file() and not {'.venv', '__pycache__', '.git'} & set(path.relative_to(root).parts) and path.name != '.DS_Store':
                    bundle.add(path, arcname=str(path.relative_to(root)), recursive=False)
        aws('s3', 'cp', str(source), archive+'/source.tar.gz', '--only-show-errors')
        deadline = datetime.now(timezone.utc)+timedelta(seconds=args.max_wall_seconds)
        deadline_text = deadline.strftime('%Y-%m-%dT%H:%M:%SZ')
        user_data = '#!/usr/bin/env bash\nexport MAP_DYNAMICS_ARCHIVE='+shlex.quote(archive)+'\nexport ALLOCATION_DEADLINE_UTC='+shlex.quote(deadline_text)+'\n'+(root/'scripts/start_objective_AWS.sh').read_text()
        tags = [{'Key':'Project','Value':project}, {'Key':'Owner','Value':'manas'}]
        request = dict(ClientToken='map-dynamics-'+identifier, ImageId='ami-09f41a8027b4bc5dd',
            InstanceType='g5.xlarge', MinCount=1, MaxCount=1, SubnetId=args.subnet_id,
            SecurityGroupIds=['sg-0b4e61f13d26b0d1d'], IamInstanceProfile={'Name':'acq-stageA-profile'},
            InstanceInitiatedShutdownBehavior='terminate',
            BlockDeviceMappings=[{'DeviceName':'/dev/sda1','Ebs':{'VolumeSize':75,'VolumeType':'gp3','DeleteOnTermination':True}}],
            MetadataOptions={'HttpTokens':'required','HttpEndpoint':'enabled'},
            UserData=base64.b64encode(user_data.encode()).decode(),
            TagSpecifications=[{'ResourceType':'instance','Tags':tags+[{'Key':'Name','Value':'map-dynamics-objective-'+identifier}]}, {'ResourceType':'volume','Tags':tags}])
        request_file = staging/'launch-request.json'
        request_file.write_text(json.dumps(request, indent=2)+'\n')
        aws('s3', 'cp', str(request_file), archive+'/deployment/launch-request.json', '--only-show-errors')
        try:
            launch = json.loads(aws('ec2', 'run-instances', '--cli-input-json', 'file://'+str(request_file)))
            instance = launch['Instances'][0]['InstanceId']
            record = dict(instance_id=instance, deadline_UTC=deadline_text, max_wall_seconds=args.max_wall_seconds,
                source=archive+'/source.tar.gz', region='us-east-1', launch=launch)
            target = {'Arn':'arn:aws:scheduler:::aws-sdk:ec2:terminateInstances',
                'RoleArn':'arn:aws:iam::434457397267:role/map-dynamics-budget-20261018',
                'Input':json.dumps({'InstanceIds':[instance]}),
                'RetryPolicy':{'MaximumEventAgeInSeconds':60,'MaximumRetryAttempts':0}}
            target_file = staging/'target.json'
            target_file.write_text(json.dumps(target)+'\n')
            schedule = 'map-dynamics-stop-'+identifier
            when = (deadline-timedelta(seconds=90)).strftime('%Y-%m-%dT%H:%M:%S')
            record['schedule'] = json.loads(aws('scheduler', 'create-schedule', '--name', schedule,
                '--schedule-expression', 'at('+when+')', '--schedule-expression-timezone', 'UTC',
                '--flexible-time-window', '{"Mode":"OFF"}', '--action-after-completion', 'DELETE',
                '--target', 'file://'+str(target_file), '--client-token', 'map-dynamics-'+identifier))
            record['schedule_configuration'] = json.loads(aws('scheduler', 'get-schedule', '--name', schedule))
            # Only this record allows the worker to proceed from setup to CUDA/training.
            armed = staging/'budget-armed.json'
            armed.write_text(json.dumps(record, indent=2, default=str)+'\n')
            aws('s3', 'cp', str(armed), archive+'/budget-armed.json', '--only-show-errors')
            print(json.dumps({'status':'allocated_budget_armed','instance':instance,'deadline_UTC':deadline_text,'archive':archive}))
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            # If arming failed after allocation, terminate this new task instance immediately.
            if instance:
                aws('ec2', 'terminate-instances', '--instance-ids', instance)
            failure = staging/'launch-failure.json'
            failure.write_text(json.dumps({'status':'launch_failed','instance':instance,
                'error':str(error),'stderr':getattr(error, 'stderr', None)}, indent=2)+'\n')
            aws('s3', 'cp', str(failure), archive+'/launch-failure.json', '--only-show-errors')
            raise


if __name__ == '__main__':
    main()
