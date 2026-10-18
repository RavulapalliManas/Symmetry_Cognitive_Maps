"""Deploy one authorized checkpoint-only worker; no scientific work on the Mac.

The $5 authorization covers one concurrent worker within the original deadline.
The fixed instance, 75GiB disk and deadline bound the resource exposure.
Source and launch metadata are the only local staging files.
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
    base = 's3://pythia-fork-experiments-434457397267/capstate/acq/map_dynamics/objective_comparison_A10G_ondemand_20261018_corrected'
    archive, campaign = base+'/checkpoint_followup_20261018_inference', base+'/campaign'
    os.environ.update(AWS_DEFAULT_REGION='us-east-1', AWS_RETRY_MODE='standard', AWS_MAX_ATTEMPTS='1')
    def aws(*args):
        return subprocess.run(['aws', *args, '--no-cli-pager', '--output', 'json'], check=True, capture_output=True, text=True, timeout=120).stdout
    if json.loads(aws('sts', 'get-caller-identity'))['Account'] != '434457397267':
        raise ValueError('Wrong AWS account')
    if json.loads(aws('s3api', 'list-objects-v2', '--bucket', 'pythia-fork-experiments-434457397267', '--prefix', archive.split('/',3)[3]+'/', '--max-keys', '1', '--query', 'KeyCount')):
        raise ValueError('Output prefix occupied')
    root = Path(__file__).resolve().parents[1]
    identifier = uuid.uuid4().hex[:16]
    instance = None
    with tempfile.TemporaryDirectory(prefix='map-dynamics-followup-deployment-') as tmp:
        staging=Path(tmp)
        prices=aws('pricing','get-products','--service-code','AmazonEC2','--filters','Type=TERM_MATCH,Field=instanceType,Value=c6i.xlarge','Type=TERM_MATCH,Field=location,Value=US East (N. Virginia)','Type=TERM_MATCH,Field=operatingSystem,Value=Linux','Type=TERM_MATCH,Field=tenancy,Value=Shared','Type=TERM_MATCH,Field=preInstalledSw,Value=NA','Type=TERM_MATCH,Field=capacitystatus,Value=Used')
        pricefile=staging/'price-snapshot.json'
        pricefile.write_text(prices)
        aws('s3','cp',str(pricefile),archive+'/price-snapshot.json','--only-show-errors')
        with tarfile.open(staging/'followup.tar.gz','w:gz') as bundle:
            for name in ('scripts/analyze_checkpoint_followup.py','scripts/summarize_checkpoint_followup.py','tests/test_checkpoint_followup.py','scripts/run_checkpoint_followup_AWS.sh','scripts/launch_checkpoint_followup_AWS.py'):
                bundle.add(root/name,arcname=name)
        aws('s3','cp',str(staging/'followup.tar.gz'),archive+'/followup.tar.gz','--only-show-errors')
        deadline=datetime(2026,10,18,9,22,12,tzinfo=timezone.utc)
        remaining=int((deadline-datetime.now(timezone.utc)).total_seconds())
        if not 300 < remaining <= 5400:
            raise ValueError('Original absolute allocation deadline has expired or changed')
        text=deadline.strftime('%Y-%m-%dT%H:%M:%SZ')
        userdata='#!/usr/bin/env bash\n'+''.join(f'export {k}={shlex.quote(v)}\n' for k,v in dict(archive=archive,campaign=campaign,deadline=text,records='/var/lib/map-dynamics-followup').items())+(root/'scripts/run_checkpoint_followup_AWS.sh').read_text()
        tags=[{'Key':'Project','Value':'map-dynamics-objective-20261018'},{'Key':'Owner','Value':'manas'}]
        request=dict(ClientToken='map-dynamics-followup-'+identifier,ImageId='ami-09f41a8027b4bc5dd',InstanceType='c6i.xlarge',MinCount=1,MaxCount=1,SubnetId='subnet-0c9de258f49defd6e',SecurityGroupIds=['sg-0b4e61f13d26b0d1d'],IamInstanceProfile={'Name':'acq-stageA-profile'},InstanceInitiatedShutdownBehavior='terminate',BlockDeviceMappings=[{'DeviceName':'/dev/sda1','Ebs':{'VolumeSize':75,'VolumeType':'gp3','DeleteOnTermination':True}}],MetadataOptions={'HttpTokens':'required','HttpEndpoint':'enabled'},UserData=base64.b64encode(userdata.encode()).decode(),TagSpecifications=[{'ResourceType':'instance','Tags':tags+[{'Key':'Name','Value':'map-dynamics-followup-'+identifier}]},{'ResourceType':'volume','Tags':tags}])
        requestfile=staging/'launch-request.json'
        requestfile.write_text(json.dumps(request,indent=2)+'\n')
        aws('s3','cp',str(requestfile),archive+'/launch-request.json','--only-show-errors')
        try:
            launch=json.loads(aws('ec2','run-instances','--cli-input-json','file://'+str(requestfile)))
            instance=launch['Instances'][0]['InstanceId']
            target={'Arn':'arn:aws:scheduler:::aws-sdk:ec2:terminateInstances','RoleArn':'arn:aws:iam::434457397267:role/map-dynamics-budget-20261018','Input':json.dumps({'InstanceIds':[instance]}),'RetryPolicy':{'MaximumEventAgeInSeconds':60,'MaximumRetryAttempts':0}}
            targetfile=staging/'target.json'
            targetfile.write_text(json.dumps(target))
            name='map-dynamics-stop-'+identifier
            aws('scheduler','create-schedule','--name',name,'--schedule-expression','at('+(deadline-timedelta(seconds=90)).strftime('%Y-%m-%dT%H:%M:%S')+')','--schedule-expression-timezone','UTC','--flexible-time-window','{"Mode":"OFF"}','--action-after-completion','DELETE','--target','file://'+str(targetfile),'--client-token',identifier)
            record=dict(instance_id=instance,deadline_UTC=text,allocation_cap_seconds=remaining,original_allocation_cap_seconds=5400,authorization_USD=5,failed_allocations=[base+'/checkpoint_followup_20261018/closeout.json',base+'/checkpoint_followup_20261018_corrected/closeout.json'],instance_type='c6i.xlarge',memory_cap='4GiB',cpu_quota='200%',training=False,region='us-east-1',archive=archive,launch=launch,cost_reservation_USD={'compute_including_AMI':1,'disk_and_public_IP':0.1,'S3_storage_first_month_and_requests':2,'contingency':1.9},schedule_configuration=json.loads(aws('scheduler','get-schedule','--name',name)))
            armed=staging/'budget-armed.json'
            armed.write_text(json.dumps(record,indent=2)+'\n')
            aws('s3','cp',str(armed),archive+'/budget-armed.json','--only-show-errors')
            print(json.dumps({k:record[k] for k in ('instance_id','deadline_UTC','archive')}))
        except BaseException:
            if instance:
                aws('ec2','terminate-instances','--instance-ids',instance)
            raise


if __name__=='__main__':
    main()
