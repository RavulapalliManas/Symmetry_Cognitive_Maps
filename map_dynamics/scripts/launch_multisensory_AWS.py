"""Transport source and allocate one on-demand L4 within the approved USD50 cap.

No local scientific compute or data. Reuse the managed worker and its absolute
16-hour termination timer. Never allocate a second instance on a repeated call.
"""
import base64
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time

import boto3
from botocore.exceptions import ClientError


def main():
    root = Path(__file__).resolve().parents[2]
    bucket = 'pythia-fork-experiments-434457397267'
    key = 'capstate/acq/overfolding/multisensory_symmetry_20261018_0150a315'
    region = 'us-east-2'
    s3 = boto3.client('s3', region_name='us-east-1')
    ec2 = boto3.client('ec2', region_name=region)
    if boto3.client('sts').get_caller_identity()['Account'] != '434457397267':
        raise ValueError('Wrong AWS account')
    try:
        s3.head_object(Bucket=bucket, Key=key+'/launch-record.json')
    except ClientError as error:
        if error.response['Error']['Code'] not in ('404', 'NoSuchKey'):
            raise
    else:
        raise RuntimeError('Campaign already has a launch record; inspect it instead of allocating again')
    filters = [{'Type': 'TERM_MATCH', 'Field': k, 'Value': v} for k, v in dict(
        instanceType='g6.2xlarge', regionCode=region, operatingSystem='Linux', tenancy='Shared',
        preInstalledSw='NA', capacitystatus='Used').items()]
    pricing = boto3.client('pricing', region_name='us-east-1').get_products(
        ServiceCode='AmazonEC2', Filters=filters, MaxResults=100)
    products = [json.loads(p) for p in pricing['PriceList']]
    rates = [float(d['pricePerUnit']['USD']) for p in products for t in p['terms']['OnDemand'].values()
             for d in t['priceDimensions'].values() if d['unit'] == 'Hrs']
    if len(rates) != 1 or rates[0] > 1.:
        raise ValueError(f'Live instance rate exceeds the fixed reservation: {rates}')
    def upload_json(name, value):
        s3.put_object(Bucket=bucket, Key=key+'/'+name,
                      Body=(json.dumps(value, indent=2, default=str)+'\n').encode(), ContentType='application/json')
    upload_json('pricing.json', products)
    paths = [root/'map_dynamics'/p for p in ('src', 'tests', 'configs', 'docs', 'registries',
                                            'README.md', 'pyproject.toml', 'uv.lock', 'AGENTS.md',
                                            'scripts/launch_multisensory_AWS.py')]
    paths.append(root/'project5_symmetry/experiments/context_reuse_launch')
    files = sorted({p for path in paths for p in (path.rglob('*') if path.is_dir() else [path])
                    if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts})
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, check=True,
                              capture_output=True, text=True).stdout.strip()
    manifest = dict(base_revision=revision, working_tree_snapshot=True,
                    files={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    with tempfile.TemporaryDirectory(prefix='multisensory-source-') as temporary:
        archive = Path(temporary)/'source.tgz'
        with tarfile.open(archive, 'w:gz') as tar:
            for path in files:
                tar.add(path, arcname=str(path.relative_to(root)), recursive=False)
            raw = json.dumps(manifest, indent=2).encode()
            entry = tarfile.TarInfo('source-manifest.json'); entry.size = len(raw)
            tar.addfile(entry, io.BytesIO(raw))
        s3.upload_file(str(archive), bucket, key+'/source.tgz')
        archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    upload_json('source-manifest.json', manifest)
    start = int(time.time())
    config_path = '/opt/context-reuse/src/map_dynamics/configs/protocols/multisensory_symmetry_L4.yaml'
    config = dict(approved_budget_usd=50, storage_reserve_usd=5, conservative_hourly_usd=1.2,
        budget_start_epoch=start, stop_epoch=start+16*3600, shutdown_reserve_seconds=180,
        aws_region='us-east-1', launch_region=region, s3_prefix=f's3://{bucket}/{key}',
        source_archive_key='source.tgz', run_config_key='run-config.json',
        memory_max_bytes=12*1024**3, cpu_quota_percent=700, cuda_python='/opt/pytorch/bin/python',
        dependencies=['numpy==2.2.6', 'scipy==1.15.3', 'scikit-learn==1.7.2', 'ripser==0.6.15', 'PyYAML==6.0.2'],
        training_module='map_dynamics.symmetry_campaign', training_args=['--config', config_path],
        evaluation_commands=[['map_dynamics.symmetry_campaign', 'analyze', '--config', config_path,
                              '--out', '/opt/context-reuse/artifacts/train', '--device', 'cpu']],
        source_base_revision=revision, source_archive_sha256=archive_hash,
        on_demand_compute_usd_per_hour=rates[0], root_volume_gib=80,
        storage_boundary='Reserve covers this allocation, capped artifacts and campaign transfer; ongoing archive storage is recorded separately.',
        selection='All registered arms and fixed endpoints; no test-score selection')
    if (config['stop_epoch']-start)*config['conservative_hourly_usd']/3600+config['storage_reserve_usd'] > 50:
        raise ValueError('Reservation exceeds the approved cap')
    upload_json('run-config.json', config)
    boot_names = ('approved_budget_usd', 'storage_reserve_usd', 'conservative_hourly_usd', 'budget_start_epoch',
                  'stop_epoch', 'shutdown_reserve_seconds', 'aws_region', 's3_prefix', 'source_archive_key',
                  'run_config_key', 'memory_max_bytes', 'cpu_quota_percent')
    encoded = base64.b64encode(json.dumps({k: config[k] for k in boot_names}).encode()).decode()
    userdata = (root/'project5_symmetry/experiments/context_reuse_launch/user-data.sh').read_text().replace('__RUN_CONFIG_B64__', encoded)
    s3.put_object(Bucket=bucket, Key=key+'/user-data.sh', Body=userdata.encode())
    # Stable EC2 token prevents a duplicated allocation if the response is lost.
    result = ec2.run_instances(ImageId='ami-0081110460c371f65', InstanceType='g6.2xlarge', MinCount=1, MaxCount=1,
        ClientToken='multisensory-symmetry-20261018-0150a315',
        IamInstanceProfile={'Name': 'overfolding-pilot-ssm'},
        InstanceInitiatedShutdownBehavior='terminate', MetadataOptions={'HttpTokens': 'required', 'HttpEndpoint': 'enabled'},
        NetworkInterfaces=[dict(DeviceIndex=0, SubnetId='subnet-07f7f1b29e81d1ce6',
                                Groups=['sg-0dcb7aaf60d9cb518'], AssociatePublicIpAddress=True)],
        BlockDeviceMappings=[dict(DeviceName='/dev/sda1', Ebs=dict(VolumeSize=80, VolumeType='gp3',
                                                               Encrypted=True, DeleteOnTermination=True))],
        TagSpecifications=[dict(ResourceType=kind, Tags=[dict(Key='Name', Value='multisensory-symmetry-L4'),
                          dict(Key='Project', Value='symmetry-cognitive-maps'),
                          dict(Key='Campaign', Value='multisensory_symmetry_20261018_0150a315'),
                          dict(Key='BudgetUSD', Value='50')]) for kind in ('instance', 'volume')], UserData=userdata)
    instance = result['Instances'][0]
    record = dict(instance_id=instance['InstanceId'], launch_time=instance['LaunchTime'], region=region,
                  instance_type=instance['InstanceType'], provisioning='on_demand',
                  stop_epoch=config['stop_epoch'], approved_total_usd=50,
                  conservative_reservation_usd=(config['stop_epoch']-start)*config['conservative_hourly_usd']/3600+config['storage_reserve_usd'], archive=f's3://{bucket}/{key}',
                  service='context-reuse.service', log='/opt/context-reuse/artifacts/worker.log')
    upload_json('launch-record.json', record)
    print(json.dumps(record, indent=2, default=str))


if __name__ == '__main__':
    main()
