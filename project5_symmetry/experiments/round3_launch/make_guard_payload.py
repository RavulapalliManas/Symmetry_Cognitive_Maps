#!/usr/bin/env python3
"""Run on the Mac right after launch. Prints (to stdout, for a pipe only) a JSON payload for guard.py on cpu-angad:
two pre-signed EC2 URLs, both bound to ONE instance id:
  describe   DescribeInstances(InstanceIds=[id], Filters=[tag:Project=symmetry-round3])   (read-only check)
  terminate  TerminateInstances(InstanceIds=[id])
cpu-angad holds no AWS credentials; the URLs expire 2 h after the deadline (SigV4 limit 7 days).
Usage: make_guard_payload.py --instance-id i-... [--hours 8.25]   (deadline = the instance's LaunchTime + hours)"""
import argparse
import datetime as dt
import json

import boto3

ap = argparse.ArgumentParser()
ap.add_argument('--instance-id', required=True)
ap.add_argument('--hours', type=float, default=8.25)
a = ap.parse_args()
ec2 = boto3.client('ec2', region_name='us-east-2')
inst = ec2.describe_instances(InstanceIds=[a.instance_id])['Reservations'][0]['Instances'][0]
tags = {t['Key']: t['Value'] for t in inst.get('Tags', [])}
assert tags.get('Project') == 'symmetry-round3' and tags.get('Name') == 'symm-round3-l40s', tags
deadline = inst['LaunchTime'] + dt.timedelta(hours=a.hours)
expires = int((deadline - dt.datetime.now(dt.timezone.utc)).total_seconds()) + 7200
assert 0 < expires <= 604800, expires
describe = ec2.generate_presigned_url('describe_instances', ExpiresIn=expires, HttpMethod='GET', Params={
    'InstanceIds': [a.instance_id], 'Filters': [{'Name': 'tag:Project', 'Values': ['symmetry-round3']}]})
terminate = ec2.generate_presigned_url('terminate_instances', ExpiresIn=expires, HttpMethod='GET',
                                       Params={'InstanceIds': [a.instance_id]})
print(json.dumps({'instance_id': a.instance_id, 'deadline': deadline.isoformat(), 'describe_url': describe,
                  'terminate_url': terminate}))
