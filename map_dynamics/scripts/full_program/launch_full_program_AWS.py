"""Transport source and launch one new USD50 L4 campaign, with no replacement.

The Mac performs source/metadata transport only. Sixteen hours at <=USD1.50/h
reserves <=USD24 compute; USD10 covers capped storage/transport and USD5 covers
bounded shared-CPU preparation. USD11 remains uncommitted. No old stop changes.
"""
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile


REGION = "us-east-1"
CAMPAIGN = "full_program_20261018_bf7a"
ARCHIVE = "s3://pythia-fork-experiments-434457397267/capstate/acq/overfolding/" + CAMPAIGN


def aws(*arguments):
    result = subprocess.run(["aws", *arguments, "--region", REGION, "--output", "json",
                             "--no-cli-pager", "--cli-connect-timeout", "10",
                             "--cli-read-timeout", "30"],
                            check=True, capture_output=True, text=True, timeout=90)
    return json.loads(result.stdout or "{}")


def main():
    os.environ.update(AWS_MAX_ATTEMPTS="1", AWS_PAGER="")
    if aws("sts", "get-caller-identity")["Account"] != "434457397267":
        raise ValueError("Wrong AWS account")
    prior = aws("ec2", "describe-instances", "--filters", "Name=tag:Campaign,Values="+CAMPAIGN)
    if any(row["Instances"] for row in prior["Reservations"]):
        raise RuntimeError("Campaign already has an instance; inspect it, do not allocate again")
    image = aws("ec2", "describe-images", "--image-ids", "ami-0d80e0723483d86f6")["Images"][0]
    if image["State"] != "available" or image.get("ProductCodes"):
        raise ValueError("Requires an available CUDA AMI without paid software products")
    prices = aws("pricing", "get-products", "--service-code", "AmazonEC2", "--filters",
        "Type=TERM_MATCH,Field=instanceType,Value=g6.2xlarge",
        "Type=TERM_MATCH,Field=regionCode,Value=us-east-1",
        "Type=TERM_MATCH,Field=operatingSystem,Value=Linux",
        "Type=TERM_MATCH,Field=tenancy,Value=Shared",
        "Type=TERM_MATCH,Field=preInstalledSw,Value=NA",
        "Type=TERM_MATCH,Field=capacitystatus,Value=Used")
    rates = [float(d["pricePerUnit"]["USD"]) for p in map(json.loads, prices["PriceList"])
             for term in p["terms"]["OnDemand"].values()
             for d in term["priceDimensions"].values() if d["unit"] == "Hrs"]
    if len(rates) != 1 or not 0 < rates[0] <= 1.5:
        raise ValueError("Live price exceeds the new campaign reservation")
    root = Path(__file__).resolve().parents[2]
    sources = root/"src/map_dynamics"
    required = [sources/name for name in
                ("physical_rooms.py", "prospective_transfer.py", "population_dynamics.py")]
    program = sources/"full_program"
    required.append(program if program.is_file() else program/"__init__.py")
    required.append(root/"configs/protocols/X0_X5_campaign.yaml")
    if not all(path.is_file() for path in required):
        raise ValueError("Experiment implementations and protocol must exist before allocation")
    started = datetime.now(timezone.utc)
    stop = started + timedelta(hours=16)
    instance = None
    with tempfile.TemporaryDirectory(prefix="full-program-source-") as temporary:
        staging = Path(temporary)

        def upload(name, value):
            path = staging/name
            path.write_text(json.dumps(value, indent=2, default=str)+"\n")
            aws("s3", "cp", str(path), ARCHIVE+"/"+name, "--only-show-errors")

        # An immutable intent prevents a second call even after a failed launch.
        intent = staging/"intent.json"
        intent.write_text(json.dumps({"campaign": CAMPAIGN, "approved_USD": 50,
                                      "start_UTC": started.isoformat(), "stop_UTC": stop.isoformat()}))
        aws("s3api", "put-object", "--bucket", "pythia-fork-experiments-434457397267",
            "--key", "capstate/acq/overfolding/"+CAMPAIGN+"/intent.json",
            "--body", str(intent), "--content-type", "application/json", "--if-none-match", "*")
        files = []
        for name in ("src", "scripts", "configs", "tests", "registries", "legacy_reference",
                     "pyproject.toml", "uv.lock", "AGENTS.md", "README.md"):
            base = root/name
            files.extend(p for p in (base.rglob("*") if base.is_dir() else [base])
                         if p.is_file() and not {"__pycache__", ".pytest_cache", ".venv"} & set(p.parts))
        hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in sorted(files)}
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                                  capture_output=True, text=True).stdout.strip()
        with tarfile.open(staging/"source.tgz", "w:gz") as bundle:
            for path in sorted(files):
                bundle.add(path, arcname="map_dynamics/"+str(path.relative_to(root)), recursive=False)
        aws("s3", "cp", str(staging/"source.tgz"), ARCHIVE+"/source.tgz",
            "--content-type", "application/gzip", "--only-show-errors")
        upload("source-manifest.json", {"base_revision": revision, "dirty_source_snapshot": True,
                "files": hashes, "source_gzip_sha256": hashlib.sha256((staging/"source.tgz").read_bytes()).hexdigest()})
        upload("pricing.json", prices)
        upload("deployment.json", {"campaign": CAMPAIGN, "approved_total_USD": 50,
            "stop_epoch": int(stop.timestamp()), "archive": ARCHIVE,
            "region": REGION, "rate_USD_hour": rates[0]})
        shell = (root/"scripts/full_program/start_full_program_AWS.sh").read_text()
        shell = shell.replace("__ARCHIVE__", ARCHIVE).replace("__STOP_EPOCH__", str(int(stop.timestamp())))
        (staging/"bootstrap.sh").write_text(shell)
        aws("s3", "cp", str(staging/"bootstrap.sh"), ARCHIVE+"/bootstrap.sh", "--only-show-errors")
        request = dict(ClientToken=CAMPAIGN, ImageId=image["ImageId"], InstanceType="g6.2xlarge",
            MinCount=1, MaxCount=1, IamInstanceProfile={"Name": "overfolding-pilot-ssm"},
            InstanceInitiatedShutdownBehavior="terminate", MetadataOptions={"HttpTokens": "required"},
            NetworkInterfaces=[{"DeviceIndex": 0, "SubnetId": "subnet-0c9de258f49defd6e",
                                "Groups": ["sg-0b4e61f13d26b0d1d"], "AssociatePublicIpAddress": True}],
            BlockDeviceMappings=[{"DeviceName": image["RootDeviceName"],
                "Ebs": {"VolumeSize": 75, "VolumeType": "gp3", "Encrypted": True, "DeleteOnTermination": True}}],
            TagSpecifications=[{"ResourceType": kind, "Tags": [
                {"Key": "Name", "Value": "map-program-L4"}, {"Key": "Campaign", "Value": CAMPAIGN},
                {"Key": "Project", "Value": "map-dynamics-objective-20261018"},
                {"Key": "BudgetUSD", "Value": "50"}]} for kind in ("instance", "volume")])
        # CLI performs user-data base64 encoding for file:// input.
        upload("launch-request.json", request)
        try:
            result = aws("ec2", "run-instances", "--cli-input-json", "file://"+str(staging/"launch-request.json"),
                         "--user-data", "file://"+str(staging/"bootstrap.sh"))
            instance = result["Instances"][0]["InstanceId"]
            target = {"Arn": "arn:aws:scheduler:::aws-sdk:ec2:terminateInstances",
                "RoleArn": "arn:aws:iam::434457397267:role/map-dynamics-budget-20261018",
                "Input": json.dumps({"InstanceIds": [instance]}),
                "RetryPolicy": {"MaximumEventAgeInSeconds": 60, "MaximumRetryAttempts": 0}}
            (staging/"target.json").write_text(json.dumps(target))
            schedule_name = "map-program-stop-20261018-bf7a"
            aws("scheduler", "create-schedule", "--name", schedule_name,
                "--schedule-expression", "at("+(stop-timedelta(seconds=90)).strftime("%Y-%m-%dT%H:%M:%S")+")",
                "--schedule-expression-timezone", "UTC", "--flexible-time-window", '{"Mode":"OFF"}',
                "--action-after-completion", "DELETE", "--target", "file://"+str(staging/"target.json"))
            record = {"campaign": CAMPAIGN, "instance_id": instance, "region": REGION,
                "instance_type": "g6.2xlarge", "approved_total_USD": 50, "rate_USD_hour": rates[0],
                "stop_epoch": int(stop.timestamp()), "absolute_stop_UTC": stop.isoformat(),
                "reservations_USD": {"compute": 24, "storage_transport": 10, "CPU_preparation": 5, "uncommitted": 11},
                "archive": ARCHIVE, "root_volume_DeleteOnTermination": True,
                "schedule": aws("scheduler", "get-schedule", "--name", schedule_name),
                "scientific_status": "notstarted", "service": "map-program.service"}
            upload("launch-record.json", record)
            print(json.dumps(record, indent=2, default=str))
        except BaseException:
            if instance:
                aws("ec2", "terminate-instances", "--instance-ids", instance)
            raise


if __name__ == "__main__":
    main()
