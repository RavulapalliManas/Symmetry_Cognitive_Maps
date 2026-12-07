#!/bin/bash
set -euo pipefail
frame_control_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$frame_control_dir"
read -r instance deadline < <(python3 - <<'PY'
import json
from pathlib import Path
record=json.loads(Path("rental.json").read_text())
assert record["label"]=="predictive_map_frame_163"
print(int(record["instance"]),int(record["deadline"]))
PY
)
[[ "$instance" =~ ^[0-9]+$ ]]
route="$(vastai ssh-url "$instance")"
read -r remote port < <(python3 - "$route" <<'PY'
import ipaddress,re,sys
from urllib.parse import urlsplit
endpoint=urlsplit(sys.argv[1])
assert endpoint.scheme=="ssh" and endpoint.username=="root" and not endpoint.password and endpoint.port
host=endpoint.hostname
if not re.fullmatch(r"ssh[0-9]+\.vast\.ai",host):
    assert ipaddress.ip_address(host).version==4
print(f"root@{host}",endpoint.port)
PY
)
options=(-i "$HOME/.ssh/id_ed25519" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=\"$frame_control_dir/frame_known_hosts\"" -o ForwardAgent=no -o ServerAliveInterval=15 -o ServerAliveCountMax=2)
remote_shell() {
    ssh -T "${options[@]}" -p "$port" "$remote" "$@"
}
remote_path="/workspace/frame_163_$instance"
local_incoming="$frame_control_dir/download_$instance"
case "${1:-}" in
ready)
    remote_shell true </dev/null
    ;;
run)
    shasum -a 256 -c reference_frame_input.sha256
    mkdir -- "$local_incoming"
    remote_shell "mkdir -- '$remote_path' && cd '$remote_path' && printf '%s\\n' 'pilot-export-round-trip-$instance' > probe.txt && sha256sum probe.txt > probe.sha256"
    scp "${options[@]}" -P "$port" "$remote:$remote_path/probe.txt" "$remote:$remote_path/probe.sha256" "$local_incoming/"
    (cd "$local_incoming" && shasum -a 256 -c probe.sha256)
    grep -Fxq "pilot-export-round-trip-$instance" "$local_incoming/probe.txt"
    scp "${options[@]}" -P "$port" reference_frame_input.tar reference_frame_input.sha256 "$remote:$remote_path/"
    remote_shell "bash -s -- '$remote_path' '$deadline'" <<'REMOTE'
set -euo pipefail
cd "$1"
deadline="$2"
sha256sum -c reference_frame_input.sha256
tar -xf reference_frame_input.tar
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
remaining=$((deadline - $(date +%s) - 600))
((remaining > 0))
if ((remaining > 480)); then remaining=480; fi
timeout --signal=TERM --kill-after=20s "${remaining}s" python -m pip install --disable-pip-version-check --no-input -r requirements-reference-frame.txt > setup.log 2>&1 || { tail -40 setup.log; exit 1; }
root=project5_symmetry/analysis/sensory_correspondence
remaining=$((deadline - $(date +%s) - 270))
((remaining > 0))
if ((remaining > 900)); then remaining=900; fi
timeout --signal=TERM --kill-after=20s "${remaining}s" python "$root/reference_frame_transfer.py" "$PWD" --out "$PWD/results" > score.log 2>&1 || { tail -50 score.log; exit 1; }
python "$root/recount_reference_frame.py" "$PWD/results" | tee recount.log
cp original_bank_sha256.json reference_frame_input.sha256 probe.sha256 score.log setup.log recount.log "$root/reference_frame_transfer.py" "$root/recount_reference_frame.py" results/
python -m pip freeze > results/environment_packages.txt
cd results
sha256sum design.npz heldout_predictions.npz raw_scores.csv source_manifest.json recount.json original_bank_sha256.json reference_frame_input.sha256 probe.sha256 score.log setup.log recount.log environment_packages.txt reference_frame_transfer.py recount_reference_frame.py > manifest.sha256
sha256sum -c manifest.sha256
tar -czf ../verified_results.tar.gz design.npz heldout_predictions.npz raw_scores.csv source_manifest.json recount.json original_bank_sha256.json reference_frame_input.sha256 probe.sha256 score.log setup.log recount.log environment_packages.txt reference_frame_transfer.py recount_reference_frame.py manifest.sha256
cd ..
sha256sum verified_results.tar.gz > verified_results.sha256
REMOTE
    ;;
export)
    scp "${options[@]}" -P "$port" "$remote:$remote_path/verified_results.tar.gz" "$remote:$remote_path/verified_results.sha256" "$local_incoming/"
    (
        cd "$local_incoming"
        shasum -a 256 -c verified_results.sha256
        mkdir -- checksummed
        python3 - <<'PY'
from pathlib import Path
import tarfile
names={"design.npz","heldout_predictions.npz","raw_scores.csv","source_manifest.json","recount.json","original_bank_sha256.json","reference_frame_input.sha256","probe.sha256","score.log","setup.log","recount.log","environment_packages.txt","reference_frame_transfer.py","recount_reference_frame.py","manifest.sha256"}
with tarfile.open("verified_results.tar.gz") as tar:
    items=tar.getmembers()
    assert len(items)==len(names) and {p.name for p in items}==names and all(p.isfile() for p in items)
    tar.extractall(Path("checksummed"),filter="data")
PY
        cd checksummed
        shasum -a 256 -c manifest.sha256
        test -s raw_scores.csv
        printf '%s\n' "$instance" > ../export_passed
    )
    ;;
*)
    echo "Specify ready, run, or export." >&2
    exit 2
    ;;
esac
