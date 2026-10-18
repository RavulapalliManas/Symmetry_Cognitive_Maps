#!/usr/bin/env bash
# Graph estimate: 64*32*65*(500+157)*4 bytes, plus model/optimizer and 2GiB reserve.
# One model per update block. Host cgroup 8GiB; CUDA allocator 4GiB.
set -uo pipefail
export PATH="/root/.local/bin:/root/google-cloud-sdk/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MAP_DYNAMICS_LEGACY_ROOT=/opt/map-dynamics-objective/legacy_reference
export PYTHONPATH=/opt/map-dynamics-objective/src
archive=gs://perseus-swe-rl/scratch/map_dynamics/objective_comparison_L4_20261018
records=/var/lib/map-dynamics-objective
cd /opt/map-dynamics-objective || exit 1
finish() {
  status=$?
  printf '%s\n' "$status" > "$records/job.exit"
  gcloud storage cp "$records/job.exit" "$archive/job.exit"
  for name in setup gpu-smoke campaign; do
    if [[ -f "$records/$name.log" ]]; then
      gcloud storage cp "$records/$name.log" "$archive/$name.log"
    fi
  done
  exit "$status"
}
trap finish EXIT
timeout --signal=TERM 600 bash -ec '
  export DEBIAN_FRONTEND=noninteractive
  apt-get update
  apt-get install -y python3-venv
  curl -LsSf https://astral.sh/uv/install.sh | sh
  uv sync --locked --extra science-gpu
' > "$records/setup.log" 2>&1
status=$?
if (( status != 0 )); then exit "$status"; fi
nvidia-smi > "$records/gpu-smoke.log" 2>&1
timeout --signal=TERM 120 .venv/bin/python - <<'PY' >> "$records/gpu-smoke.log" 2>&1
import gc
import json
from pathlib import Path
import torch
import yaml
from map_dynamics.diagnostics import C2World
from map_dynamics.legacy import LegacyModules
from map_dynamics.objective_comparison import make_learner, collect_matched, step

assert torch.cuda.is_available(), 'CUDA is required; no CPU fallback'
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(4*2**30/torch.cuda.get_device_properties(0).total_memory)
config = yaml.safe_load(Path('configs/protocols/X1_objective_comparison.yaml').read_text())
legacy = LegacyModules(Path('legacy_reference').resolve())
world = C2World(legacy)
reference = None
for arm in [config['design']['main_arms'][i] for i in (0, 2, 4)]+config['design']['positive_controls']:
    model = make_learner(legacy, world, config, arm, 21, 'cuda')
    rollout = collect_matched(model, config, 21)
    inputs = {k: rollout[k].detach().cpu() for k in ('obs', 'signals', 'initial', 'noise')}
    if reference is None:
        reference = inputs
    else:
        assert all(torch.equal(reference[k], inputs[k]) for k in reference), 'Matched inputs differ'
    del rollout, inputs
    first = step(model, config, arm, 21)
    path = Path('/var/lib/map-dynamics-objective/cuda-smoke.pt')
    model.save(path)
    expected = step(model, config, arm, 21)
    weights = {k: v.detach().cpu().clone() for k, v in model.model.state_dict().items()}
    model.load(path)
    actual = step(model, config, arm, 21)
    assert expected == actual, 'Checkpoint continuation metrics differ'
    assert all(torch.equal(v, model.model.state_dict()[k].detach().cpu()) for k, v in weights.items())
    print(json.dumps({'arm': arm['id'], 'status': 'CUDA_update_and_restore_pass', 'first': first}), flush=True)
    del model, weights
    gc.collect()
    torch.cuda.empty_cache()
print(json.dumps({'status': 'CUDA_smoke_pass', 'GPU': torch.cuda.get_device_name(0)}), flush=True)
PY
status=$?
printf '%s\n' "$status" > "$records/gpu-smoke.exit"
gcloud storage cp "$records/gpu-smoke.log" "$records/gpu-smoke.exit" "$archive/"
if (( status != 0 )); then exit "$status"; fi
.venv/bin/python scripts/run_objective_comparison.py --root . \
  --config configs/protocols/X1_objective_comparison.yaml \
  --output "$records/campaign" --device cuda --max-wall-seconds 7200 \
  --archive-root "$archive/campaign" \
  --allocation-deadline-utc "$(cat "$records/allocation-deadline")" \
  > "$records/campaign.log" 2>&1
status=$?
exit "$status"
