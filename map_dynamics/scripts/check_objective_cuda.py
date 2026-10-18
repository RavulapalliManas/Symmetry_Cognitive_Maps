"""Declared full-dimension CUDA check; outputs never enter campaign results."""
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
    path = Path('/var/lib/map-dynamics-objective') / f"cuda-smoke-{arm['id']}.pt"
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
