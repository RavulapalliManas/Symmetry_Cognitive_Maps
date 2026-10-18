"""Frozen-checkpoint follow-up: matched states and fitting-only decoders."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from types import SimpleNamespace
from copy import deepcopy


def api():
    path = Path(__file__).resolve().parents[1]/"scripts/analyze_checkpoint_followup.py"
    assert path.is_file(), "Frozen-checkpoint follow-up implementation is missing"
    spec = importlib.util.spec_from_file_location("checkpoint_followup", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture():
    rng = np.random.default_rng(51)
    coordinates = rng.normal(size=(60, 2))
    context = np.tile([0, 1], len(coordinates))
    roles = np.repeat(np.repeat(["fitting", "validation", "testing"], 20), 2)
    positions = np.repeat(coordinates, 2, axis=0)
    return positions, context, roles


def test_spatial_audit_recovers_shared_code_and_preserves_fitting_only():
    m = api()
    positions, context, roles = fixture()
    features = positions+context[:, None]*[9., -4.]
    good = m.spatial_audit(features, positions, context, roles)
    assert good["original"]["cross_context_coordinate_MSE"] < .05
    flipped = features.copy()
    flipped[context == 1] = -positions[context == 1]+[9., -4.]
    bad = m.spatial_audit(flipped, positions, context, roles)
    assert bad["original"]["cross_context_coordinate_MSE"] > .5
    changed = features.copy()
    changed[roles == "testing"] += 1000
    repeat = m.spatial_audit(changed, positions, context, roles)
    assert repeat["fit_diagnostics"] == good["fit_diagnostics"]
    assert repeat["selected_variant"] == good["selected_variant"]
    assert repeat["original"]["readouts"] == good["original"]["readouts"]


def test_same_state_outputs_distinguish_bad_head_from_lost_information():
    m = api()
    positions, context, roles = fixture()
    features = np.column_stack([context*2.-1., positions])
    query = np.tile([0, 0, 1, 1], len(context)//4)
    target = context ^ query
    # A deliberately reversed context head fails despite perfectly accessible context.
    weight = np.array([[1., 0., 0.], [-1., 0., 0.]])
    result = m.same_state_readouts(features, context, query, target, roles,
                                   weight, np.zeros(2), "context_supervision_only")
    assert result["context_linear"]["accuracy"] == 1.
    assert result["trained_actor"]["accuracy"] == 0.
    assert result["refitted_output"]["accuracy"] == 1.
    null = np.zeros_like(features)
    absent = m.same_state_readouts(null, context, query, target, roles,
                                   weight, np.zeros(2), "context_supervision_only")
    assert absent["context_linear"]["accuracy"] == .5
    changed = features.copy()
    changed[roles == "testing"] *= -1
    shifted = m.same_state_readouts(changed, context, query, target, roles,
                                    weight, np.zeros(2), "context_supervision_only")
    assert shifted["context_linear"]["readout"] == result["context_linear"]["readout"]


def test_inference_import_allows_execution_migration_but_rejects_semantic_changes(tmp_path):
    m = api()
    contract = {"device": "cpu", "torch_version": "2.14.1+cpu", "hidden_size": 3,
                "legacy_runtime": {"hoist_input_projection": True}, "task": {"rule": "context"}}
    model = torch.nn.Linear(3, 2)
    class ForbiddenOptimizer:
        def load_state_dict(self, state):
            raise AssertionError("Inference must not load optimizer state")
    learner = SimpleNamespace(model=model, contract=deepcopy(contract), protocol={"frozen": True},
                              optimizer=ForbiddenOptimizer())
    saved = {"schema_version": 1, "contract": {**deepcopy(contract), "device": "cuda", "torch_version": "2.14.1+cu130"},
             "protocol": learner.protocol, "model": model.state_dict(), "optimizer": {},
             "updates": 1200, "optimizer_steps": 2400, "environment_transitions": 100}
    path = tmp_path/"portable.pt"
    torch.save(saved, path)
    receipt = m.import_inference_checkpoint(learner, path)
    assert learner.contract == contract
    assert set(receipt["execution_differences"]) == {"device", "torch_version"}
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    assert learner.updates == 1200
    for key, value in (("hidden_size", 4), ("legacy_runtime", {"hoist_input_projection": False}),
                       ("torch_version", "2.15.0+cu130"), ("unexpected_field", True)):
        changed = deepcopy(saved)
        changed["contract"][key] = value
        torch.save(changed, path)
        with pytest.raises(ValueError, match="contract"):
            m.import_inference_checkpoint(learner, path)
    changed = deepcopy(saved)
    changed["model"].pop("weight")
    torch.save(changed, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        m.import_inference_checkpoint(learner, path)
