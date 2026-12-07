"""Focused numerical checks for training transformations and optimizer routing."""

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_map

from .capacity import parameter_estimate
from .models import build, data_batches, optimizer_for, parameter_count
from .training import loss_fn


def one_update(
    config,
    compiled=False,
    checkpoint=False,
    accumulation=1,
    optimizer_name="adamw",
    updates=1,
):
    mx.random.seed(79)
    model = build({**config, "checkpoint": checkpoint})
    optimizer = optimizer_for(model, optimizer_name)
    data = data_batches(config)
    # Compare averaging two equal-size microbatches to one concatenated batch.
    selected = (
        data[:accumulation]
        if accumulation > 1
        else [
            (
                mx.concatenate([data[0][0], data[1][0]]),
                mx.concatenate([data[0][1], data[1][1]]),
            )
        ]
    )
    state = [model.state, optimizer.state]
    mx.eval(state, selected)
    before = {k: np.array(v) for k, v in tree_flatten(model.parameters())}
    vg = nn.value_and_grad(model, loss_fn)

    def step():
        losses, grads = [], []
        for x, y in selected:
            l, g = vg(model, x, y)
            losses.append(l)
            grads.append(g)
        combined = grads[0]
        for g in grads[1:]:
            combined = tree_map(lambda a, b: a + b, combined, g)
        combined = tree_map(lambda a: a / len(grads), combined)
        optimizer.update(model, combined)
        return mx.stack(losses).mean(), combined

    if compiled:
        step = mx.compile(step, inputs=state, outputs=state)
    for _ in range(updates):
        loss, gradient = step()
        mx.eval(state, loss, gradient)
    after = {k: np.array(v) for k, v in tree_flatten(model.parameters())}
    assert any(np.max(np.abs(after[k] - before[k])) > 0 for k in before), (
        "No parameters updated"
    )
    assert all(np.isfinite(v).all() for v in after.values())
    return (
        float(loss.item()),
        {k: np.array(v) for k, v in tree_flatten(gradient)},
        after,
    )


def compare(reference, actual):
    errors = []
    for ref, got in zip(reference, actual):
        pairs = (
            [(ref[k], got[k]) for k in ref] if isinstance(ref, dict) else [(ref, got)]
        )
        for a, b in pairs:
            np.testing.assert_allclose(a, b, rtol=3e-4, atol=2e-5)
            errors.append(float(np.max(np.abs(np.asarray(a) - np.asarray(b)))))
    return max(errors)


def training_checks():
    results = []
    for arch in ["mlp", "cnn", "transformer"]:
        config = {
            "arch": arch,
            "preset": "tiny",
            "width": 16,
            "layers": 2,
            "heads": 4,
            "vocab": 32,
            "batch": 2,
            "seq": 8,
            "image_size": 16,
            "dtype": "fp32",
        }
        reference = one_update(config)
        for label, kwargs in [
            ("compiled", {"compiled": True}),
            ("accumulation", {"accumulation": 2}),
        ]:
            results.append(
                {
                    "architecture": arch,
                    "path": label,
                    "max_absolute_error": compare(
                        reference, one_update(config, **kwargs)
                    ),
                }
            )
        if arch == "transformer":
            results.append(
                {
                    "architecture": arch,
                    "path": "checkpoint",
                    "max_absolute_error": compare(
                        reference, one_update(config, checkpoint=True)
                    ),
                }
            )
            muon_reference = one_update(config, optimizer_name="muon", updates=3)
            muon_compiled = one_update(
                config, optimizer_name="muon", updates=3, compiled=True
            )
            results.append(
                {
                    "architecture": arch,
                    "path": "muon_compiled_three_updates",
                    "max_absolute_error": compare(muon_reference, muon_compiled),
                }
            )
            model = build(config)
            assert parameter_count(model) == parameter_estimate(config)
            opt = optimizer_for(model, "muon")
            muon_paths = [
                k.removesuffix(".v")
                for k, v in tree_flatten(opt.optimizers[0].state)
                if k.endswith(".v")
            ]
            expected = [
                k
                for k, v in tree_flatten(model.parameters())
                if v.ndim >= 2 and not k.startswith(("embed.", "position."))
            ]
            assert set(muon_paths) == set(expected), (muon_paths, expected)
            assert all(
                "embed" not in k and "position" not in k and "norm" not in k
                for k in muon_paths
            )
            results.append(
                {
                    "architecture": arch,
                    "path": "muon_parameter_routing",
                    "muon_matrices": len(muon_paths),
                }
            )
    return {"passed": True, "checks": results}
