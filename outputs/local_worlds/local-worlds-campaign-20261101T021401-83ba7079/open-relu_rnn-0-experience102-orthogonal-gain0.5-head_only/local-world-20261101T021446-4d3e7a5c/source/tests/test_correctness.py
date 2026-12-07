import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

from maclab.capacity import parameter_estimate
from maclab.kernels import validate as kernel_validate
from maclab.meta import validate as meta_validate
from maclab.models import build, optimizer_for, parameter_count
from maclab.verification import training_checks


def test_training_transformations():
    assert training_checks()["passed"]


def test_meta_gradient_matches_pytorch_and_finite_differences():
    assert meta_validate()["passed"]


def test_classification_meta_gradient_matches_pytorch_and_finite_differences():
    assert meta_validate("classification")["passed"]


def test_custom_metal_forward_and_higher_reverse_gradients():
    result = kernel_validate()
    assert result["passed"]
    assert max(result["max_absolute_errors"].values()) < 2e-6


def test_muon_states_exclude_embeddings_and_norms():
    config = {"arch": "transformer", "preset": "tiny", "seq": 8}
    model = build(config)
    optimizer = optimizer_for(model, "muon")
    paths = [
        k
        for k, v in tree_flatten(optimizer.optimizers[0].state)
        if isinstance(v, mx.array) and v.ndim >= 2
    ]
    assert paths
    assert not any("embed" in p or "position" in p or "norm" in p for p in paths)
    assert parameter_count(model) == parameter_estimate(config)


def test_invalid_head_shape_rejected():
    with pytest.raises(ValueError, match="divisible"):
        build(
            {"arch": "transformer", "preset": "tiny", "seq": 8, "width": 65, "heads": 4}
        )
