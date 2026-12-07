import gzip
import struct

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from maclab.mnist import read_idx, setup, split_indices
from maclab.models import MNISTCNN, parameter_count


def test_mnist_idx_rejects_wrong_length_and_labels(tmp_path):
    p = tmp_path / "labels.gz"
    p.write_bytes(gzip.compress(struct.pack(">II", 2049, 2) + bytes([3, 9])))
    np.testing.assert_array_equal(read_idx(p, False), [3, 9])
    p.write_bytes(gzip.compress(struct.pack(">II", 2049, 2) + bytes([3, 10])))
    with pytest.raises(ValueError, match="labels"):
        read_idx(p, False)
    p.write_bytes(gzip.compress(struct.pack(">IIII", 2051, 1, 28, 28)))
    with pytest.raises(ValueError, match="payload"):
        read_idx(p, True)


def test_mnist_split_is_stratified_disjoint_and_complete():
    labels = np.repeat(np.arange(10), 600)
    train, valid = split_indices(labels)
    assert len(train) == 1000 and len(valid) == 5000
    assert not np.intersect1d(train, valid).size
    np.testing.assert_array_equal(
        np.sort(np.concatenate([train, valid])), np.arange(6000)
    )
    np.testing.assert_array_equal(np.bincount(labels[valid]), [500] * 10)
    np.testing.assert_array_equal(valid, split_indices(labels)[1])


@pytest.mark.parametrize(
    "optimizer",
    ["adamw", "adafactor", "bf16-muon", "muon-only", "lion", "sgd", "nesterov"],
)
def test_mnist_compiled_updates_fp32_masters_and_routing(optimizer):
    assert parameter_count(MNISTCNN()) == 105866
    x = mx.linspace(0, 1, 3 * 28 * 28).reshape(3, 28, 28, 1).astype(mx.bfloat16)
    y = mx.array([1, 3, 5])
    mask = mx.array([1.0, 1.0, 0.0])
    results = []
    for compiled in [False, True]:
        config = {
            "seed": 19,
            "batch": 3,
            "optimizer": optimizer,
            "lr": 0.001,
            "fallback_lr": 0.001,
            "precision": "mixed",
            "compiled": compiled,
        }
        update, _, params, opt, _, _ = setup(config)
        before = {k: np.array(p) for k, p in tree_flatten(params())}
        for _ in range(3):
            loss, norm = update(x, y, mask)
            assert np.isfinite(loss) and np.isfinite(norm)
        assert all(p.dtype == mx.float32 for _, p in tree_flatten(params()))
        after = {k: np.array(p) for k, p in tree_flatten(params())}
        assert before.keys() == after.keys()
        assert any(np.any(before[k] != after[k]) for k in before)
        assert all(
            p.dtype == mx.float32
            for _, p in tree_flatten(opt.state)
            if isinstance(p, mx.array) and p.ndim > 0
        )
        if optimizer == "bf16-muon":
            paths = [
                k
                for k, p in tree_flatten(opt.optimizers[0].state)
                if isinstance(p, mx.array) and p.ndim >= 2
            ]
            assert any("convs" in k for k in paths) and any(
                "hidden" in k for k in paths
            )
            assert not any("head" in k for k in paths)
        results.append(after)
    for key in results[0]:
        np.testing.assert_allclose(
            results[0][key], results[1][key], rtol=3e-4, atol=3e-6
        )


def test_mnist_padding_mask_and_checkpoint_round_trip(tmp_path):
    config = {
        "seed": 19,
        "batch": 4,
        "optimizer": "adamw",
        "lr": 0.001,
        "precision": "mixed",
    }
    update, evaluate, params, _, _, load = setup(config)
    images = mx.zeros((3, 28, 28, 1), mx.uint8)
    labels = mx.array([0, 1, 2])
    from maclab.mnist import batch_arrays

    x, y, mask = batch_arrays(images, labels, np.arange(3), 4, mx.bfloat16)
    a = update(x, y, mask)
    assert np.isfinite(a).all()
    expected = evaluate(images, labels, np.arange(3))
    assert expected["examples"] == 3
    path = str(tmp_path / "weights.safetensors")
    mx.save_safetensors(path, dict(tree_flatten(params())))
    load(path)
    assert evaluate(images, labels, np.arange(3)) == expected
