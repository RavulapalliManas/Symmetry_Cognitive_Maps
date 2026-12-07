"""MLX semantics and checkpoint-continuation checks in the Apple Silicon lab."""
import importlib.util

import numpy as np
import pytest

if importlib.util.find_spec('mlx') is None:
    pytest.skip('Run in the existing Apple Silicon MLX environment', allow_module_level=True)

from project5_symmetry.experiments.local_world_training import Predictor, initialize_recurrence, memory_optimizer, validate_config, CONFIG
import json
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten


def batch():
    rng = np.random.default_rng(19)
    return (mx.array(rng.normal(size=(3, 6, 14)).astype(np.float32)),
            mx.array(rng.normal(size=(3, 6, 15)).astype(np.float32)),
            mx.array(rng.normal(size=(3, 6, 24)).astype(np.float32)))


@pytest.mark.parametrize('kind', ['gru', 'current_input', 'relu_rnn'])
def test_streaming_and_forecast_input_separation(kind):
    mx.random.seed(4); model = Predictor(kind, 8, 3); x, plan, _ = batch()
    full = model.encode(x); pieces = []; state = None
    for t in range(x.shape[1]):
        value = model.encode(x[:, t:t+1], state); pieces.append(value)
        state = value[:, -1] if kind != 'current_input' else None
    streamed = mx.concatenate(pieces, axis=1)
    assert np.allclose(np.asarray(full), np.asarray(streamed), atol=1e-6)
    before = np.asarray(model.encode(x)).copy()
    mx.eval(model(x, plan), model(x, plan+1))
    assert np.array_equal(before, np.asarray(model.encode(x)))


def test_optimizer_checkpoint_reproduces_next_update(tmp_path):
    mx.random.seed(2); model = Predictor('gru', 8, 3); x, plan, target = batch()
    optimizer = memory_optimizer('adamw', .002, weight_decay=0.)
    def loss(net, a, b, c): return mx.mean((net(a, b)-c)**2)
    grad = nn.value_and_grad(model, loss)
    value, gradients = grad(model, x, plan, target); optimizer.update(model, gradients)
    mx.eval(model.parameters(), optimizer.state, value)
    model.save_weights(str(tmp_path/'weights.safetensors'))
    mx.save_safetensors(str(tmp_path/'optimizer.safetensors'), dict(tree_flatten(optimizer.state)))
    clone = Predictor('gru', 8, 3); clone.load_weights(str(tmp_path/'weights.safetensors'))
    restored = memory_optimizer('adamw', .002, weight_decay=0.)
    restored.state = tree_unflatten(list(mx.load(str(tmp_path/'optimizer.safetensors')).items()))
    grad_clone = nn.value_and_grad(clone, loss)
    l1, g1 = grad(model, x, plan, target); l2, g2 = grad_clone(clone, x, plan, target)
    optimizer.update(model, g1); restored.update(clone, g2)
    mx.eval(model.parameters(), clone.parameters(), l1, l2)
    for (key, a), (other, b) in zip(tree_flatten(model.parameters()), tree_flatten(clone.parameters())):
        assert key == other and np.allclose(np.asarray(a), np.asarray(b), atol=1e-6, rtol=1e-6)


def test_control_parameter_counts_are_close():
    counts = [sum(value.size for _, value in tree_flatten(Predictor(kind, 48, 3).parameters()))
              for kind in ('gru', 'current_input')]
    assert abs(counts[0]-counts[1])/counts[0] < .1


def test_resource_shape_and_checkpoint_validation():
    config=json.loads(CONFIG.read_text());validate_config(config)
    with pytest.raises(ValueError):validate_config({**config,'probe_repeats':1000000})
    with pytest.raises(ValueError):validate_config({**config,'checkpoints':[0,100,100,600]})


def test_initialization_arms_preserve_other_parameters_and_match_frobenius_norm():
    reference = None
    for structure in ('iid', 'orthogonal', 'identity'):
        mx.random.seed(7); model = Predictor('relu_rnn', 12, 3)
        meta = initialize_recurrence(model, {'hidden':12, 'seed':7,
            'initialization_structure':structure, 'initialization_gain':.5})
        if reference is None: reference = meta['other_parameter_hashes']
        assert meta['other_parameter_hashes'] == reference
        assert np.linalg.norm(np.asarray(model.core.Whh)) == pytest.approx(.5*np.sqrt(12), rel=1e-6)
        if structure != 'iid':
            assert np.allclose(np.linalg.svd(np.asarray(model.core.Whh),compute_uv=False),.5,atol=1e-6)


@pytest.mark.parametrize('gain',[.5,1.])
def test_identity_initialization_has_the_declared_silent_positive_state_response(gain):
    model = Predictor('relu_rnn', 4, 3)
    initialize_recurrence(model, {'hidden':4,'seed':2,
        'initialization_structure':'identity','initialization_gain':gain})
    model.core.Wxh = mx.zeros_like(model.core.Wxh)
    model.core.bias = mx.zeros_like(model.core.bias)
    h = model.core(mx.zeros((1,4,4)), mx.ones((1,4)))
    assert np.allclose(np.asarray(h)[0,:,0], gain**np.arange(1,5),atol=1e-6)


def test_invalid_initialization_protocol_is_rejected():
    config = json.loads(CONFIG.with_name('initialization_development.json').read_text())
    validate_config(config)
    with pytest.raises(ValueError):
        validate_config({**config, 'models':['gru']})
    with pytest.raises(ValueError):
        validate_config({**config, 'initialization_gains':[float('nan')]})
    with pytest.raises(ValueError):
        validate_config({**config, 'initialization_gain':100.})
