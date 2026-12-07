import numpy as np


def test_corridor_clock_and_path_reset():
    from project5_symmetry.analysis.overfolding_interpret import corrected_lags, rendered_silence
    from project5_symmetry.environments.overfolding import Maze
    maze = Maze()
    quiet = rendered_silence(maze)
    corridor = np.flatnonzero(quiet & (maze.room < 0))[0]
    informative = np.flatnonzero(~quiet)[0]
    ids = np.array([informative, corridor, corridor, corridor])
    np.testing.assert_array_equal(corrected_lags(ids, np.array([0, 0, 0, 1]), quiet), [0, 1, 2, -1])
    np.testing.assert_array_equal(quiet[maze.room >= 0], maze.silent[maze.room >= 0])


def test_decoder_nonlinear_signal_and_null():
    from project5_symmetry.analysis.overfolding_interpret import decoder
    rng = np.random.default_rng(5)
    X = rng.normal(size=(2400, 4))
    y = (X[:, 0] * X[:, 1] > 0).astype(int)
    train, test = np.arange(1600), np.arange(1600, 2400)
    linear = decoder('linear').fit(X[train], y[train]).score(X[test], y[test])
    nonlinear = decoder('nonlinear').fit(X[train], y[train]).score(X[test], y[test])
    null = decoder('nonlinear').fit(X[train], rng.integers(2, size=len(train))).score(X[test], y[test])
    assert nonlinear > .85
    assert .4 < linear < .6
    assert .4 < null < .6


def test_subspace_removes_planted_room_and_preserves_position():
    from project5_symmetry.analysis.overfolding_interpret import room_basis, remove_subspace
    room = np.tile([0, 1], 200)
    keys = np.repeat(np.arange(20), 20)
    H = np.column_stack([2 * room - 1, keys, np.ones(len(room))]).astype(float)
    Q = room_basis(H, room, keys)
    assert Q.shape == (3, 1)
    removed = remove_subspace(H, Q, H.mean(0))
    np.testing.assert_allclose(removed[:, 0], 0, atol=1e-10)
    np.testing.assert_allclose(removed[:, 1:], H[:, 1:], atol=1e-10)
    np.testing.assert_allclose(remove_subspace(H, np.empty((3, 0)), H.mean(0)), H)


def test_anchor_rollout_matches_original_model():
    import torch
    from project5_symmetry.analysis.overfolding_interpret import rollout_errors
    from project5_symmetry.analysis.run_spectrum import pRNN_th, LayerNormRNNCellEager
    torch.manual_seed(2)
    model = pRNN_th(obs_size=147, act_size=5, hidden_size=12, k=2,
                    cell=LayerNormRNNCellEager, predOffset=0).eval()
    obs, act = torch.rand(1, 16, 147), torch.rand(1, 15, 5)
    with torch.no_grad():
        pred, H, target = model(obs, act, state=torch.zeros(1, 12))
    d = {'memoryless': np.column_stack([obs[0, :15].numpy(), act[0].numpy()])}
    ix = np.array([0, 3, 9])
    errors = rollout_errors(model, H[0, ix].numpy(), d, ix, 0, 0., 0)
    expected = (pred-target).square().mean(-1)[0, :, ix].T.numpy()
    np.testing.assert_allclose(errors, expected, rtol=1e-5, atol=1e-7)


def test_matched_control_and_impossible_match():
    from project5_symmetry.analysis.overfolding_interpret import matched_control
    Q = np.eye(8)[:, :2]
    control, ratio, valid = matched_control(Q, np.eye(8), np.random.default_rng(2))
    assert valid and abs(ratio-1) < 1e-8
    np.testing.assert_allclose(Q.T @ control, 0, atol=1e-8)
    _, ratio, valid = matched_control(Q, np.diag([100., 100., 1., 1., 1., 1., 1., 1.]), np.random.default_rng(2))
    assert not valid and ratio < .9
