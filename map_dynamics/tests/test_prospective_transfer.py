"""Known-answer controls for predictions frozen before transfer outcomes."""
import numpy as np
import pytest


def test_planted_signal_predicts_untouched_layouts_with_grouped_nested_cv():
    from map_dynamics.prospective_transfer import fit_predictor, predict_untouched
    groups = np.repeat(np.arange(6), 16)
    x = np.tile(np.linspace(-1, 1, 16), 6)
    features = np.column_stack([x, np.cos(np.arange(len(x))), np.sin(np.arange(len(x)))])
    target = 2+.7*x
    networks = np.tile(np.arange(16), 6)
    model, rows = fit_predictor(features, target, groups, network_ids=networks)
    assert len(rows) == len(target) and sorted(row["row_index"] for row in rows) == list(range(len(target)))
    assert np.mean([(row["prediction"]-row["target"])**2 for row in rows]) < .001
    for row in rows:
        assert row["group"] not in row["fitting_groups"]
        assert not set(row["testing_groups"]) & set(row["fitting_groups"])
        assert row["network_id"] == int(networks[row["row_index"]])
        assert row["selected_alpha"] in (.1, 1., 10.)
        fitting = np.isin(groups, row["fitting_groups"])
        np.testing.assert_allclose(row["scaler_mean"], features[fitting].mean(0))
    new = np.array([[-.8, 0., 0.], [.8, 0., 0.]])
    mean = model.pipeline.named_steps["scale"].mean_.copy()
    prediction = predict_untouched(model, new, ["new_layout", "new_layout"])
    np.testing.assert_allclose(prediction, 2+.7*new[:, 0], atol=.01, rtol=0)
    np.testing.assert_array_equal(model.pipeline.named_steps["scale"].mean_, mean)
    np.testing.assert_allclose(mean, features.mean(0))
    with pytest.raises(ValueError, match="overlap"):
        predict_untouched(model, new, [0, "new_layout"])
    with pytest.raises(TypeError):
        predict_untouched(model, new, ["new_layout"]*2, target=np.ones(2))


def test_permuted_no_effect_code_does_not_produce_predictive_advantage():
    from map_dynamics.prospective_transfer import fit_predictor
    groups = np.repeat(np.arange(6), 16)
    features = np.tile([-1., 1., -1., 1.], 24)[:, None]
    # Balanced within every layout: this permutation destroys the planted relation.
    target = np.tile([.3, .7, .7, .3], 24)
    _, rows = fit_predictor(features, target, groups)
    np.testing.assert_allclose([row["prediction"] for row in rows], .5, atol=1e-12)
    np.testing.assert_allclose(np.mean([(row["prediction"]-row["target"])**2 for row in rows]), .04)


def test_failed_learning_targets_are_retained_and_baselines_use_declared_columns():
    from map_dynamics.prospective_transfer import fit_predictor, fit_baselines, predict_untouched
    groups = np.repeat(np.arange(4), 4)
    features = np.column_stack([np.arange(16), np.arange(16)**2, np.arange(16) % 3]).astype(float)
    # Fixed-budget normalized error area. A nonconverged row retains its full error.
    error_curves = np.tile([1., .8, .6], (16, 1))
    error_curves[::4] = 1.
    target = np.trapezoid(error_curves, x=[0., .5, 1.], axis=1)
    model, rows = fit_predictor(features, target, groups, columns=[0, 2])
    assert len(rows) == len(target)
    np.testing.assert_array_equal([row["target"] for row in rows], target)
    assert model.columns == (0, 2)
    baselines = fit_baselines(features, target, groups, columns={"size": 0, "pathlength": 1, "cueage": 2})
    assert set(baselines) == {"size", "pathlength", "cueage"}
    for name, (baseline, baseline_rows) in baselines.items():
        assert baseline.columns == ({"size": 0, "pathlength": 1, "cueage": 2}[name],)
        assert len(baseline_rows) == len(rows)
        assert np.isfinite(predict_untouched(baseline, features[:2], ["unseen"]*2)).all()


def test_predictor_rejects_insufficient_groups_missing_targets_and_unregistered_alphas():
    from map_dynamics.prospective_transfer import fit_predictor
    features = np.arange(12).reshape(6, 2)
    for target, groups, alphas in ((np.ones(6), [0, 0, 0, 1, 1, 1], (.1, 1., 10.)),
                                   ([1., 1., np.nan, 1., 1., 1.], [0, 0, 1, 1, 2, 2], (.1, 1., 10.)),
                                   (np.ones(6), [0, 0, 1, 1, 2, 2], (100.,))):
        with pytest.raises(ValueError):
            fit_predictor(features, target, groups, alphas=alphas)
