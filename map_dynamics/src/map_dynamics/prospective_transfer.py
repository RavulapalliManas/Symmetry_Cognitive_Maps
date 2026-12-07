"""Grouped prospective prediction of supplied fixed-budget adaptation errors.

The caller fixes descriptors, group labels, budgets and failure scoring before
outcomes. This module never removes unsuccessful networks or infers uncertainty
from repeated rows. Save predictions before collecting untouched outcomes.
Matrix cap: 20000*64*8 bytes, with serial fits and less than 16 matrix copies;
allow a 512 MiB library/container reserve within the caller's 2 GiB process cap.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class FrozenPredictor:
    pipeline: Pipeline
    training_groups: tuple
    columns: tuple[int, ...]
    feature_count: int
    selected_alpha: float
    alphas: tuple[float, ...]


def _matrix(features):
    shape = np.shape(features)
    if len(shape) != 2 or not 1 <= shape[0] <= 20000 or not 1 <= shape[1] <= 64:
        raise ValueError("Descriptor matrix exceeds the declared row/column cap")
    values = np.asarray(features, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Descriptors must be finite")
    return values


def fit_predictor(X, y, groups, alphas=(.1, 1., 10.), *, columns=None, network_ids=None):
    """Return a fitted predictor and one outer-validation record per input row.

    Layout families remain intact in both validation levels. Network identifiers
    are metadata, not independent replicates. Targets include the predeclared
    full-budget error assigned to each failed or nonconverged learning run.
    """
    features = _matrix(X)
    target, groups = np.asarray(y, dtype=np.float64), np.asarray(groups)
    if (target.shape != (len(features),) or groups.shape != target.shape
            or not np.isfinite(target).all() or np.any(target < 0)
            or any(value is None for value in groups)):
        raise ValueError("Every row needs a finite nonnegative target and a layout group")
    if np.issubdtype(groups.dtype, np.number) and not np.isfinite(groups).all():
        raise ValueError("Layout groups cannot be missing")
    unique = np.unique(groups)
    if not 3 <= len(unique) <= 64:
        raise ValueError("Nested grouped validation requires between 3 and 64 layout groups")
    alphas = tuple(float(alpha) for alpha in alphas)
    if not alphas or len(set(alphas)) != len(alphas) or any(alpha not in (.1, 1., 10.) for alpha in alphas):
        raise ValueError("Alpha candidates must be distinct registered values: .1, 1, 10")
    selected = tuple(range(features.shape[1])) if columns is None else tuple(columns)
    if (not selected or len(set(selected)) != len(selected)
            or any(type(column) is not int or not 0 <= column < features.shape[1] for column in selected)):
        raise ValueError("Descriptor columns must be distinct valid indices")
    identifiers = np.full(len(features), None, dtype=object) if network_ids is None else np.asarray(network_ids)
    if identifiers.shape != target.shape:
        raise ValueError("Network metadata must retain one identifier per row")
    design = features[:, selected]

    def fit(fitting):
        pipeline = Pipeline([("scale", StandardScaler()), ("ridge", Ridge())])
        search = GridSearchCV(pipeline, {"ridge__alpha": alphas},
                              cv=GroupKFold(n_splits=min(3, len(np.unique(groups[fitting])))),
                              scoring="neg_mean_squared_error", n_jobs=1, pre_dispatch=1,
                              error_score="raise", refit=True)
        search.fit(design[fitting], target[fitting], groups=groups[fitting])
        return search

    rows = []
    outer = GroupKFold(n_splits=min(5, len(unique)))
    for fold, (fitting, testing) in enumerate(outer.split(design, target, groups)):
        search = fit(fitting)
        predicted = search.predict(design[testing])
        fitting_groups, testing_groups = np.unique(groups[fitting]).tolist(), np.unique(groups[testing]).tolist()
        mean = search.best_estimator_.named_steps["scale"].mean_.tolist()
        for index, prediction in zip(testing, predicted):
            rows.append({"row_index": int(index), "fold": fold,
                         "group": groups[index].item() if isinstance(groups[index], np.generic) else groups[index],
                         "network_id": identifiers[index].item() if isinstance(identifiers[index], np.generic) else identifiers[index],
                         "target": float(target[index]), "prediction": float(prediction),
                         "selected_alpha": float(search.best_params_["ridge__alpha"]),
                         "fitting_groups": fitting_groups, "testing_groups": testing_groups,
                         "scaler_mean": mean, "split_unit": "layout_family"})
    final = fit(np.arange(len(target)))
    model = FrozenPredictor(final.best_estimator_, tuple(unique.tolist()), selected,
                            features.shape[1], float(final.best_params_["ridge__alpha"]), alphas)
    return model, sorted(rows, key=lambda row: row["row_index"])


def predict_untouched(model, X_new, newgroups):
    """Predict without outcomes; reject any development-layout family."""
    features = _matrix(X_new)
    groups = np.asarray(newgroups, dtype=object)
    if groups.shape != (len(features),) or features.shape[1] != model.feature_count:
        raise ValueError("Untouched descriptors and groups differ from the frozen contract")
    if any(value in model.training_groups for value in groups):
        raise ValueError("Untouched layout groups overlap the development groups")
    if any(value is None for value in groups):
        raise ValueError("Untouched layout groups cannot be missing")
    return model.pipeline.predict(features[:, model.columns])


def fit_baselines(X, y, groups, *, columns=None, network_ids=None, alphas=(.1, 1., 10.)):
    """Fit the declared size, path-length and cue-age controls identically."""
    columns = {"size": 0, "pathlength": 1, "cueage": 2} if columns is None else columns
    if set(columns) != {"size", "pathlength", "cueage"}:
        raise ValueError("Baseline columns must declare size, pathlength and cueage")
    return {name: fit_predictor(X, y, groups, alphas, columns=[column], network_ids=network_ids)
            for name, column in columns.items()}
