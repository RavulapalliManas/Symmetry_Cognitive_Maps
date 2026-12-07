"""Aggregate frozen Section 148 measures and reconstruct independent contrasts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pca_copy import PENALTIES, STAGES, center, cosine_weights, gain_for_loss, rms

METRICS = ("signed", "full_signed", "whole_projection", "sham_signed")


def score_world(root, world):
    spec = dict(np.load(root / f"{world}_design.npz"))
    ids, goals, splits, cuts = [spec[name] for name in ("ids", "goals", "splits", "cuts")]
    entries = {}
    for path in json.loads((root / f"{world}_manifest.json").read_text()):
        model, seed, stage = path.removeprefix(world + "_").removesuffix(".npz").rsplit("_", 2)
        entries[model, int(seed), int(stage)] = root / path
    shared = np.array([np.load(path)["loss"] for key, path in entries.items()
                       if key[0] in ("trained", "reservoir")])
    common = np.max(shared[:, :, 0] - 2 * shared[:, :, 1] + shared[:, :, 2], axis=0)
    min_null = np.min(shared[:, :, 2], axis=0)
    support = (common <= .70) & (common <= min_null)
    score_rows, mode_rows = [], []
    for (model, seed, stage), path in entries.items():
        d = np.load(path)
        sig = d["scores"] if "scores" in d else None
        if sig is not None:
            for label, e in zip(("1-4", "5-8", "9-12", "1-12"), d["energy"], strict=True):
                mode_rows.append((world, model, seed, stage, label, *e))
        prediction, losses, penalties = d["pred"], d["loss"], d["penalty"]
        best = losses[:, 0] - 2 * losses[:, 1] + losses[:, 2]
        feasible = support & (common + 1e-10 >= best) & (common <= losses[:, 2])
        gain = gain_for_loss(*losses.swapaxes(0, 1), common)
        verified = losses[:, 0] * gain**2 - 2 * losses[:, 1] * gain + losses[:, 2]
        np.testing.assert_allclose(verified[feasible], common[feasible], atol=1e-9)
        var = goals.var(0)
        for i, split in enumerate(splits):
            train, _, test = np.split(split, cuts)
            source_mean = goals[train].mean(0)
            p = prediction[i, test]
            y = goals[test]
            matched = source_mean + gain[i] * (p - source_mean)
            all_matched = source_mean + gain[i] * (prediction[i] - source_mean)
            raw_error = rms(p, y[:, None], var)
            matched_error = rms(matched, y[:, None], var)
            raw_all_error = rms(prediction[i], goals[:, None], var)
            matched_all_error = rms(all_matched, goals[:, None], var)
            shape = cosine_weights(center(p), center(y)[:, None], axis=0)
            shape_all = cosine_weights(center(prediction[i]), center(goals)[:, None], axis=0)
            null_error = rms(source_mean[None, :], y, var)
            for phase in range(1, ids.shape[1]):
                metrics = {name: d[name][phase - 1] for name in ("signed", "full_signed", "sham_signed")
                           if name in d}
                if sig is not None:
                    metrics.update({name: d[name] for name in ("source_projection", "whole_projection")})
                    metrics.update({f"signed_{band+1}": d["bands"][band, phase - 1] for band in range(3)})
                for g in range(goals.shape[1]):
                    active = feasible[i, g]
                    row = dict(world=world, model=model, seed=seed, step=stage, phase=phase,
                               repeat=i, goal=g, eval=g >= 24, eligible=active,
                               common=common[i, g], cal=best[i, g], gain=gain[i, g] if active else np.nan,
                               penalty=PENALTIES[penalties[i, g]], source_raw=raw_error[0, g],
                               target_raw=raw_error[phase, g], target_raw_all=raw_all_error[phase, g],
                               source=matched_error[0, g] if active else np.nan,
                               target=matched_error[phase, g] if active else np.nan,
                               target_all=matched_all_error[phase, g] if active else np.nan,
                               source_shape=shape[0, g], target_shape=shape[phase, g],
                               target_shape_all=shape_all[phase, g], null=null_error[g])
                    row.update({name: scores[g] for name, scores in metrics.items()})
                    score_rows.append(row)
        d.close()
    score = pd.DataFrame(score_rows)
    modes = pd.DataFrame(mode_rows, columns=[
        "world", "model", "seed", "step", "band", "pca_fraction", "invariant",
        "copy_offset", "interaction", "spatial_smooth"
    ])
    return score, modes


def source_gate(score):
    rows = []
    for world in ("s2", "s4"):
        world_rows = score[(score.world == world) & score["eval"]]
        base = world_rows[world_rows.model == "reservoir"]
        valid = base[base.eligible].drop_duplicates(["repeat", "goal"])
        tuned = base[base.eligible].groupby("seed").source.mean()
        for stage in STAGES:
            t = world_rows[(world_rows.model == "trained") & (world_rows.step == stage)]
            trained = t[t.eligible].groupby("seed").source.mean()
            gap = (trained - tuned.mean()).abs().mean()
            maximum = pd.concat([trained, tuned]).max()
            rows.append(dict(world=world, step=stage, support=len(valid), total=96,
                             train_mean=trained.mean(), reservoir_mean=tuned.mean(),
                             abs_gap=gap, worst=maximum, passed=bool(gap <= .08 and maximum <= .75)))
    return pd.DataFrame(rows)


def evaluate_geometry(score):
    geometry = score.query("model in ['trained', 'reservoir']")
    current = score.query("model == 'input'")[["world", "goal", "phase", "signed"]]
    current = current.drop_duplicates().rename(columns={"signed": "input_alignment"})
    geometry = geometry.merge(current, on=["world", "goal", "phase"], validate="many_to_one")
    features = ["world", "model", "seed", "step", "goal", "eval"]
    cols = ["source_shape", "target_shape", "source_projection", "input_alignment", *METRICS]
    ret, correlations = [], []
    for label, z in (("raw", geometry), ("calibration_overlap", geometry[geometry.eligible])):
        avg = z.groupby(features, as_index=False)[cols].mean()
        t = avg[avg.model == "trained"].copy()
        t["quarter"] = t.world.eq("s4").astype(int)
        t["log_step"] = np.log(t.step)
        nuisance = ["quarter", "log_step", "source_shape", "source_projection", "input_alignment"]
        for world in ("s2", "s4"):
            for seed in sorted(t[t.world == world].seed.unique()):
                tr = t[(t.seed != seed) & ~t["eval"]]
                te = t[(t.world == world) & (t.seed == seed) & t["eval"]]
                if len(tr) == 0 or len(te) == 0:
                    continue
                for term in ("baseline", *METRICS):
                    x = nuisance if term == "baseline" else nuisance + [term]
                    model = make_pipeline(StandardScaler(), Ridge(alpha=1.))
                    model.fit(tr[x], tr.target_shape)
                    pred = model.predict(te[x])
                    for row, value in zip(te.itertuples(), pred, strict=True):
                        ret.append((label, world, seed, row.step, row.goal, term, row.target_shape, value))
        for (world, model, seed, stage), rows in avg[avg["eval"]].groupby(
            ["world", "model", "seed", "step"]
        ):
            for metric in ["source_shape", *METRICS]:
                if len(rows) >= 8:
                    value = spearmanr(rows[metric], rows.target_shape).statistic
                    correlations.append((label, world, model, seed, stage, metric, len(rows), value))
    return (pd.DataFrame(ret, columns=[
        "sample", "world", "seed", "step", "goal", "term", "observed", "predicted"]),
        pd.DataFrame(correlations, columns=[
            "sample", "world", "model", "seed", "step", "metric", "n_goals", "spearman"]))


def verify(root, score):
    """Use the primal normal equations and direct array predictions, bypassing scorer centering."""
    checks = []
    for world in ("s2", "s4"):
        spec = np.load(root / f"{world}_design.npz")
        ids, goals, splits, cuts = [spec[k] for k in ("ids", "goals", "splits", "cuts")]
        for model, seed, step in (("trained", 0, 5000), ("trained", 0, 80000),
                                  ("reservoir", 10, 0)):
            raw = np.load(root / f"{world}_{model}_{seed}_{step}.npz")
            a, b, c, d = [raw[f"features_{k}"] for k in "abcd"]
            idx, g = 0, 24
            train, calibrate, test = np.split(splits[idx], cuts)
            subset = score[(score.world == world) & (score.model == model) &
                           (score.seed == seed) & (score.step == step) &
                           (score.goal == g) & (score.repeat == idx) & (score.phase == 1)]
            row = subset.iloc[0]
            xb, yb = b[ids[train, 0]], goals[train, g]
            xc = c[ids[calibrate, 0]]
            xd = d[ids[test].ravel()]
            x = xb - xb.mean(0)
            shrink = row.penalty * (x**2).sum() / len(x)
            w = solve(x.T @ x + shrink * np.eye(x.shape[1]),
                      x.T @ (yb - yb.mean()), assume_a="pos")
            fitted = ((xd - xb.mean(0)) @ w + yb.mean()).reshape(len(test), ids.shape[1])
            np.testing.assert_allclose(fitted, raw["pred"][idx, test, :, g], atol=2e-8)
            hold = goals[test, g]
            expected = np.square(fitted[:, 1] - hold).mean() / goals[:, g].var()
            np.testing.assert_allclose(expected, row.target_raw, atol=1e-8)
            if row.eligible:
                c_prediction = (xc - xb.mean(0)) @ w
                actual = np.square(yb.mean() + row.gain*c_prediction - goals[calibrate,g]).mean()
                np.testing.assert_allclose(actual / goals[:, g].var(), row.common, atol=1e-8)
            _, _, vh = np.linalg.svd(a - a.mean(0), full_matrices=False)
            z = a @ vh[:12].T
            ys = goals[:, g] - goals[:, g].mean()
            vectors = [np.sum(z[ids[:, j]] * ys[:, None], axis=0) for j in (0, 1)]
            expected = np.dot(*vectors) / (np.linalg.norm(vectors[0]) * np.linalg.norm(vectors[1]))
            np.testing.assert_allclose(expected, row.signed, atol=2e-10)
            checks.append([world, model, seed, step, g, float(expected), bool(row.eligible)])
        oracle = score[(score.world == world) & (score.model == "folded_rbf")]
        np.testing.assert_allclose(oracle.source_raw, oracle.target_raw, atol=2e-10)
        if any(oracle.eligible):
            np.testing.assert_allclose(oracle.source[oracle.eligible],
                                       oracle.target[oracle.eligible], atol=2e-10)
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    a, b = zip(*[score_world(out / "raw", w) for w in ("s2", "s4")], strict=True)
    scores, modes = pd.concat(a, ignore_index=True), pd.concat(b, ignore_index=True)
    required = ["source_raw", "target_raw", "source_shape", "target_shape"]
    assert np.isfinite(scores[required].to_numpy()).all()
    counts = scores.groupby(["world", "model"]).size().to_dict()
    assert counts[("s2", "trained")] == 9*48*4 and counts[("s4", "trained")] == 15*48*4*3
    assert not scores.duplicated(["world", "model", "seed", "step", "phase", "repeat", "goal"]).any()
    checks = verify(out / "raw", scores)
    calibration = source_gate(scores)
    predictions, rank = evaluate_geometry(scores)
    scores.to_csv(out / "scores.csv", index=False)
    modes.to_csv(out / "modes.csv", index=False)
    calibration.to_csv(out / "source_gate.csv", index=False)
    predictions.to_csv(out / "predictions.csv", index=False)
    rank.to_csv(out / "rank.csv", index=False)
    (out / "verification.json").write_text(json.dumps({"primal_svd_reconstruction": checks}, indent=2))
    print(calibration.to_string(index=False))


if __name__ == "__main__":
    main()
