"""Section 149: fresh-path rotation assay and error decomposition."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.distance import pdist
import torch

from pca_copy import (
    N, XY, bank, center, cosine_weights, exact_inputs, gain_for_loss, model_bank,
    pc_scores, raw_predictions, reservoir_matrices, rms,
)


def decompose(p, y, var):
    mu_p, mu_y = p.mean(0), y.mean(0)
    s_p, s_y = p.std(0), y.std(0)
    rho = cosine_weights(center(p), center(y))
    bias = (mu_p - mu_y)**2 / var
    spread = (s_p - s_y)**2 / var
    orientation = 2 * s_p * s_y * (1 - rho) / var
    return bias, spread, orientation, rho


def new_goals(world, spec):
    order = int(world[1])
    coords = XY[spec["ids"][:, 0]]
    old = set(map(tuple, spec["pairs"]))
    pairs = np.array([(i, j) for i in range(len(coords)) for j in range(i + 1, len(coords))
                      if (i, j) not in old and ((coords[i] - coords[j])**2).sum() >= 16])
    rng = np.random.default_rng(946953 + order)
    pairs = pairs[rng.permutation(len(pairs))[:24]]
    bumps = np.exp(-((coords[:, None] - coords[None, :])**2).sum(-1) / (2 * 2.8**2))
    w = rng.uniform(.35, .65, size=(len(pairs), 1))
    return pairs, (w * bumps[pairs[:, 0]] + (1 - w) * bumps[pairs[:, 1]]).T


def rotation(a, b):
    u, _, v = np.linalg.svd(center(a).T @ center(b))
    return u @ v


def rotate_features(d, mean, basis, transform):
    projected = (d - mean) @ basis
    return d + ((projected @ transform) - projected) @ basis.T


def verify_plant():
    rng = np.random.default_rng(1722)
    b = rng.normal(size=(60, 12))
    q = np.linalg.qr(rng.normal(size=(12, 12)))[0]
    a = b @ q + np.arange(12)
    np.testing.assert_allclose(rotation(a, b), q.T, atol=2e-14)
    np.testing.assert_allclose(rotation(a, a), np.eye(12), atol=2e-14)
    np.testing.assert_allclose(pdist(a @ q.T), pdist(a), atol=2e-14)
    np.testing.assert_allclose(decompose(center(b[:, 0]), -center(b[:, 0]), b[:, 0].var()), [0.00, 0, 4, -1],
                               atol=2e-14)
    print("Rotation, identity, spectrum and error-term plants passed", flush=True)


def metric_rows(world, models, goals, splits, cuts, done):
    core = np.stack([row["loss"] for row in done])
    common = (core[:, :, 0] - 2*core[:, :, 1] + core[:, :, 2]).max(0)
    active = (common <= .70) & (common <= core[:, :, 2].min(0))
    for (model, seed, data), row in zip(models, done, strict=True):
        gains = gain_for_loss(*row["loss"].swapaxes(0, 1), common)
        verify = row["loss"][:, 0]*gains**2 - 2*row["loss"][:, 1]*gains + row["loss"][:, 2]
        np.testing.assert_allclose(verify[active], common[active], atol=1e-9)
        for i, split in enumerate(splits):
            fit, _, test = np.split(split, cuts)
            intercept = goals[fit].mean(0)
            target = goals[test]
            variance = goals.var(0)
            matched = intercept + gains[i] * (row["pred"][i, test] - intercept)
            source = rms(matched[:, 0], target, variance)
            for edit, p in data.items():
                p = intercept + gains[i] * (p[i, test] - intercept)
                np.testing.assert_allclose(matched[:, 0], p[:, 0], atol=1e-12, rtol=0)
                y = target[:, None]
                bias, spread, direction, shape = decompose(p, y, variance)
                nmse = rms(p, y, variance)
                np.testing.assert_allclose(nmse, bias + spread + direction, atol=1e-10)
                for ph in range(1, p.shape[1]):
                    for k in range(goals.shape[1]):
                        yield (world, model, seed, i, k, ph, edit, bool(active[i,k]), source[k],
                               nmse[ph,k], shape[ph,k], bias[ph,k], spread[ph,k], direction[ph,k])


def replay(args):
    verify_plant()
    torch.set_num_threads(4)
    expected = json.loads(args.hashes.read_text())["checkpoint_sha256"]
    reservoirs = {seed: reservoir_matrices(2000, seed) for seed in (10, 11, 12)}
    rows = []
    audit = []
    for world in ("s2", "s4"):
        spec = dict(np.load(args.out / "raw" / f"{world}_design.npz"))
        ids, splits, cuts = [spec[k] for k in ("ids", "splits", "cuts")]
        fresh_key = 879107 + 1000 * int(world[1])
        fresh = bank(exact_inputs(world)[0], fresh_key)
        pairs, goals = new_goals(world, spec)
        np.savez_compressed(args.out / "edit" / f"{world}_design.npz", pairs=pairs, goals=goals,
                            ids=ids, splits=splits, cuts=cuts, bank=fresh_key)
        bank_models = []
        original = []
        # Reuse the verified loader. The early generator items need no probe banks.
        for model, seed, step, _, [d] in model_bank(world, [fresh], args.archive, expected, reservoirs):
            if (model == "trained" and step != 80000) or model == "input":
                continue
            data = np.load(args.out / "raw" / f"{world}_{model}_{seed}_{step}.npz")
            a, b, c = [data[f"features_{k}"] for k in "abc"]
            score, _ = pc_scores(a)
            norm = (score**2).sum(0)
            basis = center(a).T @ (score / norm)
            np.testing.assert_allclose(basis.T @ basis, np.eye(12), atol=3e-10)
            readout = raw_predictions(b, c, d, ids, goals, splits, cuts)
            variants = {"identity": readout["pred"], "aligned": [], "sham": []}
            for i, split in enumerate(splits):
                train = np.split(split, cuts)[0]
                variants_d = {k: d.copy() for k in ("aligned", "sham")}
                for ph in range(1, ids.shape[1]):
                    source, target = a[ids[train, 0]], a[ids[train, ph]]
                    q = rotation(target @ basis, source @ basis)
                    ref, _ = orthogonal_procrustes(center(target @ basis), center(source @ basis))
                    np.testing.assert_allclose(q, ref, atol=5e-12)
                    rng = np.random.default_rng(318715 + 1000*int(world[1]) + 10*i + ph)
                    v = np.linalg.qr(rng.normal(size=(12, 12)))[0]
                    sham = v.T @ q @ v
                    np.testing.assert_allclose(np.linalg.norm(q - np.eye(12)),
                                               np.linalg.norm(sham - np.eye(12)), atol=4e-14)
                    for name, transform in (("aligned", q), ("sham", sham)):
                        pos = ids[:, ph]
                        variants_d[name][pos] = rotate_features(d[pos], target.mean(0), basis, transform)
                        before, after = pdist(d[pos]), pdist(variants_d[name][pos])
                        audit.append(np.max(np.abs(before-after) / np.maximum(before, 1e-12)))
                        np.testing.assert_allclose(before, after, atol=2e-10)
                for name, feature in variants_d.items():
                    np.testing.assert_array_equal(feature[ids[:, 0]], d[ids[:, 0]])
                    out = raw_predictions(b, c, feature, ids, goals, split[None], cuts)
                    np.testing.assert_array_equal(out["penalty"][0], readout["penalty"][i])
                    np.testing.assert_array_equal(out["loss"][0], readout["loss"][i])
                    variants[name].append(out["pred"][0])
            variants = {name: np.array(item) for name, item in variants.items()}
            np.savez_compressed(args.out / "edit" / f"{world}_{model}_{seed}.npz",
                                **variants, source_cal=readout["loss"], features_d=d)
            bank_models.append((model, seed, variants))
            original.append(readout)
            print(world, model, seed, flush=True)
        rows.extend(metric_rows(world, bank_models, goals, splits, cuts, original))
    columns = ["world", "model", "seed", "repeat", "goal", "phase", "edit", "eligible", "source",
               "target", "shape", "bias", "spread", "direction"]
    pd.DataFrame(rows, columns=columns).to_csv(args.out / "edit_scores.csv", index=False)
    (args.out / "edit_audit.json").write_text(json.dumps({
        "max_relative_distance_change": float(max(audit)), "n_distance_checks": len(audit)
    }, indent=2))


def archive_decomposition(out):
    scores = pd.read_csv(out / "scores.csv")
    subset = scores[(scores["eval"]) & scores.eligible &
                    scores.model.isin(["trained", "reservoir"])]
    frames = []
    for (world, model, seed, step), rows in subset.groupby(["world", "model", "seed", "step"]):
        spec = np.load(out / "raw" / f"{world}_design.npz")
        arrays = np.load(out / "raw" / f"{world}_{model}_{seed}_{step}.npz")
        goals, splits, cuts = [spec[k] for k in ("goals", "splits", "cuts")]
        items = rows.copy()
        for name in ("bias", "spread", "direction"):
            items[name] = np.nan
        for (repeat, phase), data in rows.groupby(["repeat", "phase"]):
            tr, _, te = np.split(splits[repeat], cuts)
            gs = data.goal.to_numpy()
            mu = goals[tr][:, gs].mean(0)
            p = arrays["pred"][repeat, te, phase][:, gs]
            p = mu + data.gain.to_numpy() * (p - mu)
            y = goals[te][:, gs]
            terms = decompose(p, y, goals[:, gs].var(0))
            np.testing.assert_allclose(np.sum(terms[:3], axis=0), data.target, atol=1e-10)
            items.loc[data.index, ["bias", "spread", "direction"]] = np.stack(terms[:3], axis=1)
        frames.append(items[["world", "model", "seed", "step", "repeat", "goal", "phase",
                             "target", "bias", "spread", "direction"]])
    pd.concat(frames).to_csv(out / "error_terms.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("hashes", type=Path)
    args = parser.parse_args()
    replay(args)
    archive_decomposition(args.out)
