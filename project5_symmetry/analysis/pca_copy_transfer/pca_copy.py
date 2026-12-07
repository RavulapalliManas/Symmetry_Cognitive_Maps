"""Section 148: independent-bank, source-only transfer and PCA analysis."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
import torch

from goal_transfer_checkpoint import (
    N, XY, audit_forward, audit_renderer, audit_solver, bank, cell_id,
    checkpoint_model, exact_inputs, features, fit_from_grams, images,
    orbit_and_phase, reservoir_matrices,
)

STAGES = (5000, 20000, 80000)
PENALTIES = (.0001, .001, .01, .1)
BANK_KEYS = (834711, 834729, 834761, 834799)


def design(world):
    order = int(world[1])
    orbit, phase = orbit_and_phase(XY, f"c{order}")
    ids = cell_id(images(XY[phase == 0], f"c{order}"))
    np.testing.assert_array_equal(np.sort(ids.ravel()), np.arange(N))
    np.testing.assert_array_equal(orbit[ids], np.repeat(orbit[ids[:, :1]], order, axis=1))
    canonical = XY[ids[:, 0]]
    rng = np.random.default_rng(937711 + order)
    pairs = np.array([(i, j) for i in range(len(ids)) for j in range(i + 1, len(ids))
                      if np.sum((canonical[i] - canonical[j])**2) >= 16])
    pairs = pairs[rng.permutation(len(pairs))[:48]]
    dists = ((canonical[:, None] - canonical[None, :])**2).sum(-1)
    bumps = np.exp(-dists / (2 * 2.8**2))
    mixing = rng.uniform(.35, .65, size=(48, 1))
    goal = (mixing * bumps[pairs[:, 0]] + (1 - mixing) * bumps[pairs[:, 1]]).T
    a, c = int(.65 * len(ids)), int(.825 * len(ids))
    splits = np.array([rng.permutation(len(ids)) for _ in range(4)])
    return ids, pairs, goal, splits, (a, c), rng.permutation(len(ids))


def center(array, axis=0):
    return array - array.mean(axis=axis, keepdims=True)


def cosine_weights(a, b, axis=0):
    denom = np.linalg.norm(a, axis=axis) * np.linalg.norm(b, axis=axis)
    return np.divide((a * b).sum(axis=axis), denom, out=np.zeros_like(denom),
                     where=denom > 1e-13)


def smooth_basis():
    freqs = sorted(((i, j) for i in range(5) for j in range(5) if i or j),
                   key=lambda ij: (ij[0]**2 + ij[1]**2, ij))[:12]
    xy = (XY - .5) * np.pi / 18
    return np.linalg.qr(np.stack([np.cos(i * xy[:, 0]) * np.cos(j * xy[:, 1])
                                  for i, j in freqs], axis=-1))[0]


def pc_scores(a):
    a = center(a)
    values, vectors = eigh(a @ a.T, subset_by_index=(N - 12, N - 1))
    vectors = vectors[:, ::-1]
    return vectors * np.sqrt(np.maximum(0, values[::-1])), vectors


def goal_alignment(values, ids, goal):
    loads = np.einsum("icf,ig->cfg", center(values[ids]), center(goal), optimize=True)
    return cosine_weights(loads[:1], loads[1:], axis=1)


def geometry(a, ids, goal, permutation):
    scores, vectors = pc_scores(a)
    rotated = scores[ids]
    smooth = smooth_basis()
    descriptions = []
    for j, k in ((0, 4), (4, 8), (8, 12), (0, 12)):
        z = rotated[:, :, j:k]
        invariant = z.mean(1, keepdims=True)
        copy_offset = z.mean(0, keepdims=True)
        interaction = z - invariant - copy_offset
        total = (z**2).sum()
        desc = [component**2 for component in (
            np.broadcast_to(invariant, z.shape), np.broadcast_to(copy_offset, z.shape), interaction
        )]
        energy = [i.sum() / total for i in desc]
        np.testing.assert_allclose(sum(energy), 1., atol=3e-13)
        smooth_energy = (smooth.T @ scores[:, j:k])**2
        descriptions.append([total / (center(a)**2).sum(), *energy, smooth_energy.sum() / total])
    y = center(goal)
    vsource = np.linalg.qr(center(vectors[ids[:, 0]]))[0]
    source = ((vsource.T @ y)**2).sum(0) / (y**2).sum(0)
    all_goal = np.empty((N, goal.shape[1]))
    all_goal[ids] = y[:, None]
    whole = ((vectors.T @ all_goal)**2).sum(0) / (all_goal**2).sum(0)
    sham = ids.copy()
    sham[:, 1:] = sham[permutation, 1:]
    signed = goal_alignment(scores, ids, goal)
    bands = np.array([goal_alignment(scores[:, j:k], ids, goal)
                      for j, k in ((0, 4), (4, 8), (8, 12))])
    return dict(scores=scores, energy=np.array(descriptions), source_projection=source,
                whole_projection=whole, signed=signed, bands=bands,
                full_signed=goal_alignment(a, ids, goal),
                sham_signed=goal_alignment(scores, sham, goal))


def rms(pred, goal, variance):
    return np.square(pred - goal).mean(axis=0) / variance


def raw_predictions(b, c, d, ids, goal, splits, cuts):
    n, p = ids.shape
    flat = ids.ravel()
    all_pred, all_loss, all_penalty = [], [], []
    for split in splits:
        fit, cal = np.split(split, cuts)[:2]
        train = ids[fit, 0]
        cal_cells = ids[cal, 0]
        predict_set = np.concatenate([c[cal_cells], d[flat]])
        cross, gram = predict_set @ b[train].T, b[train] @ b[train].T
        var = goal.var(0)
        candidates = np.array([fit_from_grams(gram, cross, goal[fit], rel=reg)
                               for reg in PENALTIES])
        losses = ((candidates[:, :len(cal)] - goal[cal])**2).mean(1) / var
        choice = losses.argmin(0)
        chosen = candidates[choice, :, np.arange(goal.shape[1])].T
        all_pred.append(chosen[len(cal):].reshape(n, p, -1))
        baseline = goal[fit].mean(0)
        r = chosen[:len(cal)] - baseline
        t = goal[cal] - baseline
        all_loss.append(np.stack([(r**2).mean(0), (r*t).mean(0), (t**2).mean(0)]) / var)
        all_penalty.append(choice)
    return dict(pred=np.array(all_pred), loss=np.array(all_loss), penalty=np.array(all_penalty))


def gain_for_loss(sq, cross, null, target):
    delta = null - target
    root = np.sqrt(np.maximum(0., cross**2 - sq * delta))
    d = cross + root
    gain = np.divide(delta, d, out=np.zeros_like(delta), where=d > 1e-14)
    return np.clip(gain, 0., 1.)


def gates():
    audit_solver()
    rng = np.random.default_rng(8287)
    ids = np.arange(N).reshape(162, 2)
    src = rng.normal(size=(162, 16))
    goal = src[:, :3]
    def pairs(copy):
        out = np.stack([src, copy], axis=1).reshape(N, -1)
        return out
    for sign in (1, -1):
        a = pairs(sign * src + 10)
        sc = goal_alignment(a, ids, goal)
        assert np.all(sc * sign > .999999999)
        orthogonal = np.linalg.qr(rng.normal(size=(16, 16)))[0]
        np.testing.assert_allclose(goal_alignment(a @ orthogonal, ids, goal), sc, atol=1e-12)
        shifted = pairs(sign * src - 20)
        np.testing.assert_allclose(goal_alignment(shifted, ids, goal), sc, atol=1e-12)
        p = raw_predictions(a, a, a, ids, goal, np.arange(162)[None], (100, 132))
        y = p["pred"][0, 132:]
        assert np.all(cosine_weights(center(y[:, 0]), center(goal[132:])) > .999)
        assert np.all(sign * cosine_weights(center(y[:, 1]), center(goal[132:])) > .999)
    for _ in range(45):
        a, t = rng.normal(size=60), rng.normal(size=60)
        t += a
        sq, cross, null = (a**2).mean(), (a * t).mean(), (t**2).mean()
        low = min(1., cross / sq)
        target = (null + sq * low**2 - 2 * cross * low + null) / 2
        match = gain_for_loss(np.array(sq), np.array(cross), np.array(null), np.array(target))
        expected = brentq(lambda g: null + sq * g**2 - 2 * cross * g - target, 0, low)
        np.testing.assert_allclose(match, expected, atol=3e-12)
    for world in ("s2", "s4"):
        ids, _, _, _, _, _ = design(world)
        x = np.zeros(N)
        x[ids] = np.arange(len(ids))[:, None]
        assert np.array_equal(x[ids[:, 0]], x[ids[:, -1]])
    print("Known answers passed: signed targets, offset, rotation, ridge, root, and indexing", flush=True)


def model_bank(world, banks, archive, expected, reservoir):
    for seed in range(3 if world == "s2" else 5):
        for step in STAGES:
            path = archive / world / f"seed_{seed:02d}" / f"ckpt_{step}.pt"
            digest = sha256(path.read_bytes()).hexdigest()
            assert digest == expected[f"{world}/{seed}/{step}"], path
            model = checkpoint_model(path)
            if (seed, step) == (0, STAGES[0]):
                audit_forward(model, banks[0][0])
            yield "trained", seed, step, digest, [features(*x, 500, model=model) for x in banks]
    for seed, (rec, u, _) in reservoir.items():
        weights = (rec * .1, u, .3, 100.)
        yield "reservoir", seed, 0, "", [
            features(*x, 2000, weights=weights, mode="reservoir") for x in banks]
    yield "input", -1, 0, "", [features(*x, 152, mode="input") for x in banks]


def run(args):
    gates()
    torch.set_num_threads(4)
    archive = args.archive
    checkpoint_data = json.loads(args.hashes.read_text())
    expected = checkpoint_data["checkpoint_sha256"]
    # Reservoir draws are shared across worlds, matching the conservative seed blocks.
    reservoirs = {seed: reservoir_matrices(2000, seed) for seed in (10, 11, 12)}
    for world in ("s2", "s4"):
        ids, pairs, goals, splits, cuts, permutation = design(world)
        views, env = exact_inputs(world)
        audit_renderer(views, env, None)
        keys = np.array(BANK_KEYS) + 1000 * int(world[1])
        banks = [bank(views, key) for key in keys]
        assert len(set(keys)) == 4
        np.savez_compressed(args.out / f"{world}_design.npz", ids=ids, pairs=pairs,
                            goals=goals, splits=splits, cuts=cuts, permutation=permutation,
                            keys=keys)
        done = []
        for model, seed, step, digest, arrays in model_bank(world, banks, archive, expected, reservoirs):
            out = args.out / f"{world}_{model}_{seed}_{step}.npz"
            a, b, c, d = arrays
            geo = geometry(a, ids, goals, permutation)
            raw = raw_predictions(b, c, d, ids, goals, splits, cuts)
            np.savez_compressed(out, **geo, **raw, features_a=a, features_b=b,
                                features_c=c, features_d=d, sha256=digest)
            done.append(out.name)
            print(out.name, flush=True)
        for name, canonical in (("folded_rbf", True), ("absolute_rbf", False)):
            xy = XY.copy()
            if canonical:
                xy[ids] = XY[ids[:, 0]][:, None, :]
            dist_sq = ((xy[:, None] - xy[None, :])**2).sum(-1)
            k = np.exp(-dist_sq / 8)
            # Square root preserves the stipulated kernel in the common ridge implementation.
            evals, evecs = eigh(k)
            feat = evecs * np.sqrt(np.maximum(evals, 0))
            raw = raw_predictions(feat, feat, feat, ids, goals, splits, cuts)
            out = args.out / f"{world}_{name}_-1_0.npz"
            np.savez_compressed(out, **raw)
            done.append(out.name)
        (args.out / f"{world}_manifest.json").write_text(json.dumps(done, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("hashes", type=Path)
    parser.add_argument("out", type=Path)
    run(parser.parse_args())
