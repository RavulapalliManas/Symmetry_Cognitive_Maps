"""Replay the last query after controlled edits to the prequery twin activity."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch


def family_rows(bank, role):
    for family in np.unique(bank["family"][bank["roles"] == role]):
        rows = np.flatnonzero(bank["family"] == family)
        rows = rows[np.lexsort((bank["query"][rows], bank["context"][rows]))]
        np.testing.assert_array_equal(bank["context"][rows], [0, 0, 1, 1])
        np.testing.assert_array_equal(bank["query"][rows], [0, 1, 0, 1])
        np.testing.assert_array_equal(bank["target"][rows], [0, 1, 1, 0])
        yield int(family), rows


def check_twins(bank, pop, rows, age):
    for i, j, differing_frame in ((0, 1, 24), (2, 3, 24), (0, 2, 24-age), (1, 3, 24-age)):
        a, b = rows[i], rows[j]
        delta = np.any(bank["obs"][a] != bank["obs"][b], axis=1)
        np.testing.assert_array_equal(np.flatnonzero(delta), [differing_frame])
        for key in ("signals",):
            np.testing.assert_array_equal(bank[key][a], bank[key][b])
        for key in ("initial", "noise"):
            np.testing.assert_array_equal(pop[key][a], pop[key][b])
    h = pop["activity"][rows, -2]
    np.testing.assert_array_equal(h[[0, 2]], h[[1, 3]])
    return h


def analyze(run):
    _, objective, schedule, seed = run.name.split("__")
    params = torch.load(run / "checkpoint_final.pt", map_location="cpu", weights_only=False)["model"]
    for alias, key in (("W_in", "weight_ih"), ("W", "weight_hh"), ("bias", "bias")):
        assert torch.equal(params["backbone."+alias], params["backbone.rnn.cell."+key])
    win, wrec, bias, wout, bout = (params[k].numpy() for k in
        ("backbone.W_in", "backbone.W", "backbone.bias", "actor.weight", "actor.bias"))
    archived = {}
    for line in (run / "predictions.jsonl").read_text().splitlines():
        item = json.loads(line)
        if item["intervention"] == "original" and item["endpoint"] == "final":
            archived[item["age"], item["trial"]] = item["prediction"]
    perm = np.random.default_rng(20261125534).permutation(wrec.shape[0])
    for age in (2, 4, 8, 16, 24):
        with np.load(run / f"bank_age_{age}.npz") as f:
            bank = dict(f)
        with np.load(run / f"final_age_{age}_population.npz") as f:
            pop = dict(f)
        if age == 2:
            differences = []
            for _, rows in family_rows(bank, "fitting"):
                h = check_twins(bank, pop, rows, age)
                differences.append(h[2] - h[0])
            reference = np.mean(differences, axis=0)
            ref_norm = np.linalg.norm(reference)
            assert ref_norm > 0
        for family, rows in family_rows(bank, "testing"):
            h = check_twins(bank, pop, rows, age)
            dif = h[2] - h[0]
            length = np.linalg.norm(dif)
            cosine = np.dot(dif, reference)/(length*ref_norm) if length else np.nan
            mid = (h[0] + h[2])/2
            signs = (bank["context"][rows, None]*2-1).astype(np.float32)
            inputs = np.concatenate((pop["visual_features"][rows, -1], bank["signals"][rows, -1]), axis=1)
            projected = inputs @ win.T
            edits = {"native": h, "erase": np.broadcast_to(mid, h.shape)}
            for key, vector in (("amplify", dif*(ref_norm/length) if length else dif),
                                ("short", reference), ("reverse", -reference),
                                ("permuted", reference[perm])):
                edit = mid + signs*vector/2
                edits[key] = edit
                edits[key+"_relu"] = np.maximum(edit, 0)
            for edit, states in edits.items():
                x = projected + states @ wrec.T
                z = (x - x.mean(-1, keepdims=True))/(x.std(-1, keepdims=True)+1e-4)
                final = np.maximum(z + bias + pop["noise"][rows,-1], 0)
                logits = final @ wout.T + bout
                choices = logits.argmax(axis=1)
                native_delta = np.max(np.abs(final-pop["activity"][rows,-1])) if edit=="native" else None
                if edit == "native":
                    assert native_delta < 5e-6, native_delta
                    np.testing.assert_array_equal(choices, [archived[age, int(i)] for i in rows])
                if edit == "erase":
                    np.testing.assert_array_equal(choices[:2], choices[2:])
                for i, row in enumerate(rows):
                    target = bank["target"][row]
                    yield dict(objective=objective, schedule=schedule, seed=int(seed[4:]),
                               age=age, family=family, trial=int(row), edit=edit,
                               target=target, prediction=choices[i],
                               margin=float(logits[i,target]-logits[i,1-target]),
                               native_length=float(length), short_reference_length=float(ref_norm),
                               cosine=float(cosine), negative_fraction=float(np.mean(states[i]<0)),
                               native_replay_max_abs=native_delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    runs = sorted(args.archive.glob("moving_fixed_horizon__*__seed*"))
    assert len(runs) == 18
    with args.output.open("w", newline="") as f:
        writer = None
        for run in runs:
            for item in analyze(run):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=item)
                    writer.writeheader()
                writer.writerow(item)


if __name__ == "__main__":
    main()
