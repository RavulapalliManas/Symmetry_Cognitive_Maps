"""Exploratory frozen-checkpoint recovery and matched-state diagnostics. No training.

Run on AWS against an extracted, immutable campaign source and campaign data.
One checkpoint and one age recording at a time. At the frozen dimensions an
activity bank uses 384*65*500*4 bytes; pooled endpoints use
2*5*384*500*8 bytes. Recovery also runs the original no-grad prediction assay:
four prediction/target/error/baseline tensors use at most
4*384*6*60*157*4 bytes, plus activity/noise/initial and loaded model/runtime.
Use a managed 4GiB memory cap, two CPU threads and an explicit wall deadline.
Original evaluation files are never changed. New fits use fitting families;
robustness selection uses validation families, never testing families.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import signal

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from map_dynamics.diagnostics import C2World
from map_dynamics.legacy import LegacyModules
from map_dynamics import objective_comparison
from map_dynamics.objective_comparison import _classifier, make_learner, probe, spatial_transfer
from map_dynamics.preparation import file_hash
from map_dynamics.replay import write_json
from map_dynamics.s3_archive import archive_directory


def classifier_record(model):
    scale, estimator = model.steps[0][1], model.steps[1][1]
    return {"mean": scale.mean_.tolist(), "scale": scale.scale_.tolist(),
            "coef": estimator.coef_.tolist(), "intercept": estimator.intercept_.tolist()}


def scored(choices, target, selected):
    return {"accuracy": float(np.mean(choices == target[selected])),
            "indices": np.flatnonzero(selected).tolist(),
            "target": target[selected].tolist(), "prediction": choices.tolist()}


def same_state_readouts(features, context, query, target, roles, weight, bias, mode):
    """Compare output functions at the identical supplied state, without recurrence."""
    test = roles == "testing"
    result = {}
    for kind in ("linear", "knn"):
        model = _classifier(features, context, roles, kind)
        result["context_"+kind] = scored(model.predict(features[test]), context, test)
        if kind == "linear":
            result["context_linear"]["readout"] = classifier_record(model)
    labels = context if mode == "context_supervision_only" else target
    trained = (features[test] @ weight.T+bias).argmax(-1)
    result["trained_actor"] = scored(trained, labels, test)
    result["trained_actor"]["trained"] = mode != "predictive_only"
    refit = _classifier(features, labels, roles)
    result["refitted_output"] = scored(refit.predict(features[test]), labels, test)
    result["refitted_output"]["readout"] = classifier_record(refit)
    # XOR need not be linearly separable. This diagnostic provides the query to
    # the analyst, not the learner. It cannot count as pre-query policy behavior.
    conditional = np.empty(int(test.sum()), dtype=np.int64)
    indices = np.flatnonzero(test)
    for value in (0, 1):
        subset = query == value
        model = _classifier(features[subset], context[subset], roles[subset])
        keep = query[indices] == value
        conditional[keep] = model.predict(features[indices[keep]])
    result["query_stratified_context"] = scored(conditional, context, test)
    result["query_stratified_context"]["privileged_analyst_query"] = True
    result["query_stratified_XOR_response"] = scored(conditional ^ query[test], context ^ query, test)
    result["query_stratified_XOR_response"]["privileged_analyst_query"] = True
    return result


def spatial_audit(features, positions, context, roles):
    """Preserve the alpha1 assay; inspect scaling, support and regularization."""
    x = np.asarray(features, dtype=np.float64)
    fit = roles == "fitting"
    original = spatial_transfer(x, positions, context, roles, "testing")
    means = {c: x[fit & (context == c)].mean(0) for c in (0, 1)}
    centered = x-np.stack([means[int(c)] for c in context])
    diagnostics, variants = [], []
    for source in (0, 1):
        training = fit & (context == source)
        scale = StandardScaler().fit(centered[training])
        singular = np.linalg.svd(scale.transform(centered[training]), compute_uv=False)
        variance = np.var(centered[training], axis=0)
        diagnostics.append({"source_context": source, "n_fit": int(training.sum()),
            "constant_features": int(np.count_nonzero(variance == 0)),
            "minimum_positive_variance": float(variance[variance > 0].min()) if np.any(variance > 0) else None,
            "maximum_variance": float(variance.max()), "singular_values": singular.tolist()})
    for standardized in (True, False):
        for alpha in (.01, 1., 100., 10000.):
            raw = []
            for source in (0, 1):
                training = fit & (context == source)
                ridge = Ridge(alpha=alpha, solver="svd")
                model = make_pipeline(StandardScaler(), ridge) if standardized else ridge
                model.fit(centered[training], positions[training])
                for role in ("validation", "testing"):
                    indices = np.flatnonzero(roles == role)
                    predicted = model.predict(centered[indices])
                    for index, prediction in zip(indices, predicted):
                        raw.append({"index": int(index), "role": role, "source_context": source,
                            "kind": "within" if context[index] == source else "cross",
                            "target": positions[index].tolist(), "prediction": prediction.tolist(),
                            "squared_error": float(np.square(prediction-positions[index]).mean()),
                            "outside_arena": bool(np.any((prediction < 1) | (prediction > 18)))})
            metrics = {}
            for role in ("validation", "testing"):
                for kind in ("within", "cross"):
                    selected = [r for r in raw if r["role"] == role and r["kind"] == kind]
                    errors = np.array([r["squared_error"] for r in selected])
                    metrics[role+"_"+kind] = {"MSE": float(errors.mean()),
                        "median_squared_error": float(np.median(errors)), "max_squared_error": float(errors.max()),
                        "outside_arena_fraction": float(np.mean([r["outside_arena"] for r in selected]))}
            variants.append({"standardized": standardized, "alpha": alpha, "solver": "svd",
                             "metrics": metrics, "predictions": raw})
    # Preserve both transfer directions and report every variant. Selection uses
    # within-context validation only, before consulting any testing score.
    chosen = min(range(len(variants)), key=lambda i: variants[i]["metrics"]["validation_within"]["MSE"])
    support = {}
    for role in ("fitting", "validation", "testing"):
        selected = roles == role
        support[role] = {"coordinate_min": positions[selected].min(0).tolist(),
                         "coordinate_max": positions[selected].max(0).tolist(),
                         "state_norm_max": float(np.linalg.norm(x[selected], axis=1).max())}
    return {"original": original, "fit_diagnostics": diagnostics, "variants": variants,
            "selected_variant": chosen, "selection": "minimum_within_context_validation_MSE",
            "support": support,
            "mean_coordinate_MSE": float(np.square(positions[roles == "testing"]-positions[fit].mean(0)).mean()),
            "boundary": "Exploratory; analyst context centering is retained. No testing-fitted alignment or clipping."}


def verify_source(root, campaign):
    if Path(objective_comparison.__file__).resolve() != (root/"src/map_dynamics/objective_comparison.py").resolve():
        raise ValueError("Imported assay does not come from the archived source root")
    manifest = json.loads((campaign/"source_manifest.json").read_text())
    for name, digest in manifest["source_hashes"].items():
        if name.startswith("src/") and file_hash(root/name) != digest:
            raise ValueError(f"Archived source differs: {name}")
    if file_hash(root/"uv.lock") != manifest["lock_sha256"]:
        raise ValueError("Archived lockfile differs")
    return {"source_manifest_sha256": file_hash(campaign/"source_manifest.json"),
            "config_sha256": file_hash(campaign/"config.json"), "recipe_sha256": file_hash(Path(__file__))}


def import_inference_checkpoint(learner, path):
    """Import exact scientific weights across runtimes; never resume training."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["schema_version"] != 1 or saved["protocol"] != learner.protocol:
        raise ValueError("Inference checkpoint schema or protocol differs")
    source, destination = saved["contract"], learner.contract
    differences = {key: {"source": source.get(key), "destination": destination.get(key)}
                   for key in source.keys() | destination.keys()
                   if key not in source or key not in destination or source[key] != destination[key]}
    forbidden = {}
    for key, values in differences.items():
        allowed = key in source and key in destination and (
            (key == "device" and destination[key] == "cpu" and source[key] in {"cpu", "cuda", "cuda:0"})
            or (key == "torch_version" and source[key].split("+", 1)[0] == destination[key].split("+", 1)[0]))
        if not allowed:
            forbidden[key] = values
    if forbidden:
        raise ValueError("Inference contract differs: "+json.dumps(forbidden, sort_keys=True))
    learner.model.load_state_dict(saved["model"], strict=True)
    learner.model.eval().requires_grad_(False)
    for key in ("updates", "optimizer_steps", "environment_transitions"):
        setattr(learner, key, saved[key])
    receipt = {"inference_only": True, "optimizer_or_RNG_restored": False,
               "source_contract": source, "destination_contract": destination,
               "execution_differences": differences}
    learner.inference_receipt = receipt
    return receipt


def load_learner(root, campaign, config, arm, seed, update):
    legacy = LegacyModules(root/"legacy_reference")
    learner = make_learner(legacy, C2World(legacy), config, arm, seed, "cpu")
    path = campaign/f"{arm['id']}__seed{seed}"/f"checkpoint_{update:06d}.pt"
    import_inference_checkpoint(learner, path)
    if learner.updates != update:
        raise ValueError(f"Checkpoint endpoint differs: {path}")
    return learner, path


@torch.no_grad()
def compatibility(root, campaign, config, output, provenance):
    """Reference-only GPU-to-CPU recurrence comparison; fixed tolerances."""
    arm = next(a for a in config["design"]["main_arms"] if a["id"] == "predictive")
    learner, checkpoint = load_learner(root, campaign, config, arm, 21, config["learning"]["rollout_updates"])
    recording = campaign/"predictive__seed21"/"final_testing"
    rows = []
    for age in config["task"]["cue_age_steps"]:
        bank, population = recording/f"bank_age_{age}.npz", recording/f"population_age_{age}.npz"
        with np.load(bank, allow_pickle=False) as b, np.load(population, allow_pickle=False) as p:
            activity = learner.model.activity(torch.from_numpy(b["obs"]), torch.from_numpy(b["signals"]),
                                               torch.from_numpy(p["initial"]), torch.from_numpy(p["noise"]))
            expected = torch.from_numpy(p["activity"])
            logits, expected_logits = learner.model.actor(activity[:, -1]), torch.from_numpy(p["logits"])
            rows.append({"age": age, "n_trials": len(activity), "bank_sha256": file_hash(bank),
                "population_sha256": file_hash(population),
                "maximum_state_absolute_error": float((activity-expected).abs().max()),
                "maximum_logit_absolute_error": float((logits-expected_logits).abs().max()),
                "states_allclose": bool(torch.allclose(activity, expected, rtol=1e-5, atol=1e-5)),
                "logits_allclose": bool(torch.allclose(logits, expected_logits, rtol=1e-5, atol=1e-5)),
                "identical_decisions": bool(torch.equal(logits.argmax(-1), expected_logits.argmax(-1)))})
            del activity, expected, logits, expected_logits
        gc.collect()
    report = {**provenance, "reference": "predictive__seed21", "checkpoint_sha256": file_hash(checkpoint),
              "rtol": 1e-5, "atol": 1e-5, "rows": rows, "portable_inference": learner.inference_receipt,
              "passed": all(r["states_allclose"] and r["logits_allclose"] and r["identical_decisions"] for r in rows),
              "boundary": "Reference checkpoint only; this does not establish recurrent parity for every network."}
    write_json(output/"compatibility.json", report)
    return report


def initial_equivalence(campaign, arms, seed, config):
    reference, hashes = None, {}
    for arm in arms:
        path = campaign/f"{arm['id']}__seed{seed}"/"checkpoint_000000.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["updates"] != 0 or saved["protocol"] != {"config": config, "arm": arm, "pair_seed": seed}:
            raise ValueError(f"Wrong initial checkpoint: {path}")
        state = saved["model"]
        if reference is None:
            reference = state
        elif state.keys() != reference.keys() or any(not torch.equal(state[k], reference[k]) for k in state):
            raise ValueError(f"Initial weights differ across arms: seed{seed}")
        hashes[str(path.relative_to(campaign))] = file_hash(path)
        del saved
    return hashes


def diagnose(learner, config, recording, output):
    """Stream immutable recordings; compare pre/post query under the same noise."""
    output.mkdir(parents=True, exist_ok=False)
    weight = learner.model.actor.weight.detach().cpu().numpy()
    bias = learner.model.actor.bias.detach().cpu().numpy()
    arm = learner.protocol["arm"]
    pooled, inputs = [], {}
    for age in config["task"]["cue_age_steps"]:
        bank_path, population_path = recording/f"bank_age_{age}.npz", recording/f"population_age_{age}.npz"
        inputs[str(age)] = {"bank_sha256": file_hash(bank_path), "population_sha256": file_hash(population_path)}
        with np.load(bank_path, allow_pickle=False) as b, np.load(population_path, allow_pickle=False) as p:
            activity = p["activity"]
            if activity.shape != (4*config["randomness_and_splits"]["diagnostic_families_per_age"], config["task"]["frames"], config["model"]["hidden_size"]):
                raise ValueError("Recording dimensions differ from frozen protocol")
            if not np.isfinite(activity).all():
                raise ValueError("Nonfinite recorded state")
            if not np.allclose(activity[:, -1] @ weight.T+bias, p["logits"], rtol=1e-5, atol=1e-5):
                raise ValueError("Saved output does not match checkpoint at identical post-query states")
            data = {key: b[key].copy() for key in ("context", "query", "target", "roles", "family")}
            if any(len(set(data["roles"][data["family"] == f])) != 1 for f in np.unique(data["family"])):
                raise ValueError("Family crosses fitting/validation/testing roles")
            data["pre"], data["post"] = activity[:, -2].copy(), activity[:, -1].copy()
            data["age"] = np.full(len(activity), age)
            data["current"] = np.concatenate([b["obs"][:, -2], b["signals"][:, -2]], -1)
            data["coordinate"] = learner.task.world.states[b["states"][:, -2], :2].copy()
            data["coordinate"][data["context"] == 1] = 19-data["coordinate"][data["context"] == 1]
            pooled.append(data)
            del activity
        gc.collect()
    data = {key: np.concatenate([a[key] for a in pooled]) for key in pooled[0]}
    del pooled
    if max(np.count_nonzero(data["roles"] == r) for r in np.unique(data["roles"])) > config["proposed_resources"]["max_spatial_states_per_split"]:
        raise MemoryError("Protocol endpoint state cap exceeded")
    temporal = []
    for age in config["task"]["cue_age_steps"]:
        selected = data["age"] == age
        row = {"response_cue_age": age, "probe_cue_age": age-1}
        roles, context = data["roles"][selected], data["context"][selected]
        for time in ("pre", "post"):
            row[time] = same_state_readouts(data[time][selected], context, data["query"][selected],
                data["target"][selected], roles, weight, bias, arm["mode"])
        row["cross_time"] = {}
        for train_time, test_time in (("pre", "post"), ("post", "pre")):
            model = _classifier(data[train_time][selected], context, roles)
            test = roles == "testing"
            row["cross_time"][train_time+"_to_"+test_time] = scored(model.predict(data[test_time][selected][test]), context, test)
        temporal.append(row)
    np.savez_compressed(output/"endpoints.npz", **data)
    write_json(output/"matched_states.json", {"exploratory": True, "rows": temporal,
        "boundary": "Pre-query output is a counterfactual readout, not behavior. Query-stratified analyses use analyst query labels."})
    write_json(output/"spatial_robustness.json", spatial_audit(data["pre"], data["coordinate"], data["context"], data["roles"]))
    write_json(output/"current_input_robustness.json", spatial_audit(data["current"], data["coordinate"], data["context"], data["roles"]))
    write_json(output/"inputs.json", inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Extracted archived package source")
    parser.add_argument("--campaign", type=Path, required=True, help="Immutable archived campaign artifacts")
    parser.add_argument("--output", type=Path, required=True, help="New single-writer output prefix")
    parser.add_argument("--mode", choices=["compatibility", "recover", "diagnose"], required=True)
    parser.add_argument("--job", nargs="+", help="Exact arm__seedN or initial_baseline_seedN jobs; default all")
    parser.add_argument("--max-wall-seconds", type=int, required=True)
    parser.add_argument("--archive-root", help="New S3 prefix for incremental archival")
    args = parser.parse_args()
    if not 0 < args.max_wall_seconds <= 7200:
        raise ValueError("Wall deadline must lie in (0,7200] seconds")
    if args.output.resolve().is_relative_to(args.root.resolve()) or args.output.resolve().is_relative_to(args.campaign.resolve()):
        raise ValueError("Output must be outside immutable source/campaign")
    torch.set_num_threads(2)
    def deadline(signum, frame):
        raise TimeoutError("Frozen-checkpoint analysis reached its hard wall limit")
    signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, args.max_wall_seconds)
    provenance = verify_source(args.root, args.campaign)
    config = json.loads((args.campaign/"config.json").read_text())
    arms = config["design"]["main_arms"]+config["design"]["positive_controls"]
    seeds = config["design"]["initialization_seeds"]
    jobs = [(f"{a['id']}__seed{s}", a, s, config["learning"]["rollout_updates"]) for s in seeds for a in arms]
    jobs += [(f"initial_baseline_seed{s}", arms[0], s, 0) for s in seeds]
    if args.job and set(args.job)-{j[0] for j in jobs}:
        raise ValueError("Unknown job identifier")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "compatibility":
        if (args.output/"compatibility.json").exists():
            raise FileExistsError(args.output/"compatibility.json")
        report = compatibility(args.root, args.campaign, config, args.output, provenance)
        if args.archive_root:
            archive_directory(args.output, args.archive_root, timeout=120)
        if not report["passed"]:
            raise RuntimeError("CPU recurrence compatibility failed; checkpoint recovery is blocked")
        print(json.dumps({"compatibility_passed": True}), flush=True)
        return
    if args.mode == "recover":
        report = json.loads((args.output/"compatibility.json").read_text())
        reference = args.campaign/"predictive__seed21"/f"checkpoint_{config['learning']['rollout_updates']:06d}.pt"
        if (not report["passed"] or report["reference"] != "predictive__seed21"
                or report["checkpoint_sha256"] != file_hash(reference)
                or any(report[key] != value for key, value in provenance.items())
                or report["rtol"] != 1e-5 or report["atol"] != 1e-5
                or [r["age"] for r in report["rows"]] != config["task"]["cue_age_steps"]
                or any(not (r["states_allclose"] and r["logits_allclose"] and r["identical_decisions"])
                       for r in report["rows"])):
            raise ValueError("Missing, failed or stale CPU recurrence compatibility receipt")
    for name, arm, seed, update in jobs:
        if args.job and name not in args.job:
            continue
        original = args.campaign/name/("final_testing" if update else "")
        recovered = args.output/"recovered"/name
        if args.mode == "recover" and (original/"summary.json").is_file():
            if json.loads((original/"summary.json").read_text())["checkpoint_update"] != update:
                raise ValueError(f"Wrong archived endpoint: {name}")
            print(json.dumps({"job": name, "status": "original_evaluation_preserved"}), flush=True)
            continue
        if args.mode == "recover" and recovered.exists():
            raise FileExistsError(recovered)
        learner, checkpoint = load_learner(args.root, args.campaign, config, arm, seed, update)
        receipt = {**provenance, "job": name, "checkpoint_update": update,
                   "checkpoint_sha256": file_hash(checkpoint), "exploratory": args.mode == "diagnose",
                   "portable_inference": learner.inference_receipt}
        if args.mode == "recover":
            if update == 0:
                receipt["initial_equivalence"] = initial_equivalence(args.campaign, arms, seed, config)
            probe(learner, config, arm, seed, recovered, final=True)
            write_json(recovered/"recovery_receipt.json", receipt)
        else:
            recording = original if (original/"summary.json").is_file() else recovered
            if json.loads((recording/"summary.json").read_text())["checkpoint_update"] != update:
                raise ValueError(f"Wrong diagnostic endpoint: {name}")
            destination = args.output/"diagnostics"/name
            diagnose(learner, config, recording, destination)
            write_json(destination/"receipt.json", receipt)
        del learner
        gc.collect()
        if args.archive_root:
            archive_directory(args.output, args.archive_root, timeout=120)
        print(json.dumps({"job": name, "status": "complete", "mode": args.mode}), flush=True)
    signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    main()
