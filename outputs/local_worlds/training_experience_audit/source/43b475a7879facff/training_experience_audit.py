"""Read-only reconstruction of the short pilot's actual training experience.

Reconstruct both complete 2,000-update streams and check their terminal saved RNG
states. Contrast the trajectories with the already saved diagnostic probes.
Legacy settings are source-level protocol references, not a recount of old logs.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from project5_symmetry.environments.local_worlds import make_world, sample

OUT = ROOT / "outputs/local_worlds/training_experience_audit"
CAMPAIGN = ROOT / "outputs/local_worlds/local-worlds-campaign-20261101T021401-83ba7079"


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def describe(states):
    ordered = np.sort(states, axis=1)
    unique = 1 + np.count_nonzero(np.diff(ordered, axis=1), axis=1)
    counts = np.bincount(states.reshape(-1), minlength=81)
    return {
        "trajectories": len(states),
        "frames": states.shape[1],
        "mean_unique_locations": float(unique.mean()),
        "unique_location_quartiles": np.quantile(unique, [0.25, 0.5, 0.75]).tolist(),
        "stationary_transition_fraction": float(
            np.mean(states[:, 1:] == states[:, :-1])
        ),
        "globally_visited_locations": int(np.count_nonzero(counts)),
        "occupancy_maximum_to_minimum_ratio": float(counts.max() / counts.min()),
        "mean_endpoint_euclidean_displacement": float(
            np.mean(
                np.linalg.norm(
                    np.column_stack(
                        [
                            states[:, -1] % 9 - states[:, 0] % 9,
                            states[:, -1] // 9 - states[:, 0] // 9,
                        ]
                    ),
                    axis=1,
                )
            )
        ),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    arms = json.loads((CAMPAIGN / "arms.json").read_text())
    world = make_world("open")
    streams = []
    hashes = {}
    probe_run = None
    for experience in [101, 102]:
        arm = next(
            a
            for a in arms
            if a["experience_seed"] == experience
            and a["learning_rule"] == "bptt"
            and a["seed"] == 0
            and a["initialization_structure"] == "iid"
            and a["initialization_gain"] == 0.5
        )
        run = next((ROOT / arm["path"]).glob("local-world-*/record.json")).parent
        probe_run = run
        cfg = json.loads((run / "record.json").read_text())["config"]
        rng = np.random.default_rng(1000 + experience)
        states = []
        action_counts = np.zeros(5, dtype=np.int64)
        for _ in range(2000):
            batch = sample(
                world,
                cfg["batch"],
                cfg["frames"],
                cfg["horizon"],
                rng,
                cfg["mask_rate"],
            )
            states.append(batch["states"])
            actions = (
                batch["plan"]
                .reshape(cfg["batch"], cfg["frames"], cfg["horizon"], 5)[:, :-1, 0]
                .argmax(-1)
            )
            action_counts += np.bincount(actions.reshape(-1), minlength=5)
        state_path = run / "checkpoint_2000/state.json"
        expected = json.loads(state_path.read_text())["numpy_rng"]
        assert rng.bit_generator.state == expected
        streams.append(
            dict(
                experience_seed=experience,
                terminal_rng_matches_saved=True,
                action_fractions=(action_counts / action_counts.sum()).tolist(),
                **describe(np.concatenate(states)),
            )
        )
        hashes[str(state_path)] = fingerprint(state_path)
    probes = {}
    for role, path in [
        ("common_backbone_testing", probe_run / "testing_probes.npz"),
        (
            "uniform_action_testing",
            ROOT
            / "outputs/local_worlds/initialization_analysis/natural_testing_probes.npz",
        ),
    ]:
        with np.load(path) as bank:
            probes[role] = describe(bank["states"])
        hashes[str(path)] = fingerprint(path)
    sources = [
        "project5_symmetry/environments/local_worlds.py",
        "project5_symmetry/environments/generate_trajectories.py",
        "project5_symmetry/experiments/run_init_study.py",
        "project5_symmetry/experiments/run_ensemble_sweep.py",
    ]
    hashes.update({p: fingerprint(ROOT / p) for p in sources})
    result = {
        "scope": "Reconstructed actual short-pilot training streams; no training or new trajectory-policy intervention.",
        "training_streams": streams,
        "probe_distributions": probes,
        "pilot": {
            "optimizer_updates": 2000,
            "batch": 32,
            "history_frames": 24,
            "horizon": 3,
            "nominal_input_frame_presentations": 2000 * 32 * 24,
            "hidden_state_reset": "zero at every independently started history",
            "policy": "iid uniform E,N,W,S,stay; fresh trajectories each update",
        },
        "legacy_initialization_reference": {
            "evidence": "Source protocol defaults, not raw-log recount",
            "optimizer_updates": 80000,
            "batch": 8,
            "trajectory_movement_steps": 200,
            "offline_trajectories": 10000,
            "nominal_movement_step_presentations": 80000 * 8 * 200,
            "policy": {"forward": 0.6, "left": 0.15, "right": 0.15, "stop": 0.1},
            "initial_activity": "random uniform [0,0.1), plus model noise during activity",
        },
        "limitations": [
            "Different model, sensory interface, optimizer and trajectory process prevent update-equivalent replication.",
            "No universal 60000-update emergence requirement is established by a protocol endpoint.",
            "Two thousand updates cannot establish asymptotic failure, converged initialization ranking or permanent loss of spatial geometry.",
            "Extra updates do not lengthen the 24-frame recurrent history or change its reset/policy distribution.",
            "Common-backbone probes differ from training trajectories. Their sRSA remains the declared assay, not a distribution-independent result.",
        ],
        "source_sha256": fingerprint(__file__),
        "input_hashes": hashes,
    }
    target = OUT / "source" / result["source_sha256"][:16] / Path(__file__).name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(Path(__file__).read_bytes())
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {k: result[k] for k in ["training_streams", "probe_distributions"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
