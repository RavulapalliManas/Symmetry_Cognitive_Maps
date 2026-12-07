"""Build a minimal immutable transport package and MLX numerical fixtures.

Run on the original Apple Silicon environment: MLX reference execution requires
Apple hardware. Only two one-update numerical fixtures are evaluated, not a new
training campaign. The package is staged to cpu-angad as the data-of-record hub.
No credentials, git history or unrelated datasets enter the archive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np

from project5_symmetry.environments.local_worlds import make_world, sample
from project5_symmetry.experiments.local_world_training import (
    Predictor,
    clip_grad_norm,
    memory_optimizer,
    mx,
    nn,
    tree_flatten,
    tree_unflatten,
)
from project5_symmetry.experiments.map_development_l4.core import PARAMETER_NAMES

PARENT = ROOT / "outputs/local_worlds/local-worlds-campaign-20261101T013425-388f9427"
LATE = ROOT / "outputs/local_worlds/local-worlds-campaign-20261101T021401-83ba7079"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(arm):
    return tuple(
        arm[k]
        for k in (
            "initialization_structure",
            "initialization_gain",
            "seed",
            "experience_seed",
        )
    )


def checkpoint(arm, step):
    return (
        next(Path(arm["path"]).glob("local-world-*/record.json")).parent
        / f"checkpoint_{step:04d}"
    )


def pack_state(checkpoints, path):
    values = {}
    states = []
    for cp in checkpoints:
        weights = mx.load(str(cp / "model.safetensors"))
        optimizer = mx.load(str(cp / "optimizer_and_rng.safetensors"))
        state = json.loads((cp / "state.json").read_text())
        states.append(state)
        assert set(weights) == set(PARAMETER_NAMES)
        assert int(np.asarray(optimizer["step"])) == state["step"]
        for name in PARAMETER_NAMES:
            for prefix, value in [
                ("p", weights[name]),
                ("m", optimizer[name + ".m"]),
                ("v", optimizer[name + ".v"]),
            ]:
                values.setdefault(prefix + "/" + name, []).append(
                    np.asarray(value).copy()
                )
    values = {k: np.stack(v) for k, v in values.items()}
    values.update(
        active=np.ones(36, dtype=bool), failed_at=np.full(36, -1, dtype=np.int64)
    )
    np.savez_compressed(path, **values)
    return states


def reference(checkpoints, tags, states, bank, out):
    world = make_world("open")
    batches = {}
    for tag, state in zip(tags, states):
        seed = tag["experience_seed"]
        if seed not in batches:
            rng = np.random.default_rng()
            rng.bit_generator.state = state["numpy_rng"]
            batches[seed] = sample(world, 32, 24, 3, rng, 0.15)
    result = {
        key: np.stack([batches[t["experience_seed"]][key] for t in tags])
        for key in ("inputs", "plan", "targets")
    }
    expected = {}
    losses = []
    norms = []
    hidden = []
    for cp, tag in zip(checkpoints, tags):
        model = Predictor("relu_rnn", 48, 3)
        model.load_weights(str(cp / "model.safetensors"))
        optimizer = memory_optimizer("adamw", 0.002, weight_decay=0.0)
        opt = mx.load(str(cp / "optimizer_and_rng.safetensors"))
        opt.pop("mlx_random_state")
        optimizer.state = tree_unflatten(list(opt.items()))
        h = model.encode(mx.array(bank["inputs"][:4]))
        mx.eval(h)
        hidden.append(np.asarray(h))
        batch = batches[tag["experience_seed"]]

        def loss(net, x, plan, target):
            return mx.mean((net(x, plan) - target) ** 2)

        value, grad = nn.value_and_grad(model, loss)(
            model, *[mx.array(batch[k]) for k in ("inputs", "plan", "targets")]
        )
        grad, norm = clip_grad_norm(grad, 1.0)
        optimizer.update(model, grad)
        mx.eval(model.parameters(), optimizer.state, value, norm)
        losses.append(float(value.item()))
        norms.append(float(norm.item()))
        flat = dict(tree_flatten(optimizer.state))
        for name, p in tree_flatten(model.parameters()):
            for prefix, v in [
                ("p", p),
                ("m", flat[name + ".m"]),
                ("v", flat[name + ".v"]),
            ]:
                expected.setdefault(prefix + "/" + name, []).append(
                    np.asarray(v).copy()
                )
    result.update({k: np.stack(v) for k, v in expected.items()})
    result.update(
        loss=np.asarray(losses),
        norm=np.asarray(norms),
        hidden=np.stack(hidden),
        probe_inputs=bank["inputs"][:4],
    )
    np.savez_compressed(out, **result)


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    data = out / "data"
    data.mkdir()
    source = out / "source"
    source.mkdir()
    parents = json.loads((PARENT / "arms.json").read_text())
    late = {
        identity(a): a
        for a in json.loads((LATE / "arms.json").read_text())
        if a["learning_rule"] == "bptt"
    }
    assert len(parents) == len(late) == 36 and all(
        a["returncode"] == 0 for a in parents
    )
    tags = [
        {
            k: a[k]
            for k in (
                "initialization_structure",
                "initialization_gain",
                "seed",
                "experience_seed",
            )
        }
        for a in parents
    ]
    original = [checkpoint(a, 0) for a in parents]
    trained = [checkpoint(late[identity(a)], 2000) for a in parents]
    hashes = {
        str(p): digest(p)
        for cp in original + trained
        for p in [
            cp / "model.safetensors",
            cp / "optimizer_and_rng.safetensors",
            cp / "state.json",
        ]
    }
    initial_states = pack_state(original, data / "initial_state.npz")
    trained_states = pack_state(trained, data / "trained_control_state.npz")
    rngs = {}
    for tag, state in zip(tags, initial_states):
        seed = str(tag["experience_seed"])
        assert seed not in rngs or rngs[seed] == state["numpy_rng"]
        rngs[seed] = state["numpy_rng"]
    donor = original[0].parent
    for role in ["fitting", "testing"]:
        shutil.copy2(donor / f"{role}_probes.npz", data / f"common_{role}.npz")
        shutil.copy2(
            ROOT
            / f"outputs/local_worlds/initialization_analysis/natural_{role}_probes.npz",
            data / f"natural_{role}.npz",
        )
    shutil.copy2(
        ROOT / "outputs/local_worlds/initialization_characterization/probe_indices.npz",
        data / "primary_indices.npz",
    )
    with np.load(data / "common_testing.npz") as bank:
        bank = {k: bank[k] for k in bank.files}
    reference(original, tags, initial_states, bank, data / "reference_initial.npz")
    reference(trained, tags, trained_states, bank, data / "reference_trained.npz")
    folder = Path(__file__).parent
    paths = list(folder.glob("*.py")) + [
        folder / "protocol.json",
        ROOT / "tests/project5_symmetry/test_map_development_l4.py",
        ROOT / "project5_symmetry/environments/local_worlds.py",
        ROOT / "project5_symmetry/evaluation/metrics.py",
        ROOT / "project5_symmetry/analysis/initialization_development.py",
        ROOT / "project5_symmetry/analysis/initialization_characterization.py",
    ]
    for sub in [
        "project5_symmetry",
        "project5_symmetry/environments",
        "project5_symmetry/evaluation",
        "project5_symmetry/experiments",
        "project5_symmetry/analysis",
    ]:
        paths.append(ROOT / sub / "__init__.py")
    for path in paths:
        target = source / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    manifest = {
        "protocol": "map_development_duration_context_credit_v1",
        "parents": tags,
        "initial_rng": rngs,
        "initial_updates": 0,
        "trained_control_updates": 2000,
        "owner": subprocess.check_output(
            ["git", "config", "user.name"], text=True
        ).strip(),
        "parent_input_hashes": hashes,
        "files": {
            str(p.relative_to(out)): digest(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    archive = out.with_suffix(".tar.gz")
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(out.rglob("*")):
            if path.is_file():
                tar.add(path, arcname=path.relative_to(out))
    print(
        json.dumps(
            {
                "package": str(out),
                "archive": str(archive),
                "sha256": digest(archive),
                "bytes": archive.stat().st_size,
                "parents": len(tags),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
