"""Bounded GPU campaign; 36 independent networks per batched cohort.

One training hidden array: 36*768*48*4=5.31 MB. Largest inference hidden
array: 36*32*192*48*4=42.47 MB. Only selected states/endpoints are retained.
CUDA allocator is capped at 2 GiB; RSS, disk, host availability and wall time
are guarded. Checkpoint directories are atomically sealed before collection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from project5_symmetry.environments.local_worlds import make_world
from project5_symmetry.experiments.map_development_l4.core import (
    atomic_json,
    encode,
    load_arrays,
    load_state,
    make_step,
    predict,
    sample_policy,
    stack_batches,
    tensors,
    validate,
)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def guard(protocol, out, deadline):
    r = protocol["resources"]
    process = psutil.Process()
    rss = process.memory_info().rss
    for child in process.children(recursive=True):
        try:
            rss += child.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    if rss > r["worker_rss_gib"] * 2**30:
        raise MemoryError("Worker/compiler RSS guard")
    if psutil.virtual_memory().available < r["minimum_host_available_gib"] * 2**30:
        raise MemoryError("Host availability guard")
    if shutil.disk_usage(out).free < r["minimum_disk_free_gib"] * 2**30:
        raise OSError("Disk free-space guard")
    if time.time() > deadline:
        raise TimeoutError("Approved worker deadline")
    output_bytes = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    if output_bytes > r["maximum_output_gib"] * 2**30:
        raise OSError("Output-size guard")
    return {
        "rss_bytes": rss,
        "cuda_peak_bytes": torch.cuda.max_memory_allocated(),
        "available_bytes": psutil.virtual_memory().available,
        "output_bytes": output_bytes,
    }


def rngs_from(manifest):
    rngs = {}
    for seed, state in manifest["initial_rng"].items():
        rng = np.random.default_rng()
        rng.bit_generator.state = state
        rngs[int(seed)] = rng
    return rngs


def fixed_banks(package, protocol):
    data = package / "data"
    world = make_world("open")
    banks = {}
    for name in ["common_fitting", "common_testing", "natural_testing"]:
        with np.load(data / f"{name}.npz") as bank:
            banks[name] = {k: bank[k] for k in bank.files}
    for name, policy, seed in [
        ("long_uniform", "uniform", 83000),
        ("long_persistent", "persistent", 84000),
    ]:
        bank = sample_policy(
            world, 1024, 192, 3, np.random.default_rng(seed), 0.0, policy
        )
        banks[name] = {k: bank[k] for k in ["inputs", "states"]}
    base = banks["common_testing"]
    noise = np.random.default_rng(95000)
    for name in ["noise", "occlusion"]:
        x = base["inputs"].copy()
        if name == "noise":
            x[:, :, :8] = np.clip(
                x[:, :, :8] + noise.normal(0, 0.1, x[:, :, :8].shape), 0, 1
            )
        else:
            x[:, 8:, :8] = 0
        banks[name] = {"inputs": x, "states": base["states"]}
    with np.load(data / "primary_indices.npz") as saved:
        primary = saved["primary"]
        balanced = saved["balanced"]
    indices = {}
    for name, bank in banks.items():
        n, t = bank["states"].shape
        assert n <= 1024 and t <= 192 and bank["inputs"].shape == (n, t, 14)
        eligible = np.arange(n * t).reshape(n, t)[:, 8:].reshape(-1)
        index = (
            primary
            if name in ["common_testing", "noise", "occlusion"]
            else np.random.default_rng(93000).choice(eligible, 1024, replace=False)
        )
        indices[name] = index
    return banks, indices, balanced


@torch.no_grad()
def population(parameters, bank, index, chunk, device, rule="bptt"):
    n = len(next(iter(parameters.values())))
    rows, frames = divmod(index, bank["inputs"].shape[1])
    selected = np.empty((n, len(index), 48), np.float32)
    endpoints = np.empty((n, len(bank["inputs"]), 48), np.float32)
    for lo in range(0, len(bank["inputs"]), chunk):
        hi = min(lo + chunk, len(bank["inputs"]))
        x = (
            torch.as_tensor(bank["inputs"][lo:hi], device=device)
            .unsqueeze(0)
            .expand(n, -1, -1, -1)
        )
        h = encode(parameters, x, rule)
        endpoints[:, lo:hi] = h[:, :, -1].cpu().numpy()
        ids = np.flatnonzero((rows >= lo) & (rows < hi))
        if len(ids):
            selected[:, ids] = h[:, rows[ids] - lo, frames[ids]].cpu().numpy()
    return selected, endpoints


def checkpoint(
    folder,
    step,
    state,
    rngs,
    metadata,
    banks,
    indices,
    balanced,
    protocol,
    device,
    with_probes=True,
):
    final = folder / f"checkpoint_{step:06d}"
    temporary = folder / f".checkpoint_{step:06d}.writing"
    if final.exists():
        raise FileExistsError("Refuse checkpoint overwrite")
    if temporary.exists():
        temporary.rename(
            temporary.with_name(temporary.name + f".failed_{time.time_ns()}")
        )
    temporary.mkdir()
    p, m, v, active, failed = state
    arrays = {
        prefix + "/" + key: value.detach().cpu().numpy()
        for prefix, group in [("p", p), ("m", m), ("v", v)]
        for key, value in group.items()
    }
    arrays.update(active=active.cpu().numpy(), failed_at=failed.cpu().numpy())
    np.savez_compressed(temporary / "state.npz", **arrays)
    if with_probes:
        observations = {}
        for name, bank in banks.items():
            selected, end = population(p, bank, indices[name], 32, device)
            observations[name + "_selected"] = selected
            if name in ["common_fitting", "common_testing", "noise", "occlusion"]:
                observations[name + "_endpoint"] = end
        extra, _ = population(p, banks["common_testing"], balanced, 32, device)
        observations["common_balanced_selected"] = extra
        if metadata["rule"] in ["reset24", "reset1"]:
            selected, _ = population(
                p,
                banks["long_uniform"],
                indices["long_uniform"],
                32,
                device,
                metadata["rule"],
            )
            observations["operating_long_uniform_selected"] = selected
        np.savez_compressed(temporary / "observations.npz", **observations)
    record = {
        "step": step,
        "cohort": metadata,
        "random_states": {str(k): r.bit_generator.state for k, r in rngs.items()},
        "files": {f.name: file_hash(f) for f in temporary.iterdir() if f.is_file()},
        "active": active.cpu().tolist(),
        "failed_at": failed.cpu().tolist(),
    }
    atomic_json(temporary / "record.json", record)
    temporary.rename(final)
    return final


def verify_manifest(package):
    manifest = json.loads((package / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if file_hash(package / name) != expected:
            raise ValueError(f"Package hash mismatch: {name}")
    return manifest


def latest_checkpoint(folder, cohort):
    candidates = sorted(Path(folder).glob("checkpoint_*/record.json"))
    if not candidates:
        return None
    path = candidates[-1].parent
    record = json.loads(candidates[-1].read_text())
    if record["cohort"] != cohort:
        raise ValueError("Resume cohort mismatch")
    for name, expected in record["files"].items():
        if file_hash(path / name) != expected:
            raise ValueError("Resume checksum mismatch")
    return path, record


def restore_checkpoint(path, record, device):
    state = load_state(path / "state.npz", device)
    rngs = {}
    for key, value in record["random_states"].items():
        rng = np.random.default_rng()
        rng.bit_generator.state = value
        rngs[int(key)] = rng
    return state, rngs, record["step"]


def compare_fixture(package, protocol, device):
    result = {}
    for suffix, state_name in [
        ("initial", "initial_state"),
        ("trained", "trained_control_state"),
    ]:
        state = load_state(package / "data" / f"{state_name}.npz", device)
        fixture = load_arrays(package / "data" / f"reference_{suffix}.npz", device)
        p, _m, _v, _active, _failed = state
        inputs = [fixture[k] for k in ("inputs", "plan", "targets")]
        x = fixture["probe_inputs"].unsqueeze(0).expand(36, -1, -1, -1)
        h = encode(p, x)
        assert torch.allclose(
            h,
            fixture["hidden"],
            atol=protocol["gates"]["forward_atol"],
            rtol=protocol["gates"]["forward_rtol"],
        )
        eager = make_step("bptt")(*state, torch.tensor(1, device=device), *inputs)
        max_error = 0.0
        for prefix, group in zip(["p", "m", "v"], eager[:3]):
            for key, value in group.items():
                expected = fixture[prefix + "/" + key]
                max_error = max(max_error, float((value - expected).abs().max()))
                if not torch.allclose(
                    value,
                    expected,
                    atol=protocol["gates"]["update_atol"],
                    rtol=protocol["gates"]["update_rtol"],
                ):
                    raise AssertionError(
                        f"MLX {suffix} update mismatch in {prefix}/{key}: {max_error}"
                    )
        assert bool(eager[3].all())
        result[suffix] = {
            "maximum_update_error": max_error,
            "maximum_forward_error": float((h - fixture["hidden"]).abs().max()),
        }
    return result


def cuda_calibration(package, protocol, manifest, device, out, deadline):
    """Benchmark disposable state; scientific runs still start at archived step zero."""
    world = make_world("open")
    calibration_start = time.monotonic()
    compiled = {}
    timings = {}
    for cohort in protocol["cohorts"]:
        key = (cohort["frames"], cohort["batch"], cohort["rule"])
        if key in compiled:
            continue
        guard(protocol, out, deadline)
        state = load_state(package / "data/initial_state.npz", device)
        batch = tensors(
            stack_batches(
                world, cohort, rngs_from(manifest), manifest["parents"], 0.15
            ),
            device,
        )
        eager = make_step(cohort["rule"])
        fast = torch.compile(eager, mode="reduce-overhead", fullgraph=True)
        t0 = time.monotonic()
        reference = state
        for i in range(protocol["gates"]["cuda_parity_updates"]):
            count = torch.tensor(i + 1, device=device)
            reference = eager(*reference[:5], count, *batch)
            state = fast(*state[:5], count, *batch)
            torch.cuda.synchronize()
            for a, b in zip(reference[:3], state[:3]):
                for name in a:
                    if not torch.allclose(
                        a[name],
                        b[name],
                        atol=protocol["gates"]["update_atol"],
                        rtol=protocol["gates"]["update_rtol"],
                    ):
                        raise AssertionError(
                            f"CUDA compile parity failed: {key}, {name}"
                        )
        guard(protocol, out, deadline)
        torch.cuda.synchronize()
        tick = time.monotonic()
        for i in range(protocol["gates"]["cuda_calibration_updates"]):
            state = fast(*state[:5], torch.tensor(i + 10, device=device), *batch)
        torch.cuda.synchronize()
        seconds = (time.monotonic() - tick) / protocol["gates"][
            "cuda_calibration_updates"
        ]
        compiled[key] = fast
        timings[str(key)] = {
            "seconds_per_update": seconds,
            "compile_and_check_seconds": tick - t0,
        }
        atomic_json(out / "calibration_progress.json", timings)
        if (
            time.monotonic() - calibration_start
            > protocol["resources"]["calibration_maximum_minutes"] * 60
        ):
            raise TimeoutError("Total calibration deadline")
    return compiled, timings


def run(package, out, deadline, resume=False):
    manifest = verify_manifest(package)
    protocol = json.loads(
        (
            package
            / "source/project5_symmetry/experiments/map_development_l4/protocol.json"
        ).read_text()
    )
    validate(protocol)
    out.mkdir(parents=True, exist_ok=resume)
    if not torch.cuda.is_available():
        raise RuntimeError("Scientific campaign requires the approved L4")
    device = torch.device("cuda")
    torch.set_num_threads(protocol["resources"]["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    memory = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        protocol["resources"]["gpu_memory_gib"] * 2**30 / memory
    )
    if "L4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Approved GPU model mismatch")
    info = {
        "status": "calibrating",
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "protocol_sha256": file_hash(
            package
            / "source/project5_symmetry/experiments/map_development_l4/protocol.json"
        ),
        "start_unix": time.time(),
        "deadline_unix": deadline,
        "cohorts": [],
    }
    if resume and (out / "campaign.json").exists():
        previous = json.loads((out / "campaign.json").read_text())
        if previous["protocol_sha256"] != info["protocol_sha256"]:
            raise ValueError("Resume protocol changed")
        info["cohorts"] = previous.get("cohorts", [])
        info["previous_attempts"] = previous.get("previous_attempts", []) + [
            {
                k: previous.get(k)
                for k in [
                    "status",
                    "start_unix",
                    "finish_unix",
                    "error",
                    "deadline_unix",
                ]
            }
        ]
    atomic_json(out / "campaign.json", info)
    try:
        info["mlx_transfer"] = compare_fixture(package, protocol, device)
        compiled, timings = cuda_calibration(
            package, protocol, manifest, device, out, deadline
        )
        projected = 0.0
        for c in protocol["cohorts"]:
            key = str((c["frames"], c["batch"], c["rule"]))
            saved = latest_checkpoint(out / c["id"], c)
            start_step = saved[1]["step"] if saved else 0
            projected += (protocol["updates"] - start_step) * timings[key][
                "seconds_per_update"
            ]
        projected *= protocol["gates"]["runtime_projection_margin"]
        info.update(calibration=timings, projected_training_seconds=projected)
        if time.time() + projected > deadline - 600:
            raise TimeoutError("Measured runtime cannot fit approved deadline")
        banks, indices, balanced = fixed_banks(package, protocol)
        for name, bank in banks.items():
            target = out / "probe_banks"
            target.mkdir(exist_ok=True)
            np.savez_compressed(target / f"{name}.npz", **bank, index=indices[name])
        np.savez_compressed(out / "probe_banks/balanced.npz", index=balanced)
        info["status"] = "running"
        atomic_json(out / "campaign.json", info)
        world = make_world("open")
        for cohort in protocol["cohorts"]:
            folder = out / cohort["id"]
            folder.mkdir(exist_ok=resume)
            saved = latest_checkpoint(folder, cohort)
            if saved:
                state, rngs, start_step = restore_checkpoint(*saved, device)
            else:
                state = load_state(package / "data/initial_state.npz", device)
                rngs = rngs_from(manifest)
                start_step = 0
            if start_step == protocol["updates"]:
                continue
            key = (cohort["frames"], cohort["batch"], cohort["rule"])
            update = compiled[key]
            validation = sample_policy(
                world,
                96,
                cohort["frames"],
                3,
                np.random.default_rng(31000),
                0.15,
                cohort["policy"],
            )
            val = {
                k: np.stack([validation[k]] * 36) for k in ["inputs", "plan", "targets"]
            }
            val = tensors(val, device)
            trace = []
            if saved and (folder / "trace.json").exists():
                shutil.copy2(
                    folder / "trace.json",
                    folder / f"trace_attempt_{time.time_ns()}.json",
                )
                trace = [
                    r
                    for r in json.loads((folder / "trace.json").read_text())
                    if r["step"] <= start_step
                ]
            last_recovery = time.monotonic()
            if not saved:
                checkpoint(
                    folder,
                    0,
                    state[:5],
                    rngs,
                    cohort,
                    banks,
                    indices,
                    balanced,
                    protocol,
                    device,
                )
            for step in range(start_step + 1, protocol["updates"] + 1):
                batch = stack_batches(world, cohort, rngs, manifest["parents"], 0.15)
                state = update(
                    *state[:5],
                    torch.tensor(step, device=device),
                    *tensors(batch, device),
                )
                if step % protocol["trace_every"] == 0:
                    resources = guard(protocol, out, deadline)
                    with torch.no_grad():
                        loss = (
                            (predict(state[0], val[0], val[1], cohort["rule"]) - val[2])
                            .square()
                            .mean((1, 2, 3))
                            .cpu()
                            .tolist()
                        )
                    trace.append(
                        {
                            "step": step,
                            "validation_mse": [
                                x if np.isfinite(x) else None for x in loss
                            ],
                            "active": state[3].cpu().tolist(),
                            "resources": resources,
                        }
                    )
                    atomic_json(folder / "trace.json", trace)
                if step in protocol["checkpoints"]:
                    checkpoint(
                        folder,
                        step,
                        state[:5],
                        rngs,
                        cohort,
                        banks,
                        indices,
                        balanced,
                        protocol,
                        device,
                    )
                elif (
                    step % protocol["recovery_every"] == 0
                    and time.monotonic() - last_recovery >= 120
                ):
                    checkpoint(
                        folder,
                        step,
                        state[:5],
                        rngs,
                        cohort,
                        banks,
                        indices,
                        balanced,
                        protocol,
                        device,
                        False,
                    )
                    last_recovery = time.monotonic()
            info["cohorts"] = [r for r in info["cohorts"] if r["id"] != cohort["id"]]
            info["cohorts"].append(
                {
                    "id": cohort["id"],
                    "status": "completed",
                    "active": state[3].cpu().tolist(),
                    "failed_at": state[4].cpu().tolist(),
                }
            )
            atomic_json(out / "campaign.json", info)
        info["status"] = "completed"
        info["finish_unix"] = time.time()
        atomic_json(out / "campaign.json", info)
    except BaseException as exc:
        info.update(status="failed", error=repr(exc), finish_unix=time.time())
        atomic_json(out / "campaign.json", info)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deadline-unix", type=float, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.package, args.out, args.deadline_unix, args.resume)
