"""FP32 batched rate RNN and controlled experience for the L4 experiment.

36*768*48*4 = 5,308,416 bytes per hidden population. Six times all
intermediate features plus parameter/Adam state is below 200 MiB, excluding
compiler/CUDA workspaces. The worker enforces a 2 GiB CUDA allocation ceiling.
Protocol validation rejects larger dimensions before constructing tensors.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from project5_symmetry.environments.local_worlds import agent_inputs, sample

RULES = {"bptt", "detach24", "reset24", "one_step", "head_only", "reset1"}
PARAMETER_NAMES = (
    "encoder.weight",
    "encoder.bias",
    "core.Wxh",
    "core.Whh",
    "core.bias",
    "forecast.weight",
    "forecast.bias",
    "output.weight",
    "output.bias",
)


def validate(protocol):
    assert protocol["models_per_cohort"] == 36
    assert protocol["model"]["hidden"] == 48 and protocol["model"]["horizon"] == 3
    assert protocol["updates"] == 80000
    assert protocol["optimizer"]["bias_correction"] is False
    assert protocol["optimizer"]["weight_decay"] == 0
    assert protocol["checkpoints"] == sorted(set(protocol["checkpoints"]))
    assert protocol["checkpoints"][0] == 0 and protocol["checkpoints"][-1] == 80000
    assert len(protocol["cohorts"]) == 9
    for cohort in protocol["cohorts"]:
        assert (
            cohort["frames"] in (24, 192) and cohort["batch"] * cohort["frames"] == 768
        )
        assert cohort["rule"] in RULES
        assert cohort["policy"] in {"uniform", "persistent", "motion_matched"}
        assert cohort["start_step"] in (0, 2000)


def linear(parameters, name, x):
    shape = x.shape
    flat = x.reshape(shape[0], -1, shape[-1])
    result = torch.baddbmm(
        parameters[name + ".bias"][:, None, :],
        flat,
        parameters[name + ".weight"].transpose(1, 2),
    )
    return result.reshape(*shape[:-1], result.shape[-1])


def encode(parameters, inputs, rule="bptt", hidden=None):
    if rule not in RULES:
        raise ValueError("Unknown credit/state intervention")
    encoded = torch.tanh(linear(parameters, "encoder", inputs))
    n, b, t, h = encoded.shape
    driven = torch.baddbmm(
        parameters["core.bias"][:, None, :],
        encoded.reshape(n, b * t, h),
        parameters["core.Wxh"].transpose(1, 2),
    ).reshape(n, b, t, h)
    if rule == "reset1":
        return torch.relu(driven)
    values = []
    for frame in range(t):
        if hidden is not None:
            if rule == "one_step" or (rule == "detach24" and frame % 24 == 0):
                hidden = hidden.detach()
            if rule == "reset24" and frame % 24 == 0:
                hidden = torch.zeros_like(hidden)
            hidden = torch.baddbmm(
                driven[:, :, frame], hidden, parameters["core.Whh"].transpose(1, 2)
            )
        else:
            hidden = driven[:, :, frame]
        hidden = torch.relu(hidden)
        values.append(hidden)
    return torch.stack(values, dim=2)


def predict(parameters, inputs, plans, rule="bptt"):
    hidden = encode(parameters, inputs, rule)
    if rule == "head_only":
        hidden = hidden.detach()
    return linear(
        parameters,
        "output",
        torch.tanh(linear(parameters, "forecast", torch.cat((hidden, plans), dim=-1))),
    )


def make_step(rule, learning_rate=0.002):
    """Per-network gradients/clipping and uncorrected Adam; no ensemble averaging."""

    def objective(parameters, inputs, plans, targets):
        losses = (
            (predict(parameters, inputs, plans, rule) - targets)
            .square()
            .mean(dim=(1, 2, 3))
        )
        return losses.sum(), losses

    grad_fn = torch.func.grad_and_value(objective, has_aux=True)

    def step(
        parameters,
        moments,
        variances,
        active,
        failed_at,
        update,
        inputs,
        plans,
        targets,
    ):
        gradients, (_, losses) = grad_fn(parameters, inputs, plans, targets)
        squared = torch.zeros_like(losses)
        healthy = torch.isfinite(losses) & active
        for name, g in gradients.items():
            if rule == "head_only" and name.startswith(("encoder.", "core.")):
                continue
            squared = squared + g.reshape(len(losses), -1).square().sum(1)
            healthy = healthy & g.reshape(len(losses), -1).isfinite().all(1)
        norms = torch.sqrt(squared)
        healthy = healthy & norms.isfinite()
        failed_at = torch.where(active & ~healthy, update, failed_at)
        scale = torch.minimum(1 / (norms + 1e-6), torch.ones_like(norms))
        pnew = {}
        mnew = {}
        vnew = {}
        for name, p in parameters.items():
            if rule == "head_only" and name.startswith(("encoder.", "core.")):
                pnew[name] = p
                mnew[name] = moments[name]
                vnew[name] = variances[name]
                continue
            view = (len(losses),) + (1,) * (p.ndim - 1)
            g = torch.where(
                healthy.reshape(view), gradients[name] * scale.reshape(view), 0.0
            )
            m = 0.9 * moments[name] + 0.1 * g
            v = 0.999 * variances[name] + 0.001 * g.square()
            value = p - learning_rate * m / (torch.sqrt(v) + 1e-8)
            healthy = healthy & value.reshape(len(losses), -1).isfinite().all(1)
            pnew[name] = value
            mnew[name] = m
            vnew[name] = v
        failed_at = torch.where(active & ~healthy, update, failed_at)
        # Quarantine a failed slice without poisoning the other independent models.
        for name, p in pnew.items():
            view = (len(losses),) + (1,) * (p.ndim - 1)
            pnew[name] = torch.where(healthy.reshape(view), p, 0.0)
            mnew[name] = torch.where(healthy.reshape(view), mnew[name], 0.0)
            vnew[name] = torch.where(healthy.reshape(view), vnew[name], 0.0)
        return pnew, mnew, vnew, healthy, failed_at, losses, norms

    return step


def sample_policy(world, batch, frames, horizon, rng, mask_rate, policy):
    if policy == "uniform":
        return sample(world, batch, frames, horizon, rng, mask_rate)
    if policy not in {"persistent", "motion_matched"}:
        raise ValueError("Unknown policy")
    states = np.empty((batch, frames + horizon), np.int32)
    states[:, 0] = rng.integers(81, size=batch)
    heading = rng.integers(4, size=batch)
    draws = rng.random((batch, frames + horizon - 1))
    actions = np.empty(draws.shape, np.int32)
    for t in range(actions.shape[1]):
        draw = draws[:, t]
        if policy == "persistent":
            # Non-stay rotations precede a move. Rejection flips velocity.
            rotation = np.where(
                draw < 0.6, 0, np.where(draw < 0.75, -1, np.where(draw < 0.9, 1, 0))
            )
            heading = (heading + rotation) % 4
            action = np.where(draw < 0.9, heading, 4)
        else:
            action = np.minimum((draw / 0.225).astype(int), 4)
        states[:, t + 1] = world.next_state[states[:, t], action]
        if policy == "persistent":
            rejected = (action != 4) & (states[:, t + 1] == states[:, t])
            heading = np.where(rejected, (heading + 2) % 4, heading)
        actions[:, t] = action
    inputs = agent_inputs(
        world,
        states[:, :frames],
        actions[:, : frames - 1],
        rng.random((batch, frames)) < mask_rate,
    )
    plans = np.stack(
        [
            np.eye(5, dtype=np.float32)[actions[:, k : k + frames]]
            for k in range(horizon)
        ],
        axis=2,
    )
    targets = np.stack(
        [world.observation[states[:, k + 1 : k + frames + 1]] for k in range(horizon)],
        axis=2,
    )
    return {
        "inputs": inputs,
        "plan": plans.reshape(batch, frames, -1),
        "targets": targets.reshape(batch, frames, -1),
        "states": states[:, :frames],
    }


def policy_kernel(world):
    """Exact augmented transition and its stationary position marginal."""
    kernel = np.zeros((81 * 4, 81 * 4))
    for state in range(81):
        for heading in range(4):
            for rotation, probability in [(0, 0.6), (-1, 0.15), (1, 0.15), (None, 0.1)]:
                h = heading if rotation is None else (heading + rotation) % 4
                following = (
                    state if rotation is None else int(world.next_state[state, h])
                )
                if rotation is not None and following == state:
                    h = (h + 2) % 4
                kernel[4 * state + heading, 4 * following + h] += probability
    marginal = kernel.reshape(81, 4, 81, 4).sum(3).mean(1)
    return kernel, marginal


def stack_batches(world, cohort, rngs, tags, mask_rate):
    batches = {
        seed: sample_policy(
            world,
            cohort["batch"],
            cohort["frames"],
            3,
            rng,
            mask_rate,
            cohort["policy"],
        )
        for seed, rng in rngs.items()
    }
    return {
        key: np.stack([batches[tag["experience_seed"]][key] for tag in tags])
        for key in ("inputs", "plan", "targets")
    }


def tensors(batch, device):
    return [
        torch.as_tensor(batch[key], device=device)
        for key in ("inputs", "plan", "targets")
    ]


def load_arrays(path, device="cpu"):
    with np.load(path) as bank:
        return {
            key: torch.as_tensor(bank[key].copy(), device=device) for key in bank.files
        }


def load_state(path, device="cpu"):
    data = load_arrays(path, device)
    groups = [
        {k[2:]: v for k, v in data.items() if k.startswith(prefix + "/")}
        for prefix in ("p", "m", "v")
    ]
    return (*groups, data["active"], data["failed_at"])


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".writing")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
