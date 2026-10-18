"""Measure gradients from the unchanged PPO objective before an update.

Planning bound: 512 MiB reserve + 64 * B * T * (H + 157) * 4 bytes for
the retained recurrent graph, plus 32 * P bytes for model/optimizer state.
B=32, T=25, H=32 stays below 2 GiB for this calibration. The caller must
also enforce MemoryMax=2G. No full recurrent Jacobian is allocated.
"""
from __future__ import annotations

import math

import torch


def _statistics(gradient, tensor):
    if gradient is None:
        return {"rms": 0., "l2_norm": 0., "active_fraction": 0.,
                "connected": False, "n_elements": tensor.numel()}
    value = gradient.detach().double()
    if not torch.isfinite(value).all():
        raise FloatingPointError("Nonfinite diagnostic gradient")
    return {"rms": float(value.square().mean().sqrt()),
            "l2_norm": float(value.norm()),
            "active_fraction": float((value != 0).double().mean()),
            "connected": True, "n_elements": tensor.numel()}


def summarize_chain_gradients(loss, states, *, retain_graph=False):
    """Return d(loss)/d(state_t), distinguishing unused from connected zeros.

    A returned RMS includes the loss's existing batch reduction. It is not
    a recurrent Jacobian norm or a loss-independent measure of memory.
    autograd.grad leaves parameter and state .grad fields unchanged.
    """
    inputs = [state for state in states if state.requires_grad]
    gradients = iter(torch.autograd.grad(
        loss, inputs, allow_unused=True, retain_graph=retain_graph)
        if loss.requires_grad and inputs else [None] * len(inputs))
    return [_statistics(next(gradients) if state.requires_grad else None, state)
            for state in states]


def capture_gradients(learner, rollout):
    """Replay one saved on-policy rollout; do not update parameters or RNG.

    These are gradients of the exact learner loss on this rollout before its
    first PPO epoch. They do not reconstruct unsaved historical gradients.
    The saved reset state and noise avoid drawing a new recurrent trajectory.
    Actor/critic gradients are unweighted component derivatives. Total includes
    the learner's value and entropy weights, before gradient clipping.
    """
    if learner.mode not in {"task_only", "frozen_population"}:
        raise ValueError("Temporal PPO capture requires no predictive rollout")
    if learner.contract["legacy_runtime"]["hoist_input_projection"]:
        raise ValueError("Temporal PPO capture requires cell forward hooks")
    batch, frames = rollout["obs"].shape[:2]
    width = learner.contract["hidden_size"]
    parameters = [p for p in learner.model.parameters() if p.requires_grad]
    estimate = (512 * 2**20 + 64 * batch * frames * (width + 157) * 4
                + 32 * sum(p.numel() for p in learner.model.parameters()))
    if estimate > 2 * 2**30:
        raise MemoryError("Gradient capture exceeds the 2 GiB planning bound")
    states = []

    def capture(module, arguments, result):
        states.append(result[0])

    handle = learner.model.backbone.rnn.cell.register_forward_hook(capture)
    try:
        with torch.enable_grad():
            losses = learner.losses(rollout)
    finally:
        handle.remove()
    if len(states) != frames:
        raise RuntimeError("Cell hook count differs from the rollout frame count")
    profiles = {name: summarize_chain_gradients(losses[name], states, retain_graph=True)
                for name in ("actor", "critic", "total")}
    gradients = (torch.autograd.grad(losses["total"], parameters, allow_unused=True)
                 if losses["total"].requires_grad else [None] * len(parameters))
    statistics = [_statistics(g, p) for g, p in zip(gradients, parameters)]
    elements = sum(row["n_elements"] for row in statistics)
    active = sum(row["active_fraction"] * row["n_elements"] for row in statistics)
    squared_norm = sum(row["l2_norm"] ** 2 for row in statistics)
    rewards, baseline = rollout["rewards"], rollout["old_values"]
    return {"objective": "PPO_before_update", "policy_version": int(rollout["policy_version"]),
            "mode": learner.mode, "n_trials": batch, "n_frames": frames,
            "estimated_peak_bytes": estimate,
            "reward_mean": float(rewards.mean()), "old_value_mean": float(baseline.mean()),
            "advantage_rms": float((rewards - baseline).double().square().mean().sqrt()),
            "losses": {name: float(value.detach()) for name, value in losses.items()},
            "hidden_gradients": profiles,
            "parameter_total_gradient": {
                "l2_norm": math.sqrt(squared_norm),
                "active_fraction": active / elements if elements else 0.,
                "n_elements": elements,
                "n_connected_tensors": sum(row["connected"] for row in statistics)}}
