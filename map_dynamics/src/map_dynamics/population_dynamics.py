"""Bounded finite and linear responses of the actual X1 recurrent update.

Peak plan: 512 MiB reserve + 32 * parameter_bytes +
64 * T * (H + 157) * element_bytes. T <= 64, H <= 2048, and the
estimate must be below 2 GiB. No H-by-H Jacobian or trajectory graph is stored.
The caller must also enforce a process memory limit on the AWS host.
"""
from __future__ import annotations

import math

import torch


def local_response(model, observations, signals, initial, noise, perturbation,
                   relative_doses=(0., .001, .01), max_steps=64):
    """Return per-step responses for one trajectory, holding inputs/noise fixed.

    Each dose sets the initial displacement norm to dose * ||initial||.
    The supplied perturbation specifies its direction. The tangent propagates
    through the complete cell update, including normalization and saved noise.
    Actor logits use the unchanged original head. These local responses do not
    establish attractors, information erasure, or causal task dependence.
    """
    if not isinstance(max_steps, int) or not 1 <= max_steps <= 64:
        raise ValueError("max_steps must be an integer in [1, 64]")
    arrays = (observations, signals, initial, noise, perturbation)
    if not all(isinstance(value, torch.Tensor) for value in arrays):
        raise ValueError("Response inputs must be tensors")
    if observations.ndim != 2 or initial.ndim != 1:
        raise ValueError("Expected observations[T,147] and initial[H]")
    frames, width = observations.shape[0], initial.shape[0]
    if not 1 <= frames <= max_steps or not 1 <= width <= 2048:
        raise ValueError("Trajectory or hidden width exceeds the response limit")
    if (observations.shape != (frames, 147) or signals.shape != (frames, 10)
            or noise.shape != (frames, width) or perturbation.shape != (width,)):
        raise ValueError("Response arrays have incompatible dimensions")
    if initial.dtype not in (torch.float32, torch.float64) or any(
            value.dtype != initial.dtype or value.device != initial.device for value in arrays):
        raise ValueError("Response tensors require one float32/float64 dtype and device")
    if not isinstance(relative_doses, (tuple, list)) or not 1 <= len(relative_doses) <= 16:
        raise ValueError("Supply between one and sixteen relative doses")
    doses = tuple(float(dose) for dose in relative_doses)
    if not all(math.isfinite(dose) and dose >= 0 for dose in doses):
        raise ValueError("Relative doses must be finite and nonnegative")
    cell = model.backbone.rnn.cell
    if cell.__class__.__name__ != "LayerNormRNNCellEager":
        raise ValueError("Complete state is checked only for the eager legacy cell")
    if (cell.hidden_size != width or cell.input_size != 157
            or model.visual_encoder_mode not in {"identity", "frozen_cnn", "trainable_cnn"}):
        raise ValueError("Model dimensions or framewise encoder differ from the X1 contract")
    parameters = tuple(model.parameters())
    if any(p.device != initial.device or p.dtype != initial.dtype for p in parameters):
        raise ValueError("Model parameters and response tensors differ in dtype or device")
    estimated = (512 * 2**20 + 32 * sum(p.numel() * p.element_size() for p in parameters)
                 + 64 * frames * (width + 157) * initial.element_size())
    if estimated > 2 * 2**30:
        raise MemoryError("Response estimate exceeds 2 GiB")
    if not all(bool(torch.isfinite(value).all()) for value in arrays):
        raise ValueError("Response arrays must be finite")
    initial_norm = float(initial.detach().norm())
    direction_norm = float(perturbation.detach().norm())
    if direction_norm == 0 or (initial_norm == 0 and any(doses)):
        raise ValueError("Nonzero direction and nonzero initial norm for nonzero doses are required")

    rows = []
    with torch.no_grad():
        encoded = model.visual_features(observations.detach()[None])[0]
        direction = perturbation.detach() / direction_norm
        for dose in doses:
            intact = initial.detach().clone()
            tangent = direction * (dose * initial_norm)
            finite = intact + tangent
            for step in range(frames):
                value = torch.cat([encoded[step], signals[step].detach()])[None]
                fixed_noise = noise[step].detach()[None]

                def update(state):
                    _, complete = cell(value, fixed_noise, (state[None], 0))
                    if len(complete) != 2 or complete[1] != 0:
                        raise ValueError("Unrecorded complete recurrent state component")
                    return complete[0][0]

                intact, tangent = torch.func.jvp(update, (intact,), (tangent,))
                finite = update(finite)
                intact, tangent, finite = (item.detach() for item in (intact, tangent, finite))
                logits, changed_logits = model.actor(intact), model.actor(finite)
                displacement = finite - intact
                finite_norm, linear_norm = float(displacement.norm()), float(tangent.norm())
                residual = float((displacement - tangent).norm())
                denominator = max(finite_norm, linear_norm, torch.finfo(initial.dtype).eps)
                cosine = (float(torch.dot(displacement / finite_norm, tangent / linear_norm))
                          if finite_norm > 0 and linear_norm > 0 else None)
                row = {"dose": dose, "step": step, "state_norm": float(intact.norm()),
                       "finite_displacement_norm": finite_norm,
                       "linear_displacement_norm": linear_norm,
                       "linear_residual_norm": residual,
                       "relative_linear_residual": residual / denominator,
                       "direction_cosine": None if cosine is None else max(-1., min(1., cosine)),
                       "intact_logits": logits.tolist(), "perturbed_logits": changed_logits.tolist(),
                       "logit_change_norm": float((changed_logits - logits).norm())}
                if (not all(torch.isfinite(item).all() for item in (intact, finite, tangent, logits, changed_logits))
                        or not all(math.isfinite(row[key]) for key in (
                            "state_norm", "finite_displacement_norm", "linear_displacement_norm",
                            "linear_residual_norm", "relative_linear_residual", "logit_change_norm"))):
                    raise FloatingPointError("Nonfinite local recurrent response")
                rows.append(row)
    return {"estimated_peak_bytes": estimated, "initial_state_norm": initial_norm,
            "rows": rows}
