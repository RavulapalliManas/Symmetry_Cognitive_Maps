"""Causal, whole-episode models for controlled symmetry comparisons.

These models are new comparators, not replacements for the pinned pRNN cell.
Inputs contain observations and declared arrival signals only. The runner owns
target alignment, terminal exclusion, data splits, and complete checkpoints.
Each forward call starts a new episode; it never carries state between calls.

Population recordings cost B * T * H * dtype_bytes per recorded top layer.
Attention also needs a T * T boolean mask and backend-dependent workspace.
The runner must cap B/T/H, measure peak memory, and stream recordings.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class SymmetryModel(nn.Module):
    """Common input projection and heads around distinct memory architectures."""

    def __init__(self, config: dict, input_size: int, output_size: int, task_size: int):
        super().__init__()
        self.family = str(config.get("family", "rnn"))
        self.width = int(config.get("width", 128))
        self.layers = int(config.get("layers", 1))
        self.heads = int(config.get("heads", 4))
        self.noise_std = float(config.get("noise_std", 0.))
        self.activation = str(config.get("activation", "tanh"))
        self.input_size = int(input_size)
        if min(self.width, self.layers, input_size, output_size, task_size) < 1:
            raise ValueError("Model dimensions and layers must be positive")
        if not math.isfinite(self.noise_std) or self.noise_std < 0:
            raise ValueError("noise_std must be finite and nonnegative")
        self.input_projection = nn.Linear(input_size, self.width)
        if self.family == "rnn":
            self.core = nn.RNN(self.width, self.width, self.layers,
                               nonlinearity=self.activation, batch_first=True)
        elif self.family == "gru":
            self.core = nn.GRU(self.width, self.width, self.layers, batch_first=True)
        elif self.family == "transformer":
            if self.heads < 1 or self.width % self.heads:
                raise ValueError("Transformer width must be divisible by heads")
            # Construct layers separately so their initial parameters are distinct.
            self.core = nn.ModuleList([
                nn.TransformerEncoderLayer(self.width, self.heads, 4 * self.width,
                                           dropout=0., activation="gelu",
                                           batch_first=True, norm_first=True)
                for _ in range(self.layers)
            ])
        else:
            raise ValueError(f"Unknown model family: {self.family}")
        self.prediction_head = nn.Linear(self.width, output_size)
        self.task_head = nn.Linear(self.width, task_size)

    def forward(self, inputs: torch.Tensor, noise: torch.Tensor | None = None):
        """Return prediction, task output, and final-layer population activity.

        Explicit noise has shape B,T,H and contains the actual additive drive.
        Otherwise training draws Gaussian projected-input noise with noise_std;
        evaluation is noiseless. This is not noise on the recurrent state itself.
        All rows within a batch must belong to separate, unpadded episodes.
        """
        if inputs.ndim != 3 or inputs.shape[-1] != self.input_size or inputs.shape[1] < 1:
            raise ValueError("inputs must have shape B,T,input_size with T positive")
        drive = self.input_projection(inputs)
        if noise is not None:
            if noise.shape != drive.shape:
                raise ValueError("noise must have shape B,T,width")
            drive = drive + noise
        elif self.training and self.noise_std:
            drive = drive + torch.randn_like(drive) * self.noise_std
        if self.family == "transformer":
            length = drive.shape[1]
            times = torch.arange(length, device=drive.device, dtype=drive.dtype)[:, None]
            frequencies = torch.exp(torch.arange(0, self.width, 2, device=drive.device,
                                                 dtype=drive.dtype) * (-math.log(10000.) / self.width))
            angles = times * frequencies
            positions = drive.new_zeros(length, self.width)
            positions[:, 0::2] = angles.sin()
            positions[:, 1::2] = angles[:, :self.width // 2].cos()
            hidden = drive + positions
            # Encoder masks use True to forbid attention, unlike SDPA boolean masks.
            mask = torch.ones(length, length, dtype=torch.bool,
                              device=drive.device).triu(diagonal=1)
            for layer in self.core:
                hidden = layer(hidden, src_mask=mask, is_causal=True)
        else:
            # No supplied hidden state means an independent zero reset each call.
            hidden, _ = self.core(drive)
        return self.prediction_head(hidden), self.task_head(hidden), hidden

    def architecture_spec(self, sequence_length: int) -> dict:
        """Report actual parameters and declared memory, not parameter matching.

        For attention, memory is a KV-cache equivalent, not an allocated cache.
        This implementation recomputes the entire causal prefix. The returned
        final-layer population is not the model's complete historical memory.
        For multilayer RNNs/GRUs, complete recurrent memory includes every layer.
        """
        if sequence_length < 1:
            raise ValueError("sequence_length must be positive")
        is_attention = self.family == "transformer"
        state_scalars = self.layers * self.width
        if is_attention:
            state_scalars *= 2 * sequence_length
        return {
            "family": self.family,
            "population_width": self.width,
            "layers": self.layers,
            "heads": self.heads if is_attention else None,
            "input_size": self.input_size,
            "output_size": self.prediction_head.out_features,
            "task_size": self.task_head.out_features,
            "parameter_count": sum(p.numel() for p in self.parameters()),
            "parameter_matched": False,
            "state_scalars_per_episode": state_scalars,
            "state_memory_basis": "kv_cache_equivalent" if is_attention else "all_recurrent_layers",
            "sequence_length": sequence_length,
            "population_is_complete_memory": not is_attention and self.layers == 1,
            "population": "final_layer_residual" if is_attention else "final_layer_hidden",
            "activity_cost": "mean_squared_final_population",
            "activation": "gelu" if is_attention else (self.activation if self.family == "rnn" else "gru"),
            "position_encoding": "fixed_sinusoidal" if is_attention else None,
            "noise_std": self.noise_std,
            "noise_location": "projected_input_drive",
            "dropout": 0.,
            "reset": "every_forward_call",
        }


def build_model(config: dict, input_size: int, output_size: int,
                task_size: int, seed: int) -> nn.Module:
    """Initialize on CPU from an isolated seed without changing device RNGs."""
    with torch.random.fork_rng(devices=[]):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        torch.set_rng_state(generator.get_state())
        return SymmetryModel(config, input_size, output_size, task_size)


def loss_terms(outputs, predictive_target: torch.Tensor, task_target: torch.Tensor,
               task_weight: float = 1., activity_weight: float = 0.) -> dict:
    """Score already aligned, unpadded rows without silently broadcasting targets.

    The runner must exclude terminal/padded prediction rows and choose targets
    after forward; neither future targets nor analyst metadata enter the model.
    Activity regularization concerns recorded final-layer activity only. It is
    not a calibrated measure of energy across architectures.
    """
    prediction, task, hidden = outputs
    if prediction.shape != predictive_target.shape or task.shape != task_target.shape:
        raise ValueError("Prediction and task target shape must match their outputs")
    if (not math.isfinite(task_weight) or not math.isfinite(activity_weight)
            or min(task_weight, activity_weight) < 0):
        raise ValueError("Loss weights must be finite and nonnegative")
    predictive_loss = F.mse_loss(prediction, predictive_target)
    task_loss = F.mse_loss(task, task_target)
    activity_loss = hidden.square().mean()
    return {"prediction": predictive_loss, "task": task_loss, "activity": activity_loss,
            "total": predictive_loss + task_weight * task_loss + activity_weight * activity_loss}
