"""Training store that keeps the room-B tint in FLOAT (L6 redesign).

PackedTrajectoryStore rounds every observation to uint8, so a tint added in float before
storage becomes round(255 * tint) / 255 per pixel (measured in
results/checks/L6/tint_quant_check.csv: d' 0.43 -> no tint, d' 0.86 and 1.29 -> 1/255).

This store holds the UNTINTED base views as uint8 (exact: the untinted renders are k/255) plus
a per-step room-B mask, and adds the tint in float at batch time, one tint per model row:

    obs = base_u8 / 255 + tint_row * inB

The mask is the same rule generate_trajectories._add_tint uses (agent cell in room B, decided
per observation index from `pos`). Validated by analysis/l6_float_store_check.py against the
float-tinted npz stores. Decoding (`.float().mul_(1/255)`) and action dtype (float16) follow
PackedTrajectoryStore, so at tint k/255 the batches equal that store's to float32 rounding.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import torch

from project5_symmetry.environments.compartment_arenas import B0, SIZE


def room_b_mask(pos: np.ndarray) -> np.ndarray:
    """pos is MiniGrid (col, row), shape (T+1, 2). True where the agent is inside room B."""
    r, c = pos[:, 1], pos[:, 0]
    return (r >= B0[0]) & (r < B0[0] + SIZE) & (c >= B0[1]) & (c < B0[1] + SIZE)


class FloatTintStore:
    def __init__(self, base_dir: str, device, max_traj: int | None = None,
                 act_dtype: torch.dtype = torch.float16):
        files = sorted(glob.glob(str(Path(base_dir) / 'traj_*.npz')))
        if max_traj is not None:
            files = files[:max_traj]
        if not files:
            raise FileNotFoundError(f'no traj_*.npz in {base_dir}')
        d0 = np.load(files[0])
        n, (t1, o), (t, a) = len(files), d0['obs'].shape, d0['act_enc'].shape
        obs_u8 = np.empty((n, t1, o), np.uint8)
        act = np.empty((n, t, a), np.float32)
        mask = np.empty((n, t1), bool)
        err = 0.0
        for i, f in enumerate(files):
            d = np.load(f)
            ob = d['obs'].astype(np.float32)
            u = np.round(np.clip(ob, 0.0, 1.0) * 255.0)
            err = max(err, float(np.abs(ob - u / 255.0).max()))
            obs_u8[i] = u.astype(np.uint8)
            act[i] = d['act_enc']
            mask[i] = room_b_mask(d['pos'].astype(int))
        self.base_quant_err = err          # the base store must be untinted: err ~ 0
        self.device = torch.device(device)
        self.num_traj = n
        self.obs_u8 = torch.from_numpy(obs_u8).to(self.device)
        self.act = torch.from_numpy(act).to(act_dtype).to(self.device)
        self.mask_b = torch.from_numpy(mask).to(self.device)

    def __len__(self):
        return self.num_traj

    def get(self, indices: torch.Tensor, tints: torch.Tensor):
        """indices (S, B) long, tints (S,) float -> obs (S, B, T+1, O), act (S, B, T, A)."""
        obs = self.obs_u8[indices].float().mul_(1.0 / 255.0)
        tint = tints.to(obs.device, obs.dtype).view(-1, 1, 1, 1)
        obs = obs + tint * self.mask_b[indices].unsqueeze(-1).to(obs.dtype)
        return obs, self.act[indices].float()

    def sample(self, tints: torch.Tensor, batch_size: int):
        idx = torch.randint(self.num_traj, (len(tints), batch_size), device=self.device)
        return self.get(idx, tints)
