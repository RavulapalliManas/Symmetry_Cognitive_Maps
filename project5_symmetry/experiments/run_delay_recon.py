#!/usr/bin/env python3
"""J5 / E3: delayed reconstruction, a non-predictive objective that needs memory.

The target at step t is the view at step t - d (d >= 1), with k = 0. The network must hold a past
view for d steps, so the task needs memory, but it never infers a view it has not seen, so it needs
no path integration and no heading. Prediction (k >= 1) needs both.

Prediction declared before training (GPU_PLAN.md):
  - if the axis/parity split needs prediction, every encoding folds alike here, as at k = 0;
  - if the split appears, memory alone suffices, and the paper's line "because the objective is
    prediction" must become "because the objective needs memory of the path".

For t < d the target is obs[0]: 1 or 3 of 200 steps carry a meaningless target. This is recorded,
not hidden.

Runs run_hd_invariance.main() with build_models_k replaced, so data, encodings, seeds, ensemble
training and checkpoint format are unchanged. Shared code is not modified.
Usage: run_delay_recon.py --delay 1 [run_hd_invariance args, with --k 0]
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import project5_symmetry.experiments.run_hd_invariance as R  # noqa: E402
from utils.Architectures import pRNN_th  # noqa: E402
from utils.thetaRNN import LayerNormRNNCellEager  # noqa: E402


class pRNN_delay(pRNN_th):
    """pRNN_th whose target is the view d steps in the past."""

    def __init__(self, *args, delay: int = 1, **kw):
        super().__init__(*args, **kw)
        if delay < 1:
            raise ValueError("delay must be >= 1")
        self.delay = delay

    def restructure_inputs(self, obs, act, anchor_idx=None):
        d = self.delay
        first = obs[:, :1].expand(-1, d, -1)
        obs_past = torch.cat([first, obs[:, :-d]], dim=1)          # obs_past[t] = obs[t - d]
        x_t, _, outmask = super().restructure_inputs(obs, act, anchor_idx)
        _, target, _ = super().restructure_inputs(obs_past, act, anchor_idx)
        return x_t, target, outmask


def selftest():
    torch.manual_seed(0)
    T, O = 20, 147
    obs = torch.arange(T + 1, dtype=torch.float32).view(1, T + 1, 1).expand(1, T + 1, O).contiguous()
    act = torch.zeros(1, T, 5)
    ok = True
    for d in (1, 3):
        m = pRNN_delay(obs_size=O, act_size=5, k=0, hidden_size=16, cell=LayerNormRNNCellEager,
                       dropp=0.0, trunc=T, neuralTimescale=2, predOffset=0, hidden_init_sigma=0.1, delay=d)
        _, target, _ = m.restructure_inputs(obs, act)
        tgt = target.reshape(-1, O)[:, 0]            # value encodes the source time index
        n = tgt.numel()
        want = torch.tensor([max(t - d, 0) for t in range(n)], dtype=torch.float32)
        good = torch.equal(tgt, want)
        print(f"{'PASS' if good else 'FAIL'} delay={d}: target[t] == obs[t-{d}] for t >= {d}"
              f"  (first values {tgt[:5].tolist()})", flush=True)
        ok &= good
    print("SELFTEST", "PASS" if ok else "FAIL", flush=True)
    return ok


def main():
    if "--selftest" in sys.argv:
        raise SystemExit(0 if selftest() else 1)
    if "--delay" not in sys.argv:
        raise SystemExit("need --delay d")
    i = sys.argv.index("--delay")
    delay = int(sys.argv[i + 1])
    del sys.argv[i:i + 2]
    if "--k" in sys.argv and sys.argv[sys.argv.index("--k") + 1] != "0":
        raise SystemExit("delayed reconstruction uses k = 0")

    def build_models_k(init_seeds, device, k, hidden_size=R.HIDDEN_SIZE):
        models = []
        for s in init_seeds:
            torch.manual_seed(s)
            models.append(pRNN_delay(obs_size=R.OBS, act_size=R.ACT, k=k, hidden_size=hidden_size,
                                     cell=LayerNormRNNCellEager, dropp=R.DROPOUT_P, trunc=R.T,
                                     neuralTimescale=2, predOffset=R.PRED_OFFSET,
                                     hidden_init_sigma=R.HIDDEN_INIT_SIGMA, delay=delay).to(device))
        return models

    R.build_models_k = build_models_k
    print(f"delayed reconstruction: delay = {delay}", flush=True)
    R.main()


if __name__ == "__main__":
    main()
