"""Compact sensory RNN and width-matched memory controls."""
from dataclasses import dataclass

import torch
from torch import nn

from utils.thetaRNN import LayerNormRNNCellEager

WIDTH = 128
FAST = 96
SLOW = WIDTH - FAST
VIEW = 147
INPUT = VIEW + 5


@dataclass(frozen=True)
class Arm:
    kind: str
    leak: float = 1.0
    feedback: bool = False


ARMS = {"current": Arm("current")}
for leak in (.125, .25, .5):
    tag = str(leak).replace(".", "p")
    ARMS[f"uniform_{tag}"] = Arm("uniform", leak)
    ARMS[f"heterogeneous_{tag}"] = Arm("heterogeneous", leak)
    ARMS[f"split_{tag}"] = Arm("split", leak)
    ARMS[f"feedback_{tag}"] = Arm("split", leak, feedback=True)


class Predictor(nn.Module):
    """Both models read out the full 128-dimensional state with a linear view head."""

    def __init__(self, arm: Arm):
        super().__init__()
        self.arm = arm
        self.cell = LayerNormRNNCellEager(INPUT, FAST if arm.kind == "split" else WIDTH)
        if arm.kind == "split":
            self.slow = LayerNormRNNCellEager(FAST, SLOW)
        self.head = nn.Linear(WIDTH, VIEW)
        if arm.feedback:
            self.feedback = nn.Linear(SLOW, FAST, bias=False)
            nn.init.zeros_(self.feedback.weight)
        rates = torch.ones(WIDTH)
        if arm.kind == "uniform":
            rates.fill_(arm.leak)
        if arm.kind in {"heterogeneous", "split"}:
            rates[FAST:] = arm.leak
        self.register_buffer("rates", rates)

    def zero_state(self, x):
        return x.new_zeros((x.shape[0], WIDTH))

    def advance(self, projected, state):
        if self.arm.kind != "split":
            candidate = self.cell.forward_projected(projected, 0., state)
            return torch.lerp(state, candidate, self.rates)
        fast, slow = state.split((FAST, SLOW), dim=-1)
        if self.arm.feedback:
            projected = projected + self.feedback(slow)
        fast = self.cell.forward_projected(projected, 0., fast)
        candidate = self.slow.forward_projected(self.slow.project_input(fast), 0., slow)
        slow = torch.lerp(slow, candidate, self.arm.leak)
        return torch.cat((fast, slow), dim=-1)

    def states(self, x, initial=None):
        state = self.zero_state(x) if initial is None else initial
        outputs = []
        for drive in self.cell.project_input(x).unbind(dim=1):
            state = self.advance(drive, state)
            outputs.append(state)
        return torch.stack(outputs, dim=1)

    def forward(self, x):
        return self.head(self.states(x))
