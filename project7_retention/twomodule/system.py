"""The prefrontal module and the closed loop of the two-module system (section 5.8).

Section 5.8: "The prefrontal module is a second recurrent network trained by actor-critic
reinforcement learning. It receives a projection of the hippocampal state ..., and outputs
actions and a narrow channel added to the hippocampal module's input."

Prefrontal: a learned linear projection of the hippocampal state (hpc_hidden -> proj), the same
recurrent cell as the hippocampus (LayerNormRNNCellEager, the same identity leak 1 - 1/2 on its
recurrent weights, the same hidden noise 0.03 and initial-state draw), and three linear heads:
actor (logits over the world's actions), critic (state value) and channel (tanh, `width` values;
absent at width 0). Using the hippocampus's cell keeps the cell type from confounding region-wise
code comparisons.

Timing. The hippocampal input of step t is [obs_t, efference_t, channel_t] (train.py's alignment:
act[t] is the action taken after obs[t]). The action a_t and channel_t therefore come from the
prefrontal state that has read h_{t-1}, the hippocampal state after obs_{t-1} and a_{t-1}, which
is trained to predict obs_t. The prefrontal module acts on the map's prediction of the current
view, not on the view itself: a one-step perceptual lag, stated as a design choice.

Gradients (section 5.8, regime 2: "the hippocampal module receives gradients only from
prediction, and the reward gradient stops at the channel"):
  * replay() steps the hippocampal cell with detached weights, so the actor-critic loss reaches
    the hippocampal activations, passes through them into the channel and the projection, and
    leaves no gradient on any hippocampal weight;
  * the hippocampal update (hippocampus.Hippocampus.update) receives the channel values as
    recorded data, so the prediction loss leaves no gradient on any prefrontal weight.

Update pattern forked from map_dynamics/src/map_dynamics/active_learning.py (ActiveLearner):
collect fresh on-policy episodes under no_grad with every random draw recorded (initial states,
hidden noise), then replay them once with gradients. Changes: a separate prefrontal network
reading the hippocampal state; GAE(lambda) advantages with a bootstrap value at a truncated path
end, in place of finite-horizon returns.

Peak memory of one replay: B x T x (hpc_hidden + 3 x pfc_hidden) x 4 bytes of stored activations
(B = 8, T = 200, 500 + 384: 5.7 MB), plus the recorded episode of the same order.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

from project5_symmetry.experiments.run_ensemble_sweep import HIDDEN_INIT_SIGMA, NOISE_STD
from utils.thetaRNN import LayerNormRNNCellEager

PFC_STREAM = 0x9FC0         # torch seed of the prefrontal initialisation: PFC_STREAM + network seed
COLLECT_STREAM = 0xC011     # first entry of the key of the closed-loop episodes (numpy) and torch generator seed
NEURAL_TIMESCALE = 2        # pRNN_th's neuralTimescale: weight_hh += I (1 - 1 / 2)


class Prefrontal(nn.Module):
    def __init__(self, hpc_hidden, n_actions, width=0, hidden=128, proj=64):
        super().__init__()
        self.width, self.hidden, self.n_actions = int(width), int(hidden), int(n_actions)
        self.proj = nn.Linear(hpc_hidden, proj)
        self.cell = LayerNormRNNCellEager(proj, hidden)
        with torch.no_grad():
            self.cell.weight_hh.add_(torch.eye(hidden) * (1 - 1 / NEURAL_TIMESCALE))
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)
        self.channel = nn.Linear(hidden, self.width) if self.width else None

    def forward(self, h, z, noise):
        """(hippocampal state h, prefrontal state z, hidden noise) -> z, logits, value, channel."""
        z, _ = self.cell(self.proj(h), noise, (z, 0))
        c = torch.tanh(self.channel(z)) if self.width else z.new_zeros(z.shape[0], 0)
        return z, self.actor(z), self.critic(z).squeeze(-1), c


def build_prefrontal(seed, hpc_hidden, n_actions, width=0, hidden=128, proj=64, device='cpu'):
    """Initialised from its own seed inside fork_rng: the global torch stream (the hippocampal
    module's training stream) is untouched."""
    dev = torch.device(device)
    with torch.random.fork_rng(devices=[dev] if dev.type == 'cuda' else []):
        torch.manual_seed(PFC_STREAM + int(seed))
        return Prefrontal(hpc_hidden, n_actions, width, hidden, proj).to(dev)


def hpc_step(cell, hp, obs_t, eff_t, c, noise, h):
    """One step of the hippocampal cell with weights hp on [obs_t, efference_t, channel_t]."""
    x = torch.cat([obs_t, eff_t, c], dim=-1)
    return functional_call(cell, hp, (x, noise, (h, 0)))[0]


def make_generator(seed, device='cpu'):
    g = torch.Generator(device=torch.device(device))
    g.manual_seed(COLLECT_STREAM * 1_000_003 + int(seed))
    return g


@torch.no_grad()
def collect(env, pfc, cell, hp, B, T, key, gen, device='cpu', greedy=False):
    """B closed-loop episodes of T steps. key: (network seed, update index) -> the numpy stream
    of the world (start states, stochastic rewards) and the observation-noise key. Every torch
    draw (initial states, hidden noise, action samples) comes from `gen`. Returns the record."""
    dev = torch.device(device)
    rng = np.random.default_rng([COLLECT_STREAM, *key])
    H, Z = hp['weight_hh'].shape[0], pfc.hidden
    h0 = torch.rand(B, H, generator=gen, device=dev) * HIDDEN_INIT_SIGMA
    z0 = torch.rand(B, Z, generator=gen, device=dev) * HIDDEN_INIT_SIGMA
    nh = NOISE_STD * torch.randn(B, T, H, generator=gen, device=dev)
    nz = NOISE_STD * torch.randn(B, T + 1, Z, generator=gen, device=dev)
    s = env.reset(rng, B)
    h, z = h0, z0
    obs, eff, lab, chan, acts, rews, vals, logs, hs, zs, states = [], [], [], [], [], [], [], [], [], [], [s]
    for t in range(T):
        z, logits, v, c = pfc(h, z, nz[:, t])
        a = logits.argmax(-1) if greedy else torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).squeeze(1)
        an = a.cpu().numpy()
        o, e, lb = env.observe(s, an, t, key)
        o, e = torch.as_tensor(o, device=dev), torch.as_tensor(e, device=dev)
        h = hpc_step(cell, hp, o, e, c, nh[:, t], h)
        s, r = env.step(s, an, rng, t)
        obs.append(o); eff.append(e); lab.append(torch.as_tensor(lb)); chan.append(c); acts.append(a)
        rews.append(torch.as_tensor(r, dtype=torch.float32, device=dev)); vals.append(v); logs.append(logits)
        hs.append(h); zs.append(z); states.append(s)
    obs.append(torch.as_tensor(env.observe_last(s, T, key), device=dev))
    _, _, v_last, _ = pfc(h, z, nz[:, T])
    st = lambda xs: torch.stack(xs, dim=1)
    return dict(obs=st(obs), eff=st(eff), label=st(lab).long().to(dev), chan=st(chan), actions=st(acts),
                rewards=st(rews), values=st(vals), logits=st(logs), h=st(hs), z=st(zs), v_last=v_last,
                h0=h0, z0=z0, nh=nh, nz=nz, states=np.stack([np.asarray(x) for x in states], 1))


def replay(pfc, cell, hp, rec, detach_hpc_to_pfc=False):
    """The recorded episodes again, with gradients. hp is detached here, so no hippocampal weight
    is in the graph. detach_hpc_to_pfc cuts the hippocampal state before the projection (a test
    control: the channel then receives no reward gradient)."""
    hp = {k: v.detach() for k, v in hp.items()}
    h, z = rec['h0'], rec['z0']
    T = rec['actions'].shape[1]
    logits, values, chans, hs = [], [], [], []
    for t in range(T):
        z, lg, v, c = pfc(h.detach() if detach_hpc_to_pfc else h, z, rec['nz'][:, t])
        h = hpc_step(cell, hp, rec['obs'][:, t], rec['eff'][:, t], c, rec['nh'][:, t], h)
        logits.append(lg); values.append(v); chans.append(c); hs.append(h)
    _, _, v_last, _ = pfc(h.detach() if detach_hpc_to_pfc else h, z, rec['nz'][:, T])
    st = lambda xs: torch.stack(xs, dim=1)
    return dict(logits=st(logits), values=st(values), chan=st(chans), h=st(hs), v_last=v_last)


def a2c_loss(logits, values, v_last, actions, rewards, gamma=0.95, lam=0.95, entropy=0.01, value_coef=0.5,
             terminal=False):
    """Advantage actor-critic loss with GAE(lambda). terminal: the episode ends at T (no
    bootstrap); else the path is truncated and v_last (detached) bootstraps it."""
    with torch.no_grad():
        vals = values.detach()
        nxt = torch.zeros_like(v_last) if terminal else v_last.detach()
        gae = torch.zeros_like(nxt)
        adv = torch.empty_like(rewards)
        for t in reversed(range(rewards.shape[1])):
            delta = rewards[:, t] + gamma * nxt - vals[:, t]
            gae = delta + gamma * lam * gae
            adv[:, t] = gae
            nxt = vals[:, t]
        ret = adv + vals
    logp_all = F.log_softmax(logits, dim=-1)
    logp = logp_all.gather(-1, actions[..., None]).squeeze(-1)
    ent = -(logp_all.exp() * logp_all).sum(-1).mean()
    pg = -(logp * adv).mean()
    vl = F.mse_loss(values, ret)
    return pg + value_coef * vl - entropy * ent, dict(pg=pg.detach(), value=vl.detach(), entropy=ent.detach())
