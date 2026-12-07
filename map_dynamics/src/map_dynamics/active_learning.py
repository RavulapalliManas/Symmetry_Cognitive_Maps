"""On-policy recurrent actor-critic for the approved active arenas.

Every update collects fresh complete episodes, then replays their recorded
inputs, initial states, and noise once. No off-policy or yoked actor updates.
Returns are finite-horizon discounted returns, zero beyond the declared episode
deadline. A truncated trial remains explicitly marked in the saved record.
Peak graph plan: 512 MiB reserve + 64*episodes*(max_steps+1)*(H+161)*4
bytes + 32*P bytes. Pilot limits episodes<=8, max_steps<=64, H<=64.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from map_dynamics.preparation import file_hash


def policy_loss(log_probabilities, returns, baseline, gamma):
    """Score-function gradient for expected discounted return from reset.

    Sum within an episode, average across independently sampled episodes.
    Discounting the reward-to-go again by gamma**t expresses the reset objective.
    """
    discount = gamma**torch.arange(len(returns), device=returns.device)
    return -(discount*log_probabilities*(returns-baseline.detach())).sum()


class ActivePopulation(nn.Module):
    def __init__(self, legacy, hidden_size):
        super().__init__()
        self.backbone = legacy.architectures.pRNN_th(
            obs_size=147, act_size=14, hidden_size=hidden_size, k=1, trunc=200,
            dropp=0, cell=legacy.cells.LayerNormRNNCellEager)
        self.actor = nn.Linear(hidden_size, 7)
        self.critic = nn.Linear(hidden_size, 1)

    def activity(self, obs, signals, initial, noise):
        return self.backbone._forward_main_trajectory(obs, signals, state=initial, noise_main=noise)


class ActiveLearner:
    def __init__(self, legacy, env, *, hidden_size=32, seed=9, device="cpu", mode="task_only",
                 learning_rate=.001, noise_std=.03, entropy_weight=.01, gamma=.99):
        if (mode not in {"task_only", "joint", "predictive_stop_gradient_actor"}
                or not 2 <= hidden_size <= 64 or not 0 < learning_rate <= .1
                or not 0 <= noise_std <= 1 or not 0 <= entropy_weight <= 1 or not 0 < gamma <= 1):
            raise ValueError("Invalid active learner contract")
        self.env, self.device, self.mode = env, torch.device(device), mode
        if self.device.type not in {"cpu", "cuda"} or (self.device.type == "cuda" and not torch.cuda.is_available()):
            raise ValueError("Requested active device is unavailable")
        self.contract = {"environment": env.contract(), "hidden_size": hidden_size, "seed": seed,
            "mode": mode, "learning_rate": learning_rate, "noise_std": noise_std,
            "entropy_weight": entropy_weight, "gamma": gamma, "device": str(self.device),
            "update": "fresh_complete_episode_actor_critic_single_replay",
            "returns": "finite_horizon_zero_after_deadline", "legacy": legacy.fingerprint(),
            "implementation": {name: file_hash(Path(__file__).with_name(name))
                               for name in ("active_learning.py", "series_tasks.py", "diagnostics.py")}}
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.model = ActivePopulation(legacy, hidden_size).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.updates, self.environment_transitions = 0, 0
        self.protocol = None

    @torch.no_grad()
    def collect(self, episodes, *, greedy=False):
        if type(episodes) is not int or not 1 <= episodes <= 32:
            raise ValueError("Active collection exceeds the episode limit")
        records = []
        width = self.contract["hidden_size"]
        for _ in range(episodes):
            data_seed = int(self.rng.integers(2**31))
            observation, info = self.env.reset(seed=data_seed)
            initial = (torch.rand(1, width)*.1).to(self.device)
            state = initial
            observations, signals, noises, actions, rewards, states, contexts = [], [], [], [], [], [], []
            terminal = truncated = False
            while not (terminal or truncated):
                obs = torch.from_numpy(observation.obs).to(self.device)
                motion = torch.from_numpy(observation.motion).to(self.device)
                noise = (torch.randn(1, width)*self.contract["noise_std"]).to(self.device)
                activity, complete = self.model.backbone.rnn.cell(torch.cat([obs, motion]).unsqueeze(0), noise, (state, 0))
                if complete[1] != 0:
                    raise ValueError("Unrecorded recurrent state")
                state = complete[0]
                distribution = Categorical(logits=self.model.actor(activity))
                action = int(distribution.logits.argmax(-1).item() if greedy else distribution.sample().item())
                observations.append(observation.obs.copy())
                signals.append(observation.motion.copy())
                noises.append(noise[0])
                states.append(info["state_id"])
                contexts.append(info["context"])
                observation, reward, terminal, truncated, info = self.env.step(action)
                actions.append(action)
                rewards.append(reward)
            observations.append(observation.obs.copy())
            signals.append(observation.motion.copy())
            noises.append(torch.zeros(width, device=self.device))
            states.append(info["state_id"])
            contexts.append(info["context"])
            records.append({"obs": torch.as_tensor(np.stack(observations), device=self.device).unsqueeze(0),
                "signals": torch.as_tensor(np.stack(signals), device=self.device).unsqueeze(0),
                "initial": initial, "noise": torch.stack(noises).unsqueeze(0),
                "actions": torch.tensor(actions, device=self.device), "rewards": rewards,
                "states": states, "contexts": contexts, "checks": info["checks"],
                "terminated": terminal, "truncated": truncated, "data_seed": data_seed,
                "policy_version": self.updates})
        return records

    def update(self, episodes=4):
        records = self.collect(episodes)
        self.optimizer.zero_grad(set_to_none=True)
        totals = []
        for record in records:
            if record["policy_version"] != self.updates:
                raise ValueError("Active update requires fresh on-policy episodes")
            activity = self.model.activity(record["obs"], record["signals"], record["initial"], record["noise"])
            population = activity[:, :-1]
            if self.mode == "predictive_stop_gradient_actor":
                population = population.detach()
            distribution = Categorical(logits=self.model.actor(population[0]))
            values = self.model.critic(population[0]).squeeze(-1)
            returns, future = [], 0.
            for reward in reversed(record["rewards"]):
                future = reward+self.contract["gamma"]*future
                returns.append(future)
            returns = torch.tensor(returns[::-1], device=self.device)
            actor = policy_loss(distribution.log_prob(record["actions"]), returns, values, self.contract["gamma"])
            loss = actor+.5*F.mse_loss(values, returns)-self.contract["entropy_weight"]*distribution.entropy().mean()
            if self.mode != "task_only":
                anchors = torch.arange(activity.shape[1]-1, device=self.device)
                prediction = self.model.backbone._rollout_from_anchors(activity, record["signals"], anchors)
                target = torch.stack([record["obs"][:, :-1], record["obs"][:, 1:]], dim=1)
                loss = loss+F.mse_loss(prediction, target.detach())
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite active loss")
            (loss/episodes).backward()
            totals.append(float(loss.detach()))
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        self.environment_transitions += sum(len(r["actions"]) for r in records)
        return {"update": self.updates, "loss": float(np.mean(totals)), "gradient_norm": float(norm),
                "environment_transitions": self.environment_transitions,
                "mean_return": float(np.mean([sum(r["rewards"]) for r in records])),
                "mean_checks": float(np.mean([r["checks"] for r in records])),
                "terminated_episodes": sum(r["terminated"] for r in records),
                "truncated_episodes": sum(r["truncated"] for r in records)}

    @torch.no_grad()
    def evaluate(self, episodes, destination, *, seed=1701, greedy=True):
        before = copy.deepcopy(self.rng.bit_generator.state)
        self.rng = np.random.default_rng(seed)
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        try:
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(seed)
                records = self.collect(episodes, greedy=greedy)
                rows = []
                for index, record in enumerate(records):
                    activity = self.model.activity(record["obs"], record["signals"], record["initial"], record["noise"])
                    np.savez_compressed(Path(destination) / f"episode_{index:03d}.npz",
                        activity=activity.cpu().numpy(), obs=record["obs"].cpu().numpy(),
                        signals=record["signals"].cpu().numpy(), initial=record["initial"].cpu().numpy(),
                        noise=record["noise"].cpu().numpy(), states=record["states"], context=record["contexts"],
                        actions=record["actions"].cpu().numpy(), rewards=record["rewards"])
                    rows.append({"episode": index, "data_seed": record["data_seed"],
                        "return": sum(record["rewards"]), "checks": record["checks"],
                        "steps": len(record["actions"]), "terminated": record["terminated"],
                        "truncated": record["truncated"]})
                return {"update": self.updates, "greedy": greedy, "seed": seed, "episodes": rows,
                        "mean_return": float(np.mean([row["return"] for row in rows])),
                        "mean_checks": float(np.mean([row["checks"] for row in rows]))}
        finally:
            self.rng.bit_generator.state = before

    @torch.no_grad()
    def evaluate_branches(self, prefix_actions, *, seed=1701, perturbation=None,
                          continuation_actions=None, greedy=False):
        """Frozen-policy diagnostic, never an actor update or learned checking claim.

        Four branches share one pre-input recurrent/environment snapshot. The
        evidence gate applies to future arrivals, after the common observation.
        Prescribed actions control experience; None follows the fixed policy.
        Recording bound: 5*(max_steps+1)*(2*H+192)*8 bytes plus a 2 MiB
        container reserve and the existing model/world, with max_steps<=128.
        """
        width = self.contract["hidden_size"]
        prefix_actions = list(prefix_actions)
        continuation_actions = None if continuation_actions is None else list(continuation_actions)
        if len(prefix_actions) >= self.env.max_steps:
            raise ValueError("Branch prefix must end before the episode deadline")
        delta = torch.zeros(1, width) if perturbation is None else torch.as_tensor(perturbation)
        if delta.shape != (1, width) or not torch.isfinite(delta).all():
            raise ValueError("Perturbation must match the complete recurrent state")
        delta = delta.to(device=self.device, dtype=next(self.model.parameters()).dtype)
        env = copy.copy(self.env)
        env.rng = np.random.default_rng(seed)
        original_schedule = (env.evidence_after_step, env.future_evidence)
        noise_rng = torch.Generator().manual_seed(seed)
        action_rng = torch.Generator().manual_seed(seed+1)
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            observation, info = env.reset(seed=seed)
            state = (torch.rand(1, width, generator=noise_rng)*.1).to(self.device)
            history = []

            def advance(observed, hidden, prescribed):
                noise = (torch.randn(1, width, generator=noise_rng)*self.contract["noise_std"]).to(self.device)
                inputs = torch.as_tensor(np.concatenate([observed.obs, observed.motion]), device=self.device).unsqueeze(0)
                activity, complete = self.model.backbone.rnn.cell(inputs, noise, (hidden, 0))
                if complete[1] != 0:
                    raise ValueError("Unrecorded recurrent state")
                probabilities = self.model.actor(activity).softmax(-1)[0].cpu()
                if prescribed is None:
                    action = int(probabilities.argmax() if greedy else torch.multinomial(probabilities, 1, generator=action_rng))
                else:
                    action = prescribed
                return action, complete[0], noise[0].cpu().numpy(), probabilities.numpy()

            for action in prefix_actions:
                chosen, state, noise, probabilities = advance(observation, state, action)
                previous = observation
                observation, reward, terminal, truncated, info = env.step(chosen)
                history.append({"obs": previous.obs.copy(), "signals": previous.motion.copy(),
                                "action": chosen, "noise": noise, "probabilities": probabilities,
                                "reward": reward, "event": info})
                if terminal or truncated:
                    raise ValueError("Branch prefix reaches a terminal or truncated state")
            snapshot = {"environment": env.clone_state(), "hidden": state.cpu().clone(),
                        "observation": {"obs": observation.obs.copy(), "signals": observation.motion.copy()},
                        "noise_rng": noise_rng.get_state().clone(), "action_rng": action_rng.get_state().clone(),
                        "history": history, "state_timing": "before_common_observation_update"}
            branches = {}
            for intervention, shift in (("sham", torch.zeros_like(delta)), ("perturbed", delta)):
                for evidence in ("available", "absent"):
                    env.evidence_after_step, env.future_evidence = original_schedule
                    env.restore_state(snapshot["environment"])
                    env.evidence_after_step, env.future_evidence = env.time+1, evidence
                    noise_rng.set_state(snapshot["noise_rng"])
                    action_rng.set_state(snapshot["action_rng"])
                    state = snapshot["hidden"].to(self.device)+shift
                    observed = type(observation)(snapshot["observation"]["obs"].copy(),
                                                 snapshot["observation"]["signals"].copy())
                    row = {"obs": [observed.obs.copy()], "signals": [observed.motion.copy()],
                           "initial_hidden": state.cpu().numpy().copy(), "actions": [], "rewards": [],
                           "noise": [], "probabilities": [], "activity": [], "events": [],
                           "evidence_after_step": env.evidence_after_step,
                           "continuation": "fixed_policy" if continuation_actions is None else "scripted_diagnostic"}
                    terminal = truncated = False
                    while not (terminal or truncated):
                        index = len(row["actions"])
                        if continuation_actions is not None and index >= len(continuation_actions):
                            raise ValueError("Scripted continuation ends before episode termination")
                        prescribed = None if continuation_actions is None else continuation_actions[index]
                        action, state, noise, probabilities = advance(observed, state, prescribed)
                        observed, reward, terminal, truncated, info = env.step(action)
                        row["actions"].append(action)
                        row["rewards"].append(reward)
                        row["noise"].append(noise)
                        row["probabilities"].append(probabilities)
                        row["activity"].append(state.cpu().numpy()[0].copy())
                        row["events"].append(info)
                        row["obs"].append(observed.obs.copy())
                        row["signals"].append(observed.motion.copy())
                    for key in ("obs", "signals", "actions", "rewards", "noise", "probabilities", "activity"):
                        row[key] = np.asarray(row[key])
                    row.update(terminated=terminal, truncated=truncated)
                    branches[intervention+"_"+evidence] = row
            return {"snapshot": snapshot, "branches": branches,
                    "scientific_boundary": "acute_frozen_policy_diagnostic_not_learning_feedback"}

    def save(self, path):
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        temporary = path.with_suffix(".partial")
        torch.save({"contract": self.contract, "protocol": self.protocol,
            "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(), "data_rng": self.rng.bit_generator.state,
            "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
            "updates": self.updates, "environment_transitions": self.environment_transitions}, temporary)
        temporary.replace(path)

    def load(self, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["contract"] != self.contract or checkpoint["protocol"] != self.protocol:
            raise ValueError("Active checkpoint contract or protocol differs")
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.rng.bit_generator.state = checkpoint["data_rng"]
        torch.set_rng_state(checkpoint["torch_rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], self.device)
        self.updates = checkpoint["updates"]
        self.environment_transitions = checkpoint["environment_transitions"]
