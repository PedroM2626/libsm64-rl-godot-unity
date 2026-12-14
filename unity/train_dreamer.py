"""Simplified Dreamer training for the Mario parkour scene (DreamerParkour).

This is a compact world-model agent in the style of Dreamer, written in PyTorch. It is
not an implementation of DreamerV3: the latent state is a diagonal Gaussian and none of
the V3 robustness techniques (symlog, two-hot targets, categorical latents) are used.

- World model: RSSM with observation, reward and episode-continuation heads.
- Behavior: actor and critic trained on trajectories imagined from replayed states,
  with lambda-returns and a target critic.
- All Marios share the weights; each keeps its own recurrent state.
- MLflow and TensorBoard logging; ONNX export for inference from Python.

Models are saved to models/<run-id>/; continue a run with --run-id <run-id> --resume.
"""

import argparse
import copy
import os
from collections import deque
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Bernoulli, Normal


OBS_DIM = 47      # MarioDreamerAgent vector observations
ACTION_DIM = 5    # joystick x, joystick y, jump, kick, stomp
HIDDEN_DIM = 256
STATE_DIM = 32


def mlp(in_dim, out_dim, hidden=HIDDEN_DIM):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, out_dim))


# ============================================================================
# World model and behavior networks
# ============================================================================

class RSSM(nn.Module):
    """Recurrent State-Space Model.

    h_t = f(h_{t-1}, z_{t-1}, a_{t-1})
    prior     p(z_t | h_t)
    posterior q(z_t | h_t, x_t)
    """

    def __init__(self):
        super().__init__()
        self.recurrent = nn.GRUCell(STATE_DIM + ACTION_DIM, HIDDEN_DIM)
        self.prior = nn.Linear(HIDDEN_DIM, STATE_DIM * 2)
        self.posterior = nn.Sequential(nn.Linear(HIDDEN_DIM + OBS_DIM, HIDDEN_DIM), nn.ReLU(),
                                       nn.Linear(HIDDEN_DIM, STATE_DIM * 2))

    def init_state(self, batch_size, device):
        return (torch.zeros(batch_size, HIDDEN_DIM, device=device),
                torch.zeros(batch_size, STATE_DIM, device=device))

    @staticmethod
    def _gaussian(params):
        mean, raw_std = params.chunk(2, dim=-1)
        return mean, F.softplus(raw_std) + 0.1

    def imagine(self, h_prev, z_prev, action):
        """One step without an observation (prior)."""
        h = self.recurrent(torch.cat([z_prev, action], dim=-1), h_prev)
        mean, std = self._gaussian(self.prior(h))
        return h, mean + std * torch.randn_like(mean), mean, std

    def observe(self, h_prev, z_prev, action, obs, sample=True):
        """One step with the observation that followed the action (posterior)."""
        h = self.recurrent(torch.cat([z_prev, action], dim=-1), h_prev)
        mean, std = self._gaussian(self.posterior(torch.cat([h, obs], dim=-1)))
        z = mean + std * torch.randn_like(mean) if sample else mean
        return h, z, mean, std


class Actor(nn.Module):
    """Policy over the latent state: Gaussian joystick and three Bernoulli buttons."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(HIDDEN_DIM + STATE_DIM, HIDDEN_DIM), nn.ReLU(),
                                  nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.ReLU())
        self.mean = nn.Linear(HIDDEN_DIM, 2)
        self.std = nn.Linear(HIDDEN_DIM, 2)
        self.buttons = nn.Linear(HIDDEN_DIM, 3)

    def forward(self, h, z):
        features = self.body(torch.cat([h, z], dim=-1))
        return (torch.tanh(self.mean(features)),
                F.softplus(self.std(features)) + 0.01,
                self.buttons(features))

    def sample(self, h, z, deterministic=False):
        """Returns (action, entropy). Gradients flow into the action (reparameterized
        joystick, straight-through buttons)."""
        mean, std, logits = self(h, z)
        stick = Normal(mean, std)
        buttons = Bernoulli(logits=logits)
        entropy = stick.entropy().sum(-1) + buttons.entropy().sum(-1)
        if deterministic:
            return torch.cat([mean, (logits > 0).float()], dim=-1), entropy
        probs = buttons.probs
        pressed = buttons.sample() + probs - probs.detach()
        return torch.cat([stick.rsample().clamp(-1, 1), pressed], dim=-1), entropy


class DreamerAgent:
    def __init__(self, device="cpu", learning_rate=1e-4, gamma=0.99, lambda_=0.95,
                 entropy_scale=3e-3):
        self.device = device
        self.gamma = gamma
        self.lambda_ = lambda_
        self.entropy_scale = entropy_scale

        latent = HIDDEN_DIM + STATE_DIM
        self.rssm = RSSM().to(device)
        self.obs_decoder = mlp(latent, OBS_DIM).to(device)
        self.reward_head = mlp(latent, 1).to(device)
        self.continue_head = mlp(latent, 1).to(device)  # logit of "episode goes on"
        self.actor = Actor().to(device)
        self.critic = mlp(latent, 1).to(device)
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)

        self.world_params = [p for module in (self.rssm, self.obs_decoder,
                                              self.reward_head, self.continue_head)
                             for p in module.parameters()]
        self.world_optimizer = optim.Adam(self.world_params, lr=learning_rate)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=learning_rate)

    # -- acting ---------------------------------------------------------------
    def initial_state(self):
        h, z = self.rssm.init_state(1, self.device)
        return h, z, torch.zeros(1, ACTION_DIM, device=self.device)

    @torch.no_grad()
    def act(self, state, obs, deterministic=False):
        """Returns (new_state, action as a numpy vector)."""
        h, z, prev_action = state
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        h, z, _, _ = self.rssm.observe(h, z, prev_action, obs_t)
        action, _ = self.actor.sample(h, z, deterministic)
        return (h, z, action), action.cpu().numpy()[0]

    # -- training -------------------------------------------------------------
    def train_world_model(self, obs, prev_actions, rewards, firsts, terminals):
        """All inputs are [batch, time, ...]. Returns (metrics, h states, z states)."""
        batch_size, seq_len = obs.shape[:2]
        h, z = self.rssm.init_state(batch_size, self.device)
        hs, zs, kls = [], [], []
        for t in range(seq_len):
            keep = 1.0 - firsts[:, t:t + 1]  # forget the previous episode at its boundary
            h, z, prev_action = h * keep, z * keep, prev_actions[:, t] * keep
            h_next, z_next, post_mean, post_std = self.rssm.observe(h, z, prev_action, obs[:, t])
            prior_mean, prior_std = self.rssm._gaussian(self.rssm.prior(h_next))
            kls.append(torch.distributions.kl_divergence(
                Normal(post_mean, post_std), Normal(prior_mean, prior_std)).sum(-1))
            h, z = h_next, z_next
            hs.append(h)
            zs.append(z)

        hs, zs = torch.stack(hs, dim=1), torch.stack(zs, dim=1)
        features = torch.cat([hs, zs], dim=-1)
        obs_loss = F.mse_loss(self.obs_decoder(features), obs)
        reward_loss = F.mse_loss(self.reward_head(features).squeeze(-1), rewards)
        continue_loss = F.binary_cross_entropy_with_logits(
            self.continue_head(features).squeeze(-1), 1.0 - terminals)
        kl_loss = torch.stack(kls, dim=1).mean()
        total = obs_loss + reward_loss + continue_loss + 0.1 * kl_loss

        self.world_optimizer.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(self.world_params, 100.0)
        self.world_optimizer.step()

        metrics = {"world_model/obs_loss": obs_loss.item(),
                   "world_model/reward_loss": reward_loss.item(),
                   "world_model/continue_loss": continue_loss.item(),
                   "world_model/kl_loss": kl_loss.item(),
                   "world_model/total_loss": total.item()}
        return metrics, hs.detach().flatten(0, 1), zs.detach().flatten(0, 1)

    def train_behavior(self, start_h, start_z, horizon):
        """Trains actor and critic on trajectories imagined from the given states."""
        h, z = start_h, start_z
        states, next_states, entropies = [], [], []
        for _ in range(horizon):
            states.append(torch.cat([h, z], dim=-1).detach())
            action, entropy = self.actor.sample(h.detach(), z.detach())
            h, z, _, _ = self.rssm.imagine(h, z, action)
            next_states.append(torch.cat([h, z], dim=-1))
            entropies.append(entropy)

        states = torch.stack(states, dim=1)            # [B, H, latent]
        next_states = torch.stack(next_states, dim=1)  # [B, H, latent]
        rewards = self.reward_head(next_states).squeeze(-1)
        discounts = self.gamma * torch.sigmoid(self.continue_head(next_states).squeeze(-1))
        values = self.target_critic(next_states).squeeze(-1)

        # lambda-returns, bootstrapped with the value of the last imagined state
        returns = [rewards[:, -1] + discounts[:, -1] * values[:, -1]]
        for t in reversed(range(horizon - 1)):
            returns.insert(0, rewards[:, t] + discounts[:, t] * (
                (1 - self.lambda_) * values[:, t] + self.lambda_ * returns[0]))
        returns = torch.stack(returns, dim=1)

        # Steps that follow a predicted episode end weigh less.
        weights = torch.cumprod(torch.cat(
            [torch.ones_like(discounts[:, :1]), discounts[:, :-1]], dim=1), dim=1).detach()

        actor_loss = -(weights * (returns + self.entropy_scale
                                  * torch.stack(entropies, dim=1))).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 100.0)
        self.actor_optimizer.step()

        critic_loss = (weights * (self.critic(states).squeeze(-1) - returns.detach()) ** 2).mean()
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 100.0)
        self.critic_optimizer.step()

        with torch.no_grad():
            for param, target in zip(self.critic.parameters(), self.target_critic.parameters()):
                target.lerp_(param, 0.01)

        return {"policy/actor_loss": actor_loss.item(),
                "policy/critic_loss": critic_loss.item(),
                "policy/returns_mean": returns.mean().item()}

    # -- persistence ----------------------------------------------------------
    _STATEFUL = ("rssm", "obs_decoder", "reward_head", "continue_head", "actor", "critic",
                 "target_critic", "world_optimizer", "actor_optimizer", "critic_optimizer")

    def save(self, path):
        torch.save({name: getattr(self, name).state_dict() for name in self._STATEFUL}, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        for name in self._STATEFUL:
            getattr(self, name).load_state_dict(checkpoint[name])


class ReplayBuffer:
    """One stream of steps per Mario, so sampled sequences never mix agents.

    A step is (obs, action that led to obs, reward received with obs, is_first, is_terminal).
    """

    def __init__(self, capacity, seq_len):
        self.capacity = capacity
        self.seq_len = seq_len
        self.streams = {}
        self.size = 0

    def add(self, key, obs, prev_action, reward, is_first, is_terminal):
        self.streams.setdefault(key, deque()).append(
            (obs, prev_action, reward, is_first, is_terminal))
        self.size += 1
        if self.size > self.capacity:
            max(self.streams.values(), key=len).popleft()
            self.size -= 1

    def __len__(self):
        return self.size

    def can_sample(self):
        return (self.size >= self.seq_len * 8
                and any(len(s) >= self.seq_len for s in self.streams.values()))

    def sample(self, batch_size, device):
        """Returns [batch, time, ...] tensors, sampled with replacement."""
        streams = [s for s in self.streams.values() if len(s) >= self.seq_len]
        starts = np.array([len(s) - self.seq_len + 1 for s in streams], dtype=np.float64)
        sequences = []
        for i in np.random.choice(len(streams), size=batch_size, p=starts / starts.sum()):
            start = np.random.randint(int(starts[i]))
            sequences.append([streams[i][start + t] for t in range(self.seq_len)])

        def column(index):
            data = np.asarray([[step[index] for step in seq] for seq in sequences], dtype=np.float32)
            return torch.from_numpy(data).to(device)

        return tuple(column(i) for i in range(5))


def export_onnx(agent, path):
    """Exports the recurrent policy for inference from Python.

    The model takes (obs, h_prev, z_prev, prev_action) and returns (action, next_h,
    next_z). It is NOT a Unity Barracuda / ML-Agents model: ML-Agents expects a
    stateless observation-to-action network. To run a policy inside Unity, train the
    behavior with ML-Agents instead.
    """
    class RecurrentPolicy(nn.Module):
        def __init__(self, rssm, actor):
            super().__init__()
            self.rssm = rssm
            self.actor = actor

        def forward(self, obs, h_prev, z_prev, prev_action):
            h, z, _, _ = self.rssm.observe(h_prev, z_prev, prev_action, obs, sample=False)
            mean, _, logits = self.actor(h, z)
            return torch.cat([mean, (logits > 0).float()], dim=-1), h, z

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    h, z, action = agent.initial_state()
    torch.onnx.export(
        RecurrentPolicy(agent.rssm, agent.actor),
        (torch.zeros(1, OBS_DIM, device=agent.device), h, z, action),
        path,
        opset_version=11,
        input_names=["obs", "h_prev", "z_prev", "prev_action"],
        output_names=["action", "next_h", "next_z"],
    )
    print(f"[OK] Dreamer ONNX (Python inference only, not Barracuda) -> {path}")


def to_action_tuple(actions):
    """[N, 5] policy actions -> ML-Agents ActionTuple (2 continuous, 3 binary branches)."""
    actions = np.asarray(actions, dtype=np.float32)
    from mlagents_envs.base_env import ActionTuple
    return ActionTuple(continuous=actions[:, :2],
                       discrete=(actions[:, 2:] > 0.5).astype(np.int32))


class Trainer:
    """Drives the Unity scene, fills the replay buffer and updates the networks."""

    def __init__(self, env, agent, args, tb_writer):
        self.env = env
        self.agent = agent
        self.args = args
        self.tb = tb_writer
        self.buffer = ReplayBuffer(args.capacity, args.seq_len)
        self.states = {}   # agent key -> recurrent state
        self.rewards = {}  # agent key -> running episode reward
        self.lengths = {}
        self.finished = deque(maxlen=50)
        self.step = 0
        self.episode = 0
        self.saved_at_episode = 0
        self.model_dir = os.path.join("models", args.run_id)

    def run(self):
        while self.args.max_steps <= 0 or self.step < self.args.max_steps:
            self._interact()
            self.step += 1
            if self.step % self.args.train_every == 0 and self.buffer.can_sample():
                self._learn()
            if self.episode - self.saved_at_episode >= 50:
                self.save()
            if self.step % 1000 == 0 and self.finished:
                rewards, lengths = zip(*self.finished)
                print(f"[Progress] Step: {self.step} | Episodes: {self.episode} | "
                      f"Avg Reward: {np.mean(rewards):.2f} | Avg Length: {np.mean(lengths):.1f}")

    def _interact(self):
        # Read every step: the scene spawns its Marios shortly after loading.
        for name in list(self.env.behavior_specs):
            decisions, terminals = self.env.get_steps(name)
            for i, agent_id in enumerate(terminals.agent_id):
                self._finish((name, int(agent_id)), terminals.obs[0][i], float(terminals.reward[i]))

            actions = []
            for i, agent_id in enumerate(decisions.agent_id):
                actions.append(self._decide((name, int(agent_id)), decisions.obs[0][i],
                                            float(decisions.reward[i])))
            if actions:
                self.env.set_actions(name, to_action_tuple(actions))
        self.env.step()

    def _decide(self, key, obs, reward):
        first = key not in self.states
        if first:
            self.states[key] = self.agent.initial_state()
            self.rewards[key], self.lengths[key] = 0.0, 0
        prev_action = self.states[key][2].cpu().numpy()[0]
        self.buffer.add(key, obs, prev_action, reward, first, False)
        self.rewards[key] += reward
        self.lengths[key] += 1
        self.states[key], action = self.agent.act(self.states[key], obs)
        return action

    def _finish(self, key, obs, reward):
        if key not in self.states:
            return
        prev_action = self.states.pop(key)[2].cpu().numpy()[0]
        self.buffer.add(key, obs, prev_action, reward, False, True)
        total = self.rewards.pop(key) + reward
        length = self.lengths.pop(key)
        self.episode += 1
        self.finished.append((total, length))
        behavior = key[0].split("?")[0]
        print(f"[{behavior} #{key[1]}] Ep {self.episode} | Reward: {total:.2f} | "
              f"Steps: {length} | Total steps: {self.step}")
        import mlflow
        mlflow.log_metric(f"{behavior}_reward", total, step=self.episode)
        mlflow.log_metric(f"{behavior}_length", length, step=self.episode)
        self.tb.add_scalar(f"Rewards/{behavior}", total, self.episode)
        self.tb.add_scalar(f"EpisodeLength/{behavior}", length, self.episode)

    def _learn(self):
        batch_size = min(self.args.batch_size, max(8, len(self.buffer) // self.args.seq_len))
        batch = self.buffer.sample(batch_size, self.agent.device)
        metrics, hs, zs = self.agent.train_world_model(*batch)
        picked = torch.randperm(len(hs), device=hs.device)[:self.args.imagine_batch]
        metrics.update(self.agent.train_behavior(hs[picked], zs[picked], self.args.horizon))
        for key, value in metrics.items():
            self.tb.add_scalar(key, value, self.step)

    def save(self):
        os.makedirs(self.model_dir, exist_ok=True)
        self.agent.save(os.path.join(self.model_dir, "dreamer_model.pt"))
        try:
            export_onnx(self.agent, os.path.join(self.model_dir, "dreamer_actor.onnx"))
        except Exception as e:  # the checkpoint above is what matters
            print(f"[!] ONNX export failed: {e}")
        self.saved_at_episode = self.episode


def main():
    parser = argparse.ArgumentParser(description="Simplified Dreamer training for Mario parkour")
    parser.add_argument("--env", default=None, help="Unity player (omit to use the Editor)")
    parser.add_argument("--run-id", default=f"DreamerParkour_{datetime.now():%Y%m%d_%H%M%S}")
    parser.add_argument("--resume", action="store_true", help="Continue the run given by --run-id")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing run")
    parser.add_argument("--tb-logdir", default="./tensorboard_logs", help="TensorBoard log directory")
    parser.add_argument("--time-scale", type=float, default=3.0, help="Unity time scale")
    parser.add_argument("--batch-size", type=int, default=256, help="Sequences per world model update")
    parser.add_argument("--seq-len", type=int, default=50, help="Sequence length for the world model")
    parser.add_argument("--horizon", type=int, default=15, help="Imagination horizon")
    parser.add_argument("--imagine-batch", type=int, default=256, help="Imagined trajectories per update")
    parser.add_argument("--train-every", type=int, default=50, help="Environment steps between updates")
    parser.add_argument("--capacity", type=int, default=200000, help="Replay buffer size in steps")
    parser.add_argument("--max-steps", type=int, default=0, help="Stop after this many environment steps (0 = until Ctrl+C)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-graphics", action="store_true", help="Run the Unity player without rendering")
    parser.add_argument("--timeout", type=int, default=300, help="Unity connection timeout in seconds")
    args = parser.parse_args()

    import mlflow
    from torch.utils.tensorboard import SummaryWriter
    from mlagents_envs.environment import UnityEnvironment
    from mlagents_envs.exception import UnityCommunicatorStoppedException
    from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

    model_path = os.path.join("models", args.run_id, "dreamer_model.pt")
    if os.path.exists(model_path) and not (args.resume or args.force):
        parser.error(f"{model_path} already exists: pass --resume or --force")

    agent = DreamerAgent(device=args.device)
    if args.resume and not args.force:
        if not os.path.exists(model_path):
            parser.error(f"nothing to resume: {model_path} does not exist")
        print(f"[*] Loading {model_path}")
        agent.load(model_path)

    print(f"[*] Run ID: {args.run_id} | device: {args.device}")
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Mario_DreamerParkour")
    tb_writer = SummaryWriter(log_dir=os.path.join(args.tb_logdir, args.run_id))

    with mlflow.start_run(run_name=args.run_id):
        mlflow.log_params({"framework": "Simplified Dreamer (PyTorch)", "scene": "DreamerParkour",
                           "time_scale": args.time_scale, "batch_size": args.batch_size,
                           "seq_len": args.seq_len, "horizon": args.horizon,
                           "device": args.device, "buffer_capacity": args.capacity})

        if args.env is None:
            print("[*] Press Play in the Unity Editor when the connection message appears.")
        channel = EngineConfigurationChannel()
        channel.set_configuration_parameters(time_scale=args.time_scale)
        env = UnityEnvironment(file_name=args.env, side_channels=[channel],
                               no_graphics=args.no_graphics, timeout_wait=args.timeout)
        trainer = Trainer(env, agent, args, tb_writer)
        try:
            env.reset()
            trainer.run()
        except KeyboardInterrupt:
            print("[!] Training interrupted by user.")
        except UnityCommunicatorStoppedException:
            print("[!] Unity closed the connection.")
        finally:
            print("[*] Saving the final model...")
            trainer.save()
            mlflow.log_artifacts(trainer.model_dir, "models_final")
            env.close()
            tb_writer.close()
    print("[*] Training finished.")


if __name__ == "__main__":
    main()
