"""
Dreamer training and evaluation for discrete and continuous Gymnasium environments and DeepMind Control Suite
================================================================================
The project uses two files.
  - `model.py` implements the core Dreamer algorithm (Encoder, Decoder, RSSM, ActorCritic, and Dreamer).
  - `train.py` provides a shared Gymnasium and DMC environment wrapper, sequence replay, training, and evaluation.

Two ways to run
  1. Gymnasium discrete control (the default, with no MuJoCo dependency)
       python train.py --env-id CartPole-v1
  2. DeepMind Control Suite continuous control (official Dreamer benchmark protocol, action_repeat=2)
       python train.py --env-id dmc:cartpole_balance --total-env-steps 100000

Time-step alignment follows the official DreamerV2/V3 implementations.
  Every replay entry records the time step at which the agent receives observation o_t.
    - After an episode reset with `reset()`, store the initial observation and zero action and reward.
        (obs=o_0, prev_action=0, reward=0.0, cont=1.0, is_first=True)
    - Apply action `a_{t-1}` with `step()` and store the resulting `(o_t, r_t, terminated, truncated)` as follows.
        (obs=o_t, prev_action=a_{t-1}, reward=r_t,
         cont=0.0 if terminated else 1.0, is_first=False)

  Termination and truncation affect the continuation target differently.
    - `terminated=True` marks a genuine failure and sets `cont=0.0`.
    - `truncated=True` at a time limit (e.g., 500 or 1,000 steps) keeps `cont=1.0`.
================================================================================
"""

from __future__ import annotations

import argparse
import random
import time
from typing import Dict, List, Tuple, Union

import numpy as np
import torch

from model import Dreamer


# ============================================================================
# 1. Unified environment wrapper for Gymnasium and DeepMind Control Suite
# ============================================================================
class UnifiedEnv:
    """
    Expose Gymnasium and DeepMind Control Suite (`dmc:<domain>_<task>`) environments
    through a shared interface.
      - Attributes: `obs_dim`, `action_dim`, `continuous`, `action_repeat`
      - Methods: `reset(seed)`, `step(action)`, `sample_action()`, `close()`

    DeepMind Control Suite behavior
      - Concatenate dictionary observations (e.g., position and velocity) into a 1D vector in a fixed key order.
      - Use `action_repeat=2` for the official DreamerV1/V2/V3 benchmark protocol. Each decision advances
        MuJoCo by `action_repeat` physics steps and sums the rewards.
    """

    def __init__(self, env_id: str, action_repeat: int = 1, seed: int = 42) -> None:
        self.env_id = env_id
        self.action_repeat = max(1, int(action_repeat))
        self.is_dmc = env_id.startswith("dmc:")
        self._rng = np.random.default_rng(seed)

        if self.is_dmc:
            from dm_control import suite  # Import lazily so Gymnasium still works without dm_control

            # Parse dmc:cartpole_balance as domain="cartpole", task="balance"
            # Also support task names with underscores, such as dmc:cartpole_balance_sparse
            spec_str = env_id[len("dmc:") :]
            domain, task = spec_str.split("_", 1)
            self._domain, self._task = domain, task
            self._env = suite.load(
                domain_name=domain,
                task_name=task,
                task_kwargs={"random": seed},
            )
            obs_spec = self._env.observation_spec()
            act_spec = self._env.action_spec()
            self._obs_keys = list(obs_spec.keys())
            self.obs_dim = int(sum(int(np.prod(obs_spec[k].shape)) for k in self._obs_keys))
            self.action_dim = int(np.prod(act_spec.shape))
            self.action_low = act_spec.minimum.astype(np.float32)
            self.action_high = act_spec.maximum.astype(np.float32)
            self.continuous = True
        else:
            import gymnasium as gym

            self._env = gym.make(env_id)
            assert isinstance(self._env.observation_space, gym.spaces.Box), (
                "This implementation only supports vector observation spaces (Box)"
            )
            self.obs_dim = int(np.prod(self._env.observation_space.shape))
            if isinstance(self._env.action_space, gym.spaces.Discrete):
                self.continuous = False
                self.action_dim = int(self._env.action_space.n)
                self.action_low = None
                self.action_high = None
            elif isinstance(self._env.action_space, gym.spaces.Box):
                self.continuous = True
                self.action_dim = int(np.prod(self._env.action_space.shape))
                self.action_low = self._env.action_space.low.astype(np.float32)
                self.action_high = self._env.action_space.high.astype(np.float32)
            else:
                raise NotImplementedError(f"Unsupported action space: {self._env.action_space}")

    def _flatten_dmc_obs(self, obs_dict: Dict[str, np.ndarray]) -> np.ndarray:
        """Concatenate DMC dictionary observations into a contiguous float32 state vector."""
        parts = [np.asarray(obs_dict[k], dtype=np.float32).reshape(-1) for k in self._obs_keys]
        return np.concatenate(parts, axis=0)

    def _scale_action(self, action_norm: np.ndarray) -> np.ndarray:
        """Map a normalized policy action from [-1, 1] to the environment's action bounds [low, high]."""
        a = np.clip(np.asarray(action_norm, dtype=np.float32), -1.0, 1.0)
        return self.action_low + 0.5 * (a + 1.0) * (self.action_high - self.action_low)

    def sample_action(self) -> Union[int, np.ndarray]:
        """Sample a valid action uniformly. Continuous actions are vectors in the normalized range [-1, 1]."""
        if self.continuous:
            return self._rng.uniform(-1.0, 1.0, size=(self.action_dim,)).astype(np.float32)
        return int(self._rng.integers(0, self.action_dim))

    def reset(self, seed: int | None = None) -> np.ndarray:
        """Reset the environment and return the initial state vector o_0."""
        if self.is_dmc:
            if seed is not None:
                from dm_control import suite

                self._env = suite.load(
                    domain_name=self._domain,
                    task_name=self._task,
                    task_kwargs={"random": seed},
                )
            time_step = self._env.reset()
            return self._flatten_dmc_obs(time_step.observation)

        obs, _ = self._env.reset(seed=seed)
        return np.asarray(obs, dtype=np.float32).reshape(-1)

    def step(
        self, action: Union[int, np.ndarray]
    ) -> Tuple[np.ndarray, float, bool, bool, int]:
        """
        Apply one decision by repeating the action for up to `action_repeat` underlying physics steps.

        Returns:
            next_obs: State vector after the transition
            total_reward: Reward summed over the repeated steps
            terminated: Whether a genuine terminal state was reached
            truncated: Whether the episode reached its time limit
            env_steps_used: Number of underlying environment steps actually taken
        """
        total_reward = 0.0
        terminated = False
        truncated = False
        env_steps_used = 0
        next_obs = None

        if self.is_dmc:
            scaled_act = self._scale_action(action)
            for _ in range(self.action_repeat):
                time_step = self._env.step(scaled_act)
                env_steps_used += 1
                total_reward += float(time_step.reward or 0.0)
                next_obs = self._flatten_dmc_obs(time_step.observation)
                if time_step.last():
                    # In DMC, discount == 0.0 indicates termination due to failure. Any other value indicates time-limit truncation.
                    if time_step.discount == 0.0:
                        terminated = True
                    else:
                        truncated = True
                    break
            return next_obs, total_reward, terminated, truncated, env_steps_used

        env_act = self._scale_action(action) if self.continuous else int(action)
        for _ in range(self.action_repeat):
            obs, reward, term, trunc, _ = self._env.step(env_act)
            env_steps_used += 1
            total_reward += float(reward)
            next_obs = np.asarray(obs, dtype=np.float32).reshape(-1)
            if term or trunc:
                terminated = bool(term)
                truncated = bool(trunc)
                break
        return next_obs, total_reward, terminated, truncated, env_steps_used

    def close(self) -> None:
        if not self.is_dmc:
            self._env.close()


# ============================================================================
# 2. Sequence replay buffer with cross-episode sampling and is_first boundary markers
# ============================================================================
class SequenceReplayBuffer:
    """
    A ring buffer for time-series experience replay.

    Store consecutive episodes in order and mark the first frame of each new episode with `is_first`.
    In a sampled sequence of length `seq_len`, the RSSM resets its hidden state when it encounters `is_first=1`.
    This supports both short episodes (e.g., 15 steps early in CartPole training) and long episodes (e.g., 500 DMC decisions).
    """

    def __init__(self, capacity: int, obs_dim: int, action_dim: int) -> None:
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.prev_action = np.zeros((capacity, action_dim), dtype=np.float32)
        self.reward = np.zeros((capacity,), dtype=np.float32)
        self.cont = np.ones((capacity,), dtype=np.float32)
        self.is_first = np.zeros((capacity,), dtype=np.float32)

        self.ptr = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        prev_action: np.ndarray,
        reward: float,
        cont: float,
        is_first: bool,
    ) -> None:
        """Store one time step of experience."""
        self.obs[self.ptr] = obs
        self.prev_action[self.ptr] = prev_action
        self.reward[self.ptr] = float(reward)
        self.cont[self.ptr] = float(cont)
        self.is_first[self.ptr] = 1.0 if is_first else 0.0

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """Randomly sample a batch of contiguous sequences of length seq_len and shape (B, T, ...)."""
        if self.size < seq_len:
            raise ValueError(f"Not enough replay data: {self.size} frames < seq_len={seq_len}")

        if self.size < self.capacity:
            starts = np.random.randint(0, self.size - seq_len + 1, size=batch_size)
        else:
            valid_starts = []
            while len(valid_starts) < batch_size:
                s = np.random.randint(0, self.capacity)
                dist_to_ptr = (self.ptr - s) % self.capacity
                if dist_to_ptr == 0 or dist_to_ptr >= seq_len:
                    valid_starts.append(s)
            starts = np.array(valid_starts, dtype=np.int64)

        offsets = np.arange(seq_len, dtype=np.int64)[None, :]
        indices = (starts[:, None] + offsets) % self.capacity

        return {
            "obs": torch.as_tensor(self.obs[indices], device=device),
            "prev_action": torch.as_tensor(self.prev_action[indices], device=device),
            "reward": torch.as_tensor(self.reward[indices], device=device),
            "cont": torch.as_tensor(self.cont[indices], device=device),
            "is_first": torch.as_tensor(self.is_first[indices], device=device),
        }


# ============================================================================
# 3. Utilities and policy evaluation
# ============================================================================
def set_seed(seed: int) -> None:
    """Set random seeds to make experiments reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def action_to_buffer_vec(
    action: Union[int, np.ndarray],
    action_dim: int,
    continuous: bool,
) -> np.ndarray:
    """Convert actions to float32 vectors for replay, with one-hot encoding for discrete actions and a copy for continuous actions."""
    if continuous:
        return np.asarray(action, dtype=np.float32).reshape(action_dim)
    vec = np.zeros(action_dim, dtype=np.float32)
    vec[int(action)] = 1.0
    return vec


@torch.no_grad()
def evaluate_agent(
    agent: Dreamer,
    env_id: str,
    action_repeat: int,
    device: torch.device,
    num_episodes: int = 10,
    seed: int = 1000,
) -> Dict[str, float]:
    """Evaluate the current Dreamer policy in a separate environment with deterministic actions and no replay writes."""
    agent.eval()
    eval_env = UnifiedEnv(env_id=env_id, action_repeat=action_repeat, seed=seed)
    returns: List[float] = []

    for ep in range(num_episodes):
        obs = eval_env.reset(seed=seed + ep)
        stoch, hidden = agent.rssm.init_state(1, device)
        prev_action = torch.zeros(1, eval_env.action_dim, device=device)

        ep_return = 0.0
        done = False
        while not done:
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            action, prev_action, stoch, hidden = agent.act(
                obs=obs_tensor,
                prev_stoch=stoch,
                prev_hidden=hidden,
                prev_action=prev_action,
                deterministic=True,
            )
            obs, reward, terminated, truncated, _ = eval_env.step(action)
            ep_return += float(reward)
            done = terminated or truncated

        returns.append(ep_return)

    eval_env.close()
    agent.train()
    return {
        "mean": float(np.mean(returns)),
        "std": float(np.std(returns)),
        "min": float(np.min(returns)),
        "max": float(np.max(returns)),
    }


# ============================================================================
# 4. Main training loop
# ============================================================================
def train(args: argparse.Namespace) -> None:
    """Run Dreamer training from warm-up through online interaction, periodic updates, evaluation, and checkpointing."""
    set_seed(args.seed)
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")

    # Use benchmark-aligned DMC defaults when DMC-specific hyperparameters are unspecified
    is_dmc = args.env_id.startswith("dmc:")
    action_repeat = args.action_repeat if args.action_repeat is not None else (2 if is_dmc else 1)
    total_env_steps = (
        args.total_env_steps if args.total_env_steps is not None else (100000 if is_dmc else 15000)
    )
    seed_env_steps = (
        args.seed_env_steps if args.seed_env_steps is not None else (5000 if is_dmc else 800)
    )
    eval_every_env = (
        args.eval_every if args.eval_every is not None else (5000 if is_dmc else 1000)
    )
    seq_len = args.seq_len if args.seq_len is not None else (32 if is_dmc else 24)
    entropy_scale = (
        args.entropy_scale if args.entropy_scale is not None else (1e-4 if is_dmc else 3e-3)
    )
    cont_scale = args.cont_scale if args.cont_scale is not None else (1.0 if is_dmc else 10.0)
    early_stop_return = (
        args.early_stop_return
        if args.early_stop_return is not None
        else (990.0 if is_dmc else 495.0)
    )

    # Create the training environment
    env = UnifiedEnv(env_id=args.env_id, action_repeat=action_repeat, seed=args.seed)

    print("=" * 80)
    print(
        f"Dreamer (Vector-State, MLP-only) | Env: {args.env_id} | "
        f"Mode: {'Continuous (Dynamics Backprop)' if env.continuous else 'Discrete (REINFORCE)'}"
    )
    print(
        f"Device: {device} | obs_dim={env.obs_dim}, action_dim={env.action_dim}, "
        f"action_repeat={action_repeat}, total_env_steps={total_env_steps}, "
        f"seed_env_steps={seed_env_steps}, seed={args.seed}"
    )
    print("=" * 80)

    # Initialize the Dreamer agent and sequence replay buffer
    agent = Dreamer(
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
        continuous=env.continuous,
        enc_dim=args.enc_dim,
        stoch_dim=args.stoch_dim,
        hidden_dim=args.hidden_dim,
        mlp_dim=args.mlp_dim,
        imag_horizon=args.imag_horizon,
        imag_batch_size=args.imag_batch_size,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        kl_free_nats=args.kl_free_nats,
        kl_balance=args.kl_balance,
        cont_scale=cont_scale,
        entropy_scale=entropy_scale,
        world_lr=args.world_lr,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
    ).to(device)

    replay_buffer = SequenceReplayBuffer(
        capacity=args.buffer_capacity,
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
    )

    # Reset the environment and store the first episode's initial observation o_0 (is_first=True)
    obs = env.reset(seed=args.seed)
    zero_action_np = np.zeros(env.action_dim, dtype=np.float32)
    replay_buffer.add(obs=obs, prev_action=zero_action_np, reward=0.0, cont=1.0, is_first=True)

    stoch, hidden = agent.rssm.init_state(1, device)
    prev_action_tensor = torch.zeros(1, env.action_dim, device=device)

    env_steps = 0
    decision_steps = 0
    next_eval_step = max(seed_env_steps, eval_every_env)
    prefill_done = False

    ep_return = 0.0
    ep_count = 0
    recent_train_returns: List[float] = []
    latest_metrics: Dict[str, float] = {}
    best_eval_mean = -float("inf")
    consecutive_solved = 0
    start_time = time.time()

    while env_steps < total_env_steps:
        # --------------------------------------------------------------------
        # Step A. Take one decision step in the real environment (action_repeat underlying steps)
        # --------------------------------------------------------------------
        if env_steps < seed_env_steps:
            action = env.sample_action()
        else:
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            action, prev_action_tensor, stoch, hidden = agent.act(
                obs=obs_tensor,
                prev_stoch=stoch,
                prev_hidden=hidden,
                prev_action=prev_action_tensor,
                deterministic=False,
                explore_noise=args.explore_noise if env.continuous else 0.0,
            )

        next_obs, reward, terminated, truncated, steps_used = env.step(action)
        env_steps += steps_used
        decision_steps += 1
        done = terminated or truncated
        ep_return += float(reward)

        replay_buffer.add(
            obs=next_obs,
            prev_action=action_to_buffer_vec(action, env.action_dim, env.continuous),
            reward=float(reward),
            cont=0.0 if terminated else 1.0,
            is_first=False,
        )

        if done:
            ep_count += 1
            recent_train_returns.append(ep_return)
            if len(recent_train_returns) > 10:
                recent_train_returns.pop(0)

            obs = env.reset()
            replay_buffer.add(
                obs=obs,
                prev_action=zero_action_np,
                reward=0.0,
                cont=1.0,
                is_first=True,
            )
            stoch, hidden = agent.rssm.init_state(1, device)
            prev_action_tensor = torch.zeros(1, env.action_dim, device=device)
            ep_return = 0.0
        else:
            obs = next_obs

        # --------------------------------------------------------------------
        # Step B. Run the initial updates after warm-up, then update every train_every decision steps
        # --------------------------------------------------------------------
        if (not prefill_done) and env_steps >= seed_env_steps:
            prefill_done = True
            for _ in range(args.prefill_updates):
                batch = replay_buffer.sample(args.batch_size, seq_len, device)
                latest_metrics = agent.train_step(batch)
        elif prefill_done and (decision_steps % args.train_every == 0):
            for _ in range(args.train_steps):
                batch = replay_buffer.sample(args.batch_size, seq_len, device)
                latest_metrics = agent.train_step(batch)

        # --------------------------------------------------------------------
        # Step C. Evaluate at environment step milestones to match the official benchmark's x-axis
        # --------------------------------------------------------------------
        if prefill_done and (env_steps >= next_eval_step or env_steps >= total_env_steps):
            eval_stats = evaluate_agent(
                agent=agent,
                env_id=args.env_id,
                action_repeat=action_repeat,
                device=device,
                num_episodes=args.eval_episodes,
                seed=args.seed + 1000,
            )
            elapsed = time.time() - start_time
            train_mean = float(np.mean(recent_train_returns)) if recent_train_returns else 0.0

            print(
                f"[EnvSteps {env_steps:6d}/{total_env_steps} | Dec {decision_steps:5d} | "
                f"Ep {ep_count:4d} | {elapsed:5.1f}s] "
                f"Eval: {eval_stats['mean']:6.1f} ± {eval_stats['std']:5.1f} "
                f"(min={eval_stats['min']:5.1f}, max={eval_stats['max']:5.1f}) | "
                f"Train10: {train_mean:6.1f} | "
                f"WM_obs={latest_metrics.get('wm_obs_loss', 0.0):.4f} "
                f"WM_rew={latest_metrics.get('wm_reward_loss', 0.0):.4f} "
                f"KL={latest_metrics.get('wm_kl', 0.0):.2f}"
            )

            if eval_stats["mean"] > best_eval_mean:
                best_eval_mean = eval_stats["mean"]
                if args.save_path:
                    torch.save(agent.state_dict(), args.save_path)

            next_eval_step += eval_every_env

            if early_stop_return > 0 and eval_stats["mean"] >= early_stop_return:
                consecutive_solved += 1
                if consecutive_solved >= args.early_stop_patience:
                    print(
                        f"\n>>> Reached the target mean return in {consecutive_solved} consecutive evaluations. Target: "
                        f"{early_stop_return:.1f} (current EnvSteps={env_steps}). Stopping training early."
                    )
                    break
            else:
                consecutive_solved = 0

    env.close()

    # Run the final independent evaluation
    print("\n" + "=" * 80)
    final_stats = evaluate_agent(
        agent=agent,
        env_id=args.env_id,
        action_repeat=action_repeat,
        device=device,
        num_episodes=10 if is_dmc else 20,
        seed=args.seed + 2000,
    )
    print(
        f"Final evaluation ({10 if is_dmc else 20} episodes with a deterministic policy): "
        f"Mean return = {final_stats['mean']:.2f} ± {final_stats['std']:.2f} "
        f"(min={final_stats['min']:.1f}, max={final_stats['max']:.1f}) | "
        f"Best evaluation mean = {best_eval_mean:.2f} | Total EnvSteps = {env_steps}"
    )
    print("=" * 80)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dreamer (Vector-State, No-CNN) for Gymnasium & DMC"
    )
    # Environment and runtime options
    parser.add_argument(
        "--env-id",
        type=str,
        default="CartPole-v1",
        help="Environment name: a Gymnasium ID (e.g., CartPole-v1) or a DMC ID (e.g., dmc:cartpole_balance)",
    )
    parser.add_argument("--action-repeat", type=int, default=None, help="Number of action repeats (default: 2 for DMC, 1 for Gymnasium)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--cpu", action="store_true", help="Force CPU use")
    parser.add_argument("--save-path", type=str, default="", help="Optional path for saving the best model weights")

    # Training and sampling schedules use underlying environment steps (env_steps) to align with the official benchmark
    parser.add_argument("--total-env-steps", type=int, default=None, help="Total underlying environment steps (default: 100k for DMC, 15k for Gymnasium)")
    parser.add_argument("--seed-env-steps", type=int, default=None, help="Random exploration warm-up steps (default: 5k for DMC, 800 for Gymnasium)")
    parser.add_argument("--prefill-updates", type=int, default=100, help="Number of initial updates after warm-up")
    parser.add_argument("--train-every", type=int, default=5, help="Number of decision steps between training updates")
    parser.add_argument("--train-steps", type=int, default=1, help="Number of gradient updates per training interval")
    parser.add_argument("--eval-every", type=int, default=None, help="Number of underlying environment steps between evaluations")
    parser.add_argument("--eval-episodes", type=int, default=10, help="Number of episodes per evaluation")
    parser.add_argument("--early-stop-return", type=float, default=None, help="Mean evaluation return threshold for early stopping (<=0 disables it)")
    parser.add_argument("--early-stop-patience", type=int, default=1, help="Number of consecutive evaluations that must meet the early stopping threshold")

    # Replay buffer and sequence batch sizes
    parser.add_argument("--buffer-capacity", type=int, default=200000, help="Replay buffer capacity in frames")
    parser.add_argument("--batch-size", type=int, default=32, help="Number of sampled sequences per batch (B)")
    parser.add_argument("--seq-len", type=int, default=None, help="Length of each sequence in time steps (T)")

    # Dreamer model and algorithm hyperparameters
    parser.add_argument("--enc-dim", type=int, default=64, help="Observation embedding dimension")
    parser.add_argument("--stoch-dim", type=int, default=16, help="RSSM stochastic latent dimension")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Dimension of the RSSM GRU's deterministic hidden state")
    parser.add_argument("--mlp-dim", type=int, default=128, help="Hidden layer width for each MLP")
    parser.add_argument("--imag-horizon", type=int, default=15, help="Number of imagined latent steps (H)")
    parser.add_argument("--imag-batch-size", type=int, default=256, help="Number of parallel imagination starting states (N)")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor γ")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="λ-return mixing coefficient")
    parser.add_argument("--kl-free-nats", type=float, default=1.0, help="KL divergence floor (free nats)")
    parser.add_argument("--kl-balance", type=float, default=0.8, help="KL balancing weight α for the dynamics term")
    parser.add_argument("--cont-scale", type=float, default=None, help="Continuation prediction loss weight")
    parser.add_argument("--entropy-scale", type=float, default=None, help="Policy entropy regularization coefficient")
    parser.add_argument("--explore-noise", type=float, default=0.3, help="Standard deviation of additional exploration noise for continuous actions during training")
    parser.add_argument("--world-lr", type=float, default=6e-4, help="World model learning rate")
    parser.add_argument("--actor-lr", type=float, default=1e-4, help="Actor learning rate")
    parser.add_argument("--critic-lr", type=float, default=3e-4, help="Critic learning rate")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
