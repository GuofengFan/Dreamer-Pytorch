"""
Core Dreamer implementation for low-dimensional state sequences (vector inputs, no convolutions)
================================================================================
Reference papers and public implementations
  1. DreamerV1: Hafner et al., "Dream to Control: Learning Behaviors by Latent
     Imagination", ICLR 2020. (Continuous Gaussian RSSM, backpropagation through imagined dynamics, λ-returns)
  2. DreamerV2: Hafner et al., "Mastering Atari with Discrete World Models",
     ICLR 2021. (KL balancing, target critic, and REINFORCE with entropy regularization for discrete actions)
  3. DreamerV3: Hafner et al., "Mastering Diverse Domains through World Models",
     2023. (Percentile-based return normalization and episode boundary resets with is_first)

The `continuous` flag selects between two action spaces that share the same world model.
  - Discrete actions (e.g., Gymnasium CartPole-v1)
      The actor outputs a Categorical distribution and learns with unbiased REINFORCE, a value baseline, and entropy regularization.
  - Continuous actions (e.g., DeepMind Control Suite cartpole_balance)
      The actor outputs a TanhNormal distribution with reparameterized sampling a = tanh(μ + σ·ε).
      Behavior learning uses Dreamer's **backpropagation through imagined latent dynamics**.
      Freeze the world model and target critic parameters so the analytic gradient of the λ-return
      flows back to the actor through H steps of RSSM prior rollout.
Tensor dimensions
  - B: Batch size
  - T: Sequence length
  - H: Imagination horizon
  - N: Number of parallel imagined trajectories (N <= B * T)
================================================================================
"""

from __future__ import annotations

import copy
from typing import Dict, Iterable, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Categorical, Independent, Normal, kl_divergence


# ============================================================================
# Context manager that temporarily freezes world model parameters during continuous-action imagination backpropagation
# ============================================================================
class _FreezeModules:
    """
    Temporarily disable `requires_grad` for the given modules and restore it when leaving the context.

    Gradient flow in DreamerV1/V2/V3 continuous control
      The world model parameters stay fixed during the actor update, while gradients still flow
      through the RSSM, reward predictor, and target critic to the actor's
      reparameterized action a_t. Freezing weights skips weight gradient computation and preserves input gradients.
    """

    def __init__(self, modules: Iterable[nn.Module]) -> None:
        self.modules = list(modules)
        self.prev_states = []

    def __enter__(self) -> None:
        self.prev_states = []
        for m in self.modules:
            for p in m.parameters():
                self.prev_states.append((p, p.requires_grad))
                p.requires_grad_(False)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for p, prev in self.prev_states:
            p.requires_grad_(prev)


# ============================================================================
# 1. State encoder and decoder (MLPs for state vector sequences, with no convolutions)
# ============================================================================
class Encoder(nn.Module):
    """
    Encode the raw low-dimensional observation o_t into the feature embedding e_t.

    Use a fully connected MLP with LayerNorm and ELU in place of the Conv2d layers in image-based Dreamer.
    Example inputs include CartPole's 4-dimensional state and DMC cartpole_balance's 5-dimensional proprioceptive state.
    """

    def __init__(self, obs_dim: int, enc_dim: int = 64, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, enc_dim),
            nn.LayerNorm(enc_dim),
            nn.ELU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs: Observation tensor of shape (..., obs_dim)
        Returns:
            obs_enc: Encoded feature e_t of shape (..., enc_dim)
        """
        return self.net(obs)


class Decoder(nn.Module):
    r"""
    Reconstruct the original observation \hat{o}_t from the latent feature s_t = [h_t, z_t].

    The reconstruction objective encourages the RSSM latent state to retain information needed to model the environment dynamics.
    For a unit-variance Gaussian reconstruction distribution N(\hat{o}_t, I), the negative log-likelihood corresponds to
    0.5 * sum((o_t - \hat{o}_t)^2), half the sum of squared errors across dimensions.
    """

    def __init__(self, feat_dim: int, obs_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, obs_dim),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        r"""
        Args:
            feat: Concatenated latent feature [h_t, z_t] of shape (..., feat_dim)
        Returns:
            pred_obs: Predicted observation mean \hat{o}_t of shape (..., obs_dim)
        """
        return self.net(feat)


class MLPHead(nn.Module):
    """
    Shared scalar prediction head for RewardPredictor and ContinuePredictor.
    Take the latent feature s_t = [h_t, z_t] and output a scalar prediction or Bernoulli logits.
    """

    def __init__(self, feat_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat: Latent feature [h_t, z_t] of shape (..., feat_dim)
        Returns:
            out: Scalar output of shape (...,)
        """
        return self.net(feat).squeeze(-1)


# ============================================================================
# 2. Recurrent State-Space Model (RSSM)
# ============================================================================
class RSSM(nn.Module):
    """
    Dreamer's core world model, the recurrent state-space model (RSSM).

    The latent state has two components.
      - Deterministic recurrent state h_t (hidden_dim): The GRU maintains long-term deterministic history.
      - Stochastic latent state z_t (stoch_dim): Samples from a diagonal Gaussian capture environmental uncertainty.

    The RSSM contains three submodels.
      1. Deterministic transition (GRU): h_t = f(h_{t-1}, z_{t-1}, a_{t-1})
      2. Prior transition: p(z_t | h_t) imagines the next latent state without a real observation.
      3. Posterior representation: q(z_t | h_t, e_t) uses the real observation embedding e_t to refine the latent state.
    """

    def __init__(
        self,
        enc_dim: int,
        stoch_dim: int,
        hidden_dim: int,
        action_dim: int,
        mlp_dim: int = 128,
        min_std: float = 0.1,
    ) -> None:
        super().__init__()
        self.enc_dim = enc_dim
        self.stoch_dim = stoch_dim
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.min_std = min_std

        # Total dimension of the concatenated feature [h_t, z_t], used by the decoder, prediction heads, and actor-critic
        self.feat_dim = hidden_dim + stoch_dim

        # Following Dreamer's implementation, embed [z_{t-1}, a_{t-1}] with a linear layer and ELU before passing it to GRUCell
        self.state_action_embed = nn.Sequential(
            nn.Linear(stoch_dim + action_dim, hidden_dim),
            nn.ELU(),
        )
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)

        # The prior network p(z_t | h_t) outputs Gaussian parameters (mean, raw_std)
        self.prior = nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim),
            nn.ELU(),
            nn.Linear(mlp_dim, 2 * stoch_dim),
        )

        # The posterior network q(z_t | h_t, e_t) combines the deterministic state h_t and the current observation embedding e_t
        self.posterior = nn.Sequential(
            nn.Linear(hidden_dim + enc_dim, mlp_dim),
            nn.ELU(),
            nn.Linear(mlp_dim, 2 * stoch_dim),
        )

    def init_state(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Initialize the stochastic latent state z_0 and deterministic state h_0 to zero."""
        stoch = torch.zeros(batch_size, self.stoch_dim, device=device)
        hidden = torch.zeros(batch_size, self.hidden_dim, device=device)
        return stoch, hidden

    @staticmethod
    def get_feat(hidden: torch.Tensor, stoch: torch.Tensor) -> torch.Tensor:
        """Concatenate the deterministic state h_t and stochastic state z_t to form s_t = [h_t, z_t]."""
        return torch.cat([hidden, stoch], dim=-1)

    def _build_dist(self, stats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Independent]:
        """
        Split the network output of size 2 * stoch_dim into a mean and standard deviation to construct a diagonal Gaussian.
        Use Independent(..., 1) so log_prob and kl_divergence sum over the last dimension.
        """
        mean, raw_std = torch.chunk(stats, 2, dim=-1)
        # Clamp raw_std to prevent softplus overflow and apply min_std=0.1 to prevent distribution collapse
        std = F.softplus(torch.clamp(raw_std, -10.0, 10.0)) + self.min_std
        dist = Independent(Normal(loc=mean, scale=std), 1)
        return mean, std, dist

    def step_prior(
        self,
        prev_stoch: torch.Tensor,
        prev_action: torch.Tensor,
        prev_hidden: torch.Tensor,
        *,
        use_mean: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Advance the prior by one step during latent imagination without a real observation.

        Transition: (z_{t-1}, a_{t-1}, h_{t-1}) -> GRU -> h_t -> Prior -> z_t ~ p(z_t | h_t)

        Args:
            prev_stoch: Previous stochastic state z_{t-1} of shape (B, stoch_dim)
            prev_action: Previous action of shape (B, action_dim), one-hot for discrete actions or real-valued for continuous actions
            prev_hidden: Previous deterministic state h_{t-1} of shape (B, hidden_dim)
        Returns:
            stoch: Sampled prior stochastic state z_t of shape (B, stoch_dim)
            hidden: Updated deterministic state h_t of shape (B, hidden_dim)
            (mean, std): Prior Gaussian parameters for computing the KL divergence
        """
        gru_in = self.state_action_embed(torch.cat([prev_stoch, prev_action], dim=-1))
        hidden = self.gru(gru_in, prev_hidden)
        prior_stats = self.prior(hidden)
        mean, std, dist = self._build_dist(prior_stats)
        # Use reparameterized sampling with rsample() so continuous-action imagination gradients can flow through the stochastic state z_t
        stoch = mean if use_mean else dist.rsample()
        return stoch, hidden, (mean, std)

    def step_posterior(
        self,
        prev_stoch: torch.Tensor,
        prev_action: torch.Tensor,
        prev_hidden: torch.Tensor,
        obs_enc: torch.Tensor,
        *,
        use_mean: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor],
    ]:
        """
        Infer the posterior for one step during world model training or online state filtering.

        Inference steps
          1) (z_{t-1}, a_{t-1}, h_{t-1}) -> GRU -> h_t
          2) Prior p(z_t | h_t), used to compute the KL divergence against the posterior
          3) Posterior q(z_t | h_t, e_t), which uses the current observation embedding to refine z_t
        """
        gru_in = self.state_action_embed(torch.cat([prev_stoch, prev_action], dim=-1))
        hidden = self.gru(gru_in, prev_hidden)

        # Prior distribution conditioned only on the history
        prior_mean, prior_std, _ = self._build_dist(self.prior(hidden))

        # Posterior distribution conditioned on the current observation embedding e_t as well
        post_in = torch.cat([hidden, obs_enc], dim=-1)
        post_mean, post_std, post_dist = self._build_dist(self.posterior(post_in))

        stoch = post_mean if use_mean else post_dist.rsample()
        return stoch, hidden, (prior_mean, prior_std), (post_mean, post_std)

    def observe_sequence(
        self,
        obs_enc: torch.Tensor,
        prev_actions: torch.Tensor,
        is_first: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Unroll posterior inference over a real experience sequence of length T by calling step_posterior at each time step.

        Reset at episode boundaries.
          When `is_first[:, t] == 1`, the time step is the first step of a new episode.
          Zero the previous `(stoch, hidden, prev_action)` to prevent information from
          the previous episode from carrying over into the new one.
        """
        batch_size, seq_len, _ = obs_enc.shape
        device = obs_enc.device
        stoch, hidden = self.init_state(batch_size, device)

        stochs, hiddens = [], []
        prior_means, prior_stds = [], []
        post_means, post_stds = [], []

        for t in range(seq_len):
            # When is_first[:, t] == 1, set mask = 0 to clear the previous state and action
            reset_mask = (1.0 - is_first[:, t]).unsqueeze(-1)  # (B, 1)
            stoch = stoch * reset_mask
            hidden = hidden * reset_mask
            act_t = prev_actions[:, t] * reset_mask

            stoch, hidden, (p_mean, p_std), (q_mean, q_std) = self.step_posterior(
                prev_stoch=stoch,
                prev_action=act_t,
                prev_hidden=hidden,
                obs_enc=obs_enc[:, t],
            )
            stochs.append(stoch)
            hiddens.append(hidden)
            prior_means.append(p_mean)
            prior_stds.append(p_std)
            post_means.append(q_mean)
            post_stds.append(q_std)

        return {
            "stoch": torch.stack(stochs, dim=1),            # (B, T, stoch_dim)
            "hidden": torch.stack(hiddens, dim=1),          # (B, T, hidden_dim)
            "prior_mean": torch.stack(prior_means, dim=1),  # (B, T, stoch_dim)
            "prior_std": torch.stack(prior_stds, dim=1),    # (B, T, stoch_dim)
            "post_mean": torch.stack(post_means, dim=1),    # (B, T, stoch_dim)
            "post_std": torch.stack(post_stds, dim=1),      # (B, T, stoch_dim)
        }


# ============================================================================
# 3. Actor-critic policy and value networks for discrete and continuous actions
# ============================================================================
class ActorCritic(nn.Module):
    """
    Learn the policy (actor) and state value (critic) networks in latent space.

    - Actor:
        * Discrete mode (`continuous=False`): Output action_dim logits for a Categorical distribution.
        * Continuous mode (`continuous=True`): Output 2 * action_dim parameters (mean, raw_std) for a TanhNormal
          distribution with actions in [-1, 1] and differentiable reparameterized sampling via `rsample()`.
    - Critic: Predict the expected discounted return V(s_t) from the latent state s_t = [h_t, z_t].
    - Target Critic: Use a slowly updated exponential moving average (EMA) of the critic to stabilize λ-return targets.
    """

    def __init__(
        self,
        action_dim: int,
        hidden_dim: int,
        stoch_dim: int,
        mlp_dim: int = 128,
        continuous: bool = False,
        min_std: float = 0.1,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.continuous = continuous
        self.min_std = min_std
        feat_dim = hidden_dim + stoch_dim

        actor_out_dim = 2 * action_dim if continuous else action_dim

        # Policy network
        self.actor = nn.Sequential(
            nn.Linear(feat_dim, mlp_dim),
            nn.LayerNorm(mlp_dim),
            nn.SiLU(),
            nn.Linear(mlp_dim, mlp_dim),
            nn.LayerNorm(mlp_dim),
            nn.SiLU(),
            nn.Linear(mlp_dim, actor_out_dim),
        )

        # Value network
        self.critic = nn.Sequential(
            nn.Linear(feat_dim, mlp_dim),
            nn.LayerNorm(mlp_dim),
            nn.SiLU(),
            nn.Linear(mlp_dim, mlp_dim),
            nn.LayerNorm(mlp_dim),
            nn.SiLU(),
            nn.Linear(mlp_dim, 1),
        )

        # Target value network, updated only through exponential moving averages
        self.target_critic = copy.deepcopy(self.critic)
        for p in self.target_critic.parameters():
            p.requires_grad_(False)

    def get_discrete_dist(self, feat: torch.Tensor) -> Categorical:
        """Return the Categorical policy for s_t with a 1% uniform mixture to prevent collapse."""
        logits = self.actor(feat)
        probs = F.softmax(logits, dim=-1)
        probs = 0.99 * probs + 0.01 / self.action_dim
        return Categorical(probs=probs)

    def sample_continuous_action(
        self,
        feat: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Continuous mode (DreamerV1 TanhNormal)
          u ~ Normal(mean, std),   a = tanh(u) ∈ (-1, 1)

        Returns:
            action: Differentiable continuous action sample of shape (..., action_dim)
            entropy: Differentiable Monte Carlo estimate of TanhNormal entropy, -log π(a|s), of shape (...,)
        """
        raw_mean, raw_std = torch.chunk(self.actor(feat), 2, dim=-1)
        # Apply DreamerV1's soft bound to the mean to prevent early tanh saturation and vanishing gradients
        mean = 5.0 * torch.tanh(raw_mean / 5.0)
        std = F.softplus(torch.clamp(raw_std, -10.0, 2.0)) + self.min_std

        if deterministic:
            action = torch.tanh(mean)
            entropy = torch.zeros(feat.shape[:-1], device=feat.device)
            return action, entropy

        base_dist = Normal(loc=mean, scale=std)
        u = base_dist.rsample()
        action = torch.tanh(u)

        # Exact change-of-variables formula: log π(a) = log p(u) - Σ log(1 - tanh²(u) + ε)
        log_prob = (base_dist.log_prob(u) - torch.log(1.0 - action.pow(2) + 1e-6)).sum(dim=-1)
        entropy = -log_prob
        return action, entropy

    def get_value(self, feat: torch.Tensor, use_target: bool = False) -> torch.Tensor:
        """Predict the scalar value of latent feature s_t, with output shape (...,)."""
        net = self.target_critic if use_target else self.critic
        return net(feat).squeeze(-1)

    def forward(self, hidden: torch.Tensor, stoch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Support the original interface by mapping (hidden, stoch) to (actor_raw_out, value)."""
        feat = torch.cat([hidden, stoch], dim=-1)
        return self.actor(feat), self.critic(feat).squeeze(-1)

    @torch.no_grad()
    def update_target_critic(self, tau: float = 0.02) -> None:
        """Soft-update the target critic by EMA (θ_target ← (1-τ)θ_target + τθ)."""
        for param, target_param in zip(self.critic.parameters(), self.target_critic.parameters()):
            target_param.data.mul_(1.0 - tau).add_(param.data, alpha=tau)


# ============================================================================
# 4. Integrated Dreamer algorithm
# ============================================================================
class Dreamer(nn.Module):
    """
    The complete Dreamer module combines the world model and actor-critic.
      1. `act(...)` performs online state filtering and action sampling during real environment interaction.
      2. `update_world_model(batch)` trains the world model on real sequences in phase 1.
      3. `update_actor_critic(...)` rolls out latent imagination, computes λ-returns, and updates the actor and critic in phases 2 and 3.
      4. `train_step(batch)` runs a complete world model and imagined behavior update.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        continuous: bool = False,
        enc_dim: int = 64,
        stoch_dim: int = 16,
        hidden_dim: int = 128,
        mlp_dim: int = 128,
        imag_horizon: int = 15,
        imag_batch_size: int = 256,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        kl_free_nats: float = 1.0,
        kl_balance: float = 0.8,
        kl_scale: float = 1.0,
        obs_scale: float = 1.0,
        reward_scale: float = 1.0,
        cont_scale: float = 10.0,
        entropy_scale: float = 3e-3,
        world_lr: float = 1e-3,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        grad_clip: float = 100.0,
        target_critic_tau: float = 0.02,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.continuous = continuous
        self.imag_horizon = imag_horizon
        self.imag_batch_size = imag_batch_size
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.kl_free_nats = kl_free_nats
        self.kl_balance = kl_balance
        self.kl_scale = kl_scale
        self.obs_scale = obs_scale
        self.reward_scale = reward_scale
        self.cont_scale = cont_scale
        self.entropy_scale = entropy_scale
        self.grad_clip = grad_clip
        self.target_critic_tau = target_critic_tau

        # ---- World model components ----
        self.encoder = Encoder(obs_dim=obs_dim, enc_dim=enc_dim, hidden_dim=mlp_dim)
        self.rssm = RSSM(
            enc_dim=enc_dim,
            stoch_dim=stoch_dim,
            hidden_dim=hidden_dim,
            action_dim=action_dim,
            mlp_dim=mlp_dim,
        )
        feat_dim = self.rssm.feat_dim
        self.decoder = Decoder(feat_dim=feat_dim, obs_dim=obs_dim, hidden_dim=mlp_dim)
        self.reward_predictor = MLPHead(feat_dim=feat_dim, hidden_dim=mlp_dim)
        self.continue_predictor = MLPHead(feat_dim=feat_dim, hidden_dim=mlp_dim)

        # ---- Behavior learning components (actor, critic, and target critic) ----
        self.actor_critic = ActorCritic(
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            stoch_dim=stoch_dim,
            mlp_dim=mlp_dim,
            continuous=continuous,
        )

        # ---- Separate optimizers for the world model, actor, and critic, following the Dreamer paper ----
        self.world_modules = [
            self.encoder,
            self.rssm,
            self.decoder,
            self.reward_predictor,
            self.continue_predictor,
        ]
        self.world_params = [p for m in self.world_modules for p in m.parameters()]
        self.world_optimizer = torch.optim.Adam(self.world_params, lr=world_lr, eps=1e-5)
        self.actor_optimizer = torch.optim.Adam(
            self.actor_critic.actor.parameters(), lr=actor_lr, eps=1e-5
        )
        self.critic_optimizer = torch.optim.Adam(
            self.actor_critic.critic.parameters(), lr=critic_lr, eps=1e-5
        )

        # Track DreamerV3-style exponential moving averages of return percentiles to adaptively scale returns and advantages
        self.register_buffer("return_low", torch.tensor(0.0))
        self.register_buffer("return_high", torch.tensor(1.0))
        self.register_buffer("return_ema_initialized", torch.tensor(False))

    # ------------------------------------------------------------------------
    # During online interaction, update the latent state from the current observation and select an action
    # ------------------------------------------------------------------------
    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        prev_stoch: torch.Tensor,
        prev_hidden: torch.Tensor,
        prev_action: torch.Tensor,
        deterministic: bool = False,
        explore_noise: float = 0.0,
        posterior_mean: bool = False,
    ) -> Tuple[Union[int, np.ndarray], torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Choose an action for one decision step in the real environment.

        Args:
            obs: Current observation tensor of shape (1, obs_dim)
            prev_stoch: Previous posterior stochastic state z_{t-1} of shape (1, stoch_dim)
            prev_hidden: Previous deterministic state h_{t-1} of shape (1, hidden_dim)
            prev_action: Previous action tensor a_{t-1} of shape (1, action_dim)
            deterministic: Use a deterministic action when True for evaluation. Sample from the policy when False for training.
            explore_noise: Standard deviation of additional Gaussian exploration noise during continuous-action training, following DreamerV1
            posterior_mean: Filter using the posterior mean to make evaluation reproducible with deterministic actions
        Returns:
            env_action: Integer index in discrete mode or float32 ndarray of shape (action_dim,) in continuous mode
            action_tensor: Action tensor of shape (1, action_dim) for the next RSSM step
            stoch: Updated posterior stochastic state z_t
            hidden: Updated deterministic state h_t
        """
        obs_enc = self.encoder(obs)
        stoch, hidden, _, _ = self.rssm.step_posterior(
            prev_stoch=prev_stoch,
            prev_action=prev_action,
            prev_hidden=prev_hidden,
            obs_enc=obs_enc,
            use_mean=posterior_mean,
        )
        feat = self.rssm.get_feat(hidden, stoch)

        if self.continuous:
            action_tensor, _ = self.actor_critic.sample_continuous_action(
                feat, deterministic=deterministic
            )
            if (not deterministic) and explore_noise > 0.0:
                action_tensor = torch.clamp(
                    action_tensor + explore_noise * torch.randn_like(action_tensor), -1.0, 1.0
                )
            env_action = action_tensor.squeeze(0).cpu().numpy().astype(np.float32)
            return env_action, action_tensor, stoch, hidden

        dist = self.actor_critic.get_discrete_dist(feat)
        if deterministic:
            action_idx = int(torch.argmax(dist.probs, dim=-1).item())
        else:
            action_idx = int(dist.sample().item())

        action_onehot = F.one_hot(
            torch.tensor([action_idx], device=obs.device), num_classes=self.action_dim
        ).float()
        return action_idx, action_onehot, stoch, hidden

    # ------------------------------------------------------------------------
    # Phase 1. World model update
    # ------------------------------------------------------------------------
    def world_model_loss(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float], Dict[str, torch.Tensor]]:
        """
        Train the world model on a batch of sequences (B, T) sampled from the replay buffer.

        The total loss is a weighted form of the negative evidence lower bound (ELBO).
            L_world = w_obs * L_obs + w_rew * L_rew + w_cont * L_cont + w_kl * L_kl

        The KL loss uses DreamerV2's KL balancing and free nats.
            L_kl = α * max(KL(sg(q) || p), free_nats)
                 + (1 - α) * max(KL(q || sg(p)), free_nats)
        """
        obs = batch["obs"]                  # (B, T, obs_dim)
        prev_actions = batch["prev_action"] # (B, T, action_dim)
        rewards = batch["reward"]           # (B, T)
        conts = batch["cont"]               # (B, T), with 1.0 for continuation and 0.0 for environment termination
        is_first = batch["is_first"]        # (B, T), with 1.0 marking step 0 of an episode

        # 1. Encode the observation sequence and unroll posterior inference through the RSSM
        obs_enc = self.encoder(obs)
        post = self.rssm.observe_sequence(obs_enc, prev_actions, is_first)
        feat = self.rssm.get_feat(post["hidden"], post["stoch"])  # (B, T, feat_dim)

        # 2. State observation reconstruction loss: 0.5 * sum_d (o_pred - o_true)^2
        pred_obs = self.decoder(feat)
        obs_loss = 0.5 * ((pred_obs - obs) ** 2).sum(dim=-1).mean()

        # 3. Reward and continuation prediction losses (use valid_mask to mask out the first frame of each episode)
        valid_mask = 1.0 - is_first  # (B, T)
        valid_denom = valid_mask.sum().clamp_min(1.0)

        pred_reward = self.reward_predictor(feat)
        reward_loss = (0.5 * ((pred_reward - rewards) ** 2) * valid_mask).sum() / valid_denom

        pred_cont_logits = self.continue_predictor(feat)
        cont_dist = Bernoulli(logits=pred_cont_logits)
        cont_loss = (-cont_dist.log_prob(conts) * valid_mask).sum() / valid_denom

        # 4. KL divergence loss with KL balancing and free nats
        p_mean, p_std = post["prior_mean"], post["prior_std"]
        q_mean, q_std = post["post_mean"], post["post_std"]

        prior_dist = Independent(Normal(p_mean, p_std), 1)
        post_dist = Independent(Normal(q_mean, q_std), 1)
        prior_dist_sg = Independent(Normal(p_mean.detach(), p_std.detach()), 1)
        post_dist_sg = Independent(Normal(q_mean.detach(), q_std.detach()), 1)

        kl_dyn = kl_divergence(post_dist_sg, prior_dist)  # (B, T)
        kl_rep = kl_divergence(post_dist, prior_dist_sg)  # (B, T)

        kl_dyn_clipped = torch.clamp(kl_dyn, min=self.kl_free_nats)
        kl_rep_clipped = torch.clamp(kl_rep, min=self.kl_free_nats)
        kl_loss = (
            self.kl_balance * kl_dyn_clipped + (1.0 - self.kl_balance) * kl_rep_clipped
        ).mean()

        # 5. Combine the losses so prediction experiments can add a multi-step prediction loss before backpropagation
        total_loss = (
            self.obs_scale * obs_loss
            + self.reward_scale * reward_loss
            + self.cont_scale * cont_loss
            + self.kl_scale * kl_loss
        )

        metrics = {
            "wm_total_loss": float(total_loss.item()),
            "wm_obs_loss": float(obs_loss.item()),
            "wm_reward_loss": float(reward_loss.item()),
            "wm_cont_loss": float(cont_loss.item()),
            "wm_kl": float(kl_dyn.mean().item()),
        }
        return total_loss, metrics, post

    def update_world_model(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
        total_loss, metrics, post = self.world_model_loss(batch)
        self.world_optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.world_params, self.grad_clip)
        self.world_optimizer.step()
        return metrics, post

    # ------------------------------------------------------------------------
    # Compute differentiable λ-returns using TD(λ)
    # ------------------------------------------------------------------------
    def compute_lambda_returns(
        self,
        rewards: torch.Tensor,
        values_next: torch.Tensor,
        discounts: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute λ-returns backward through each imagined trajectory (equation 6 in the Dreamer paper).

            G_{H-1} = r_H + d_H * V(s_H)
            G_t     = r_{t+1} + d_{t+1} * [(1 - λ) * V(s_{t+1}) + λ * G_{t+1}]

        Accumulate results in a list to preserve the autograd graph in continuous mode.
        """
        horizon = rewards.shape[0]
        returns_list = [None] * horizon
        next_return = values_next[-1]  # V_target(s_H)

        for t in reversed(range(horizon)):
            bootstrap = (1.0 - self.gae_lambda) * values_next[t] + self.gae_lambda * next_return
            next_return = rewards[t] + discounts[t] * bootstrap
            returns_list[t] = next_return

        return torch.stack(returns_list, dim=0)

    @torch.no_grad()
    def _update_return_scale(self, returns: torch.Tensor) -> torch.Tensor:
        """
        Normalize the return scale using DreamerV3's 5th and 95th percentiles.
        Track the gap between the 5th and 95th return percentiles with an EMA to stabilize actor gradient scales across reward magnitudes.
        """
        flat = returns.detach().reshape(-1)
        q_low = torch.quantile(flat, 0.05)
        q_high = torch.quantile(flat, 0.95)
        if not bool(self.return_ema_initialized.item()):
            self.return_low.copy_(q_low)
            self.return_high.copy_(q_high)
            self.return_ema_initialized.fill_(True)
        else:
            self.return_low.mul_(0.99).add_(q_low, alpha=0.01)
            self.return_high.mul_(0.99).add_(q_high, alpha=0.01)
        return torch.clamp(self.return_high - self.return_low, min=1.0)

    def _select_imagination_starts(
        self,
        post: Dict[str, torch.Tensor],
        conts: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Select nonterminal posterior starting states and detach them from the world model graph."""
        flat_stoch = post["stoch"].detach().reshape(-1, self.rssm.stoch_dim)
        flat_hidden = post["hidden"].detach().reshape(-1, self.rssm.hidden_dim)
        flat_cont = conts.detach().reshape(-1)

        live_indices = torch.nonzero(flat_cont > 0.5, as_tuple=False).squeeze(-1)
        if live_indices.numel() == 0:
            live_indices = torch.arange(flat_stoch.shape[0], device=flat_stoch.device)

        if live_indices.numel() > self.imag_batch_size:
            perm = torch.randperm(live_indices.numel(), device=flat_stoch.device)
            live_indices = live_indices[perm[: self.imag_batch_size]]

        return flat_stoch[live_indices], flat_hidden[live_indices]

    # ------------------------------------------------------------------------
    # Phases 2 and 3. Latent imagination and actor-critic updates
    # ------------------------------------------------------------------------
    def update_actor_critic(
        self,
        post: Dict[str, torch.Tensor],
        conts: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Select the Dreamer policy gradient method for the action space.
          - Continuous actions use the low-variance analytic gradient through imagined latent dynamics from DreamerV1/V2/V3.
          - Discrete actions use DreamerV2/V3's unbiased REINFORCE estimator with a value baseline and entropy regularization.
        """
        start_stoch, start_hidden = self._select_imagination_starts(post, conts)

        if self.continuous:
            return self._update_actor_critic_continuous(start_stoch, start_hidden)
        return self._update_actor_critic_discrete(start_stoch, start_hidden)

    def _update_actor_critic_continuous(
        self,
        start_stoch: torch.Tensor,
        start_hidden: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Learn continuous-action behavior by backpropagating through imagined latent dynamics, as in DreamerV1/V2/V3.
          1. Freeze world model parameters and unroll H differentiable prior steps in latent space.
          2. Predict the reward, continuation probability, and target critic value at each step, then compute differentiable λ-returns.
          3. Maximize the weighted λ-return plus entropy regularization while backpropagating through the RSSM dynamics to the actor.
          4. Detach the λ-return targets, train the critic on them, and update the target critic by EMA.
        """
        stoch, hidden = start_stoch, start_hidden
        feats = [self.rssm.get_feat(hidden, stoch)]
        entropies = []

        # 1. Freeze world model parameters while retaining gradients with respect to actions and latent states
        with _FreezeModules(self.world_modules):
            for _ in range(self.imag_horizon):
                feat_t = feats[-1]
                action_t, entropy_t = self.actor_critic.sample_continuous_action(
                    feat_t, deterministic=False
                )
                stoch, hidden, _ = self.rssm.step_prior(stoch, action_t, hidden)
                entropies.append(entropy_t)
                feats.append(self.rssm.get_feat(hidden, stoch))

            feats_tensor = torch.stack(feats, dim=0)          # (H+1, N, feat_dim)
            entropies_tensor = torch.stack(entropies, dim=0)  # (H, N)

            state_feats = feats_tensor[:-1]                   # s_0 ... s_{H-1}
            next_feats = feats_tensor[1:]                     # s_1 ... s_H

            # Both the reward and the target critic value are differentiable with respect to next_feats
            imag_rewards = self.reward_predictor(next_feats)  # (H, N)
            imag_conts = torch.sigmoid(self.continue_predictor(next_feats)).detach()
            discounts = self.gamma * imag_conts               # (H, N)

            target_values_next = self.actor_critic.get_value(next_feats, use_target=True)
            lambda_returns = self.compute_lambda_returns(
                imag_rewards, target_values_next, discounts
            )

            # Cumulative survival weights with gradients detached
            with torch.no_grad():
                ones = torch.ones_like(discounts[:1])
                weights = torch.cumprod(torch.cat([ones, discounts[:-1]], dim=0), dim=0)
                scale = self._update_return_scale(lambda_returns)

            # 2. Update the actor by maximizing the λ-return with gradients through the latent dynamics
            actor_loss = -(
                weights * (lambda_returns / scale + self.entropy_scale * entropies_tensor)
            ).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor_critic.actor.parameters(), self.grad_clip)
            self.actor_optimizer.step()

        # 3. Update the critic by fitting the detached λ-return targets
        pred_values = self.actor_critic.get_value(state_feats.detach(), use_target=False)
        critic_loss = (weights * 0.5 * ((pred_values - lambda_returns.detach()) ** 2)).mean()

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.actor_critic.critic.parameters(), self.grad_clip)
        self.critic_optimizer.step()

        # 4. Soft-update the target critic with an exponential moving average
        self.actor_critic.update_target_critic(tau=self.target_critic_tau)

        return {
            "actor_loss": float(actor_loss.item()),
            "critic_loss": float(critic_loss.item()),
            "actor_entropy": float(entropies_tensor.mean().item()),
            "imag_return_mean": float(lambda_returns.mean().item()),
            "return_scale": float(scale.item()),
        }

    def _update_actor_critic_discrete(
        self,
        start_stoch: torch.Tensor,
        start_hidden: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Learn discrete-action behavior with DreamerV2/V3 REINFORCE, a value baseline, and entropy regularization.
          Unbiased REINFORCE allows the prior rollout to run under no_grad for efficiency.
          Build a separate computation graph for the actor's log_prob and entropy.
        """
        stoch, hidden = start_stoch, start_hidden
        feats = [self.rssm.get_feat(hidden, stoch)]
        actions = []

        with torch.no_grad():
            for _ in range(self.imag_horizon):
                feat_t = feats[-1]
                action_dist = self.actor_critic.get_discrete_dist(feat_t)
                action_idx = action_dist.sample()
                action_onehot = F.one_hot(action_idx, num_classes=self.action_dim).float()
                stoch, hidden, _ = self.rssm.step_prior(stoch, action_onehot, hidden)
                actions.append(action_idx)
                feats.append(self.rssm.get_feat(hidden, stoch))

            feats_tensor = torch.stack(feats, dim=0)      # (H+1, N, feat_dim)
            actions_tensor = torch.stack(actions, dim=0)  # (H, N)

            state_feats = feats_tensor[:-1]               # s_0 ... s_{H-1}
            next_feats = feats_tensor[1:]                 # s_1 ... s_H

            rewards = self.reward_predictor(next_feats)
            imag_conts = torch.sigmoid(self.continue_predictor(next_feats))
            discounts = self.gamma * imag_conts

            target_values_curr = self.actor_critic.get_value(state_feats, use_target=True)
            target_values_next = self.actor_critic.get_value(next_feats, use_target=True)
            lambda_returns = self.compute_lambda_returns(rewards, target_values_next, discounts)

            ones = torch.ones_like(discounts[:1])
            weights = torch.cumprod(torch.cat([ones, discounts[:-1]], dim=0), dim=0)

            scale = self._update_return_scale(lambda_returns)
            advantages = (lambda_returns - target_values_curr) / scale

        # Update the actor
        action_dist = self.actor_critic.get_discrete_dist(state_feats)
        log_probs = action_dist.log_prob(actions_tensor)
        entropy = action_dist.entropy()
        actor_loss = -(weights * (log_probs * advantages + self.entropy_scale * entropy)).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor_critic.actor.parameters(), self.grad_clip)
        self.actor_optimizer.step()

        # Update the critic
        pred_values = self.actor_critic.get_value(state_feats, use_target=False)
        critic_loss = (weights * 0.5 * ((pred_values - lambda_returns) ** 2)).mean()

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.actor_critic.critic.parameters(), self.grad_clip)
        self.critic_optimizer.step()

        # Soft-update the target critic with an exponential moving average
        self.actor_critic.update_target_critic(tau=self.target_critic_tau)

        return {
            "actor_loss": float(actor_loss.item()),
            "critic_loss": float(critic_loss.item()),
            "actor_entropy": float(entropy.mean().item()),
            "imag_return_mean": float(lambda_returns.mean().item()),
            "return_scale": float(scale.item()),
        }

    # ------------------------------------------------------------------------
    # Full training step with a world model update and latent behavior learning
    # ------------------------------------------------------------------------
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Run one complete Dreamer update and return all monitoring metrics."""
        wm_metrics, post = self.update_world_model(batch)
        ac_metrics = self.update_actor_critic(post=post, conts=batch["cont"])
        wm_metrics.update(ac_metrics)
        return wm_metrics
