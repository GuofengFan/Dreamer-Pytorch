# Dreamer-PyTorch (Vector-State Sequences Oriented Control)

A clean, lightweight PyTorch implementation of **Dreamer** designed for **low-dimensional vector state sequences** (no CNNs / no image reconstruction). Supports both **discrete** and **continuous** control tasks in just **two files**.

## Why This Project?

Most open-source Dreamer repositories target Atari or pixel-based DMC tasks, bundling heavy convolutional pipelines, complex config frameworks, and dozens of files. This repo was built for researchers and practitioners who want a practical, easy-to-adapt Dreamer for state-based control:

- **Vector-state oriented (MLP-only):** Replaces image Conv/Deconv encoders & decoders with lightweight MLPs (`Linear + LayerNorm + ELU`) tailored to low-dimensional state sequences.
- **Minimal & plug-and-play (2 files total):**
  - [`model.py`](model.py) — Complete Dreamer algorithm (`Encoder`, `Decoder`, `RSSM`, `RewardPredictor`, `ContinuePredictor`, `ActorCritic`, `Dreamer`).
  - [`train.py`](train.py) — Unified environment wrapper (Gymnasium + DeepMind Control Suite), `SequenceReplayBuffer` with `is_first` boundary resets, training loop, and evaluation.
- **Well-commented for readability:** Detailed inline comments covering tensor shapes, ELBO / KL balancing + free nats, $\lambda$-returns, imagination dynamics backpropagation (continuous) vs. REINFORCE (discrete), and `terminated` vs. `truncated` handling. *(Note: inline code comments are currently written in Chinese.)*

### Implemented Highlights
- Gaussian **RSSM** with DreamerV2 **KL Balancing** ($\alpha = 0.8$) & **Free Nats**
- **Reward** and **Continue (termination)** predictors
- **Dual action modes** sharing the same world model:
  - **Continuous actions:** `TanhNormal` policy trained via **imagination dynamics backpropagation** (DreamerV1/V3)
  - **Discrete actions:** `Categorical` policy (with 1% unimix) trained via **REINFORCE + baseline + entropy regularization** (DreamerV2/V3)
- EMA **Target Critic** and DreamerV3-style **5%–95% percentile return scaling**

---

## Benchmark Results

> *Due to limited compute resources, only two representative benchmarks (one discrete, one continuous) have been tested so far. Contributions and additional benchmark runs are welcome!*

### Summary

| Environment | Action Space | Hardware | Env Steps to Solve | Final Eval Return | Official Reference |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Gymnasium `CartPole-v1`** | Discrete (2) | CPU | **10,000** (74 eps) | **500.00 ± 0.00** *(20 eps)* | Max score: 500 |
| **DMC `cartpole_balance`** (`R=2`) | Continuous (1) | Tesla T4 GPU | **30,000 – 35,000** (30–35 eps) | **996.74 ± 0.53** *(10 eps)* | DreamerV3 `dmc_proprio`: ~50k–150k (~996–999)<br>DreamerV1 (pixels): ~100k–200k (~950–990) |

### DMC `cartpole_balance` Learning Curve (`action_repeat=2`, `seed=42`)

| Env Steps | Episodes | Eval Return (10 eps) | `WM_obs` Loss | `WM_rew` Loss |
| :---: | :---: | :---: | :---: | :---: |
| 5,000 | 5 | 265.9 ± 26.3 | 0.4597 | 0.0171 |
| 10,000 | 10 | 293.6 ± 44.3 | 0.1991 | 0.0056 |
| 15,000 | 15 | 567.7 ± 109.4 | 0.1019 | 0.0024 |
| 20,000 | 20 | 713.0 ± 40.3 | 0.1244 | 0.0033 |
| 25,000 | 25 | 918.7 ± 2.9 | 0.0449 | 0.0020 |
| **30,000** | **30** | **991.3 ± 1.0** | **0.0373** | **0.0021** |
| **35,000** | **35** | **996.6 ± 0.5** | **0.0401** | **0.0012** |

---

## How to Use

### 1. Installation

Python 3.10+ and PyTorch are required:

```bash
pip install torch numpy gymnasium
```

*(Optional)* For DeepMind Control Suite tasks:

```bash
pip install dm_control mujoco
```

### 2. Quick Start

**Run on Gymnasium `CartPole-v1` (discrete actions, runs fast on CPU):**

```bash
python train.py --env-id CartPole-v1
```

**Run on DeepMind Control Suite `cartpole_balance` (continuous actions, `action_repeat=2`):**

```bash
python train.py --env-id dmc:cartpole_balance --total-env-steps 100000
```

**Run on other DMC or continuous Gymnasium tasks:**

```bash
# Other DMC proprioceptive tasks (format: dmc:<domain>_<task>)
python train.py --env-id dmc:cartpole_swingup --total-env-steps 200000 --early-stop-return 0

# Continuous Gymnasium task (e.g. Pendulum-v1)
python train.py --env-id Pendulum-v1 --total-env-steps 30000 --early-stop-return 0
```

### 3. Common Arguments

| Argument | Description | Default |
| :--- | :--- | :--- |
| `--env-id` | Gymnasium ID (e.g. `CartPole-v1`) or DMC (`dmc:cartpole_balance`) | `CartPole-v1` |
| `--action-repeat` | Action repeat factor | `2` (DMC) / `1` (Gym) |
| `--total-env-steps` | Total environment steps | `100000` (DMC) / `15000` (Gym) |
| `--seed-env-steps` | Initial random exploration steps | `5000` (DMC) / `800` (Gym) |
| `--eval-every` | Evaluate every N environment steps | `5000` (DMC) / `1000` (Gym) |
| `--early-stop-return` | Stop early when eval mean reaches threshold (`0` to disable) | `990.0` (DMC) / `495.0` (Gym) |
| `--save-path` | Optional path to save best model weights (`.pt`) | `""` |
| `--seed` | Random seed | `42` |
| `--cpu` | Force CPU execution | `False` |

### 4. Plugging `Dreamer` into Your Own Project

Because the entire algorithm lives in `model.py`, you can drop it straight into any custom environment:

```python
from model import Dreamer

agent = Dreamer(
    obs_dim=5,
    action_dim=1,
    continuous=True,  # Set False for discrete action spaces
)

# 1. Online interaction: action, action_tensor, stoch, hidden = agent.act(obs, stoch, hidden, prev_action)
# 2. Training step:      metrics = agent.train_step(batch)
```

---

## References

- **DreamerV1:** Hafner et al., *Dream to Control: Learning Behaviors by Latent Imagination*, ICLR 2020.
- **DreamerV2:** Hafner et al., *Mastering Atari with Discrete World Models*, ICLR 2021.
- **DreamerV3:** Hafner et al., *Mastering Diverse Domains through World Models*, 2023.
