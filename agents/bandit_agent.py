"""Phase 1 submission: non-stationary bandit agent (class Agent(BanditAgent)).

Algorithm: recency-weighted epsilon-greedy with two exponential moving averages.

Why this design
---------------
The market moves from bull-heavy to choppy to bear-heavy during each 200-pull
run, so the best arm changes (buy_hold, then mean_reversion, then stay_cash).
A sample-average estimate (step size 1/n) weights a reward from pull 5 as much
as one from pull 150, so it keeps backing a stale winner. Two fixes:

1. Constant step sizes (exponential recency weighting) let old evidence decay
   at a fixed rate, so estimates track the current phase.
2. Blending a FAST average (reacts to a phase switch within a few pulls) with
   a SLOW average (smooths out the very noisy weekly returns, std ~2.7% vs gaps
   of ~1% between arms) gives a better bias/variance trade-off than either one
   alone.

Exploration never decays: epsilon stays at 5%, so every arm keeps being
re-sampled and a newly good arm is noticed after the market changes.
Each arm's estimates are initialised with its first observed reward (all arms
are tried once at the start), which avoids the bias of a zero initial value
that constant-step averages otherwise carry for a long time.

Hyperparameters were picked on 200 validation seeds (5000-5199), not on the
5 leaderboard seeds, to avoid overfitting to their luck.
See experiments/tune_bandit.py and results/bandit_tuning.csv.

Self-contained: imports only numpy and agent_base. Exactly one class named Agent.
"""
import numpy as np
from agent_base import BanditAgent


class Agent(BanditAgent):
    def __init__(self, n_arms: int, epsilon: float = 0.05,
                 fast_alpha: float = 0.15, slow_alpha: float = 0.05,
                 fast_weight: float = 0.5):
        super().__init__(n_arms)
        self.epsilon = epsilon
        self.fast_alpha = fast_alpha
        self.slow_alpha = slow_alpha
        self.fast_weight = fast_weight

        self.fast = np.zeros(n_arms)            # fast-reacting value estimate
        self.slow = np.zeros(n_arms)            # slow, low-variance value estimate
        self.counts = np.zeros(n_arms, dtype=int)
        self.rng = np.random.default_rng()      # pinned by the harness during evaluation

    def values(self) -> np.ndarray:
        """Current blended value estimate for every arm."""
        return self.fast_weight * self.fast + (1.0 - self.fast_weight) * self.slow

    def select_arm(self) -> int:
        untried = np.flatnonzero(self.counts == 0)
        if untried.size:                         # try every arm once first
            return int(untried[0])
        if self.rng.random() < self.epsilon:     # explore
            return int(self.rng.integers(0, self.n_arms))
        return int(np.argmax(self.values()))     # exploit

    def update(self, arm: int, reward: float) -> None:
        if self.counts[arm] == 0:
            self.fast[arm] = self.slow[arm] = reward
        else:
            self.fast[arm] += self.fast_alpha * (reward - self.fast[arm])
            self.slow[arm] += self.slow_alpha * (reward - self.slow[arm])
        self.counts[arm] += 1
