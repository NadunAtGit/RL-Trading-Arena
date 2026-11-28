"""Hyperparameter search for the Phase 1 bandit agent.

Every candidate is scored two ways:
  * official: the kit's run_bandit_eval (5 fixed seeds, the leaderboard number)
  * validation: mean over many OTHER seeds, so we pick an algorithm that is
    genuinely good rather than one tuned to the luck of 5 seeds.

Usage (from the repo root):
    python experiments/tune_bandit.py            # full grid
    python experiments/tune_bandit.py --quick    # smaller grid, fewer seeds
"""
import argparse
import csv
import itertools
from pathlib import Path

import kit_path  # noqa: F401  (makes Assignment/ importable)
import numpy as np
from agent_base import BanditAgent
from bandit_env import STRATEGIES, TradingBanditEnv
from eval_harness import BANDIT_N_PULLS, _pin_agent_randomness, run_bandit_eval

VALIDATION_SEEDS = list(range(5000, 5200))
RESULTS = Path(__file__).resolve().parent.parent / "results"


# --------------------------------------------------------------------- #
# Candidate algorithms
# --------------------------------------------------------------------- #
class DiscountedUCB(BanditAgent):
    """D-UCB (Garivier & Moulines 2011): exponentially forget old rewards."""

    def __init__(self, n_arms, gamma=0.9, c=0.02):
        super().__init__(n_arms)
        self.gamma, self.c = gamma, c
        self.n = np.zeros(n_arms)   # discounted counts
        self.s = np.zeros(n_arms)   # discounted reward sums

    def select_arm(self):
        if np.any(self.n < 1e-12):
            return int(np.argmin(self.n))
        means = self.s / self.n
        bonus = self.c * np.sqrt(2.0 * np.log(self.n.sum()) / self.n)
        return int(np.argmax(means + bonus))

    def update(self, arm, reward):
        self.n *= self.gamma
        self.s *= self.gamma
        self.n[arm] += 1.0
        self.s[arm] += reward


class SlidingWindowUCB(BanditAgent):
    """SW-UCB: only the last `window` pulls count."""

    def __init__(self, n_arms, window=30, c=0.02):
        super().__init__(n_arms)
        self.window, self.c = window, c
        self.history = []  # (arm, reward)

    def select_arm(self):
        recent = self.history[-self.window:]
        n = np.zeros(self.n_arms)
        s = np.zeros(self.n_arms)
        for a, r in recent:
            n[a] += 1
            s[a] += r
        if np.any(n == 0):
            return int(np.argmin(n))
        bonus = self.c * np.sqrt(2.0 * np.log(min(len(self.history), self.window)) / n)
        return int(np.argmax(s / n + bonus))

    def update(self, arm, reward):
        self.history.append((arm, reward))


class DiscountedThompson(BanditAgent):
    """Gaussian Thompson sampling on discounted sufficient statistics."""

    def __init__(self, n_arms, gamma=0.9, sigma=0.027, prior_n=0.5):
        super().__init__(n_arms)
        self.gamma, self.sigma, self.prior_n = gamma, sigma, prior_n
        self.n = np.zeros(n_arms)
        self.s = np.zeros(n_arms)
        self.rng = np.random.default_rng()

    def select_arm(self):
        n_eff = self.n + self.prior_n
        mean = self.s / n_eff
        sample = self.rng.normal(mean, self.sigma / np.sqrt(n_eff))
        return int(np.argmax(sample))

    def update(self, arm, reward):
        self.n *= self.gamma
        self.s *= self.gamma
        self.n[arm] += 1.0
        self.s[arm] += reward


class ConstantStepEpsGreedy(BanditAgent):
    """Epsilon-greedy with a constant step size (recency-weighted average)."""

    def __init__(self, n_arms, epsilon=0.1, alpha=0.1):
        super().__init__(n_arms)
        self.epsilon, self.alpha = epsilon, alpha
        self.values = np.zeros(n_arms)
        self.seen = np.zeros(n_arms, dtype=bool)
        self.rng = np.random.default_rng()

    def select_arm(self):
        if not self.seen.all():
            return int(np.flatnonzero(~self.seen)[0])
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_arms))
        return int(np.argmax(self.values))

    def update(self, arm, reward):
        if not self.seen[arm]:
            self.values[arm] = reward
            self.seen[arm] = True
        else:
            self.values[arm] += self.alpha * (reward - self.values[arm])


# --------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------- #
def validation_score(cls, kwargs, seeds):
    """Same loop as run_bandit_eval, over a different (larger) seed set."""
    _pin_agent_randomness()
    totals = []
    for seed in seeds:
        agent = cls(len(STRATEGIES), **kwargs)
        env = TradingBanditEnv(total_pulls=BANDIT_N_PULLS)
        env.reset(seed=seed)
        total = 0.0
        for _ in range(BANDIT_N_PULLS):
            arm = agent.select_arm()
            r = env.pull(arm)
            agent.update(arm, r)
            total += r
        totals.append(total)
    return float(np.mean(totals)), float(np.std(totals) / np.sqrt(len(totals)))


def grid(quick):
    gammas = [0.85, 0.9, 0.93, 0.95, 0.97] if not quick else [0.9, 0.95]
    cs = [0.005, 0.01, 0.02, 0.03, 0.05] if not quick else [0.01, 0.03]
    for g, c in itertools.product(gammas, cs):
        yield DiscountedUCB, {"gamma": g, "c": c}
    for w, c in itertools.product([15, 20, 30, 40] if not quick else [20, 30], cs):
        yield SlidingWindowUCB, {"window": w, "c": c}
    for g, sig in itertools.product(gammas, [0.01, 0.02, 0.027, 0.04] if not quick else [0.027]):
        yield DiscountedThompson, {"gamma": g, "sigma": sig}
    for e, a in itertools.product([0.05, 0.1, 0.2] if not quick else [0.1],
                                  [0.05, 0.1, 0.2, 0.3] if not quick else [0.1, 0.2]):
        yield ConstantStepEpsGreedy, {"epsilon": e, "alpha": a}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = VALIDATION_SEEDS[:50] if args.quick else VALIDATION_SEEDS

    rows = []
    for cls, kw in grid(args.quick):
        val, se = validation_score(cls, kw, seeds)
        off = run_bandit_eval(cls, kw)["score"]
        rows.append({"algo": cls.__name__, "params": kw, "validation": val,
                     "validation_se": se, "official": off})
        print(f"{cls.__name__:22s} {str(kw):38s} val={val:.4f}±{se:.4f}  official={off:.4f}")

    rows.sort(key=lambda r: -r["validation"])
    print("\n=== Top 10 by validation score ===")
    for r in rows[:10]:
        print(f"{r['algo']:22s} {str(r['params']):38s} val={r['validation']:.4f}  official={r['official']:.4f}")

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "bandit_tuning.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
