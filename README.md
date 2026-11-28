# RL Trading Arena

Working repo for the RL Trading Arena course project. The original starter kit and spec
live untouched in `Assignment/`; see `Assignment/README.md` for the kit reference.

## Layout

| Path | Purpose |
|---|---|
| `Assignment/` | Starter kit + spec (reference, do not edit) |
| `agents/` | Submission files, one self-contained `Agent` class each |
| `experiments/` | Tuning, learning-curve and comparison scripts |
| `tests/` | Interface/sanity tests |
| `results/` | Experiment output (CSV/JSON, git-ignored) |
| `report/` | Final report and figures |

## Setup

```bash
pip install -r requirements.txt
```

## Usage (run from this folder)

```bash
python Assignment/test_locally.py agents/bandit_agent.py bandit
python Assignment/test_locally.py agents/qlearning_agent.py mdp
python Assignment/test_locally.py agents/sarsa_agent.py mdp
python experiments/learning_curves.py
pytest
```
