# Multi-Agent Iterated Prisoner's Dilemma

Can Q-learning agents learn the best policy against different kinds of opponents?

Agents live on a toroidal grid and play the prisoner's dilemma with their neighbours, tick after tick. Some follow a fixed strategy (Cooperator, Defector, TitForTat, Unforgiving), others learn with tabular Q-learning. It is a simplified Python version of the NetLogo model *PD N-Person Iterated* (Wilensky, 2002), as extended by Zambonelli and Mariani.

Project for the Distributed Artificial Intelligence course, Unimore. Author: Lorenzo Pioli.

## Setup

Developed with Python 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

## Run

Desktop application (set the parameters, watch the run live, save the CSV files):

```bash
python gui.py
```

Experiments, without the window:

```bash
python run_experiments.py experiments/E1_learner_vs_fixed.json
python run_experiments.py experiments/E1_learner_vs_fixed.json --runs 2 --episodes 300   # quick test
```

Results go to `results/<experiment file>/`. The script stops if that folder already exists; use `--out` to pick another one. With the same parameters and seed, the window and the script give the same results.

## The model

- **Grid:** R × C, edges wrap around, at most one agent per cell, 4 neighbours (N, S, E, W).
- **One tick:** agents are shuffled; each moves to a free neighbouring cell; each unpaired agent picks an unpaired neighbour at random; every pair plays one game. At most one game per agent per tick.
- **Payoffs:** T = 5, R = 3, P = 1, S = 0.
- **Episode:** 200 ticks. At the end scores are reset, ε decays and agents forget their last games. Q-tables are kept.
- **Learner:** state = its last game(s) with the current partner, actions C and D, ε-greedy, standard Q-learning update. By default one Q-table per partner; with `shared_table` one table for all partners.

## Experiments

One JSON file per experiment in `experiments/`; [experiments/README.md](experiments/README.md) explains each one.

| | Question |
|---|---|
| E1 | Does the learner find the best response to each fixed strategy? |
| E2 | Does a longer memory help? |
| E3 | How does the discount factor γ change the result? |
| E4 | How does the learning rate α change the result? |
| E5 | Can cooperation emerge among learners only? |
| E6 | Does grid density favour reciprocity? |
| E7 | How many Defectors can a population absorb? |
| E8 | What changes with one Q-table for all partners? |

## Output

| File | Content |
|---|---|
| `episodes.csv` | one row per episode: score, points per game, cooperation and ε of every strategy |
| `ticks.csv` | share of cooperative moves at every tick |
| `agents.csv` | final state of every agent |
| `pairs.csv` | learners' cooperation per episode, split by the partner's strategy |
| `learner_qtables.csv` | final Q-tables |
| `config.json` | parameters and seed of the run (only from `run_experiments.py`) |

`run_experiments.py` also writes `final_points_per_game.csv`, `final_coop.csv` and `final_scores.csv`: means after the warm-up, one row per experiment and seed.

## Project structure

```
gui.py                 desktop application (tkinter + matplotlib)
run_experiments.py     runs an experiment file and saves the results
experiments/           one JSON file per experiment
src/
  game.py              moves and payoff matrix
  agents.py            fixed strategies and Q-learning agents
  grid.py              toroidal grid
  simulation.py        ticks, episodes, statistics
  parameters.py        parameters, defaults and checks
  results.py           CSV output
```
