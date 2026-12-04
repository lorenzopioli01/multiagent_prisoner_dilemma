"""Saving the results of a simulation as CSV files.

write_csvs(sim, folder) writes:
    episodes.csv         one row per episode: score, points per game, cooperation,
                         games per agent and ε of every strategy
    ticks.csv            one row per tick: share of cooperative moves
    agents.csv           final state of every agent
    pairs.csv            (with learners) learners' cooperation per episode,
                         split by the partner's strategy
    learner_qtables.csv  (with learners) final Q-tables, per partner and state
An empty cell means "not defined", e.g. the cooperation of a strategy that
played no game in that episode.
"""
import csv
import math
import os

import numpy as np

from .agents import SHARED, Learner
from .game import MOVE_NAME

ALL_PARTNERS = "all partners"   # partner of a shared Q-table


def _cell(value, digits=6):
    """Value for the CSV: NaN becomes an empty cell."""
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.{digits}g}"
    return "" if value is None else value


def moving_average(values, window):
    """Trailing moving average ignoring NaN. At the start it uses the points available."""
    y = np.asarray(values, dtype=float)
    valid = ~np.isnan(y)
    sums = np.concatenate(([0.0], np.cumsum(np.where(valid, y, 0.0))))
    counts = np.concatenate(([0], np.cumsum(valid)))
    hi = np.arange(1, len(y) + 1)
    lo = np.maximum(0, hi - max(1, int(window)))
    n = counts[hi] - counts[lo]
    return np.divide(sums[hi] - sums[lo], n, out=np.full(len(y), np.nan), where=n > 0)


def _state_text(state):
    if not state:
        return "first meeting"
    mine = "".join(MOVE_NAME[m] for m, _ in state)
    theirs = "".join(MOVE_NAME[t] for _, t in state)
    return f"me={mine} partner={theirs}"


def _write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows([_cell(v) for v in row] for row in rows)
    return path


def write_csvs(sim, folder):
    os.makedirs(folder, exist_ok=True)
    columns = sim.columns
    learners = [a for a in sim.agents if isinstance(a, Learner)]
    label_of = {a.id: a.label for a in sim.agents}
    label_of[SHARED] = ALL_PARTNERS
    tpe = sim.ticks_per_episode

    paths = [
        _write_csv(os.path.join(folder, "episodes.csv"), columns,
                   ([row[c] for c in columns] for row in sim.episode_log)),
        _write_csv(os.path.join(folder, "ticks.csv"),
                   ["total_tick", "episode", "tick", "global_coop_ratio"],
                   ((i + 1, i // tpe + 1, i % tpe + 1, v) for i, v in enumerate(sim.tick_coop))),
        _write_csv(os.path.join(folder, "agents.csv"),
                   ["agent_id", "strategy", "row", "col", "score_last_episode",
                    "games_last_episode", "epsilon", "partners_known", "q_states"],
                   ([a.id, a.label, a.row, a.col, a.score, a.games,
                     *((a.epsilon, len(a.qtables), sum(map(len, a.qtables.values())))
                       if isinstance(a, Learner) else ("", "", ""))]
                    for a in sim.agents)),
    ]
    if learners:
        paths.append(_write_csv(
            os.path.join(folder, "pairs.csv"),
            ["episode", "strategy", "partner_strategy", "coop_ratio", "cooperative_moves", "moves"],
            ([e, me, other, coop / moves if moves else "", coop, moves]
             for e, me, other, coop, moves in sim.pair_log)))
        paths.append(_write_csv(
            os.path.join(folder, "learner_qtables.csv"),
            ["learner_id", "learner_type", "partner_id", "partner_strategy",
             "state", "q_cooperate", "q_defect", "greedy_action"],
            ([a.id, a.label, "" if pid == SHARED else pid, label_of[pid], _state_text(state), qc, qd,
              "C" if qc > qd else "D" if qd > qc else "C/D"]
             for a in learners
             for pid in sorted(a.qtables)
             for state, (qc, qd) in sorted(a.qtables[pid].items(), key=lambda kv: (len(kv[0]), kv[0])))))
    return paths
