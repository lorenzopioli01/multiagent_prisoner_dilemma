"""Simulation on a toroidal grid, one tick at a time.

One tick:
  1. in random order, every agent moves to a free adjacent cell;
  2. every agent still without a partner picks one at random among its free neighbours;
  3. every pair plays one game; the agents observe the outcome and learn.

An episode is a sequence of `ticks_per_episode` ticks. At the start of each
episode scores restart from zero (and, with reset_memory, so does the
episode memory).

step() runs a single tick, so the window (gui.py) can pause, slow down or
stop the simulation at any moment; run() runs it to the end (run_experiments.py).
"""
import math
import random
from array import array

from .agents import STRATEGY_NAMES, Learner
from .game import C, PAYOFF
from .grid import Grid


def mean(values):
    """Mean ignoring NaN; NaN if no value is left."""
    valid = [v for v in values if not math.isnan(v)]
    return sum(valid) / len(valid) if valid else math.nan


def ratio(part, total):
    return part / total if total else math.nan


def fmt(value, digits=3):
    return "n/a" if math.isnan(value) else f"{value:.{digits}f}"


def ranking_text(window, rows):
    if not window:
        return "No episode completed."
    lines = [f"Ranking (mean of the last {window} episodes)"]
    for i, (name, score, coop, per_game) in enumerate(rows, 1):
        lines.append(f"  {i}. {name:12s} score {fmt(score, 1):>8}   per game {fmt(per_game, 2):>5}"
                     f"   cooperation {fmt(coop)}")
    return "\n".join(lines)


class Simulation:
    def __init__(self, agents, grid_rows=30, grid_cols=30,
                 ticks_per_episode=200, episodes=1000,
                 reset_memory=True, seed=None):
        if len(agents) < 2:
            raise ValueError("At least 2 agents are needed.")
        if len({a.id for a in agents}) != len(agents):
            raise ValueError("Agent ids must all be different.")
        if grid_rows < 1 or grid_cols < 1:
            raise ValueError("The grid needs at least one row and one column.")
        if len(agents) > grid_rows * grid_cols:
            raise ValueError(f"{len(agents)} agents do not fit in a "
                             f"{grid_rows}x{grid_cols} grid.")
        if episodes < 1 or ticks_per_episode < 1:
            raise ValueError("Episodes and ticks per episode must be at least 1.")

        self.agents = agents
        self.episodes = int(episodes)
        self.ticks_per_episode = int(ticks_per_episode)
        self.reset_memory = reset_memory
        self.seed = seed
        self.rng = random.Random(seed)
        for agent in agents:
            agent.rng = self.rng
            agent.row = agent.col = None

        self.grid = Grid(grid_rows, grid_cols)
        cells = [(r, c) for r in range(grid_rows) for c in range(grid_cols)]
        for agent, (r, c) in zip(agents, self.rng.sample(cells, len(agents))): # sample random cells, assign every agent to one cell, place it in the grid
            self.grid.place(agent, r, c)

        # strategies present, in canonical order
        # Strategies present (in a fixed order), the agents of each one and which ones learn:
        # the statistics are collected per strategy, averaging over its agents.
        self.labels = [n for n in STRATEGY_NAMES if any(a.label == n for a in agents)]
        self.groups = {n: [a for a in agents if a.label == n] for n in self.labels}
        self.learner_labels = [n for n in self.labels if isinstance(self.groups[n][0], Learner)]
        # columns of the episode log (and of episodes.csv)
        self.columns = ["episode", "global_coop_ratio"]
        for name in self.labels:
            self.columns += [f"avg_score_{name}", f"points_per_game_{name}",
                             f"coop_ratio_{name}", f"games_per_agent_{name}"]
        self.columns += [f"epsilon_{name}" for name in self.learner_labels]

        self.episodes_completed = 0           # episodes done (0..episodes)
        self.current_tick = 0                 # ticks done in the current episode
        self.total_ticks = 0                  # ticks done in the simulation (all episodes)

        self.episode_log = []                 # one row (dict) per completed episode
        self.tick_coop = array("f")           # share of C moves per tick (NaN without games)
        self._moves = {}                      # strategy -> [C moves, all moves] in the episode
        self.pair_log = []                    # (episode, strategy, partner strategy, C moves, moves), learners only
        self._pair_moves = {}                 # (strategy, partner strategy) -> [C moves, all moves] in the episode

    @property
    def finished(self):
        return self.episodes_completed >= self.episodes

    # one tick: move, pair, play
    def step(self):
        """Run one tick. Returns False when the simulation is over."""
        if self.finished:
            return False
        if self.current_tick == 0:
            self._start_episode()

        order = self.agents[:]
        self.rng.shuffle(order)
        self._move(order)
        pairs = self._pair(order)
        self._play(pairs)

        self.current_tick += 1
        self.total_ticks += 1
        if self.current_tick == self.ticks_per_episode:
            self._close_episode()
        return not self.finished

    def _move(self, order):
        for agent in order:
            free = self.grid.free_cells_around(agent)
            if free: # if there is at least one free cell, move to a random one
                self.grid.place(agent, *self.rng.choice(free))

    def _pair(self, order):
        matched, pairs = set(), []
        for agent in order:
            if agent in matched:
                continue
            candidates = [n for n in self.grid.agents_around(agent) if n not in matched]
            if candidates:
                partner = self.rng.choice(candidates)
                pairs.append((agent, partner))
                matched.update((agent, partner)) # set.update() takes an iterable, so we pass a tuple of the two agents to add both to the matched set
        return pairs

    def _play(self, pairs):
        coop = 0
        for a, b in pairs:
            move_a, move_b = a.act(b), b.act(a)
            reward_a, reward_b = PAYOFF[move_a][move_b], PAYOFF[move_b][move_a]
            a.observe(b, move_a, move_b, reward_a)
            b.observe(a, move_b, move_a, reward_b)
            for agent, other, move in ((a, b, move_a), (b, a, move_b)):
                if isinstance(agent, Learner):
                    counts = self._pair_moves.setdefault((agent.label, other.label), [0, 0])
                    counts[0] += move == C # increment the number of C moves for this pair of strategies if the agent cooperated
                    counts[1] += 1 # increment the total number of moves for this pair of strategies
            for agent, move, reward in ((a, move_a, reward_a), (b, move_b, reward_b)):
                agent.score += reward
                agent.games += 1
                counts = self._moves[agent.label]
                counts[0] += move == C
                counts[1] += 1
                coop += move == C
        self.tick_coop.append(ratio(coop, 2 * len(pairs))) # append the share of C moves in this tick to the tick_coop array, which is the number of C moves divided by the total number of moves (2 times the number of pairs)

    # episode management and statistics
    def _start_episode(self):
        if self.episodes_completed > 0:
            for agent in self.agents:
                agent.new_episode(forget=self.reset_memory)
        self._moves = {n: [0, 0] for n in self.labels} # used to compute the cooperation ratio per strategy per episode.
        # ._moves is a dictionary that has as key the strategy name and as value a list of two elements: the first element is the number of C moves made by agents of that strategy in the current episode, and the second element is the total number of moves made by agents of that strategy in the current episode.
        self._pair_moves = {} # used to compute the cooperation ratio per pair of strategies

    def _close_episode(self):
        row = {"episode": self.episodes_completed + 1,
               "global_coop_ratio": ratio(sum(c for c, _ in self._moves.values()),
                                          sum(n for _, n in self._moves.values()))}
        for name in self.labels:
            group = self.groups[name]
            row[f"avg_score_{name}"] = sum(a.score for a in group) / len(group)
            # points per game: comparable across grids and densities (between 0 and 5)
            row[f"points_per_game_{name}"] = ratio(sum(a.score for a in group), sum(a.games for a in group))
            row[f"coop_ratio_{name}"] = ratio(*self._moves[name])
            row[f"games_per_agent_{name}"] = sum(a.games for a in group) / len(group)
        for name in self.learner_labels:
            group = self.groups[name]
            row[f"epsilon_{name}"] = sum(a.epsilon for a in group) / len(group)
        self.episode_log.append(row)
        order = {n: i for i, n in enumerate(self.labels)}
        for (me, other), (coop, moves) in sorted(self._pair_moves.items(), key=lambda kv: (order[kv[0][0]], order[kv[0][1]])):
            self.pair_log.append((row["episode"], me, other, coop, moves))
        self.episodes_completed += 1
        self.current_tick = 0

    def column(self, key):
        """One column of the episode log, e.g. column('avg_score_TitForTat')."""
        return [row[key] for row in self.episode_log]

    def ranking(self, last=100):
        """Ranking over the last `last` episodes: (window, [(strategy, score, coop, points per game)])."""
        window = min(last, self.episodes_completed)
        recent = lambda key: mean(self.column(key)[-window:]) if window else math.nan  # noqa: E731
        rows = [(name, recent(f"avg_score_{name}"), recent(f"coop_ratio_{name}"),
                 recent(f"points_per_game_{name}"))
                for name in self.labels]
        rows.sort(key=lambda r: -math.inf if math.isnan(r[1]) else r[1], reverse=True)
        return window, rows

    # command-line interface for running experiments
    def run(self, print_every=100):
        while not self.finished:
            self.step()
            if print_every and self.current_tick == 0 and self.episodes_completed % print_every == 0:
                row = self.episode_log[-1]
                print(f"Episode {row['episode']}/{self.episodes}  "
                      f"overall cooperation {fmt(row['global_coop_ratio'], 2)}")
        print(ranking_text(*self.ranking()))
