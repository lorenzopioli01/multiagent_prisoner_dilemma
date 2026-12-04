"""Iterated prisoner's dilemma on a 2D grid, with Q-learning agents.

    game.py        moves C/D and payoff matrix
    agents.py      the strategies, including the Q-learning agents
    grid.py        the toroidal grid
    simulation.py  one tick at a time: move, pair, play; per-episode statistics
    parameters.py  parameters: schema, validation, building a simulation
    results.py     saving the results as CSV files
"""
from .agents import (STRATEGIES, STRATEGY_COLORS, STRATEGY_NAMES, Cooperator, Defector,
                     Learner, LearnerExt, TitForTat, Unforgiving)
from .parameters import build_simulation, validate
from .results import write_csvs
from .simulation import Simulation

__all__ = ["STRATEGIES", "STRATEGY_COLORS", "STRATEGY_NAMES", "Cooperator", "Defector", "Learner",
           "LearnerExt", "TitForTat", "Unforgiving", "build_simulation", "validate", "write_csvs",
           "Simulation"]
