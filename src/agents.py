"""Agent strategies.

Every agent does two things:
  act(partner)                             choose a move (C or D) against that partner
  observe(partner, mine, theirs, reward)   after the game, see how it went

The simulation keeps the score and the number of games in `score` and `games`.
At the start of each episode it calls new_episode(forget): if forget is True
the agent forgets the episode's memory (who betrayed it, the last moves), but
learners never lose what they have learned (the Q-table).
"""
import random
from collections import deque

from .game import C, D


class Agent:
    label = "Agent"

    def __init__(self, id):
        self.id = id
        self.rng = random      # the simulation replaces it with its own generator
        self.score = 0
        self.games = 0
        self.row = self.col = None

    def act(self, partner):
        raise NotImplementedError

    def observe(self, partner, mine, theirs, reward):
        pass

    def forget(self):
        pass

    def new_episode(self, forget=True):
        self.score = 0
        self.games = 0
        if forget:
            self.forget()


class Cooperator(Agent):
    """Always cooperates."""
    label = "Cooperator"

    def act(self, partner):
        return C


class Defector(Agent):
    """Always defects."""
    label = "Defector"

    def act(self, partner):
        return D


class TitForTat(Agent):
    """Cooperates on the first meeting, then repeats the partner's last move."""
    label = "TitForTat"

    def __init__(self, id):
        super().__init__(id)
        self.last_seen = {}    # partner.id -> that partner's last move

    def act(self, partner):
        return self.last_seen.get(partner.id, C) # if there is no value for that partner, cooperate otherwise return the last move of that partner

    def observe(self, partner, mine, theirs, reward):
        self.last_seen[partner.id] = theirs

    def forget(self):
        self.last_seen.clear()


class Unforgiving(Agent):
    """Cooperates until the partner defects, then always defects against it."""
    label = "Unforgiving"

    def __init__(self, id):
        super().__init__(id)
        self.betrayed_by = set()

    def act(self, partner):
        return D if partner.id in self.betrayed_by else C

    def observe(self, partner, mine, theirs, reward):
        if theirs == D:
            self.betrayed_by.add(partner.id)

    def forget(self):
        self.betrayed_by.clear()


SHARED = -1   # key of the single Q-table of a learner with shared_table


class Learner(Agent):
    """Q-learning with a separate Q-table for each partner.

    The state is the sequence of the last `memory` games with that partner,
    each one a pair (my move, its move). On the first meeting the state is
    empty. The policy is ε-greedy; ε decays once per episode.

    With shared_table the learner keeps a single Q-table and uses it with every
    partner: what it learns with one partner applies to all the others. The
    state is still the last games with the current partner.
    """
    label = "Learner"

    def __init__(self, id, memory=1, lr=0.1, gamma=0.9,
                 eps_start=1.0, eps_min=0.01, eps_decay=0.999675, shared_table=False):
        super().__init__(id)
        self.memory = max(1, int(memory))
        self.lr = lr
        self.gamma = gamma
        self.epsilon = eps_start
        self.eps_min = eps_min
        self.eps_decay = eps_decay
        self.shared_table = bool(shared_table)
        self.qtables = {}   # partner.id -> {state: [Q(C), Q(D)]}; only SHARED with shared_table
        self.recent = {}    # partner.id -> deque of the last games

    def state(self, pid):
        return tuple(self.recent.get(pid, ())) # if there is no value for that partner, return an empty tuple otherwise return the last games with that partner

    def q(self, pid, state):
        key = SHARED if self.shared_table else pid
        return self.qtables.setdefault(key, {}).setdefault(state, [0.0, 0.0])

    def act(self, partner):
        if self.rng.random() < self.epsilon:
            return self.rng.choice((C, D))
        q_c, q_d = self.q(partner.id, self.state(partner.id))
        if q_c == q_d:
            return self.rng.choice((C, D))
        return C if q_c > q_d else D

    def observe(self, partner, mine, theirs, reward):
        pid = partner.id
        before = self.state(pid) # get the state before appending the last game
        self.recent.setdefault(pid, deque(maxlen=self.memory)).append((mine, theirs)) # append the last game to the deque of the last games with that partner
        after = self.state(pid) # get the new state after appending the last game
        q = self.q(pid, before) # get the Q-table for the previous state
        target = reward + self.gamma * max(self.q(pid, after)) # compute the target value for the Q-learning update rule
        q[mine] += self.lr * (target - q[mine]) # update the Q-value for the action taken (mine) using the Q-learning update rule

    def forget(self):
        self.recent.clear()

    def new_episode(self, forget=True):
        super().new_episode(forget)
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)


class LearnerExt(Learner):
    """Learner with a longer memory (3 games by default)."""
    label = "LearnerExt"


# Canonical order of columns, legends and colours.
STRATEGIES = [Cooperator, Defector, TitForTat, Unforgiving, Learner, LearnerExt]
STRATEGY_NAMES = [cls.label for cls in STRATEGIES]

# Colours checked for colour-blind readers (blue, aqua, green, yellow and red stay
# distinguishable together). The Learner gets blue, the strongest colour, because
# it is the subject of most experiments.
STRATEGY_COLORS = {
    "Cooperator": "#1baf7a",
    "Defector": "#e34948",
    "TitForTat": "#008300",
    "Unforgiving": "#eda100",
    "Learner": "#2a78d6",
    "LearnerExt": "#6250d6",
}
