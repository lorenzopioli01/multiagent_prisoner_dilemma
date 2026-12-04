"""Rules of the prisoner's dilemma."""

C, D = 0, 1  # cooperate, defect

# PAYOFF[my move][partner's move] = my payoff
PAYOFF = (
    (3, 0),  # I play C: partner C -> 3, partner D -> 0
    (5, 1),  # I play D: partner C -> 5, partner D -> 1
)

MOVE_NAME = {C: "C", D: "D"}
