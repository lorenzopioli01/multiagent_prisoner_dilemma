"""Toroidal grid with at most one agent per cell.

Each cell has 4 neighbours, up, down, left and right (von Neumann
neighbourhood). Agents move only to a free neighbouring cell and play only
with agents in neighbouring cells.
"""


class Grid:
    """Toroidal grid with at most one agent per cell."""

    def __init__(self, rows, cols):
        self.rows, self.cols = rows, cols
        self.cells = [[None] * cols for _ in range(rows)]
        # NSEW neighoborhood: for each cell, the 4 neighbouring cells (row, col) coordinates.
        # (1 or 2 rows/columns) the 4 directions can coincide or point back to
        # the cell itself: keep only the distinct neighbouring cells.
        self._nbrs = {}
        for r in range(rows):
            for c in range(cols):
                around = [((r - 1) % rows, c), ((r + 1) % rows, c),
                          (r, (c - 1) % cols), (r, (c + 1) % cols)]
                self._nbrs[r, c] = [rc for rc in dict.fromkeys(around) if rc != (r, c)]

    def neighbours(self, agent):
        return self._nbrs[agent.row, agent.col]

    def place(self, agent, r, c):
        if agent.row is not None:
            self.cells[agent.row][agent.col] = None
        self.cells[r][c] = agent
        agent.row, agent.col = r, c

    def free_cells_around(self, agent):
        return [(r, c) for r, c in self.neighbours(agent) if self.cells[r][c] is None]

    def agents_around(self, agent):
        return [self.cells[r][c] for r, c in self.neighbours(agent) if self.cells[r][c] is not None]
