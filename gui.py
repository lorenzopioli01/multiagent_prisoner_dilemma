"""Desktop interface, entirely in Python (tkinter + matplotlib).

    python gui.py

On the left the parameters, on the right the grid and three charts that are
updated while the simulation runs. The buttons start, pause and stop the run
and save its CSV files.

The window does not simulate anything itself. It uses the same functions as
run_experiments.py:
    parameters.validate()          checks the parameters
    parameters.build_simulation()  creates agents and grid
    sim.step()                     runs one tick
    results.write_csvs()           writes the CSV files
so the agents and the results are exactly the same.

How the window stays responsive: tkinter can only redraw the window when our
code is not running. So the simulation runs in short slices: refresh() runs
ticks for about 0.3 seconds, redraws the grid and the charts, and asks tkinter
to call it again as soon as the window has been updated.
"""
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from src.agents import STRATEGY_COLORS, STRATEGY_NAMES
from src.parameters import SCHEMA, ConfigError, build_simulation, validate
from src.results import moving_average, write_csvs

SLICE = 0.3          # seconds of simulation between two refreshes of the window
SPEEDS = {"Fast": None, "Slow (one tick at a time)": 1}   # ticks per refresh (None = as many as fit)

# Grid colours: index 0 is an empty cell, index i + 1 is STRATEGY_NAMES[i].
GRID_COLORS = ListedColormap(["white"] + [STRATEGY_COLORS[n] for n in STRATEGY_NAMES])


class App:
    def __init__(self, root):
        self.root = root
        self.sim = None          # the current simulation, kept after it ends so it can be saved
        self.running = False     # True while refresh() keeps calling itself
        self.charted = 0         # episodes already drawn in the charts

        root.title("Multi Agent Prisoner's Dilemma")
        left = ttk.Frame(root, padding=8)
        left.pack(side="left", fill="y")
        right = ttk.Frame(root, padding=8)
        right.pack(side="left", fill="both", expand=True)

        self.build_form(left)
        self.build_buttons(left)
        self.build_figure(right)
        root.protocol("WM_DELETE_WINDOW", self.close)

    # ── left side: parameters and buttons ─────────────────────────
    def build_form(self, parent):
        """One field per parameter of parameters.SCHEMA, group by group."""
        self.fields = {}         # parameter key -> tkinter variable
        for group in SCHEMA:
            box = ttk.LabelFrame(parent, text=group["title"], padding=(6, 2))
            box.pack(fill="x", pady=3)
            for row, field in enumerate(group["fields"]):
                if field["type"] == "bool":
                    var = tk.BooleanVar(value=field["default"])
                    ttk.Checkbutton(box, text=field["label"], variable=var).grid(
                        row=row, column=0, columnspan=2, sticky="w")
                else:
                    var = tk.StringVar(value=str(field["default"]))
                    ttk.Label(box, text=field["label"]).grid(row=row, column=0, sticky="w")
                    ttk.Entry(box, textvariable=var, width=10).grid(row=row, column=1, sticky="e", padx=(8, 0))
                self.fields[field["key"]] = var
            box.columnconfigure(0, weight=1)

    def build_buttons(self, parent):
        speed = ttk.Frame(parent)
        speed.pack(fill="x", pady=(8, 2))
        ttk.Label(speed, text="Speed").pack(side="left")
        self.speed = tk.StringVar(value="Fast")
        ttk.Combobox(speed, textvariable=self.speed, values=list(SPEEDS), state="readonly",
                     width=24).pack(side="right")

        buttons = ttk.Frame(parent)
        buttons.pack(fill="x", pady=4)
        self.start_button = ttk.Button(buttons, text="Start", command=self.start)
        self.pause_button = ttk.Button(buttons, text="Pause", command=self.pause, state="disabled")
        self.stop_button = ttk.Button(buttons, text="Stop", command=self.stop, state="disabled")
        self.save_button = ttk.Button(buttons, text="Save CSV", command=self.save_csv, state="disabled")
        for b in (self.start_button, self.pause_button, self.stop_button, self.save_button):
            b.pack(side="left", expand=True, fill="x", padx=1)

        self.status = tk.StringVar(value="Set the parameters and press Start.")
        ttk.Label(parent, textvariable=self.status, font="TkFixedFont", justify="left").pack(fill="x", pady=(6, 0))

    # ── right side: grid and charts ───────────────────────────────
    def build_figure(self, parent):
        self.fig = Figure(figsize=(11, 7.5), layout="constrained")
        axes = self.fig.subplots(2, 2)
        self.ax_grid, self.ax_ppg = axes[0]
        self.ax_coop, self.ax_eps = axes[1]
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.clear_figure()

    def clear_figure(self):
        for ax in (self.ax_grid, self.ax_ppg, self.ax_coop, self.ax_eps):
            ax.clear()
        self.ax_grid.set_title("Grid")
        self.ax_grid.set_xticks([])
        self.ax_grid.set_yticks([])
        for ax, title in ((self.ax_ppg, "Points per game"),
                          (self.ax_coop, "Cooperation (share of C moves)"),
                          (self.ax_eps, "Learners' exploration rate ε")):
            ax.set_title(title)
            ax.set_xlabel("Episode")
            ax.grid(alpha=0.3)
        self.canvas.draw_idle()

    def setup_figure(self):
        """Prepare the image of the grid and one empty line per strategy."""
        self.clear_figure()
        sim = self.sim
        self.grid_image = self.ax_grid.imshow(self.grid_array(), cmap=GRID_COLORS,
                                              vmin=0, vmax=len(STRATEGY_NAMES), interpolation="nearest")
        self.ax_grid.legend(handles=[Patch(color=STRATEGY_COLORS[n], label=n) for n in sim.labels],
                            loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False)
        self.lines = {}          # (chart, strategy) -> line
        for name in sim.labels:
            color = STRATEGY_COLORS[name]
            self.lines["ppg", name], = self.ax_ppg.plot([], [], color=color, label=name)
            self.lines["coop", name], = self.ax_coop.plot([], [], color=color)
        for name in sim.learner_labels:
            self.lines["eps", name], = self.ax_eps.plot([], [], color=STRATEGY_COLORS[name])
        if not sim.learner_labels:
            self.ax_eps.text(0.5, 0.5, "No learners", ha="center", va="center", transform=self.ax_eps.transAxes)
        self.ax_ppg.set_ylim(0, 5)
        self.ax_coop.set_ylim(-0.02, 1.02)
        self.ax_eps.set_ylim(-0.02, 1.02)
        for ax in (self.ax_ppg, self.ax_coop, self.ax_eps):
            ax.set_xlim(1, max(2, sim.episodes))
        self.charted = 0

    def grid_array(self):
        """Grid as numbers: 0 for an empty cell, i + 1 for an agent of strategy STRATEGY_NAMES[i]."""
        cells = np.zeros((self.sim.grid.rows, self.sim.grid.cols), dtype=int)
        for agent in self.sim.agents:
            cells[agent.row, agent.col] = STRATEGY_NAMES.index(agent.label) + 1
        return cells

    def draw(self):
        """Update grid, charts (only if a new episode has ended) and status line."""
        sim = self.sim
        self.grid_image.set_data(self.grid_array())
        if sim.episodes_completed > self.charted:
            x = np.arange(1, sim.episodes_completed + 1)
            for (chart, name), line in self.lines.items():
                column = {"ppg": "points_per_game_", "coop": "coop_ratio_", "eps": "epsilon_"}[chart] + name
                y = sim.column(column)
                line.set_data(x, y if chart == "eps" else moving_average(y, self.window))
            self.charted = sim.episodes_completed
        self.canvas.draw_idle()
        self.status.set(f"Episode {min(sim.episodes_completed + 1, sim.episodes)} of {sim.episodes}, "
                        f"tick {sim.current_tick} of {sim.ticks_per_episode}")

    # ── buttons ───────────────────────────────────────────────────
    def start(self):
        raw = {key: var.get() for key, var in self.fields.items()}
        try:
            cfg = validate(raw)
        except ConfigError as exc:
            messagebox.showerror("Invalid parameters",
                                 "\n".join(f"{key}: {msg}" for key, msg in exc.errors.items()))
            return
        self.fields["seed"].set(str(cfg["seed"]))     # show the seed actually used
        self.sim = build_simulation(cfg)
        self.window = cfg["smooth_window"]                # moving average of the charts, in episodes
        self.setup_figure()
        self.set_buttons(running=True)
        self.running = True
        self.refresh()

    def pause(self):
        if self.running:
            self.running = False
            self.pause_button.config(text="Resume")
            self.status.set(self.status.get() + "  (paused)")
        else:
            self.running = True
            self.pause_button.config(text="Pause")
            self.refresh()

    def stop(self):
        self.running = False
        self.end("Stopped.")

    def save_csv(self):
        folder = filedialog.askdirectory(title="Folder for the CSV files")
        if not folder:
            return
        paths = write_csvs(self.sim, folder)
        messagebox.showinfo("Saved", "Written:\n" + "\n".join(paths))

    def set_buttons(self, running):
        self.start_button.config(state="disabled" if running else "normal")
        self.pause_button.config(state="normal" if running else "disabled", text="Pause")
        self.stop_button.config(state="normal" if running else "disabled")
        self.save_button.config(state="disabled" if running else "normal")

    def end(self, message):
        """The run is over (finished or stopped): final drawing, ranking, buttons."""
        self.draw()
        self.set_buttons(running=False)
        window, rows = self.sim.ranking()
        lines = [f"{message} {self.sim.episodes_completed} episodes completed.", "",
                 f"Last {window} episodes   points/game   coop"]
        lines += [f"{i}. {name:12s} {per_game:8.2f} {coop:9.2f}"
                  for i, (name, score, coop, per_game) in enumerate(rows, 1)]
        self.status.set("\n".join(lines))

    # ── the simulation loop ───────────────────────────────────────
    def refresh(self):
        """Run ticks for a short slice of time, redraw, and schedule the next slice."""
        if not self.running:
            return
        sim = self.sim
        max_ticks = SPEEDS[self.speed.get()]
        deadline = time.perf_counter() + SLICE
        ticks = 0
        while not sim.finished and time.perf_counter() < deadline:
            sim.step()
            ticks += 1
            if max_ticks and ticks >= max_ticks:
                break
        if sim.finished:
            self.running = False
            self.end("Finished.")
            return
        self.draw()
        delay = 150 if max_ticks else 1            # milliseconds before the next slice
        self.root.after(delay, self.refresh)

    def close(self):
        self.running = False
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()

    # debug
    print("end")
