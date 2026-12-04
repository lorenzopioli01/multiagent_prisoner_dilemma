"""Run the experiments of a file in experiments/, without the window.

    python run_experiments.py experiments/E1_learner_vs_fixed.json
    python run_experiments.py experiments/E1_learner_vs_fixed.json --runs 2 --episodes 300

An experiment file lists the experiments to run and how to run them:

    {"description": "...",
     "runs": 10,          each experiment is repeated with seeds seed, seed + 1, ...
     "warmup": 2300,      episodes left out of the final means (learners still exploring)
     "experiments": [
         {"name": "Learner vs TitForTat", "config": {"pop_TitForTat": 50, "pop_Learner": 10, ...}},
         ...
     ]}

Every "config" uses the parameters of src/parameters.py; the ones
not written take their default value. --runs, --warmup and --episodes
replace the values of the file (useful for a quick test).

Output in results/<file name>/:
    <NN>-<experiment>/seed_<seed>/  config.json and the CSV files (see results.py)
    final_points_per_game.csv     mean points per game after the warm-up,
                                  one row per experiment and seed, one column per strategy
    final_coop.csv                mean cooperation after the warm-up, same layout
    final_scores.csv              mean score per episode after the warm-up, same layout
"""
import argparse
import csv
import json
import math
import os

from src.agents import STRATEGY_NAMES
from src.parameters import PlanError, build_simulation, slug, validate_plan
from src.results import write_csvs
from src.simulation import mean


def write_table(path, rows):
    """rows = [(experiment, seed, {strategy: value})]; one column per strategy."""
    labels = [n for n in STRATEGY_NAMES if any(n in values for *_, values in rows)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment", "seed"] + labels)
        for name, seed, values in rows:
            cells = [values.get(n, math.nan) for n in labels]
            writer.writerow([name, seed] + ["" if math.isnan(v) else f"{v:.6g}" for v in cells])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="an experiment file, e.g. experiments/E1_learner_vs_fixed.json")
    ap.add_argument("--runs", type=int, help="runs per experiment (default: the file's)")
    ap.add_argument("--warmup", type=int, help="episodes left out of the means (default: the file's)")
    ap.add_argument("--episodes", type=int, help="episodes of every experiment (default: the file's)")
    ap.add_argument("--out", help="output folder (default: results/<file name>)")
    args = ap.parse_args()

    # 1. read and check the experiment file
    with open(args.file, encoding="utf-8") as f:
        data = json.load(f)
    runs = args.runs or data.get("runs", 1)
    warmup = data.get("warmup", 0) if args.warmup is None else args.warmup
    experiments = data["experiments"]
    if args.episodes:
        experiments = [{"name": e["name"], "config": {**e["config"], "episodes": args.episodes}}
                       for e in experiments]
    try:
        plan = validate_plan(experiments)
    except PlanError as exc:
        raise SystemExit(f"Invalid parameters: {exc}")
    shortest = min(cfg["episodes"] for _, cfg in plan)
    if warmup >= shortest:
        print(f"The warm-up ({warmup}) is not shorter than the run ({shortest} episodes): using 0.")
        warmup = 0

    out_dir = args.out or os.path.join("results", os.path.splitext(os.path.basename(args.file))[0])
    if os.path.exists(out_dir):
        raise SystemExit(f"{out_dir} already exists: delete it or choose another folder with --out.")

    # 2. run every experiment `runs` times, with consecutive seeds
    points, coops, scores = [], [], [] # used to write the final tables
    for index, (name, cfg) in enumerate(plan, 1): # for every experiment in the plan
        first_seed = cfg["seed"]
        for run in range(runs):
            cfg = dict(cfg, seed=first_seed + run)
            print(f"\n=== {name}: run {run + 1} of {runs} (seed {cfg['seed']}) ===")
            sim = build_simulation(cfg)
            sim.run(print_every=500)

            folder = os.path.join(out_dir, f"{index:02d}-{slug(name)}", f"seed_{cfg['seed']}")
            write_csvs(sim, folder)
            with open(os.path.join(folder, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"experiment": name, "config": cfg}, f, indent=2, ensure_ascii=False)

            after_warmup = lambda key: mean(sim.column(key)[warmup:])  # noqa: E731
            points.append((name, cfg["seed"], {n: after_warmup(f"points_per_game_{n}") for n in sim.labels}))
            coops.append((name, cfg["seed"], {n: after_warmup(f"coop_ratio_{n}") for n in sim.labels}))
            scores.append((name, cfg["seed"], {n: after_warmup(f"avg_score_{n}") for n in sim.labels}))

    # 3. the tables with the final means
    write_table(os.path.join(out_dir, "final_points_per_game.csv"), points)
    write_table(os.path.join(out_dir, "final_coop.csv"), coops)
    write_table(os.path.join(out_dir, "final_scores.csv"), scores)
    print(f"\nResults in {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()
