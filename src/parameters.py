"""Parameters: schema, validation and construction of a simulation.

The schema is the single source of truth: the window (gui.py) builds its form
from it, and the experiment files (experiments/*.json) use the same keys.

An experiment is a name plus a configuration. A plan is a list of experiments
that run one after another.
"""
import math
import random
import re

from .agents import STRATEGIES, STRATEGY_NAMES
from .simulation import Simulation


def _int(key, label, default, lo, hi, **extra):
    return {"key": key, "label": label, "type": "int", "default": default, "min": lo, "max": hi, **extra}


def _float(key, label, default, lo, hi):
    return {"key": key, "label": label, "type": "float", "default": default, "min": lo, "max": hi}


def _bool(key, label, default):
    return {"key": key, "label": label, "type": "bool", "default": default}


SCHEMA = [
    {"title": "Population", "fields": [
        _int(f"pop_{name}", name, 10, 0, 100_000) for name in STRATEGY_NAMES
    ]},
    {"title": "Duration", "fields": [
        _int("episodes", "Episodes", 1000, 1, 10_000_000),
        _int("ticks_per_episode", "Ticks per episode", 200, 1, 1_000_000),
    ]},
    {"title": "Grid", "fields": [
        _int("grid_rows", "Rows", 30, 1, 400),
        _int("grid_cols", "Columns", 30, 1, 400),
    ]},
    {"title": "Learners", "fields": [
        _float("lr", "Learning rate α", 0.1, 0, 1),
        _float("gamma", "Discount factor γ", 0.9, 0, 1),
        _float("eps_start", "Initial ε", 1.0, 0, 1),
        _float("eps_min", "Minimum ε", 0.01, 0, 1),
        _float("eps_decay", "ε decay per episode", 0.999675, 0, 1),
        _int("ext_history", "LearnerExt memory (games)", 3, 1, 5),
        _bool("shared_table", "One Q-table for all partners", False),
    ]},
    {"title": "Run", "fields": [
        _int("seed", "Seed", 42, 0, 2**31 - 1, optional=True),     # empty: a random seed
        _bool("reset_memory", "Reset memory every episode", True),
        _int("smooth_window", "Moving-average window", 50, 1, 100_000),
    ]},
]

FIELDS = {f["key"]: f for group in SCHEMA for f in group["fields"]}
TRUE, FALSE = {"1", "true", "on", "yes"}, {"0", "false", "off", "no", ""}
MAX_EXPERIMENTS = 100
MAX_NAME_LENGTH = 60


class Invalid(ValueError):
    """Invalid value for one field; the text is the message shown to the user."""


class ConfigError(ValueError):
    """Validation errors, one per field: {key: message}."""

    def __init__(self, errors):
        super().__init__("; ".join(f"{k}: {v}" for k, v in errors.items()))
        self.errors = errors


class PlanError(ValueError):
    """Validation errors of a plan: {experiment index: {key: message}}."""

    def __init__(self, errors):
        super().__init__("; ".join(f"experiment {i + 1}: {e}" for i, e in errors.items()))
        self.errors = errors


def _parse(spec, value):
    """Convert a value (from the window or an experiment file) to the field's type."""
    if spec["type"] == "bool":
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in TRUE:
            return True
        if text in FALSE:
            return False
        raise Invalid("Use true or false")
    if value is None or (isinstance(value, str) and not value.strip()):
        if spec.get("optional"):
            return None
        raise Invalid("Required")
    try:
        if isinstance(value, bool):
            raise TypeError
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise Invalid("Enter a valid number") from None
    if not math.isfinite(number):
        raise Invalid("Enter a finite number")
    if spec["type"] == "int":
        if not number.is_integer():
            raise Invalid("Enter a whole number")
        number = int(number)
    if not spec["min"] <= number <= spec["max"]:
        raise Invalid(f"Must be between {spec['min']} and {spec['max']}")
    return number


def validate(raw=None):
    """Return a complete, valid configuration or raise ConfigError."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError({"config": "The configuration must be a key: value object"})

    errors = {key: "Unknown parameter" for key in raw if key not in FIELDS}
    cfg = {}
    for key, spec in FIELDS.items():
        try:
            cfg[key] = _parse(spec, raw.get(key, spec["default"]))
        except Invalid as exc:
            errors[key] = str(exc)

    if not errors:
        n_agents = sum(cfg[f"pop_{name}"] for name in STRATEGY_NAMES)
        cells = cfg["grid_rows"] * cfg["grid_cols"]
        if n_agents < 2:
            errors["population"] = "At least 2 agents are needed"
        elif n_agents > cells:
            errors["population"] = f"{n_agents} agents do not fit in {cells} cells"
        if cfg["eps_min"] > cfg["eps_start"]:
            errors["eps_min"] = "Cannot exceed the initial ε"
    if errors:
        raise ConfigError(errors)

    if cfg["seed"] is None:
        cfg["seed"] = random.randrange(2**31)
    return cfg


def validate_plan(experiments):
    """Validate a list of {"name": ..., "config": {...}}.

    Returns [(name, cfg), ...] or raises PlanError with the errors of every
    invalid experiment.
    """
    if isinstance(experiments, dict):
        experiments = experiments.get("experiments")
    if not isinstance(experiments, list) or not experiments:
        raise PlanError({0: {"plan": "The plan must contain at least one experiment"}})
    if len(experiments) > MAX_EXPERIMENTS:
        raise PlanError({0: {"plan": f"At most {MAX_EXPERIMENTS} experiments"}})

    plan, errors = [], {}
    for i, exp in enumerate(experiments):
        if not isinstance(exp, dict):
            errors[i] = {"plan": "Each experiment must be an object with name and config"}
            continue
        name = str(exp.get("name") or "").strip()[:MAX_NAME_LENGTH] or f"Experiment {i + 1}"
        taken = {n for n, _ in plan}
        base, copy = name, 1
        while name in taken:            # names identify experiments: keep them unique
            copy += 1
            name = f"{base} ({copy})"
        try:
            plan.append((name, validate(exp.get("config"))))
        except ConfigError as exc:
            errors[i] = exc.errors
    if errors:
        raise PlanError(errors)
    return plan


def slug(name):
    """Name usable in a folder name: 'High temptation #2' -> 'High-temptation-2'."""
    return re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-")[:40] or "experiment"


def build_simulation(cfg):
    learning = {k: cfg[k] for k in ("lr", "gamma", "eps_start", "eps_min", "eps_decay", "shared_table")}
    params = {"Learner": dict(learning, memory=1),
              "LearnerExt": dict(learning, memory=cfg["ext_history"])}
    agents = []
    for cls in STRATEGIES:
        for _ in range(cfg[f"pop_{cls.label}"]):
            agents.append(cls(len(agents), **params.get(cls.label, {})))
    return Simulation(
        agents,
        grid_rows=cfg["grid_rows"], grid_cols=cfg["grid_cols"],
        ticks_per_episode=cfg["ticks_per_episode"], episodes=cfg["episodes"],
        reset_memory=cfg["reset_memory"], seed=cfg["seed"],
    )
