"""Frozen episode-level split for G1 imitation-learning experiments."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from src.environment import JOINT_ORDER, validate_offsets

SCHEMA = "g1.coursework.initial_conditions.v1"
ROLES = ("train", "validation", "test")
# Restrict the investigation to small leg and waist offsets.
JOINT_POOL = JOINT_ORDER[:15]
STRATA = {
    "single_low": (1, 0.010, 0.025),
    "single_high": (1, 0.035, 0.050),
    "double_low": (2, 0.010, 0.025),
    "double_high": (2, 0.035, 0.050),
}
COUNTS = {
    "train": {"nominal": 1, **dict.fromkeys(STRATA, 3)},
    "validation": dict.fromkeys(STRATA, 1),
    "test": dict.fromkeys(STRATA, 4),
}


def validate_conditions(plan: dict) -> None:
    """Reject overlap, invalid physical offsets and accidental split changes."""
    if plan.get("schema") != SCHEMA:
        raise ValueError("Unknown condition schema")
    if tuple(plan.get("joint_pool", ())) != JOINT_POOL:
        raise ValueError("Unexpected joint pool")
    if type(plan.get("simulation_seed")) is not int or plan["simulation_seed"] < 0:
        raise ValueError("Invalid simulation seed")
    if type(plan.get("design_seed")) is not int:
        raise ValueError("Missing design seed")
    seeds = plan.get("training_seeds")
    if not isinstance(seeds, list) or len(seeds) != 3 or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != 3:
        raise ValueError("Expected three distinct training seeds")
    splits = plan.get("splits")
    if not isinstance(splits, dict) or set(splits) != set(ROLES):
        raise ValueError("Expected train, validation and test splits")
    seen_ids, seen_offsets = set(), set()
    for role in ROLES:
        rows = splits[role]
        if not isinstance(rows, list):
            raise ValueError(f"Invalid split: {role}")
        counts = Counter()
        for row in rows:
            condition_id = row["id"]
            if not isinstance(condition_id, str) or not condition_id.startswith(role + "_") or condition_id in seen_ids:
                raise ValueError(f"Invalid or duplicate condition ID: {condition_id}")
            seen_ids.add(condition_id)
            if row["seed"] != plan["simulation_seed"]:
                raise ValueError("Simulation seed must be common to all conditions")
            raw = row["offsets_rad"]
            if not isinstance(raw, dict) or any(type(v) not in (float, int) for v in raw.values()):
                raise ValueError("Offsets must be numeric and named")
            offsets = validate_offsets(raw)
            if not set(offsets).issubset(JOINT_POOL):
                raise ValueError("Offset outside the selected joint pool")
            # A seed or an ID change does not create a new physical condition.
            key = tuple(sorted((name, float(delta)) for name, delta in offsets.items()))
            if key in seen_offsets:
                raise ValueError("Duplicate physical initial condition")
            seen_offsets.add(key)
            stratum = row["stratum"]
            if stratum == "nominal":
                if role != "train" or offsets:
                    raise ValueError("Nominal start is reserved for training")
            else:
                if stratum not in STRATA:
                    raise ValueError("Unknown condition stratum")
                n, lo, hi = STRATA[stratum]
                if len(offsets) != n or any(not lo <= abs(v) <= hi for v in offsets.values()):
                    raise ValueError("Offsets do not match the declared stratum")
            counts[stratum] += 1
        if dict(counts) != COUNTS[role]:
            raise ValueError(f"Unexpected stratum counts in {role}: {dict(counts)}")


def load_conditions(path: Path | str) -> dict:
    """Load the explicit manifest; never generate conditions at run time."""
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_conditions(plan)
    return plan
