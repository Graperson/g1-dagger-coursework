"""Validate the frozen initial conditions without opening MJLab."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from src.conditions import ROLES, load_conditions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/initial_conditions_v1.json"))
    args = parser.parse_args()
    plan = load_conditions(args.config)
    result = {
        "schema": plan["schema"],
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "simulation_seed": plan["simulation_seed"],
        "training_seeds": plan["training_seeds"],
        "splits": {role: {"episodes_per_motion": len(plan["splits"][role]),
                          "strata": dict(Counter(row["stratum"] for row in plan["splits"][role]))}
                   for role in ROLES},
    }
    print("CONDITIONS_RESULT " + json.dumps(result, ensure_ascii=False))
    print("CONDITIONS_OK")


if __name__ == "__main__":
    main()
