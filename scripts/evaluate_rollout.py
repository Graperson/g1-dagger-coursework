"""Calculate metrics from saved rollout files, without starting MJLab."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.metrics import compare_episodes, episode_metrics, load_episode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts", type=Path, nargs="+")
    parser.add_argument("--compare", action="store_true", help="Matched runs of the same motion")
    parser.add_argument("--output", type=Path, help="Optional JSON report (never overwritten)")
    args = parser.parse_args()
    episodes = [load_episode(path) for path in args.rollouts]
    # Different motions are evaluated separately unless comparison is requested.
    if args.compare:
        result = compare_episodes(episodes)
    else:
        result = {"episodes": [episode_metrics(ep) for ep in episodes]}
    for path, record in zip(args.rollouts, result["episodes"]):
        record["rollout"] = str(path)
    text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    # Keep the console summary compact; detailed per-joint metrics are in JSON.
    compact = {**result, "episodes": [{k: v for k, v in row.items() if k != "joint_rmse_rad"}
                                       for row in result["episodes"]]}
    print("METRICS_RESULT " + json.dumps(compact, ensure_ascii=False, allow_nan=False))
    print("METRICS_OK")


if __name__ == "__main__":
    main()
