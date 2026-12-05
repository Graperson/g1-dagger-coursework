"""Prepare an expert-labelled dataset from recorded G1 episodes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.dataset import build_expert_dataset, load_dataset, save_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts", nargs="+", type=Path)
    parser.add_argument("--role", choices=("smoke", "train", "validation"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset = build_expert_dataset(args.rollouts, role=args.role)
    save_dataset(dataset, args.output)
    # Check the persisted data, not only the arrays in memory.
    restored = load_dataset(args.output)
    for name in ("observations", "expert_actions", "episode_idx", "frame_idx"):
        if not np.array_equal(getattr(dataset, name), getattr(restored, name)):
            raise RuntimeError(f"Dataset round-trip mismatch: {name}")
    print("DATASET_RESULT " + json.dumps({"role": args.role, "samples": restored.samples,
          "observations_shape": list(restored.observations.shape),
          "expert_actions_shape": list(restored.expert_actions.shape),
          "episodes": len(restored.metadata["episodes"]), "output": str(args.output)}, ensure_ascii=False))
    print("DATASET_OK")


if __name__ == "__main__":
    main()
