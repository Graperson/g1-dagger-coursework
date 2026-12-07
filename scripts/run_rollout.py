"""Run and save a single expert or student tracking episode."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from src.environment import EnvironmentConfig, open_environment, verify_ls_iterations
from src.policies import load_bc_policy, load_expert_policy
from src.rollout import run_rollout, save_rollout


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", required=True, type=Path)
    policies = parser.add_mutually_exclusive_group(required=True)
    policies.add_argument("--expert", type=Path)
    policies.add_argument("--student", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-steps", type=int, help="Short diagnostic run only")
    parser.add_argument("--ls-iterations", type=int, help="Explicit numerical solver limit")
    parser.add_argument("--solver-pilot", action="store_true", help="Mark diagnostic data, not for training")
    parser.add_argument("--offset", action="append", default=[], metavar="JOINT=RAD")
    args = parser.parse_args()
    if args.solver_pilot and (args.expert is None or args.ls_iterations is None or args.max_steps is not None):
        parser.error("Solver pilot requires an expert, explicit solver limit and full horizon")
    if args.ls_iterations is not None and args.ls_iterations < 1:
        parser.error("--ls-iterations must be positive")
    offsets = {}
    for item in args.offset:
        try:
            name, value = item.split("=", 1)
            if name in offsets:
                raise ValueError("duplicate joint")
            offsets[name] = float(value)
        except ValueError as err:
            parser.error(f"Invalid offset {item!r}: {err}")
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Output already exists; select a new output path")
    if args.device == "cpu":
        torch.set_num_threads(4)

    # Record exact input identities before running, not only the filenames.
    checkpoint = args.expert if args.expert is not None else args.student
    provenance = {"motion": str(args.motion), "motion_sha256": sha256(args.motion),
                  "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
                  "policy": "expert" if args.expert is not None else "student",
                  "device": args.device, "torch_version": str(torch.__version__)}
    if args.solver_pilot:
        provenance["purpose"] = "solver_pilot"
    with open_environment(EnvironmentConfig(args.motion, args.seed, args.device,
                                            args.ls_iterations)) as session:
        if args.ls_iterations is not None:
            provenance["ls_iterations"] = verify_ls_iterations(session.raw.sim, args.ls_iterations)
        policy = (load_expert_policy(session, args.expert) if args.expert is not None
                  else load_bc_policy(args.student, args.device))
        result = run_rollout(session, policy, seed=args.seed, offsets=offsets,
                             max_steps=args.max_steps)
    summary = save_rollout(result, args.output, provenance=provenance)
    print("ROLLOUT_RESULT " + json.dumps(summary, ensure_ascii=False))
    # A physical failure is a valid experiment, not a software exception.
    print("ROLLOUT_OK")


if __name__ == "__main__":
    main()
