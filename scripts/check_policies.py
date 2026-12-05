"""Check expert and student actions and one simulation step for each policy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.environment import EnvironmentConfig, open_environment
from src.policies import Policy, load_bc_policy, load_expert_policy


def check_policy(session, policy: Policy, name: str) -> dict:
    # Use exactly the same initial state for each policy. Repeated calls on
    # one observation must agree because both policies are feed-forward.
    obs = session.reset()
    actor_shape = list(obs["actor"].shape)
    frame_before = int(session.motion.time_steps[0].item())
    # The simulator retains mutable buffers between steps and resets.
    # Disable gradients without creating restricted inference tensors.
    with torch.no_grad():
        action = policy(obs)
        second_action = policy(obs)
        if not torch.allclose(action, second_action, atol=1e-6, rtol=1e-6):
            raise RuntimeError(f"{name}: inference is not repeatable on the same observation")
        # Compute the summary before the wrapper can clip/modify the action.
        action_shape = list(action.shape)
        raw_action_max_abs = float(action.abs().max().item())
        # The expert adapter may return an inference tensor. Clone it after
        # leaving its inference context, so the simulator gets a normal tensor.
        obs_next, _, done, _ = session.env.step(action.detach().clone())
    if list(obs_next["actor"].shape) != actor_shape or not torch.isfinite(obs_next["actor"]).all().item():
        raise RuntimeError(f"{name}: invalid observation after the first step")
    done = bool(done.reshape(-1)[0].item())
    frame_after = int(session.motion.time_steps[0].item())
    if not done and frame_after != frame_before + 1:
        raise RuntimeError(f"{name}: reference did not advance by one frame")
    return {
        "policy": name,
        "actor_shape": actor_shape,
        "action_shape": action_shape,
        "raw_action_max_abs": raw_action_max_abs,
        "repeatable_inference": True,
        "reference_before": frame_before,
        "reference_after": frame_after,
        "done_after_first_step": done,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", required=True, type=Path)
    parser.add_argument("--expert", required=True, type=Path)
    parser.add_argument("--student", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(4)
    # Loading an expert can create a runner and initialize its network. Reset
    # the simulation only after loading both policies, before each test step.
    with open_environment(EnvironmentConfig(args.motion, args.seed, args.device)) as session:
        expert = load_expert_policy(session, args.expert)
        student = load_bc_policy(args.student, args.device)
        reports = [check_policy(session, expert, "expert"),
                   check_policy(session, student, "student")]
        print("POLICIES_CHECK " + json.dumps({"motion": args.motion.name,
              "device": args.device, "seed": args.seed, "policies": reports}))
        # This smoke test is not a quality metric. A first-step failure is
        # reported explicitly rather than silently treated as a successful rollout.
        if any(report["done_after_first_step"] for report in reports):
            raise RuntimeError("At least one policy terminated on the first step; investigate before rollout")
    print("POLICIES_OK")


if __name__ == "__main__":
    main()
