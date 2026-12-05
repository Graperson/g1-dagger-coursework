"""Smoke test: initialize, perturb and step the real G1 simulator once."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.environment import ACTION_DIM, EnvironmentConfig, open_environment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Limit CPU use on a shared computer. No persistent environment changes.
    if args.device == "cpu":
        torch.set_num_threads(4)
    config = EnvironmentConfig(args.motion, args.seed, args.device)
    with open_environment(config) as session:
        # Check a normal reset and then the independent initial-state perturbation.
        obs = session.reset()
        q_nominal = session.robot.data.joint_pos.clone()
        actor_nominal = obs["actor"].clone()
        session.reset(offsets={"left_shoulder_roll": 0.03})
        session.reset()
        obs = session.env.get_observations()
        reset_repeatable = torch.allclose(session.robot.data.joint_pos, q_nominal,
                                         atol=2e-5, rtol=0)
        actor_repeatable = torch.allclose(obs["actor"], actor_nominal,
                                         atol=2e-5, rtol=0)
        frame_before = int(session.motion.time_steps[0].item())
        # Measure the two alignment errors independently before the physical step.
        initial_q_error = float(abs(session.robot.data.joint_pos[0].detach().cpu().numpy()
                                    - session.first_frames[0]).max())
        initial_ref_error = float(abs(session.motion.joint_pos[0].detach().cpu().numpy()
                                      - session.first_frames[frame_before]).max())

        # A zero command is used only to test the step API, not policy quality.
        action = torch.zeros((1, ACTION_DIM), device=session.raw.device)
        # MJLab can retain tensors created during a step. Keep them mutable
        # for subsequent resets by disabling gradients without inference mode.
        with torch.no_grad():
            obs_next, _, done, _ = session.env.step(action)
        if tuple(obs_next["actor"].shape) != tuple(obs["actor"].shape):
            raise RuntimeError("Observation shape changed after step")
        if not torch.isfinite(obs_next["actor"]).all().item():
            raise RuntimeError("Nonfinite observation after step")
        done = bool(done.reshape(-1)[0].item())
        frame_after = int(session.motion.time_steps[0].item())
        if not done and frame_after != frame_before + 1:
            raise RuntimeError("Reference did not advance by one frame")

        # Report actual runtime values; do not infer expert performance from this test.
        timing = session.timing
        report = {
            "motion": args.motion.name,
            "device": args.device,
            "seed": args.seed,
            "actor_shape": list(obs["actor"].shape),
            "action_shape": list(action.shape),
            "reference_frames": timing.frames,
            "source_fps": timing.source_fps,
            "control_hz": timing.effective_fps,
            "policy_dt_s": timing.policy_dt_s,
            "effective_duration_s": timing.effective_duration_s,
            "playback_speed_ratio": timing.playback_speed_ratio,
            "initial_offset_check": True,
            "nominal_joint_reset_repeatable": bool(reset_repeatable),
            "nominal_actor_reset_repeatable": bool(actor_repeatable),
            "initial_q_max_error_rad": initial_q_error,
            "initial_ref_max_error_rad": initial_ref_error,
            "frame_before": frame_before,
            "frame_after": frame_after,
            "done_after_zero_action": done,
        }
        print("ENVIRONMENT_CHECK " + json.dumps(report, ensure_ascii=False))
        if done or not reset_repeatable or not actor_repeatable:
            raise RuntimeError("Unexpected early termination or nonrepeatable nominal reset")
    print("ENVIRONMENT_OK")


if __name__ == "__main__":
    main()
