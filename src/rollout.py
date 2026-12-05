"""Run one closed-loop tracking episode without crossing a reset boundary."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.environment import (ACTION_DIM, INITIAL_REFERENCE_FRAME, JOINT_ORDER,
                             OBS_DIM, TrackingEnvironment, validate_offsets)
from src.policies import Policy, check_action


@dataclass(frozen=True)
class RolloutResult:
    """One row per action, sampled before the action changes the state."""

    times_s: np.ndarray
    frame_idx: np.ndarray
    observations: np.ndarray
    q_ref: np.ndarray
    q_actual: np.ndarray
    actions: np.ndarray
    done_after_action: np.ndarray
    policy_dt_s: float
    reference_frames: int
    requested_steps: int
    seed: int
    offsets: dict[str, float]
    stop_reason: str
    fired_terms: tuple[str, ...]

    @property
    def steps(self) -> int:
        return len(self.frame_idx)

    @property
    def duration_s(self) -> float:
        # Each stored row corresponds to one executed control interval.
        return self.steps * self.policy_dt_s

    @property
    def success(self) -> bool:
        return self.stop_reason == "reference_complete"

    def summary(self) -> dict[str, Any]:
        return {
            "schema": "g1.coursework.rollout.v1",
            "seed": self.seed, "initial_joint_offsets_rad": self.offsets,
            "joint_order": list(JOINT_ORDER),
            "policy_dt_s": self.policy_dt_s, "reference_frames": self.reference_frames,
            "planned_full_steps": self.reference_frames - INITIAL_REFERENCE_FRAME,
            "requested_steps": self.requested_steps, "steps": self.steps,
            "first_frame": int(self.frame_idx[0]), "last_frame": int(self.frame_idx[-1]),
            "duration_s": self.duration_s, "success": self.success,
            "stop_reason": self.stop_reason, "fired_terms": list(self.fired_terms),
        }


def _snapshot(tensor: torch.Tensor, dim: int, name: str) -> np.ndarray:
    """Copy one vector before mutable simulator buffers can change it."""
    if (not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != (1, dim)
            or not tensor.is_floating_point() or not torch.isfinite(tensor).all().item()):
        raise RuntimeError(f"Invalid {name}; expected a finite (1, {dim}) tensor")
    return tensor[0].detach().cpu().numpy().copy()


def _flag(tensor: torch.Tensor) -> bool:
    if not isinstance(tensor, torch.Tensor) or tensor.numel() != 1:
        raise RuntimeError("Expected one termination flag for the single environment")
    return bool(tensor.item())


def _termination(session: TrackingEnvironment) -> tuple[bool, tuple[str, ...]]:
    """Read the flags for the just-executed step, before any new step/reset."""
    manager = session.raw.termination_manager
    terminated = _flag(manager.terminated)
    terms = tuple(str(name) for name in manager.active_terms
                  if _flag(manager.get_term(name)))
    return terminated, terms


@torch.no_grad()
def run_rollout(session: TrackingEnvironment, policy: Policy, *,
                seed: int | None = None, offsets: Mapping[str, float] | None = None,
                max_steps: int | None = None) -> RolloutResult:
    """Execute a feed-forward policy from the native initial reference frame.

    Stop after the first environment done or after executing the final reference
    frame (whichever comes first). An optional shorter limit is diagnostic only.
    A failed action is counted in elapsed simulation time, but no post-reset
    state is recorded. Policy outputs are stored before wrapper clipping.
    """
    if torch.is_inference_mode_enabled():
        raise RuntimeError("Use no_grad, not inference_mode, around a rollout")
    initial_offsets = validate_offsets(offsets)
    actual_seed = session.config.seed if seed is None else seed
    full_steps = session.timing.frames - INITIAL_REFERENCE_FRAME
    if full_steps < 1:
        raise ValueError("The reference must have at least one executable frame")
    if max_steps is not None and (type(max_steps) is not int or not 1 <= max_steps <= full_steps):
        raise ValueError(f"max_steps must be between 1 and {full_steps}")
    limit = full_steps if max_steps is None else max_steps
    dt = session.timing.policy_dt_s

    # Reset exactly once. Keep all records from this single episode.
    obs = session.reset(seed=actual_seed, offsets=initial_offsets)
    frames, actors, refs, actuals, actions, dones = [], [], [], [], [], []
    reason = "step_limit"
    terms: tuple[str, ...] = ()
    for k in range(limit):
        # Sample the actual pose and active target at the same instant.
        frame = int(session.motion.time_steps[0].item())
        if frame != INITIAL_REFERENCE_FRAME + k:
            raise RuntimeError(f"Unexpected reference index at step {k}: {frame}")
        actor = obs["actor"]
        frames.append(frame)
        actors.append(_snapshot(actor, OBS_DIM, "actor observation"))
        refs.append(_snapshot(session.motion.joint_pos, ACTION_DIM, "reference joints"))
        actuals.append(_snapshot(session.robot.data.joint_pos, ACTION_DIM, "actual joints"))

        # Store the raw action. Clone outside the expert's inference context
        # to avoid restricted tensors and protect against in-place clipping.
        action = check_action(policy(obs), actor)
        actions.append(_snapshot(action, ACTION_DIM, "raw action"))
        obs_next, _, done_tensor, _ = session.env.step(action.detach().clone())
        done = _flag(done_tensor)
        dones.append(done)
        last = k + 1 == full_steps

        # Environment done has priority over nominal completion. A fall on
        # the final action is not a success. Do not step an auto-reset state.
        if done:
            terminated, terms = _termination(session)
            if terminated or any(name != "time_out" for name in terms):
                reason = "failure"
            elif "time_out" in terms:
                reason = "reference_complete" if last else "early_timeout"
            else:
                # Avoid interpreting an unexplained done as a success.
                reason = "unclassified_done"
            break
        if last:
            reason = "reference_complete"
            break
        obs = obs_next

    return RolloutResult(
        times_s=np.arange(len(frames), dtype=np.float64) * dt,
        frame_idx=np.asarray(frames, dtype=np.int32),
        observations=np.stack(actors), q_ref=np.stack(refs), q_actual=np.stack(actuals),
        actions=np.stack(actions), done_after_action=np.asarray(dones, dtype=np.bool_),
        policy_dt_s=dt, reference_frames=session.timing.frames, requested_steps=limit,
        seed=actual_seed, offsets=initial_offsets, stop_reason=reason, fired_terms=terms,
    )


def save_rollout(result: RolloutResult, path: Path, *,
                 provenance: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Save the numerical trajectory and a separate human-readable run summary."""
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Trajectory path must end in .npz")
    report = path.with_suffix(".json")
    if path.exists() or report.exists():
        raise FileExistsError(f"Refusing to overwrite a saved rollout: {path}")
    summary = result.summary()
    summary["provenance"] = dict(provenance or {})
    report_text = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, times_s=result.times_s, frame_idx=result.frame_idx,
                        observations=result.observations, q_ref=result.q_ref,
                        q_actual=result.q_actual, actions=result.actions,
                        done_after_action=result.done_after_action)
    report.write_text(report_text, encoding="utf-8")
    return summary
