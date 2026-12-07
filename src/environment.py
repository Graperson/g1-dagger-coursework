"""Shared MJLab environment for G1 tracking experiments.

This module only configures the simulator and the initial state. It does not
load an expert, choose actions, train a policy, or calculate episode metrics.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Iterator

import numpy as np

TASK_ID = "Mjlab-Tracking-Flat-Unitree-G1"
OBS_DIM = 160
ACTION_DIM = 29
POLICY_RATE_HZ = 50.0
# Native reset convention for the pinned tracking environment: physical
# joint positions at frame 0, reference for the first action at frame 1.
INITIAL_REFERENCE_FRAME = 1

# Joint order expected by the supplied G1 Moves reference and expert policies.
JOINT_ORDER = (
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee",
    "left_ankle_pitch", "left_ankle_roll", "right_hip_pitch", "right_hip_roll",
    "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch", "left_shoulder_pitch",
    "left_shoulder_roll", "left_shoulder_yaw", "left_elbow", "left_wrist_roll",
    "left_wrist_pitch", "left_wrist_yaw", "right_shoulder_pitch",
    "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll",
    "right_wrist_pitch", "right_wrist_yaw",
)


@dataclass(frozen=True)
class EnvironmentConfig:
    """Inputs that define a single tracking environment."""

    motion_file: Path
    seed: int = 42
    device: str = "cpu"
    ls_iterations: int | None = None


@dataclass(frozen=True)
class MotionTiming:
    """Source and simulation timing, assuming one reference frame per action."""

    frames: int
    source_fps: float
    policy_dt_s: float

    @property
    def effective_fps(self) -> float:
        return 1.0 / self.policy_dt_s

    @property
    def source_duration_s(self) -> float:
        return self.frames / self.source_fps

    @property
    def effective_duration_s(self) -> float:
        return self.frames * self.policy_dt_s

    @property
    def playback_speed_ratio(self) -> float:
        return self.effective_fps / self.source_fps


def normalize_joint_name(name: str) -> str:
    """Remove the optional namespace and _joint suffix, not the joint order."""
    return str(name).split("/")[-1].removesuffix("_joint")


def require_joint_order(names, source: str) -> None:
    """Fail rather than silently permuting joint coordinates."""
    actual = tuple(normalize_joint_name(name) for name in names)
    if actual != JOINT_ORDER:
        raise ValueError(f"Unexpected joint order in {source}: {actual}")


def read_motion_timing(motion_file: Path, policy_dt_s: float) -> MotionTiming:
    """Check the reference joint positions and determine the episode duration."""
    if not math.isfinite(policy_dt_s) or policy_dt_s <= 0:
        raise ValueError("Policy time step must be positive and finite")
    with np.load(motion_file, allow_pickle=False) as motion:
        joint_pos = motion["joint_pos"]
        fps = np.asarray(motion["fps"]).reshape(-1)
        if joint_pos.ndim != 2 or joint_pos.shape[1] != ACTION_DIM:
            raise ValueError(f"Unexpected reference joint shape: {joint_pos.shape}")
        if len(joint_pos) < 2 or not np.isfinite(joint_pos).all():
            raise ValueError("Reference has fewer than two frames or nonfinite positions")
        if fps.size != 1 or not math.isfinite(float(fps[0])) or float(fps[0]) <= 0:
            raise ValueError("Reference FPS must be one positive finite value")
        if "joint_names" in motion.files:
            require_joint_order(motion["joint_names"].tolist(), "reference file")
        # The supplied references contain no joint_names field. In that case
        # JOINT_ORDER is an explicit source-format assumption, not a measured fact.
        return MotionTiming(len(joint_pos), float(fps[0]), policy_dt_s)


def validate_offsets(offsets: Mapping[str, float] | None) -> dict[str, float]:
    """Allow controlled initial offsets of at most two joints, in radians."""
    result = dict(offsets or {})
    if len(result) > 2:
        raise ValueError("At most two joints may be perturbed")
    for name, delta in result.items():
        if name not in JOINT_ORDER:
            raise ValueError(f"Unknown G1 joint: {name}")
        if not math.isfinite(delta) or not 0 < abs(delta) <= 0.05:
            raise ValueError(f"Invalid offset for {name}: {delta} rad")
    return result


def require_reset_alignment(frame: int, q_actual: np.ndarray,
                            q_ref: np.ndarray, first_frames: np.ndarray) -> None:
    """Check the physical pose and the next reference separately."""
    if frame != INITIAL_REFERENCE_FRAME:
        raise RuntimeError(
            f"Unexpected reference index after reset: {frame}; "
            f"expected {INITIAL_REFERENCE_FRAME} for the selected MJLab revision"
        )
    if first_frames.shape != (2, ACTION_DIM):
        raise ValueError(f"Expected first two reference frames, got {first_frames.shape}")
    for name, actual, expected in (
        ("physical joints", q_actual, first_frames[0]),
        ("reference joints", q_ref, first_frames[INITIAL_REFERENCE_FRAME]),
    ):
        if actual.shape != (ACTION_DIM,) or not np.isfinite(actual).all():
            raise RuntimeError(f"Invalid {name} after reset: shape={actual.shape}")
        if not np.allclose(actual, expected, atol=2e-5, rtol=0):
            error = float(np.max(np.abs(actual - expected)))
            raise RuntimeError(f"Unexpected {name} after reset: max error={error:.8g} rad")


@dataclass
class TrackingEnvironment:
    """A running environment and its corresponding runner configuration."""

    env: Any
    agent_cfg: Any
    timing: MotionTiming
    config: EnvironmentConfig
    first_frames: np.ndarray

    @property
    def raw(self):
        return self.env.unwrapped

    @property
    def robot(self):
        return self.raw.scene["robot"]

    @property
    def motion(self):
        return self.raw.command_manager.get_term("motion")

    def reset(self, seed: int | None = None, offsets: Mapping[str, float] | None = None):
        """Reset the physical state to frame zero, preserving native reference timing."""
        import torch

        requested = validate_offsets(offsets)
        self.raw.reset(seed=self.config.seed if seed is None else seed)
        # The physical state and the active reference need not share an index.
        # Check both against the original motion instead of changing MJLab's clock.
        require_reset_alignment(
            int(self.motion.time_steps[0].item()),
            self.robot.data.joint_pos[0].detach().cpu().numpy(),
            self.motion.joint_pos[0].detach().cpu().numpy(),
            self.first_frames,
        )

        # Change the physical state, not just its observation. Refresh kinematics,
        # the motion command and sensors before the policy receives the new input.
        if requested:
            old = self.robot.data.joint_pos.clone()
            target = old.clone()
            for name, delta in requested.items():
                target[0, JOINT_ORDER.index(name)] += delta
            self.robot.write_joint_state_to_sim(target, self.robot.data.joint_vel.clone())
            self.raw.scene.write_data_to_sim()
            self.raw.sim.forward()
            self.motion.update_relative_body_poses()
            self.raw.sim.sense()
            self.raw.obs_buf = self.raw.observation_manager.compute(update_history=True)
            if not torch.allclose(self.robot.data.joint_pos - old, target - old,
                                  atol=2e-5, rtol=0):
                raise RuntimeError("Initial offsets were not applied as requested")

        # The same observation group is used for both expert and student.
        obs = self.env.get_observations()
        actor = obs["actor"]
        if tuple(actor.shape) != (1, OBS_DIM) or not torch.isfinite(actor).all().item():
            raise RuntimeError(f"Invalid actor observation: shape={tuple(actor.shape)}")
        return obs


def configure_ls_iterations(mujoco_cfg, requested: int | None) -> None:
    """Override only the line-search limit, before the simulator is created."""
    if requested is None:
        return
    if type(requested) is not int or requested < 1:
        raise ValueError("ls_iterations must be a positive integer")
    if not hasattr(mujoco_cfg, "ls_iterations"):
        raise RuntimeError("This MJLab version exposes no ls_iterations setting")
    mujoco_cfg.ls_iterations = requested


def verify_ls_iterations(sim, expected: int) -> int:
    """Check both the compiled MuJoCo model and the active Warp model."""
    mj_value = int(sim.mj_model.opt.ls_iterations)
    wp_value = int(sim.wp_model.opt.ls_iterations)
    if mj_value != expected or wp_value != expected:
        raise RuntimeError(
            f"Expected ls_iterations={expected}; MuJoCo={mj_value}, Warp={wp_value}"
        )
    return wp_value


@contextmanager
def open_environment(config: EnvironmentConfig) -> Iterator[TrackingEnvironment]:
    """Create one headless tracking environment and always release its resources."""
    # Keep MJLab-specific imports here so reference/config tests do not need MJLab.
    import mjlab.tasks  # noqa: F401 - registers the tracking task
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from mjlab.tasks.tracking.mdp import MotionCommandCfg
    from mjlab.utils.torch import configure_torch_backends

    configure_torch_backends()
    env_cfg = load_env_cfg(TASK_ID, play=True)
    agent_cfg = load_rl_cfg(TASK_ID)
    motion = env_cfg.commands.get("motion")
    if not isinstance(motion, MotionCommandCfg):
        raise RuntimeError("Expected the MJLab MotionCommand tracking task")

    # Preserve the expert's original control timing and the reference samples.
    dt = float(env_cfg.sim.mujoco.timestep * env_cfg.decimation)
    timing = read_motion_timing(Path(config.motion_file), dt)
    if not math.isclose(timing.effective_fps, POLICY_RATE_HZ, rel_tol=0, abs_tol=1e-6):
        raise RuntimeError(f"Expected 50 Hz control, got {timing.effective_fps} Hz")
    motion.motion_file = str(Path(config.motion_file).resolve())

    # One environment, no randomization or observation noise. Keep the task's
    # dynamics, action clipping and termination criteria unchanged.
    env_cfg.scene.num_envs = 1
    env_cfg.seed = config.seed
    env_cfg.events = {}
    env_cfg.episode_length_s = timing.effective_duration_s
    env_cfg.observations["actor"].enable_corruption = False
    motion.sampling_mode = "start"
    motion.pose_range = {}
    motion.velocity_range = {}
    motion.joint_position_range = (0.0, 0.0)

    # Apply an explicit numerical sensitivity setting before model compilation.
    configure_ls_iterations(env_cfg.sim.mujoco, config.ls_iterations)

    # Use the same wrapper as the expert runner (including action clipping).
    raw = ManagerBasedRlEnv(cfg=env_cfg, device=config.device, render_mode=None)
    wrapped = None
    try:
        if config.ls_iterations is not None:
            verify_ls_iterations(raw.sim, config.ls_iterations)
        wrapped = RslRlVecEnvWrapper(raw, clip_actions=agent_cfg.clip_actions)
        require_joint_order(raw.scene["robot"].joint_names, "MJLab robot")
        if raw.action_manager.total_action_dim != ACTION_DIM:
            raise RuntimeError("Unexpected action dimension")
        if not math.isclose(float(raw.step_dt), dt, rel_tol=0, abs_tol=1e-8):
            raise RuntimeError("Runtime control period differs from the configuration")
        # Read two reference poses once; repeated resets need no extra disk I/O.
        with np.load(config.motion_file, allow_pickle=False) as reference:
            first_frames = reference["joint_pos"][:2].copy()
        yield TrackingEnvironment(wrapped, agent_cfg, timing, config, first_frames)
    finally:
        (wrapped if wrapped is not None else raw).close()
