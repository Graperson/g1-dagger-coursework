"""Common interface for expert and student policies in G1 tracking.

Policies return raw actions. The simulation wrapper, not the policy loader,
implements the environment's configured action clipping and scaling.
"""
from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path
from typing import Any, Protocol, Sequence

import torch
from torch import nn

from src.environment import ACTION_DIM, OBS_DIM, TASK_ID, TrackingEnvironment

BC_SCHEMA = "mjlab.g1_tracking_bc.v1"
DEFAULT_HIDDEN_DIMS = (512, 256, 128)
DEFAULT_NORMALIZATION_EPS = 1e-2


class Policy(Protocol):
    """A policy maps a batch of environment observations to raw actions."""

    def __call__(self, obs: Any) -> torch.Tensor: ...


def _check_actor(actor: torch.Tensor) -> None:
    if (not isinstance(actor, torch.Tensor) or actor.ndim != 2
            or actor.shape[0] < 1 or actor.shape[1] != OBS_DIM):
        raise ValueError(f"Expected a nonempty actor tensor (B, {OBS_DIM})")
    if not actor.is_floating_point() or not torch.isfinite(actor).all().item():
        raise ValueError("Actor observations must be finite floating-point values")


def check_action(action: torch.Tensor, actor: torch.Tensor) -> torch.Tensor:
    """Validate output without altering the expert's or student's action."""
    if not isinstance(action, torch.Tensor) or tuple(action.shape) != (len(actor), ACTION_DIM):
        raise ValueError(f"Expected action tensor ({len(actor)}, {ACTION_DIM})")
    if action.device != actor.device:
        raise ValueError(f"Action and observation devices differ: {action.device}/{actor.device}")
    if not action.is_floating_point() or not torch.isfinite(action).all().item():
        raise ValueError("Actions must be finite floating-point values")
    return action


def _validate_hidden_dims(hidden_dims: Sequence[int]) -> tuple[int, ...]:
    dims = tuple(hidden_dims)
    if not dims or any(type(d) is not int or d <= 0 for d in dims):
        raise ValueError("Hidden layer sizes must be positive integers")
    return dims


def build_mlp(hidden_dims: Sequence[int] = DEFAULT_HIDDEN_DIMS) -> nn.Sequential:
    """One architecture shared by BC and the DAgger variants."""
    dims = (OBS_DIM, *_validate_hidden_dims(hidden_dims))
    layers: list[nn.Module] = []
    # Hidden layers are nonlinear; the final layer returns raw actions.
    for input_dim, output_dim in zip(dims[:-1], dims[1:]):
        layers.extend((nn.Linear(input_dim, output_dim), nn.ELU()))
    layers.append(nn.Linear(dims[-1], ACTION_DIM))
    return nn.Sequential(*layers)


class BCPolicy(nn.Module):
    """Feed-forward student; normalization is part of the policy."""

    def __init__(self, mean: Any, std: Any,
                 hidden_dims: Sequence[int] = DEFAULT_HIDDEN_DIMS,
                 normalization_eps: float = DEFAULT_NORMALIZATION_EPS):
        super().__init__()
        self.hidden_dims = _validate_hidden_dims(hidden_dims)
        self.normalization_eps = float(normalization_eps)
        if not math.isfinite(self.normalization_eps) or self.normalization_eps <= 0:
            raise ValueError("Normalization epsilon must be positive and finite")

        # Reuse the statistics of the training set for inference. Buffers move
        # with the network to CPU/GPU, but are not optimized as model parameters.
        mean = torch.as_tensor(mean, dtype=torch.float32).detach().clone()
        std = torch.as_tensor(std, dtype=torch.float32).detach().clone()
        if mean.shape != (OBS_DIM,) or std.shape != (OBS_DIM,):
            raise ValueError(f"Expected {OBS_DIM} normalization values")
        if not torch.isfinite(mean).all().item() or not torch.isfinite(std).all().item():
            raise ValueError("Nonfinite normalization statistics")
        if (std <= 0).any().item():
            raise ValueError("Standard deviations must be positive (floored during training)")
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.model = build_mlp(self.hidden_dims).to(mean.device)
        if std.device != mean.device:
            self.std = self.std.to(mean.device)

    def forward_actor(self, actor: torch.Tensor) -> torch.Tensor:
        """The same differentiable computation is used for training and inference."""
        _check_actor(actor)
        x = actor.to(self.mean.device, dtype=torch.float32)
        normalized = (x - self.mean) / (self.std + self.normalization_eps)
        return self.model(normalized)

    def forward(self, obs: Any) -> torch.Tensor:
        """Consume the full environment observation through the common interface."""
        actor = obs["actor"]
        return check_action(self.forward_actor(actor), actor)


def load_bc_policy(path: str | Path, device: str | torch.device = "cpu") -> BCPolicy:
    """Load a feed-forward BC checkpoint with its own normalization parameters."""
    # Only tensors and basic Python containers are needed by this file format.
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("metadata"), dict):
        raise ValueError("Expected a BC checkpoint with metadata and state_dict")
    meta = checkpoint["metadata"]
    if meta.get("schema") != BC_SCHEMA:
        raise ValueError("Unsupported BC checkpoint schema")
    if meta.get("obs_dim") != OBS_DIM or meta.get("action_dim") != ACTION_DIM:
        raise ValueError("BC checkpoint dimensions do not match G1 tracking")
    # A one-frame input is a deliberate experimental choice: all learner
    # branches will use the same architecture and no extra history.
    if meta.get("history_length") != 1:
        raise ValueError("Only feed-forward BC checkpoints with history_length=1 are supported")
    policy = BCPolicy(meta["mean"], meta["std"], meta["hidden_dims"], meta["normalization_eps"])
    policy.model.load_state_dict(checkpoint["state_dict"], strict=True)
    if any(not torch.isfinite(p).all().item() for p in policy.model.parameters()):
        raise ValueError("Nonfinite BC checkpoint weights")
    return policy.to(device).eval()


class ExpertPolicy:
    """Adapter for a native MJLab inference policy; no student normalization."""

    def __init__(self, inference_policy: Any, runner: Any):
        self._inference_policy = inference_policy
        # Retain the runner for as long as its inference policy is in use.
        self._runner = runner

    @torch.inference_mode()
    def __call__(self, obs: Any) -> torch.Tensor:
        actor = obs["actor"]
        _check_actor(actor)
        return check_action(self._inference_policy(obs), actor)


def load_expert_policy(session: TrackingEnvironment, path: str | Path) -> ExpertPolicy:
    """Use MJLab's original actor loader to preserve its inference behavior."""
    # Import lazily so BC unit tests work without a simulation installation.
    from mjlab.rl import MjlabOnPolicyRunner
    from mjlab.tasks.registry import load_runner_cls

    path = Path(path).resolve(strict=True)
    device = session.config.device
    runner_cls = load_runner_cls(TASK_ID) or MjlabOnPolicyRunner
    runner = runner_cls(session.env, asdict(session.agent_cfg), device=device)
    # Expert checkpoints must come from a trusted source. The native loader
    # determines the original architecture and restores its observation normalizer.
    runner.load(str(path), load_cfg={"actor": True}, strict=True, map_location=device)
    return ExpertPolicy(runner.get_inference_policy(device=device), runner)
