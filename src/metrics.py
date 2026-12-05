"""Tracking and completion metrics for saved closed-loop G1 episodes."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from collections.abc import Sequence

import numpy as np

from src.environment import ACTION_DIM, INITIAL_REFERENCE_FRAME, JOINT_ORDER, OBS_DIM


@dataclass(frozen=True)
class RecordedEpisode:
    """Validated numerical trajectory and the matching JSON run summary."""

    metadata: dict
    times_s: np.ndarray
    frame_idx: np.ndarray
    q_ref: np.ndarray
    q_actual: np.ndarray

    @property
    def steps(self) -> int:
        return len(self.frame_idx)

    @property
    def dt(self) -> float:
        return float(self.metadata["policy_dt_s"])


def _finite_matrix(values, shape, name: str) -> np.ndarray:
    array = np.asarray(values)
    if (array.shape != shape or array.dtype.kind not in "fiu"
            or not np.isfinite(array).all()):
        raise ValueError(f"{name}: expected a finite numeric array of shape {shape}")
    return array.astype(np.float64, copy=False)


def joint_error_per_step(q_ref: np.ndarray, q_actual: np.ndarray) -> np.ndarray:
    """RMS error across 29 joints at each sampled instant, in radians."""
    reference = np.asarray(q_ref)
    if reference.ndim != 2 or reference.shape[0] == 0:
        raise ValueError("Expected at least one reference row")
    shape = (len(reference), ACTION_DIM)
    error = _finite_matrix(q_actual, shape, "q_actual") - _finite_matrix(reference, shape, "q_ref")
    return np.sqrt(np.mean(np.square(error), axis=1))


def tracking_rmse(q_ref: np.ndarray, q_actual: np.ndarray) -> float:
    """RMSE over all sampled instants and joints, not mean per-step RMSE."""
    errors = joint_error_per_step(q_ref, q_actual)
    return float(np.sqrt(np.mean(np.square(errors))))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_episode(path: Path | str) -> RecordedEpisode:
    """Check a v1 rollout's arrays, frame timing and termination summary."""
    path = Path(path)
    _require(path.suffix == ".npz", "Expected a .npz rollout")
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    _require(meta.get("schema") == "g1.coursework.rollout.v1", "Unknown rollout schema")
    _require(tuple(meta["joint_order"]) == JOINT_ORDER, "Unexpected joint order")
    steps, requested, frames = (meta[k] for k in ("steps", "requested_steps", "reference_frames"))
    _require(all(type(v) is int for v in (steps, requested, frames)), "Invalid step counts")
    full = frames - INITIAL_REFERENCE_FRAME
    _require(1 <= steps <= requested <= full and meta["planned_full_steps"] == full,
             "Inconsistent episode length")
    dt = float(meta["policy_dt_s"])
    _require(np.isfinite(dt) and dt > 0, "Invalid policy time step")
    _require(np.isclose(meta["duration_s"], steps * dt, rtol=0, atol=1e-9), "Invalid duration")
    _require(meta["first_frame"] == INITIAL_REFERENCE_FRAME and
             meta["last_frame"] == INITIAL_REFERENCE_FRAME + steps - 1, "Invalid frame summary")

    # Validate the complete saved record, even though the RMSE uses only angles.
    with np.load(path, allow_pickle=False) as data:
        times = _finite_matrix(data["times_s"], (steps,), "times_s")
        idx = data["frame_idx"]
        _require(idx.dtype.kind in "iu" and np.array_equal(idx, np.arange(steps) + INITIAL_REFERENCE_FRAME),
                 "Invalid reference frame sequence")
        _require(np.allclose(times, np.arange(steps) * dt, rtol=0, atol=1e-9), "Invalid sample times")
        q_ref = _finite_matrix(data["q_ref"], (steps, ACTION_DIM), "q_ref")
        q_actual = _finite_matrix(data["q_actual"], (steps, ACTION_DIM), "q_actual")
        _finite_matrix(data["observations"], (steps, OBS_DIM), "observations")
        _finite_matrix(data["actions"], (steps, ACTION_DIM), "actions")
        done = data["done_after_action"]
        _require(done.shape == (steps,) and done.dtype.kind == "b" and not done[:-1].any(),
                 "Unexpected termination flags")

    # Completion and physical failure are different from a diagnostic stop.
    reason = meta["stop_reason"]
    success = meta["success"]
    terms = meta["fired_terms"]
    _require(type(success) is bool and success == (reason == "reference_complete"),
             "Inconsistent success flag")
    _require(isinstance(terms, list) and all(isinstance(term, str) for term in terms),
             "Invalid termination terms")
    if reason == "reference_complete":
        _require(steps == full and (not terms or set(terms) == {"time_out"}) and
                 (bool(done[-1]) == bool(terms)), "Invalid reference completion")
    elif reason in {"failure", "early_timeout", "unclassified_done"}:
        _require(bool(done[-1]), "Missing final termination flag")
        if reason == "early_timeout":
            _require(steps < full and set(terms) == {"time_out"}, "Invalid early timeout")
        if reason == "unclassified_done":
            _require(not terms, "Inconsistent unclassified stop")
        # Failure can have no named term if the aggregate terminated flag fired.
    elif reason == "step_limit":
        _require(steps == requested < full and not done[-1] and not terms, "Invalid diagnostic stop")
    else:
        raise ValueError(f"Unknown stop reason: {reason}")
    return RecordedEpisode(meta, times, idx, q_ref, q_actual)


def episode_metrics(episode: RecordedEpisode, *, rmse_steps: int | None = None) -> dict:
    """Keep full observed duration separate from the requested RMSE prefix."""
    n = episode.steps if rmse_steps is None else rmse_steps
    _require(type(n) is int and 1 <= n <= episode.steps, "RMSE window exceeds available samples")
    ref, actual = episode.q_ref[:n], episode.q_actual[:n]
    # Use signed angle differences in the native joint coordinates; no wrapping.
    per_joint = np.sqrt(np.mean(np.square(actual - ref), axis=0))
    return {
        "steps": episode.steps,
        "duration_s": episode.steps * episode.dt,
        "planned_duration_s": episode.metadata["planned_full_steps"] * episode.dt,
        "completion_fraction": episode.steps / episode.metadata["planned_full_steps"],
        "success": episode.metadata["success"],
        "stop_reason": episode.metadata["stop_reason"],
        "rmse_rad": tracking_rmse(ref, actual),
        "rmse_steps": n,
        "rmse_first_sample_s": float(episode.times_s[0]),
        "rmse_last_sample_s": float(episode.times_s[n - 1]),
        "rmse_window_s": n * episode.dt,
        "joint_rmse_rad": dict(zip(JOINT_ORDER, per_joint.tolist())),
    }


def _same_reference(episodes: Sequence[RecordedEpisode]) -> None:
    _require(bool(episodes), "No episodes supplied")
    first = episodes[0]
    first_hash = first.metadata.get("provenance", {}).get("motion_sha256")
    _require(isinstance(first_hash, str) and len(first_hash) == 64, "Missing reference hash")
    for episode in episodes:
        meta = episode.metadata
        _require(meta.get("provenance", {}).get("motion_sha256") == first_hash and
                 meta["joint_order"] == first.metadata["joint_order"] and
                 episode.dt == first.dt and meta["reference_frames"] == first.metadata["reference_frames"],
                 "Episodes must use the same reference and time scale")


def compare_episodes(episodes: Sequence[RecordedEpisode]) -> dict:
    """Compare a matched set of runs over the same observed reference prefix."""
    _require(len(episodes) >= 2, "Comparison requires at least two episodes")
    _same_reference(episodes)
    first = episodes[0]
    n = min(episode.steps for episode in episodes)
    for episode in episodes:
        meta = episode.metadata
        _require(meta["seed"] == first.metadata["seed"] and
                 meta["initial_joint_offsets_rad"] == first.metadata["initial_joint_offsets_rad"],
                 "Comparison requires matched initial conditions")
        _require(meta["requested_steps"] == first.metadata["requested_steps"], "Different requested horizons")
        _require(np.array_equal(episode.frame_idx[:n], first.frame_idx[:n]) and
                 np.allclose(episode.q_ref[:n], first.q_ref[:n], rtol=0, atol=1e-7),
                 "Reference trajectories differ on the comparison interval")
    return {"common_rmse_steps": n, "common_rmse_window_s": n * first.dt,
            "episodes": [episode_metrics(ep, rmse_steps=n) for ep in episodes]}


def summarize_episodes(episodes: Sequence[RecordedEpisode]) -> dict:
    """Summarize a caller-selected method and motion; no mixed-window RMSE."""
    _same_reference(episodes)
    for ep in episodes:
        _require(ep.metadata["requested_steps"] == ep.metadata["planned_full_steps"] and
                 ep.metadata["stop_reason"] in {"reference_complete", "failure"},
                 "Only full-horizon trials with known outcomes may enter the success rate")
    durations = np.asarray([ep.steps * ep.dt for ep in episodes])
    successes = sum(ep.metadata["success"] for ep in episodes)
    return {"episodes": len(episodes), "successes": successes,
            "success_rate_pct": 100.0 * successes / len(episodes),
            "mean_duration_s": float(durations.mean()),
            "std_duration_s": float(durations.std(ddof=1)) if len(episodes) > 1 else None}
