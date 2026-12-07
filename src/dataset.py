"""Expert-labelled pairs and episode-level provenance for initial BC training."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from src.environment import ACTION_DIM, INITIAL_REFERENCE_FRAME, JOINT_ORDER, OBS_DIM, validate_offsets
from src.metrics import load_episode

DATASET_SCHEMA = "g1.coursework.expert_dataset.v1"
ROLES = {"smoke", "train", "validation"}
STD_FLOOR = 1e-6


@dataclass(frozen=True)
class ExpertDataset:
    """One motion and one expert; observations and labels are not normalized."""

    observations: np.ndarray
    expert_actions: np.ndarray
    episode_idx: np.ndarray
    frame_idx: np.ndarray
    metadata: dict

    @property
    def samples(self) -> int:
        return len(self.observations)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _hash_ok(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _pairs_hash(obs: np.ndarray, actions: np.ndarray) -> str:
    # Hash values, not the ZIP container or filename, to detect copied data.
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(obs, dtype="<f4").tobytes())
    digest.update(np.ascontiguousarray(actions, dtype="<f4").tobytes())
    return digest.hexdigest()


def _matrix(values, dim: int, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] != dim or len(array) == 0 or array.dtype.kind != "f":
        raise ValueError(f"{name}: expected nonempty floating-point (N, {dim}) array")
    with np.errstate(over="ignore", invalid="ignore"):
        array = array.astype(np.float32, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name}: nonfinite values")
    return array


def _condition(record: dict) -> tuple:
    # Changing seed alone need not change a deterministic initial condition.
    offsets = validate_offsets(record["initial_joint_offsets_rad"])
    return tuple(sorted((name, float(delta)) for name, delta in offsets.items()))


def _identity(meta: dict) -> tuple:
    return (meta["motion_sha256"], meta["expert_sha256"], meta["policy_dt_s"],
            meta["reference_frames"], meta["device"], meta["torch_version"],
            meta.get("ls_iterations"))


def validate_dataset(dataset: ExpertDataset) -> None:
    """Validate dimensions, episode boundaries, labels and dataset metadata."""
    meta = dataset.metadata
    if meta.get("schema") != DATASET_SCHEMA or meta.get("role") not in ROLES:
        raise ValueError("Invalid dataset schema or role")
    if meta.get("obs_dim") != OBS_DIM or meta.get("action_dim") != ACTION_DIM or tuple(meta.get("joint_order", ())) != JOINT_ORDER:
        raise ValueError("Dataset does not match the G1 interface")
    if not _hash_ok(meta.get("motion_sha256")) or not _hash_ok(meta.get("expert_sha256")):
        raise ValueError("Missing motion or expert identity")
    dt = meta["policy_dt_s"]
    frames = meta["reference_frames"]
    if not np.isfinite(dt) or dt <= 0 or type(frames) is not int or frames <= INITIAL_REFERENCE_FRAME:
        raise ValueError("Invalid reference timing")
    if not all(isinstance(meta.get(k), str) and meta[k] for k in ("device", "torch_version")):
        raise ValueError("Missing simulator environment information")
    ls = meta.get("ls_iterations")
    if ls is not None and (type(ls) is not int or ls < 1):
        raise ValueError("Invalid solver line-search limit")
    obs = _matrix(dataset.observations, OBS_DIM, "observations")
    act = _matrix(dataset.expert_actions, ACTION_DIM, "expert_actions")
    n = len(obs)
    if len(act) != n or meta.get("samples") != n:
        raise ValueError("Observation and expert action counts differ")
    if dataset.episode_idx.shape != (n,) or dataset.frame_idx.shape != (n,) or any(a.dtype.kind not in "iu" for a in (dataset.episode_idx, dataset.frame_idx)):
        raise ValueError("Invalid episode or frame index")
    records = meta.get("episodes")
    if not isinstance(records, list) or not records:
        raise ValueError("Missing episode provenance")
    cursor = 0
    seen = set()
    for i, row in enumerate(records):
        steps = row["steps"]
        reason = row["stop_reason"]
        if type(steps) is not int or not 1 <= steps <= frames - INITIAL_REFERENCE_FRAME or cursor + steps > n:
            raise ValueError("Invalid episode length")
        if reason not in {"reference_complete", "failure"} or (reason == "reference_complete" and steps != frames - INITIAL_REFERENCE_FRAME):
            raise ValueError("Only full-horizon attempts with known outcomes are supported")
        if type(row.get("seed")) is not int:
            raise ValueError("Missing episode seed")
        _condition(row)
        if not all(_hash_ok(row.get(k)) for k in ("rollout_sha256", "summary_sha256", "pairs_sha256")):
            raise ValueError("Missing episode hashes")
        sl = slice(cursor, cursor + steps)
        if not np.all(dataset.episode_idx[sl] == i) or not np.array_equal(dataset.frame_idx[sl], np.arange(steps) + INITIAL_REFERENCE_FRAME):
            raise ValueError("Episode boundaries or reference indices are inconsistent")
        pair_hash = _pairs_hash(obs[sl], act[sl])
        if pair_hash != row["pairs_sha256"] or pair_hash in seen:
            raise ValueError("Corrupt or duplicate expert episode")
        seen.add(pair_hash)
        cursor += steps
    if cursor != n:
        raise ValueError("Rows without episode provenance")


def build_expert_dataset(rollouts: Sequence[Path | str], *, role: str) -> ExpertDataset:
    """Convert expert-only full-horizon attempts into supervised pairs.

    The caller assigns complete episodes to a role before building the dataset.
    Failed expert attempts are kept, provided their termination is classified.
    A student's executed action is never interpreted as an expert label.
    """
    if role not in ROLES or not rollouts:
        raise ValueError("Provide at least one rollout and an explicit dataset role")
    obs_rows, act_rows, indices, frames, records = [], [], [], [], []
    meta = None
    for i, filename in enumerate(rollouts):
        path = Path(filename)
        episode = load_episode(path)
        run = episode.metadata
        source = run.get("provenance", {})
        if source.get("purpose") == "solver_pilot" and role != "smoke":
            raise ValueError(f"{path}: solver pilot is not training or validation data")
        if source.get("policy") != "expert":
            raise ValueError(f"{path}: only expert rollouts provide expert labels")
        if run["requested_steps"] != run["planned_full_steps"] or run["stop_reason"] not in {"reference_complete", "failure"}:
            raise ValueError(f"{path}: expected a full-horizon attempt with a known outcome")
        identity = {"motion_sha256": source.get("motion_sha256"),
                    "expert_sha256": source.get("checkpoint_sha256"),
                    "policy_dt_s": episode.dt, "reference_frames": run["reference_frames"],
                    "device": source.get("device"), "torch_version": source.get("torch_version"),
                    "ls_iterations": source.get("ls_iterations")}
        if meta is None:
            meta = {"schema": DATASET_SCHEMA, "role": role, "obs_dim": OBS_DIM,
                    "action_dim": ACTION_DIM, "joint_order": list(JOINT_ORDER), **identity}
        elif _identity(meta) != _identity(identity):
            raise ValueError("Do not mix motions, expert checkpoints or environments")

        # Both arrays are pre-action samples of the same recorded control step.
        with np.load(path, allow_pickle=False) as data:
            obs = _matrix(data["observations"], OBS_DIM, "observations")
            actions = _matrix(data["actions"], ACTION_DIM, "expert_actions")
        obs_rows.append(obs)
        act_rows.append(actions)
        indices.append(np.full(episode.steps, i, dtype=np.int32))
        frames.append(episode.frame_idx.astype(np.int32))
        records.append({"rollout": str(path), "rollout_sha256": _sha256(path),
                        "summary_sha256": _sha256(path.with_suffix(".json")),
                        "pairs_sha256": _pairs_hash(obs, actions), "seed": run["seed"],
                        "initial_joint_offsets_rad": run["initial_joint_offsets_rad"],
                        "steps": episode.steps, "stop_reason": run["stop_reason"]})
    dataset = ExpertDataset(np.concatenate(obs_rows), np.concatenate(act_rows),
                            np.concatenate(indices), np.concatenate(frames),
                            {**meta, "episodes": records, "samples": sum(len(x) for x in obs_rows)})
    validate_dataset(dataset)
    return dataset


def check_train_validation(train: ExpertDataset, validation: ExpertDataset) -> None:
    """Reject shared trajectories or identical configured initial conditions."""
    validate_dataset(train)
    validate_dataset(validation)
    if train.metadata["role"] != "train" or validation.metadata["role"] != "validation":
        raise ValueError("Expected train and validation datasets")
    if _identity(train.metadata) != _identity(validation.metadata):
        raise ValueError("Training and validation must use the same motion and expert environment")
    a, b = train.metadata["episodes"], validation.metadata["episodes"]
    for key in ("rollout_sha256", "pairs_sha256"):
        if {r[key] for r in a} & {r[key] for r in b}:
            raise ValueError("Shared episode between training and validation")
    if {_condition(r) for r in a} & {_condition(r) for r in b}:
        raise ValueError("Shared initial condition between training and validation")


def normalization_stats(train: ExpertDataset) -> tuple[np.ndarray, np.ndarray]:
    """Fit one statistic per training feature, never on validation or smoke data."""
    validate_dataset(train)
    if train.metadata["role"] != "train":
        raise ValueError("Normalization must be fitted on training data only")
    obs = train.observations.astype(np.float64)
    mean = obs.mean(axis=0).astype(np.float32)
    std = np.maximum(obs.std(axis=0, ddof=0), STD_FLOOR).astype(np.float32)
    return mean, std


def save_dataset(dataset: ExpertDataset, path: Path | str) -> dict:
    """Save the paired arrays and a versioned provenance sidecar without overwrite."""
    validate_dataset(dataset)
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Expected an .npz dataset path")
    sidecar = path.with_suffix(".json")
    if path.exists() or sidecar.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, observations=dataset.observations,
                            expert_actions=dataset.expert_actions,
                            episode_idx=dataset.episode_idx, frame_idx=dataset.frame_idx)
    report = {**dataset.metadata, "dataset_sha256": _sha256(path)}
    with sidecar.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return report


def load_dataset(path: Path | str) -> ExpertDataset:
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Expected an .npz dataset path")
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if meta.get("dataset_sha256") != _sha256(path):
        raise ValueError("Dataset checksum mismatch")
    with np.load(path, allow_pickle=False) as data:
        dataset = ExpertDataset(data["observations"], data["expert_actions"],
                                data["episode_idx"], data["frame_idx"], meta)
    validate_dataset(dataset)
    return dataset
