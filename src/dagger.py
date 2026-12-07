"""Full DAgger collection: learner acts, expert labels the very same state."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.environment import ACTION_DIM, OBS_DIM
from src.metrics import load_episode
from src.policies import Policy, check_action
from src.rollout import RolloutResult, run_rollout, save_rollout


def _hash(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class FullLabelPolicy:
    """Adapter for one rollout (beta=0). Query once, execute only learner action."""
    def __init__(self, student: Policy, expert: Policy):
        self.student, self.expert = student, expert
        self.observations: list[np.ndarray] = []
        self.expert_actions: list[np.ndarray] = []
        self.student_actions: list[np.ndarray] = []
        self.expert_calls = 0

    @torch.no_grad()
    def __call__(self, obs):
        actor = obs['actor']
        before = actor.detach().clone()
        # Clone the action before the expert is called; the expert must never
        # replace the command that will actually be executed.
        action = check_action(self.student(obs), actor).detach().clone()
        if not torch.equal(obs['actor'], before):
            raise RuntimeError('Student mutated the actor observation')
        self.expert_calls += 1
        label = check_action(self.expert(obs), actor).detach().clone()
        if not torch.equal(obs['actor'], before):
            raise RuntimeError('Expert mutated the actor observation')
        self.observations.append(before[0].cpu().numpy().copy())
        self.expert_actions.append(label[0].cpu().numpy().copy())
        self.student_actions.append(action[0].cpu().numpy().copy())
        return action


def collect_full_episode(session, student: Policy, expert: Policy, *, seed, offsets):
    """Reuse the verified episode boundary and sample-before-action convention."""
    policy = FullLabelPolicy(student, expert)
    rollout = run_rollout(session, policy, seed=seed, offsets=offsets)
    # Check that the labels refer to the exact observations in the rollout,
    # including the last action before an automatic reset.
    if (policy.expert_calls != rollout.steps
            or not np.array_equal(np.stack(policy.observations), rollout.observations)
            or not np.array_equal(np.stack(policy.student_actions), rollout.actions)):
        raise RuntimeError('Label alignment or executed student action mismatch')
    if rollout.stop_reason not in ('failure', 'reference_complete'):
        raise RuntimeError('Unclassified or truncated episode')
    return rollout, np.stack(policy.expert_actions)


def label_paths(path: Path):
    return path.with_suffix('.labels.npz'), path.with_suffix('.labels.json')


def save_full_episode(rollout: RolloutResult, labels: np.ndarray, path: Path, provenance: dict):
    """Separate expert targets from raw executed actions; retain provenance."""
    path = Path(path)
    label_path, label_meta = label_paths(path)
    if any(p.exists() for p in (path, path.with_suffix('.json'), label_path, label_meta)):
        raise FileExistsError(f'Refusing to overwrite {path}')
    if (labels.shape != (rollout.steps, ACTION_DIM) or labels.dtype.kind != 'f'
            or not np.isfinite(labels).all()):
        raise ValueError('Expected one finite expert target per visited state')
    if (provenance.get('policy') != 'student' or provenance.get('purpose') != 'dagger_full'
            or provenance.get('beta') != 0 or not provenance.get('expert_sha256')):
        raise ValueError('Expected full DAgger provenance')
    save_rollout(rollout, path, provenance=provenance)
    np.savez_compressed(label_path, frame_idx=rollout.frame_idx,
                        observations=rollout.observations, expert_actions=labels)
    meta = {'schema': 'g1.coursework.dagger_full_labels.v1', 'beta': 0,
            'expert_calls': rollout.steps, 'labels': rollout.steps,
            'rollout_sha256': _hash(path), 'rollout_summary_sha256': _hash(path.with_suffix('.json')),
            'labels_sha256': _hash(label_path), 'expert_sha256': provenance['expert_sha256']}
    with label_meta.open('x', encoding='utf-8') as stream:
        json.dump(meta, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return meta


def load_full_labels(path: Path):
    """Validate alignment and integrity before the labels may enter training."""
    path = Path(path)
    episode = load_episode(path)
    label_path, label_meta = label_paths(path)
    meta = json.loads(label_meta.read_text(encoding='utf-8'))
    p = episode.metadata['provenance']
    if (meta.get('schema') != 'g1.coursework.dagger_full_labels.v1'
            or meta.get('beta') != 0 or p.get('beta') != 0
            or p.get('policy') != 'student' or p.get('purpose') != 'dagger_full'
            or not p.get('expert_sha256') or meta.get('expert_sha256') != p['expert_sha256']
            or meta.get('expert_calls') != episode.steps or meta.get('labels') != episode.steps
            or meta.get('rollout_sha256') != _hash(path)
            or meta.get('rollout_summary_sha256') != _hash(path.with_suffix('.json'))
            or meta.get('labels_sha256') != _hash(label_path)
            or episode.metadata['requested_steps'] != episode.metadata['planned_full_steps']
            or episode.metadata['stop_reason'] not in ('failure', 'reference_complete')):
        raise ValueError('Invalid full DAgger label provenance')
    with np.load(path, allow_pickle=False) as data, np.load(label_path, allow_pickle=False) as labeled:
        obs, actions = labeled['observations'], labeled['expert_actions']
        if (not np.array_equal(labeled['frame_idx'], data['frame_idx'])
                or not np.array_equal(obs, data['observations'])
                or obs.shape != (episode.steps, OBS_DIM) or actions.shape != (episode.steps, ACTION_DIM)
                or actions.dtype.kind != 'f' or not np.isfinite(actions).all()):
            raise ValueError('Invalid or misaligned expert labels')
    return episode, obs, actions, meta
