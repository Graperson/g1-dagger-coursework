"""Selective DAgger: query only when the current joint RMS error exceeds tau."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.dagger import _hash, label_paths
from src.environment import ACTION_DIM, OBS_DIM
from src.metrics import load_episode
from src.policies import check_action
from src.rollout import run_rollout, save_rollout
from src.selection import score, query_mask


class SelectiveLabelPolicy:
    """The learner always acts. Unselected states never call the expert."""
    def __init__(self, session, student, expert, threshold_rad):
        query_mask([0.0], threshold_rad)  # Validate even before the first action.
        self.session, self.student, self.expert = session, student, expert
        self.threshold_rad = float(threshold_rad)
        self.errors, self.observations, self.actions, self.labels = [], [], [], []
        self.indices = []
        self.expert_calls = 0

    @torch.no_grad()
    def __call__(self, obs):
        # Observe the same physical state and reference as the rollout logger.
        ref = self.session.motion.joint_pos.detach().cpu().numpy().copy()
        actual = self.session.robot.data.joint_pos.detach().cpu().numpy().copy()
        error = float(score(ref, actual)[0])
        index = len(self.errors)
        self.errors.append(error)
        actor = obs['actor']
        before = actor.detach().clone()
        action = check_action(self.student(obs), actor).detach().clone()
        if not torch.equal(obs['actor'], before):
            raise RuntimeError('Student mutated the actor observation')
        # The expert is invoked only inside the selected branch.
        if error > self.threshold_rad:
            self.expert_calls += 1
            label = check_action(self.expert(obs), actor).detach().clone()
            if not torch.equal(obs['actor'], before):
                raise RuntimeError('Expert mutated the actor observation')
            self.indices.append(index)
            self.labels.append(label[0].cpu().numpy().copy())
        self.observations.append(before[0].cpu().numpy().copy())
        self.actions.append(action[0].cpu().numpy().copy())
        return action


def collect_selective_episode(session, student, expert, *, threshold_rad, seed, offsets):
    """Return the complete learner rollout plus sparse expert targets."""
    policy = SelectiveLabelPolicy(session, student, expert, threshold_rad)
    rollout = run_rollout(session, policy, seed=seed, offsets=offsets)
    errors = score(rollout.q_ref, rollout.q_actual)
    indices = np.asarray(policy.indices, dtype=np.int64)
    labels = (np.stack(policy.labels) if policy.labels else
              np.empty((0, ACTION_DIM), dtype=rollout.actions.dtype))
    # Audit every decision against the recorded pre-action state.
    if (not np.array_equal(errors, np.asarray(policy.errors))
            or not np.array_equal(indices, np.flatnonzero(query_mask(errors, threshold_rad)))
            or policy.expert_calls != len(indices)
            or not np.array_equal(np.stack(policy.observations), rollout.observations)
            or not np.array_equal(np.stack(policy.actions), rollout.actions)):
        raise RuntimeError('Selection or action alignment mismatch')
    if rollout.stop_reason not in ('failure', 'reference_complete'):
        raise RuntimeError('Unclassified or truncated episode')
    return rollout, indices, labels


def _check_sparse(indices, labels, errors, threshold):
    expected = np.flatnonzero(query_mask(errors, threshold))
    if (indices.dtype.kind not in 'iu' or not np.array_equal(indices, expected)
            or labels.shape != (len(indices), ACTION_DIM) or labels.dtype.kind != 'f'
            or not np.isfinite(labels).all()):
        raise ValueError('Invalid sparse labels or query mask')


def _check_provenance(p):
    if (p.get('policy') != 'student' or p.get('purpose') != 'dagger_selective'
            or p.get('beta') != 0 or not p.get('expert_sha256')
            or not p.get('calibration_report_sha256')):
        raise ValueError('Expected selective DAgger provenance')
    query_mask([0.0], p['threshold_rad'])


def save_selective_episode(rollout, indices, labels, path, provenance):
    """Save all visited states, and a separate sparse file of expert answers."""
    path = Path(path)
    lp, lm = label_paths(path)
    if any(p.exists() for p in (path, path.with_suffix('.json'), lp, lm)):
        raise FileExistsError(f'Refusing to overwrite {path}')
    _check_provenance(provenance)
    errors = score(rollout.q_ref, rollout.q_actual)
    _check_sparse(indices, labels, errors, provenance['threshold_rad'])
    if (rollout.requested_steps != rollout.summary()['planned_full_steps']
            or rollout.stop_reason not in ('failure', 'reference_complete')):
        raise ValueError('Expected full-horizon attempt')
    save_rollout(rollout, path, provenance=provenance)
    np.savez_compressed(lp, row_idx=indices, frame_idx=rollout.frame_idx[indices],
                        observations=rollout.observations[indices], expert_actions=labels)
    meta = {'schema':'g1.coursework.selective_labels.v1','beta':0,
            'threshold_rad':provenance['threshold_rad'], 'visited_states':rollout.steps,
            'expert_calls':len(indices), 'labels':len(indices),
            'rollout_sha256':_hash(path), 'rollout_summary_sha256':_hash(path.with_suffix('.json')),
            'labels_sha256':_hash(lp), 'expert_sha256':provenance['expert_sha256'],
            'calibration_report_sha256':provenance['calibration_report_sha256']}
    with lm.open('x', encoding='utf-8') as stream:
        json.dump(meta, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return meta


def load_selective_labels(path):
    """Recompute mask from actual recorded angles; reject altered/misaligned labels."""
    path = Path(path)
    ep = load_episode(path)
    lp, lm = label_paths(path)
    meta = json.loads(lm.read_text(encoding='utf-8'))
    p = ep.metadata['provenance']
    _check_provenance(p)
    if (meta.get('schema') != 'g1.coursework.selective_labels.v1' or meta.get('beta') != 0
            or any(meta.get(k) != p[k] for k in ('threshold_rad','expert_sha256','calibration_report_sha256'))
            or meta.get('visited_states') != ep.steps
            or meta.get('rollout_sha256') != _hash(path)
            or meta.get('rollout_summary_sha256') != _hash(path.with_suffix('.json'))
            or meta.get('labels_sha256') != _hash(lp)
            or ep.metadata['requested_steps'] != ep.metadata['planned_full_steps']
            or ep.metadata['stop_reason'] not in ('failure','reference_complete')):
        raise ValueError('Invalid selective label provenance')
    with np.load(path, allow_pickle=False) as raw, np.load(lp, allow_pickle=False) as data:
        indices, obs, labels = data['row_idx'], data['observations'], data['expert_actions']
        _check_sparse(indices, labels, score(ep.q_ref,ep.q_actual), p['threshold_rad'])
        if (meta.get('expert_calls') != len(indices) or meta.get('labels') != len(indices)
                or obs.shape != (len(indices), OBS_DIM)
                or not np.array_equal(obs, raw['observations'][indices])
                or not np.array_equal(data['frame_idx'], raw['frame_idx'][indices])):
            raise ValueError('Selective labels misaligned with rollout')
    return ep, obs, labels, meta
