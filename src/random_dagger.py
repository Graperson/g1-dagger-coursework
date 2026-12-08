"""Uniform budget-matched labeling of a fixed learner trajectory, beta=0."""
from __future__ import annotations
import numpy as np
import torch
from src.environment import ACTION_DIM, OBS_DIM
from src.policies import check_action
from src.rollout import run_rollout


def random_indices(lengths, budget, seed):
    """Uniform sample of unique rows across the entire round, then split by episode."""
    if not lengths or any(type(n) is not int or n <= 0 for n in lengths):
        raise ValueError('Expected positive episode lengths')
    if type(budget) is not int or budget < 0 or type(seed) is not int or seed < 0:
        raise ValueError('Invalid random budget/seed')
    n = sum(lengths)
    chosen = np.sort(np.random.Generator(np.random.PCG64(seed)).choice(n, size=min(n,budget), replace=False))
    edges = np.cumsum([0,*lengths])
    return [chosen[(chosen>=a)&(chosen<b)]-a for a,b in zip(edges[:-1],edges[1:])]


def check_indices(indices, steps):
    idx = np.asarray(indices)
    if (idx.ndim != 1 or idx.dtype.kind not in 'iu' or (len(idx) and
            (np.any(idx<0) or np.any(idx>=steps) or np.any(idx[1:]<=idx[:-1])))):
        raise ValueError('Invalid sorted unique row indices')
    return idx.astype(np.int64)


class RandomReplayPolicy:
    """Only label planned rows, verifying the replay BEFORE calling the expert."""
    def __init__(self, student, expert, indices, reference, session, atol=1e-6):
        self.student, self.expert, self.session = student, expert, session
        self.reference, self.atol = reference, atol
        self.indices = check_indices(indices,len(reference['observations']))
        self.selected = set(self.indices.tolist())
        self.labels, self.observations, self.calls, self.step = [], [], 0, 0

    @torch.no_grad()
    def __call__(self, obs):
        t = self.step
        if t >= len(self.reference['observations']):
            raise RuntimeError('Replay longer than baseline')
        actor = obs['actor']; before = actor.detach().clone()
        action = check_action(self.student(obs), actor).detach().clone()
        if not torch.equal(actor,before):
            raise RuntimeError('Student mutated actor observation')
        # Validate alignment for every step, even when it is not selected.
        for name, tensor in [('observations',before),('actions',action),
                ('q_ref',self.session.motion.joint_pos),('q_actual',self.session.robot.data.joint_pos)]:
            a = tensor[0].detach().cpu().numpy()
            if not np.allclose(a,self.reference[name][t],atol=self.atol,rtol=0):
                raise RuntimeError(f'Replay diverged before expert call: {name} at row {t}')
        if t in self.selected:
            self.calls += 1
            label = check_action(self.expert(obs),actor).detach().clone()
            if not torch.equal(actor,before):
                raise RuntimeError('Expert mutated actor observation')
            self.labels.append(label[0].cpu().numpy().copy())
            self.observations.append(before[0].cpu().numpy().copy())
        self.step += 1
        return action


def collect_random_episode(session,student,expert,indices,reference,*,seed,offsets):
    policy = RandomReplayPolicy(student,expert,indices,reference,session)
    rollout = run_rollout(session,policy,seed=seed,offsets=offsets)
    if (rollout.steps!=len(reference['observations']) or rollout.stop_reason not in ('failure','reference_complete')
            or not np.array_equal(rollout.frame_idx,reference['frame_idx'])
            or not np.array_equal(rollout.done_after_action,reference['done_after_action'])
            or policy.calls!=len(policy.indices)):
        raise RuntimeError('Replay length, termination or query count mismatch')
    labels = np.stack(policy.labels) if policy.labels else np.empty((0,ACTION_DIM),dtype=rollout.actions.dtype)
    x = np.stack(policy.observations) if policy.observations else np.empty((0,OBS_DIM),dtype=rollout.observations.dtype)
    if not np.array_equal(x,rollout.observations[policy.indices]):
        raise RuntimeError('Random labels misaligned')
    return rollout, labels
