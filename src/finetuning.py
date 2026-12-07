"""Matched-update fine-tuning for independent imitation-learning branches."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.dataset import ExpertDataset, check_train_validation, normalization_stats
from src.environment import OBS_DIM, ACTION_DIM
from src.policies import load_bc_policy
from src.training import checkpoint_for, evaluate_mse


@dataclass(frozen=True)
class RoundConfig:
    seed: int
    updates: int
    batch_size: int = 256
    learning_rate: float = 3e-4
    report_every: int = 144

    def __post_init__(self):
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError('Invalid sampler seed')
        if any(type(v) is not int or v <= 0 for v in (self.updates, self.batch_size, self.report_every)):
            raise ValueError('Invalid update budget or batch size')
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError('Invalid learning rate')


def combine_pairs(train: ExpertDataset, additions=()):
    """Append expert labels without modifying the initial expert dataset."""
    xs, ys = [train.observations], [train.expert_actions]
    for x, y in additions:
        x, y = np.asarray(x), np.asarray(y)
        if (x.ndim != 2 or y.ndim != 2 or x.shape != (len(y), OBS_DIM)
                or y.shape[1] != ACTION_DIM or len(x) == 0
                or x.dtype.kind != 'f' or y.dtype.kind != 'f'):
            raise ValueError('Invalid new observation/label pairs')
        xs.append(x)
        ys.append(y)
    with np.errstate(over='ignore', invalid='ignore'):
        x, y = np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float32)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite training pair')
    return x, y


def fit_round(parent: Path, train: ExpertDataset, validation: ExpertDataset,
              additions, config: RoundConfig, *, extra_metadata=None, on_progress=None):
    """Use exactly the prescribed number of full batches; save final weights.

    Normalization is inherited from the initial BC, never fitted on added data.
    Adam is reset for each branch. Validation measures performance, not weights.
    """
    check_train_validation(train, validation)
    policy = load_bc_policy(parent, 'cpu')
    mean, std = normalization_stats(train)
    if not np.array_equal(policy.mean.numpy(), mean) or not np.array_equal(policy.std.numpy(), std):
        raise ValueError('Parent normalization differs from initial train statistics')
    x, y = combine_pairs(train, additions)
    tx, ty = torch.from_numpy(x), torch.from_numpy(y)
    bx, by = torch.as_tensor(train.observations), torch.as_tensor(train.expert_actions)
    vx, vy = torch.as_tensor(validation.observations), torch.as_tensor(validation.expert_actions)
    sampler = torch.Generator(device='cpu').manual_seed(config.seed)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate)
    history = []
    def measure(updates):
        row = {'updates': updates,
               'base_train_mse': evaluate_mse(policy, bx, by, config.batch_size),
               'train_mse': evaluate_mse(policy, tx, ty, config.batch_size),
               'validation_mse': evaluate_mse(policy, vx, vy, config.batch_size)}
        history.append(row)
        if on_progress:
            on_progress(row.copy())
    measure(0)
    # Uniform sampling with replacement gives the same number of scalar targets
    # and optimizer steps in both branches, irrespective of dataset sizes.
    for update in range(1, config.updates + 1):
        policy.train()
        idx = torch.randint(len(tx), (config.batch_size,), generator=sampler)
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(policy.forward_actor(tx[idx]), ty[idx])
        if not torch.isfinite(loss).item():
            raise FloatingPointError('Nonfinite training loss')
        loss.backward()
        optimizer.step()
        if update % config.report_every == 0 or update == config.updates:
            measure(update)
    parent_meta = torch.load(parent, map_location='cpu', weights_only=True)['metadata']
    # Do not describe a final fixed-update checkpoint as a validation-selected one.
    meta = {k: v for k, v in parent_meta.items() if k not in ('best_epoch', 'best_updates')}
    meta.update(extra_metadata or {})
    meta.update({'round_config': vars(config), 'round_updates': config.updates,
                 'checkpoint_selection': 'final_fixed_updates', 'optimizer_reset': True,
                 'sampling': 'uniform_with_replacement'})
    return checkpoint_for(policy, meta), {'base_samples': len(bx), 'new_samples': len(tx)-len(bx),
        'train_samples': len(tx), 'validation_samples': len(vx), 'updates': config.updates,
        'batch_size': config.batch_size, 'sample_draws': config.updates * config.batch_size,
        'initial': history[0], 'final': history[-1], 'history': history}
