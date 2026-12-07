"""Supervised BC training using the common student network and train-only statistics."""
from __future__ import annotations

from dataclasses import dataclass
import math
import random

import numpy as np
import torch
from torch.nn import functional as F

from src.dataset import ExpertDataset, check_train_validation, normalization_stats
from src.environment import ACTION_DIM, OBS_DIM
from src.policies import BCPolicy, BC_SCHEMA


@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    epochs: int = 50
    batch_size: int = 256
    learning_rate: float = 3e-4
    device: str = "cpu"

    def __post_init__(self):
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Invalid training seed")
        if any(type(v) is not int or v < 1 for v in (self.epochs, self.batch_size)):
            raise ValueError("Epochs and batch size must be positive integers")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be positive and finite")


def checkpoint_for(policy: BCPolicy, extra: dict) -> dict:
    """Use the existing BC loader's schema; tensors are independent CPU copies."""
    return {"metadata": {**extra, "schema": BC_SCHEMA, "obs_dim": OBS_DIM,
                         "action_dim": ACTION_DIM, "history_length": 1,
                         "mean": policy.mean.detach().cpu().tolist(),
                         "std": policy.std.detach().cpu().tolist(),
                         "hidden_dims": list(policy.hidden_dims),
                         "normalization_eps": policy.normalization_eps},
            "state_dict": {k: v.detach().cpu().clone()
                           for k, v in policy.model.state_dict().items()}}


@torch.no_grad()
def evaluate_mse(policy: BCPolicy, x: torch.Tensor, y: torch.Tensor, batch_size: int) -> float:
    """Weight each batch by its actual number of scalar action targets."""
    if len(x) == 0 or len(x) != len(y) or batch_size < 1:
        raise ValueError("Invalid evaluation data")
    policy.eval()
    squared_sum = 0.0
    for start in range(0, len(x), batch_size):
        target = y[start:start + batch_size]
        error = policy.forward_actor(x[start:start + batch_size]) - target
        squared_sum += error.double().square().sum().item()
    mse = squared_sum / y.numel()
    if not math.isfinite(mse):
        raise FloatingPointError("Nonfinite evaluation loss")
    return mse


def fit_bc(train: ExpertDataset, validation: ExpertDataset, config: TrainingConfig,
           *, on_epoch=None) -> tuple[dict, dict]:
    """Train for a fixed epoch budget and return best validation checkpoint plus history.

    The validation set never updates weights or normalization. The best checkpoint
    is independent of later updates; ties select the earlier epoch.
    """
    check_train_validation(train, validation)
    mean, std = normalization_stats(train)
    random.seed(config.seed)
    np.random.seed(config.seed % (2**32))
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; explicitly choose CPU instead")
    policy = BCPolicy(mean, std).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate)
    # Keep the sampler on CPU so its sequence depends on the training seed.
    sampler = torch.Generator(device="cpu").manual_seed(config.seed)
    tx = torch.as_tensor(train.observations, dtype=torch.float32, device=device)
    ty = torch.as_tensor(train.expert_actions, dtype=torch.float32, device=device)
    vx = torch.as_tensor(validation.observations, dtype=torch.float32, device=device)
    vy = torch.as_tensor(validation.expert_actions, dtype=torch.float32, device=device)
    history = []
    best, best_mse, updates = None, float("inf"), 0
    initial_train = evaluate_mse(policy, tx, ty, config.batch_size)
    initial_validation = evaluate_mse(policy, vx, vy, config.batch_size)
    for epoch in range(1, config.epochs + 1):
        policy.train()
        # Every sample is used once per epoch; do not drop the final short batch.
        order = torch.randperm(len(tx), generator=sampler)
        for start in range(0, len(tx), config.batch_size):
            idx = order[start:start + config.batch_size].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(policy.forward_actor(tx[idx]), ty[idx])
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            updates += 1
        # Evaluate both sets with the same end-of-epoch weights.
        train_mse = evaluate_mse(policy, tx, ty, config.batch_size)
        val_mse = evaluate_mse(policy, vx, vy, config.batch_size)
        row = {"epoch": epoch, "updates": updates, "train_mse": train_mse,
               "validation_mse": val_mse}
        history.append(row)
        if val_mse < best_mse:
            best_mse = val_mse
            best = checkpoint_for(policy, {"training_seed": config.seed, "best_epoch": epoch,
                                            "best_updates": updates})
        if on_epoch is not None:
            on_epoch(row.copy())
    summary = {"initial_train_mse": initial_train, "initial_validation_mse": initial_validation,
               "best_epoch": best["metadata"]["best_epoch"],
               "best_updates": best["metadata"]["best_updates"],
               "best_validation_mse": best_mse, "total_updates": updates,
               "history": history}
    return best, summary
