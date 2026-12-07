"""BC fit, validation separation, and checkpoint regression tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from src.dataset import build_expert_dataset, normalization_stats
from src.policies import BCPolicy, load_bc_policy
from src.training import TrainingConfig, fit_bc, evaluate_mse
from src.rollout import run_rollout, save_rollout
from test_rollout import FakeSession, expert
from dataclasses import replace


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        def make(role, offsets, shift):
            path = self.root / f"{role}.npz"
            result = run_rollout(FakeSession(), expert(), offsets=offsets)
            result = replace(result, observations=result.observations + shift)
            save_rollout(result, path, provenance={"policy":"expert", "motion_sha256":"a"*64,
                         "checkpoint_sha256":"b"*64, "device":"cpu", "torch_version":"test"})
            return build_expert_dataset([path], role=role)
        self.train = make("train", {}, 0)
        self.val = make("validation", {"left_knee": .03}, 0.01)
        self.config = TrainingConfig(seed=101, epochs=5, batch_size=2)

    def test_fixed_update_budget_and_best_epoch(self):
        ckpt, summary = fit_bc(self.train, self.val, self.config)
        self.assertEqual(summary["total_updates"], 10)
        best = min(summary["history"], key=lambda row: row["validation_mse"])
        self.assertEqual(ckpt["metadata"]["best_epoch"], best["epoch"])
        self.assertEqual(summary["best_updates"], best["updates"])
        self.assertLess(summary["history"][-1]["train_mse"], summary["initial_train_mse"])

    def test_train_only_normalization_and_checkpoint(self):
        ckpt, summary = fit_bc(self.train, self.val, self.config)
        mean, std = normalization_stats(self.train)
        np.testing.assert_array_equal(ckpt["metadata"]["mean"], mean)
        np.testing.assert_array_equal(ckpt["metadata"]["std"], std)
        path = self.root / "best.pt"
        torch.save(ckpt, path)
        restored = load_bc_policy(path)
        self.assertAlmostEqual(evaluate_mse(restored, torch.from_numpy(self.val.observations),
                               torch.from_numpy(self.val.expert_actions), 2), summary["best_validation_mse"], places=10)

    def test_repeated_seed(self):
        a, sa = fit_bc(self.train, self.val, self.config)
        b, sb = fit_bc(self.train, self.val, self.config)
        self.assertEqual(sa, sb)
        for k in a["state_dict"]:
            torch.testing.assert_close(a["state_dict"][k], b["state_dict"][k], rtol=0, atol=0)

    def test_validation_does_not_change_updates(self):
        # Changing validation labels cannot change the trained weights for one epoch.
        # Rebuild valid metadata hashes for a synthetic label change.
        from src.dataset import _pairs_hash
        y = self.val.expert_actions + 1
        meta = {**self.val.metadata, "episodes": [{**self.val.metadata["episodes"][0],
                 "pairs_sha256": _pairs_hash(self.val.observations, y)}]}
        other = replace(self.val, expert_actions=y, metadata=meta)
        cfg = replace(self.config, epochs=1)
        a, sa = fit_bc(self.train, self.val, cfg)
        b, sb = fit_bc(self.train, other, cfg)
        for k in a["state_dict"]:
            torch.testing.assert_close(a["state_dict"][k], b["state_dict"][k], rtol=0, atol=0)
        self.assertNotEqual(sa["best_validation_mse"], sb["best_validation_mse"])

    def test_weighted_mse_short_batch(self):
        policy = BCPolicy(np.zeros(160), np.ones(160), hidden_dims=(2,))
        for p in policy.parameters():
            torch.nn.init.zeros_(p)
        x = torch.zeros(3, 160)
        y = torch.zeros(3, 29)
        y[-1] = 3
        self.assertAlmostEqual(evaluate_mse(policy, x, y, 2), 3.0)

    def test_invalid_split_and_config(self):
        with self.assertRaises(ValueError):
            fit_bc(self.val, self.train, self.config)
        with self.assertRaises(ValueError):
            TrainingConfig(seed=1, batch_size=0)
        with self.assertRaises(ValueError):
            TrainingConfig(seed=1, learning_rate=float("nan"))
