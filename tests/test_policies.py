"""Policy tests independent of MJLab and external weights."""
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from src.environment import ACTION_DIM, OBS_DIM
from src.policies import BC_SCHEMA, BCPolicy, ExpertPolicy, build_mlp, load_bc_policy


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(7)
        self.mean = torch.randn(OBS_DIM)
        self.std = torch.rand(OBS_DIM) + 0.1
        self.actor = torch.randn(3, OBS_DIM)
        self.policy = BCPolicy(self.mean, self.std, hidden_dims=(8, 4))

    def checkpoint(self):
        return {"metadata": {"schema": BC_SCHEMA, "obs_dim": OBS_DIM,
                "action_dim": ACTION_DIM, "history_length": 1,
                "mean": self.mean.tolist(), "std": self.std.tolist(),
                "hidden_dims": [8, 4], "normalization_eps": 0.01},
                "state_dict": self.policy.model.state_dict()}

    def load(self, checkpoint):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save(checkpoint, path)
            return load_bc_policy(path)

    def test_default_architecture(self):
        net = build_mlp()
        self.assertEqual([tuple(layer.weight.shape) for layer in net if isinstance(layer, nn.Linear)],
                         [(512, 160), (256, 512), (128, 256), (29, 128)])
        self.assertEqual(sum(p.numel() for p in net.parameters()), 250397)
        self.assertIsInstance(net[-1], nn.Linear)

    def test_manual_forward(self):
        x = (self.actor - self.mean) / (self.std + 0.01)
        # Independent calculation of the layer sequence and normalization.
        net = self.policy.model
        x = F.elu(F.linear(x, net[0].weight, net[0].bias))
        x = F.elu(F.linear(x, net[2].weight, net[2].bias))
        expected = F.linear(x, net[4].weight, net[4].bias)
        torch.testing.assert_close(self.policy({"actor": self.actor}), expected)

    def test_gradients_for_training(self):
        self.policy.forward_actor(self.actor).square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in self.policy.parameters()))
        self.assertFalse(self.policy.mean.requires_grad)
        self.assertFalse(self.policy.std.requires_grad)

    def test_checkpoint_roundtrip(self):
        loaded = self.load(self.checkpoint())
        self.assertFalse(loaded.training)
        torch.testing.assert_close(loaded({"actor": self.actor}), self.policy({"actor": self.actor}))

    def test_invalid_checkpoint_metadata(self):
        for key, value in [("schema", "wrong"), ("obs_dim", 159), ("action_dim", 28), ("history_length", 2)]:
            with self.subTest(key=key):
                checkpoint = self.checkpoint()
                checkpoint["metadata"][key] = value
                with self.assertRaises(ValueError):
                    self.load(checkpoint)

    def test_nonfinite_checkpoint_weights(self):
        checkpoint = self.checkpoint()
        checkpoint["state_dict"]["0.weight"] = torch.full_like(checkpoint["state_dict"]["0.weight"], float("nan"))
        with self.assertRaises(ValueError):
            self.load(checkpoint)

    def test_invalid_normalization(self):
        for mean, std, eps in [(self.mean[:-1], self.std, 0.01),
                               (self.mean, self.std * 0, 0.01),
                               (self.mean * float("nan"), self.std, 0.01),
                               (self.mean, self.std, -1.0)]:
            with self.subTest(eps=eps):
                with self.assertRaises(ValueError):
                    BCPolicy(mean, std, normalization_eps=eps)

    def test_invalid_observation(self):
        for actor in [torch.zeros(1, OBS_DIM-1), torch.zeros(OBS_DIM),
                      torch.full((1, OBS_DIM), float("nan")), torch.zeros(0, OBS_DIM)]:
            with self.subTest(shape=tuple(actor.shape)):
                with self.assertRaises(ValueError):
                    self.policy({"actor": actor})

    def test_expert_passes_full_observation_and_preserves_raw_actions(self):
        obs = {"actor": self.actor, "critic": torch.zeros(3, 286)}
        action = torch.full((3, ACTION_DIM), 2.5)
        def native(given):
            self.assertIs(given, obs)
            return action
        expert = ExpertPolicy(native, runner=None)
        self.assertIs(expert(obs), action)

    def test_expert_rejects_invalid_actions(self):
        for action in [torch.zeros(3, ACTION_DIM-1), torch.full((3, ACTION_DIM), float("inf"))]:
            expert = ExpertPolicy(lambda obs: action, runner=None)
            with self.assertRaises(ValueError):
                expert({"actor": self.actor})


if __name__ == "__main__":
    unittest.main()
