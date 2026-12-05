"""Regression test for repeated simulation resets after policy inference."""
from types import SimpleNamespace
import unittest

import torch

from scripts.check_policies import check_policy
from src.environment import ACTION_DIM, OBS_DIM
from src.policies import BCPolicy, ExpertPolicy


class FakeSession:
    """Minimal stateful simulator that allocates a persistent contact buffer."""

    def __init__(self):
        self.env = self
        self.motion = SimpleNamespace(time_steps=torch.tensor([1]))
        self.contact_buffer = torch.zeros(1)
        self.step_modes = []
        self.step_actions = []

    def reset(self):
        # Like a real contact sensor, reset mutates a buffer from the last step.
        self.contact_buffer.zero_()
        self.motion.time_steps.fill_(1)
        return {"actor": torch.zeros(1, OBS_DIM)}

    def step(self, action):
        self.step_modes.append((torch.is_inference_mode_enabled(),
                                torch.is_grad_enabled(), action.is_inference()))
        self.step_actions.append(action.clone())
        # A lazy buffer allocated here must remain mutable at the next reset.
        self.contact_buffer = torch.ones(1)
        self.motion.time_steps.add_(1)
        return {"actor": torch.zeros(1, OBS_DIM)}, torch.zeros(1), torch.zeros(1, dtype=torch.bool), {}


class PolicySimulationBoundaryTests(unittest.TestCase):
    def test_expert_step_followed_by_student_reset(self):
        session = FakeSession()
        expert = ExpertPolicy(lambda obs: torch.full((1, ACTION_DIM), 2.5), runner=None)
        student = BCPolicy(torch.zeros(OBS_DIM), torch.ones(OBS_DIM), hidden_dims=(8, 4)).eval()

        # The expert's native inference can return a restricted inference tensor.
        self.assertTrue(expert(session.reset()).is_inference())
        expert_report = check_policy(session, expert, "expert")
        student_report = check_policy(session, student, "student")
        session.reset()

        # Both physical steps run without gradients, but not in inference mode.
        self.assertEqual(session.step_modes, [(False, False, False)] * 2)
        self.assertFalse(session.contact_buffer.is_inference())
        torch.testing.assert_close(session.step_actions[0], torch.full((1, ACTION_DIM), 2.5))
        for report in (expert_report, student_report):
            self.assertEqual(report["reference_before"], 1)
            self.assertEqual(report["reference_after"], 2)
            self.assertFalse(report["done_after_first_step"])
        self.assertEqual(expert_report["raw_action_max_abs"], 2.5)


if __name__ == "__main__":
    unittest.main()
