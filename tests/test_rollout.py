"""Exercise episode boundaries and logging without a simulator installation."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from src.environment import ACTION_DIM, OBS_DIM, MotionTiming
from src.policies import ExpertPolicy
from src.rollout import run_rollout, save_rollout


class FakeSession:
    """Mutable buffers, a cyclic reference, clipping, and automatic reset on done."""

    def __init__(self, frames=4, done_step=None, terms=(), jump=False):
        self.timing = MotionTiming(frames, 60, 0.02)
        self.config = SimpleNamespace(seed=42)
        self.env = self
        self.raw = self
        self.robot = SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros(1, ACTION_DIM)))
        self.motion = SimpleNamespace(time_steps=torch.tensor([1]), joint_pos=torch.ones(1, ACTION_DIM))
        self.actor = torch.zeros(1, OBS_DIM)
        self.termination_manager = SimpleNamespace(
            terminated=torch.tensor([False]), active_terms=["time_out", "anchor_pos", "ee_body_pos"],
            get_term=lambda name: torch.tensor([name in self.fired]))
        self.done_step, self.terms, self.jump = done_step, terms, jump
        self.buffer = torch.zeros(1)
        self.fired = ()
        self.calls = self.resets = 0
        self.reset_args = None

    def reset(self, *, seed, offsets):
        self.buffer.zero_()
        self.resets += 1
        self.calls = 0
        self.fired = ()
        self.reset_args = seed, offsets
        self.robot.data.joint_pos.zero_()
        self.motion.time_steps.fill_(1)
        self.motion.joint_pos.fill_(1)
        self.actor.zero_()
        return {"actor": self.actor}

    def step(self, action):
        assert not torch.is_inference_mode_enabled()
        assert not torch.is_grad_enabled()
        assert not action.is_inference()
        self.buffer = torch.ones(1)
        self.calls += 1
        action.clamp_(-1, 1)
        done = self.calls == self.done_step
        self.fired = self.terms if done else ()
        self.termination_manager.terminated.fill_(any(x != "time_out" for x in self.fired))
        # Mutate existing buffers to detect accidental aliasing in the logger.
        self.actor.fill_(999 if done else self.calls)
        self.robot.data.joint_pos.fill_(999 if done else self.calls)
        frame = 0 if done else (self.calls + 1) % self.timing.frames
        self.motion.time_steps.fill_(frame + (1 if self.jump else 0))
        self.motion.joint_pos.fill_(frame)
        return {"actor": self.actor}, torch.zeros(1), torch.tensor([done]), {}


def expert():
    return ExpertPolicy(lambda obs: torch.full((1, ACTION_DIM), 2.5), runner=None)


class RolloutTests(unittest.TestCase):
    def test_complete_stops_before_wrap(self):
        session = FakeSession()
        result = run_rollout(session, expert())
        self.assertEqual((session.calls, session.resets), (3, 1))
        self.assertTrue(result.success)
        np.testing.assert_array_equal(result.frame_idx, [1, 2, 3])
        np.testing.assert_allclose(result.times_s, [0, .02, .04])
        self.assertAlmostEqual(result.duration_s, .06)
        self.assertEqual(result.stop_reason, "reference_complete")

    def test_first_failure_and_mutable_buffers(self):
        result = run_rollout(FakeSession(done_step=2, terms=("ee_body_pos",)), expert())
        self.assertFalse(result.success)
        self.assertEqual(result.stop_reason, "failure")
        self.assertEqual(result.fired_terms, ("ee_body_pos",))
        np.testing.assert_array_equal(result.done_after_action, [False, True])
        np.testing.assert_array_equal(result.observations[:, 0], [0, 1])
        np.testing.assert_array_equal(result.q_actual[:, 0], [0, 1])
        np.testing.assert_array_equal(result.q_ref[:, 0], [1, 2])
        np.testing.assert_array_equal(result.actions, np.full((2, ACTION_DIM), 2.5))
        self.assertAlmostEqual(result.duration_s, .04)

    def test_failure_at_last_frame_is_failure(self):
        result = run_rollout(FakeSession(done_step=3, terms=("time_out", "anchor_pos")), expert())
        self.assertFalse(result.success)
        self.assertEqual(result.stop_reason, "failure")

    def test_timeout_at_last_frame_is_success(self):
        result = run_rollout(FakeSession(done_step=3, terms=("time_out",)), expert())
        self.assertTrue(result.success)
        self.assertTrue(result.done_after_action[-1])

    def test_early_timeout_and_unknown_done(self):
        for terms, reason in [( ("time_out",), "early_timeout"), ((), "unclassified_done")]:
            with self.subTest(terms=terms):
                result = run_rollout(FakeSession(done_step=1, terms=terms), expert())
                self.assertFalse(result.success)
                self.assertEqual(result.stop_reason, reason)

    def test_short_limit_and_seed_offsets(self):
        session = FakeSession()
        offsets = {"left_knee": .03}
        result = run_rollout(session, expert(), seed=15, offsets=offsets, max_steps=2)
        self.assertEqual(session.reset_args, (15, offsets))
        self.assertEqual(result.stop_reason, "step_limit")
        self.assertFalse(result.success)
        self.assertEqual(result.steps, 2)

    def test_invalid_limit_and_unexpected_reference(self):
        for limit in (0, 4, 1.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                run_rollout(FakeSession(), expert(), max_steps=limit)
        with self.assertRaisesRegex(RuntimeError, "reference index"):
            run_rollout(FakeSession(jump=True), expert())

    def test_repeated_rollouts_and_inference_mode_guard(self):
        session = FakeSession()
        first = run_rollout(session, expert())
        second = run_rollout(session, expert())
        np.testing.assert_array_equal(first.q_actual, second.q_actual)
        self.assertEqual(session.resets, 2)
        with torch.inference_mode(), self.assertRaisesRegex(RuntimeError, "no_grad"):
            run_rollout(session, expert())

    def test_invalid_action_rejected(self):
        session = FakeSession()
        with self.assertRaises(ValueError):
            run_rollout(session, lambda obs: torch.full((1, ACTION_DIM), float("nan")))
        self.assertEqual(session.calls, 0)

    def test_save_with_no_overwrite(self):
        result = run_rollout(FakeSession(), expert())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run.npz"
            summary = save_rollout(result, path, provenance={"policy": "expert"})
            self.assertTrue(summary["success"])
            self.assertTrue(path.with_suffix(".json").is_file())
            with np.load(path, allow_pickle=False) as arr:
                np.testing.assert_array_equal(arr["q_actual"], result.q_actual)
                np.testing.assert_array_equal(arr["frame_idx"], result.frame_idx)
            with self.assertRaises(FileExistsError):
                save_rollout(result, path)


if __name__ == "__main__":
    unittest.main()
