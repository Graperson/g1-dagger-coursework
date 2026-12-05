"""Known-value, mismatched-window and malformed-record tests for metrics."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np

from src.environment import ACTION_DIM, JOINT_ORDER
from src.metrics import (compare_episodes, episode_metrics, joint_error_per_step,
                         load_episode, summarize_episodes, tracking_rmse)
from src.rollout import run_rollout, save_rollout
from test_rollout import FakeSession, expert


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.good = self.make_episode("good")
        self.failed = self.make_episode("failed", done_step=2, terms=("anchor_pos",))

    def make_episode(self, name, *, seed=42, max_steps=None, motion_hash="a" * 64, **kwargs):
        result = run_rollout(FakeSession(**kwargs), expert(), seed=seed, max_steps=max_steps)
        path = self.root / f"{name}.npz"
        save_rollout(result, path, provenance={"motion_sha256": motion_hash})
        return load_episode(path)

    def test_known_rmse_and_per_joint(self):
        ref = np.zeros((2, ACTION_DIM))
        actual = np.zeros_like(ref)
        actual[1, :] = 2
        np.testing.assert_allclose(joint_error_per_step(ref, actual), [0, 2])
        self.assertAlmostEqual(tracking_rmse(ref, actual), np.sqrt(2))
        episode = replace(self.failed, q_ref=ref, q_actual=actual)
        report = episode_metrics(episode)
        self.assertEqual(list(report["joint_rmse_rad"]), list(JOINT_ORDER))
        self.assertAlmostEqual(report["joint_rmse_rad"][JOINT_ORDER[0]], np.sqrt(2))

    def test_reject_bad_angles(self):
        ref = np.zeros((2, ACTION_DIM))
        for bad in (np.zeros((1, ACTION_DIM)), np.full_like(ref, np.nan), np.zeros((2, 28))):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                tracking_rmse(ref, bad)
        with self.assertRaises(ValueError):
            tracking_rmse(ref[:0], ref[:0])

    def test_episode_time_and_failure(self):
        report = episode_metrics(self.failed)
        self.assertFalse(report["success"])
        self.assertAlmostEqual(report["duration_s"], .04)
        self.assertAlmostEqual(report["rmse_last_sample_s"], .02)
        self.assertAlmostEqual(report["completion_fraction"], 2 / 3)

    def test_common_prefix_avoids_truncation_bias(self):
        # A long run has an error of 10 only after the short one has ended.
        long = replace(self.good, q_actual=self.good.q_ref + np.array([[1], [1], [10]]))
        short = replace(self.failed, q_actual=self.failed.q_ref + 2)
        self.assertGreater(episode_metrics(long)["rmse_rad"], episode_metrics(short)["rmse_rad"])
        report = compare_episodes([long, short])
        self.assertEqual(report["common_rmse_steps"], 2)
        self.assertEqual([r["rmse_rad"] for r in report["episodes"]], [1.0, 2.0])
        self.assertAlmostEqual(report["episodes"][0]["duration_s"], .06)

    def test_reject_different_motion_and_initial_seed(self):
        different = self.make_episode("other_motion", motion_hash="b" * 64)
        seed = self.make_episode("other_seed", seed=123)
        for other in (different, seed):
            with self.assertRaises(ValueError):
                compare_episodes([self.good, other])

    def test_reject_inconsistent_reference(self):
        other = replace(self.failed, q_ref=self.failed.q_ref + .001)
        with self.assertRaises(ValueError):
            compare_episodes([self.good, other])

    def test_invalid_window(self):
        for n in (0, 4, -1, True):
            with self.assertRaises(ValueError):
                episode_metrics(self.good, rmse_steps=n)

    def test_success_rate_counts_failures(self):
        report = summarize_episodes([self.good, self.failed])
        self.assertEqual(report["success_rate_pct"], 50.0)
        self.assertAlmostEqual(report["mean_duration_s"], .05)
        self.assertAlmostEqual(report["std_duration_s"], np.sqrt(.0002))
        self.assertIsNone(summarize_episodes([self.good])["std_duration_s"])

    def test_invalid_termination_excluded_from_group(self):
        diagnostic = self.make_episode("short", max_steps=1)
        unknown = self.make_episode("unknown", done_step=1)
        for other in (diagnostic, unknown):
            with self.assertRaises(ValueError):
                summarize_episodes([self.good, other])

    def test_reject_inconsistent_summary(self):
        path = self.root / "good.json"
        meta = json.loads(path.read_text())
        meta["duration_s"] = 99.0
        path.write_text(json.dumps(meta))
        with self.assertRaises(ValueError):
            load_episode(path.with_suffix(".npz"))

    def test_reject_bad_frame_sequence(self):
        path = self.root / "good.npz"
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        arrays["frame_idx"][1] = 0
        np.savez_compressed(path, **arrays)
        with self.assertRaises(ValueError):
            load_episode(path)


if __name__ == "__main__":
    unittest.main()
