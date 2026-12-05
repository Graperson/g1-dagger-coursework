"""Check expert label alignment, split isolation and dataset storage."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.dataset import (build_expert_dataset, check_train_validation, load_dataset,
                         normalization_stats, save_dataset, validate_dataset)
from src.environment import ACTION_DIM, OBS_DIM
from src.rollout import run_rollout, save_rollout
from test_rollout import FakeSession, expert


class DatasetTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.good = self.make("good")

    def make(self, name, *, kind="expert", motion="a", checkpoint="b", seed=42,
             offsets=None, max_steps=None, done_step=None, terms=(), shift=0):
        result = run_rollout(FakeSession(done_step=done_step, terms=terms), expert(),
                             seed=seed, offsets=offsets, max_steps=max_steps)
        if shift:
            result = replace(result, observations=result.observations + shift)
        path = self.root / f"{name}.npz"
        save_rollout(result, path, provenance={"policy": kind, "motion_sha256": motion * 64,
                     "checkpoint_sha256": checkpoint * 64, "device": "cpu", "torch_version": "test"})
        return path

    def test_pairs_and_raw_labels(self):
        ds = build_expert_dataset([self.good], role="smoke")
        self.assertEqual(ds.observations.shape, (3, OBS_DIM))
        self.assertEqual(ds.expert_actions.shape, (3, ACTION_DIM))
        np.testing.assert_array_equal(ds.observations[:, 0], [0, 1, 2])
        np.testing.assert_array_equal(ds.expert_actions, np.full((3, ACTION_DIM), 2.5))
        np.testing.assert_array_equal(ds.frame_idx, [1, 2, 3])

    def test_multiple_episodes_and_failure_retained(self):
        failed = self.make("failed", done_step=2, terms=("anchor_pos",), offsets={"left_knee": .03})
        ds = build_expert_dataset([self.good, failed], role="train")
        np.testing.assert_array_equal(ds.episode_idx, [0, 0, 0, 1, 1])
        np.testing.assert_array_equal(ds.frame_idx, [1, 2, 3, 1, 2])
        self.assertEqual(ds.metadata["episodes"][1]["stop_reason"], "failure")

    def test_student_rejected(self):
        with self.assertRaisesRegex(ValueError, "expert labels"):
            build_expert_dataset([self.make("student", kind="student")], role="train")

    def test_mixed_motion_or_expert_rejected(self):
        for path in (self.make("motion", motion="c"), self.make("checkpoint", checkpoint="d")):
            with self.assertRaisesRegex(ValueError, "Do not mix"):
                build_expert_dataset([self.good, path], role="train")

    def test_duplicate_pairs_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_expert_dataset([self.good, self.make("copy", seed=123)], role="train")

    def test_diagnostic_and_unknown_rejected(self):
        for path in (self.make("short", max_steps=1), self.make("unknown", done_step=1)):
            with self.assertRaisesRegex(ValueError, "full-horizon"):
                build_expert_dataset([path], role="train")

    def test_roundtrip_and_no_overwrite(self):
        ds = build_expert_dataset([self.good], role="smoke")
        path = self.root / "dataset.npz"
        save_dataset(ds, path)
        restored = load_dataset(path)
        np.testing.assert_array_equal(restored.observations, ds.observations)
        np.testing.assert_array_equal(restored.expert_actions, ds.expert_actions)
        np.testing.assert_array_equal(restored.episode_idx, ds.episode_idx)
        np.testing.assert_array_equal(restored.frame_idx, ds.frame_idx)
        with self.assertRaises(FileExistsError):
            save_dataset(ds, path)
        with path.open("ab") as stream:
            stream.write(b"modified")
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_dataset(path)

    def test_normalization_known_values_and_constant_floor(self):
        ds = build_expert_dataset([self.good], role="train")
        mean, std = normalization_stats(ds)
        np.testing.assert_allclose(mean, 1)
        np.testing.assert_allclose(std, np.sqrt(2 / 3))
        # Use a genuinely recorded constant trajectory to test the floor.
        path = self.make("one", done_step=1, terms=("anchor_pos",))
        mean, std = normalization_stats(build_expert_dataset([path], role="train"))
        np.testing.assert_array_equal(mean, 0)
        np.testing.assert_allclose(std, 1e-6)
        for role in ("smoke", "validation"):
            with self.assertRaisesRegex(ValueError, "training data only"):
                normalization_stats(build_expert_dataset([self.good], role=role))

    def test_split_overlap_rejected_and_distinct_accepted(self):
        train = build_expert_dataset([self.good], role="train")
        for path in (self.good, self.make("same_start", seed=123, shift=1)):
            with self.assertRaisesRegex(ValueError, "Shared"):
                check_train_validation(train, build_expert_dataset([path], role="validation"))
        other = self.make("different_start", offsets={"left_knee": .04}, shift=1)
        check_train_validation(train, build_expert_dataset([other], role="validation"))

    def test_corrupt_alignment_and_labels_rejected(self):
        ds = build_expert_dataset([self.good], role="train")
        for broken in (replace(ds, frame_idx=np.array([1, 3, 2])),
                       replace(ds, expert_actions=ds.expert_actions + 1),
                       replace(ds, observations=np.full_like(ds.observations, np.nan))):
            with self.assertRaises(ValueError):
                validate_dataset(broken)


if __name__ == "__main__":
    unittest.main()
