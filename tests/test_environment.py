"""Unit tests of the parts that do not require a live simulator."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.environment import (
    JOINT_ORDER, read_motion_timing, require_joint_order, validate_offsets,
    require_reset_alignment,
)


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "motion.npz"

    def make_motion(self, positions=None, fps=60.0, names=None):
        if positions is None:
            positions = np.zeros((100, 29), dtype=np.float32)
        arrays = {"joint_pos": positions, "fps": np.array([fps])}
        if names is not None:
            arrays["joint_names"] = np.array(names)
        np.savez(self.path, **arrays)

    def test_frame_per_step_timing(self):
        self.make_motion()
        timing = read_motion_timing(self.path, 0.02)
        self.assertEqual(timing.frames, 100)
        self.assertAlmostEqual(timing.effective_fps, 50)
        self.assertAlmostEqual(timing.effective_duration_s, 2)
        self.assertAlmostEqual(timing.playback_speed_ratio, 5 / 6)

    def test_wrong_dimensions_rejected(self):
        self.make_motion(np.zeros((100, 28)))
        with self.assertRaises(ValueError):
            read_motion_timing(self.path, 0.02)

    def test_nonfinite_reference_rejected(self):
        q = np.zeros((100, 29))
        q[0, 0] = np.nan
        self.make_motion(q)
        with self.assertRaises(ValueError):
            read_motion_timing(self.path, 0.02)

    def test_invalid_time_and_fps_rejected(self):
        self.make_motion(fps=0)
        with self.assertRaises(ValueError):
            read_motion_timing(self.path, 0.02)
        self.make_motion()
        with self.assertRaises(ValueError):
            read_motion_timing(self.path, 0)

    def test_joint_order(self):
        require_joint_order([f"robot/{n}_joint" for n in JOINT_ORDER], "test")
        with self.assertRaises(ValueError):
            require_joint_order(JOINT_ORDER[::-1], "test")
        self.make_motion(names=JOINT_ORDER[::-1])
        with self.assertRaises(ValueError):
            read_motion_timing(self.path, 0.02)

    def test_native_reset_alignment(self):
        frames = np.stack((np.zeros(29), np.full(29, 0.03)))
        require_reset_alignment(1, frames[0], frames[1], frames)

    def test_reset_wrong_index_rejected(self):
        frames = np.stack((np.zeros(29), np.full(29, 0.03)))
        with self.assertRaisesRegex(RuntimeError, "Unexpected reference index.*0"):
            require_reset_alignment(0, frames[0], frames[1], frames)

    def test_reset_wrong_pose_rejected(self):
        frames = np.stack((np.zeros(29), np.full(29, 0.03)))
        with self.assertRaisesRegex(RuntimeError, "physical joints"):
            require_reset_alignment(1, frames[1], frames[1], frames)
        with self.assertRaisesRegex(RuntimeError, "reference joints"):
            require_reset_alignment(1, frames[0], frames[0], frames)
        invalid = frames[0].copy()
        invalid[0] = np.nan
        with self.assertRaisesRegex(RuntimeError, "Invalid physical joints"):
            require_reset_alignment(1, invalid, frames[1], frames)

    def test_valid_offsets(self):
        self.assertEqual(validate_offsets(None), {})
        self.assertEqual(validate_offsets({"left_shoulder_roll": 0.03}),
                         {"left_shoulder_roll": 0.03})

    def test_invalid_offsets_rejected(self):
        for offsets in ({"unknown": 0.03}, {"left_elbow": 0.06},
                        {"left_elbow": float("nan")},
                        {"left_elbow": 0.01, "right_elbow": -0.01, "waist_yaw": 0.01}):
            with self.subTest(offsets=offsets), self.assertRaises(ValueError):
                validate_offsets(offsets)


if __name__ == "__main__":
    unittest.main()
