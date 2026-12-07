"""Test solver configuration, paired screening and exclusion from training."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

from scripts.run_solver_pilot import compare_pair, pilot_conditions
from src.conditions import load_conditions
from src.dataset import build_expert_dataset, check_train_validation
from src.environment import configure_ls_iterations, verify_ls_iterations
from src.metrics import load_episode
from src.rollout import run_rollout, save_rollout
from test_rollout import FakeSession, expert


class SolverPilotTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def make(self, name, limit, *, seed=42, done_step=None, terms=(), shift=0,
             purpose="solver_pilot", offsets=None):
        result = run_rollout(FakeSession(done_step=done_step, terms=terms), expert(),
                             seed=seed, offsets=offsets)
        if shift:
            result = replace(result, q_actual=result.q_actual + shift,
                             observations=result.observations + shift)
        path = self.root / f"{name}.npz"
        save_rollout(result, path, provenance={"motion_sha256": "a"*64,
            "checkpoint_sha256": "b"*64, "policy": "expert", "purpose": purpose,
            "device": "cpu", "torch_version": "test", "ls_iterations": limit})
        return path

    def test_train_conditions_only(self):
        plan = load_conditions(Path(__file__).resolve().parents[1] / "configs/initial_conditions_v1.json")
        self.assertEqual([r["id"] for r in pilot_conditions(plan)], ["train_00", "train_12"])

    def test_config_override_only_one_setting(self):
        cfg = NS(ls_iterations=20, iterations=10, timestep=.005)
        configure_ls_iterations(cfg, None)
        self.assertEqual(cfg.ls_iterations, 20)
        configure_ls_iterations(cfg, 60)
        self.assertEqual(vars(cfg), {"ls_iterations": 60, "iterations": 10, "timestep": .005})
        for value in (0, -1, True, 60.0):
            with self.assertRaises(ValueError):
                configure_ls_iterations(cfg, value)
        with self.assertRaises(RuntimeError):
            configure_ls_iterations(NS(), 60)

    def test_verify_compiled_and_warp_limits(self):
        sim = NS(mj_model=NS(opt=NS(ls_iterations=60)), wp_model=NS(opt=NS(ls_iterations=60)))
        self.assertEqual(verify_ls_iterations(sim, 60), 60)
        sim.wp_model.opt.ls_iterations = 20
        with self.assertRaises(RuntimeError):
            verify_ls_iterations(sim, 60)

    def test_identical_pair_passes(self):
        low, high = [load_episode(self.make(str(n), n)) for n in (20, 60)]
        report = compare_pair(low, high, (20, 60), (6, 0))
        self.assertTrue(report["screen_stable"])
        self.assertEqual(report["trajectory_rmse_rad"], 0.0)
        self.assertEqual(report["runs"][0]["reported_ls_warnings"], 6)

    def test_trajectory_difference_fails_screen(self):
        low = load_episode(self.make("low", 20))
        high = load_episode(self.make("high", 60, shift=.1))
        report = compare_pair(low, high, (20, 60), (1, 0))
        self.assertFalse(report["screen_stable"])
        self.assertAlmostEqual(report["trajectory_rmse_rad"], .1, places=6)

    def test_outcome_difference_fails_on_matched_prefix(self):
        low = load_episode(self.make("low", 20))
        high = load_episode(self.make("high", 60, done_step=2, terms=("anchor_pos",)))
        report = compare_pair(low, high, (20, 60), (1, 0))
        self.assertEqual(report["common_rmse_steps"], 2)
        self.assertFalse(report["screen_stable"])
        self.assertFalse(report["same_outcome"])

    def test_mismatched_seed_or_limit_rejected(self):
        low = load_episode(self.make("low", 20))
        for high in (self.make("wrong_seed", 60, seed=99), self.make("wrong_limit", 20)):
            with self.assertRaises(ValueError):
                compare_pair(low, load_episode(high), (20, 60), (0, 0))

    def test_pilot_not_training_and_solver_identity(self):
        pilot = self.make("pilot", 20)
        for role in ("train", "validation"):
            with self.assertRaisesRegex(ValueError, "pilot"):
                build_expert_dataset([pilot], role=role)
        build_expert_dataset([pilot], role="smoke")
        a = self.make("a", 20, purpose="collection")
        b = self.make("b", 60, purpose="collection", shift=1, offsets={"left_knee": .03})
        with self.assertRaisesRegex(ValueError, "Do not mix"):
            build_expert_dataset([a, b], role="train")
        with self.assertRaises(ValueError):
            check_train_validation(build_expert_dataset([a], role="train"),
                                   build_expert_dataset([b], role="validation"))


if __name__ == "__main__":
    unittest.main()
