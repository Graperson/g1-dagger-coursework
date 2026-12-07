"""Collection gates and dataset provenance, using a small synthetic simulation."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.collect_bc import (collection_jobs, validate_episode, verify_pilot,
                                persist_dataset, collect_one, sha256)
from scripts.run_solver_pilot import MOTIONS, pilot_conditions
from src.conditions import load_conditions
from src.rollout import run_rollout, save_rollout
from test_rollout import FakeSession, expert


class CollectionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = Path(__file__).resolve().parents[1] / "configs/initial_conditions_v1.json"
        self.plan = load_conditions(self.config)
        self.identities = {motion: {"policy": "expert", "device": "cpu", "torch_version": "test",
                                    "motion_sha256": key * 64, "checkpoint_sha256": "b" * 64}
                           for motion, key in zip(MOTIONS, "ac")}

    def make(self, path, condition, identity, limit=60, *, pilot=False, shift=0, failure=False):
        result = run_rollout(FakeSession(done_step=2 if failure else None,
                            terms=("anchor_pos",) if failure else ()), expert(),
                             seed=condition["seed"], offsets=condition["offsets_rad"])
        if shift:
            result = replace(result, observations=result.observations + shift, q_actual=result.q_actual + shift)
        source = {**identity, "ls_iterations": limit}
        if pilot:
            source["purpose"] = "solver_pilot"
        save_rollout(result, path, provenance=source)
        path.with_suffix(".log").write_text("ROLLOUT_OK\n", encoding="utf-8")
        return path

    def pilot(self):
        rows = []
        for motion, stem in MOTIONS.items():
            for condition in pilot_conditions(self.plan):
                rows.append({"motion": motion, "condition": condition})
                for limit in (20, 60):
                    self.make(self.root / f"{stem}__{condition['id']}__ls{limit}.npz", condition,
                              self.identities[motion], limit, pilot=True)
        report = self.root / "report.json"
        report.write_text(json.dumps({"schema": "g1.coursework.solver_pilot.v1",
            "config_sha256": sha256(self.config), "limits": [20, 60], "pairs": rows,
            "all_pairs_stable": True, "high_limit_no_reported_ls_warnings": True}), encoding="utf-8")
        return report

    def test_exact_schedule_no_test(self):
        jobs = list(collection_jobs(self.plan))
        self.assertEqual(len(jobs), 34)
        for motion in MOTIONS:
            for role, n in (("train", 13), ("validation", 4)):
                self.assertEqual([j[3] for j in jobs if j[0] == motion and j[2] == role], self.plan["splits"][role])
                self.assertEqual(sum(j[0] == motion and j[2] == role for j in jobs), n)

    def test_pilot_acceptance_and_recalculated_warnings(self):
        report = self.pilot()
        self.assertEqual(verify_pilot(report, self.config, self.plan, self.identities)["ls_iterations"], 60)
        path = next(self.root.glob("*ls60.log"))
        path.write_text("linesearch iterations limit reached\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "screen failed"):
            verify_pilot(report, self.config, self.plan, self.identities)

    def test_pilot_completed_but_failed_gate(self):
        report = self.pilot()
        data = json.loads(report.read_text())
        data["all_pairs_stable"] = False
        report.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "did not pass"):
            verify_pilot(report, self.config, self.plan, self.identities)

    def test_reject_wrong_start_or_solver_or_pilot(self):
        condition = self.plan["splits"]["train"][0]
        other = self.plan["splits"]["train"][1]
        identity = self.identities["karate"]
        path = self.make(self.root / "run.npz", condition, identity)
        for wrong, limit, pilot in ((other, 60, False), (condition, 20, False), (condition, 60, True)):
            with self.assertRaises(ValueError):
                validate_episode(path, wrong, identity, limit, pilot=pilot)

    def test_resume_preserves_failure_and_rejects_partial(self):
        condition = self.plan["splits"]["train"][0]
        identity = self.identities["karate"]
        path = self.make(self.root / "run.npz", condition, identity, failure=True)
        row = collect_one(MOTIONS["karate"], condition, identity, path)
        self.assertFalse(row["success"])
        self.assertEqual(row["steps"], 2)
        path.with_suffix(".log").write_text("interrupted\n")
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            collect_one(MOTIONS["karate"], condition, identity, path)

    def test_dataset_resume_validates_exact_source(self):
        condition, other = self.plan["splits"]["train"][:2]
        identity = self.identities["karate"]
        a = self.make(self.root / "a.npz", condition, identity)
        b = self.make(self.root / "b.npz", other, identity, shift=1)
        output = self.root / "train.npz"
        ds = persist_dataset([a, b], "train", output)
        self.assertEqual(ds.samples, 6)
        self.assertEqual(persist_dataset([a, b], "train", output).samples, 6)
        with self.assertRaisesRegex(ValueError, "does not match"):
            persist_dataset([a], "train", output)


if __name__ == "__main__":
    unittest.main()
