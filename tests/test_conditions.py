"""Validation of the declared initial-condition split."""
from copy import deepcopy
from pathlib import Path
import unittest

from src.conditions import COUNTS, load_conditions, validate_conditions

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "initial_conditions_v1.json"


class ConditionsTests(unittest.TestCase):
    def setUp(self):
        self.plan = load_conditions(CONFIG)

    def test_frozen_split(self):
        self.assertEqual({k: len(v) for k, v in self.plan["splits"].items()},
                         {k: sum(v.values()) for k, v in COUNTS.items()})
        validate_conditions(self.plan)

    def test_same_physical_start_rejected(self):
        plan = deepcopy(self.plan)
        train = plan["splits"]["train"][1]
        test = plan["splits"]["test"][0]
        test["offsets_rad"] = train["offsets_rad"].copy()
        with self.assertRaisesRegex(ValueError, "Duplicate physical"):
            validate_conditions(plan)

    def test_invalid_joint_rejected(self):
        self.plan["splits"]["train"][1]["offsets_rad"] = {"left_wrist_yaw": .02}
        with self.assertRaisesRegex(ValueError, "joint pool"):
            validate_conditions(self.plan)

    def test_wrong_stratum_rejected(self):
        row = self.plan["splits"]["validation"][0]
        row["offsets_rad"] = {"left_hip_roll": .049}
        with self.assertRaisesRegex(ValueError, "stratum"):
            validate_conditions(self.plan)

    def test_missing_condition_rejected(self):
        self.plan["splits"]["test"].pop()
        with self.assertRaisesRegex(ValueError, "stratum counts"):
            validate_conditions(self.plan)

    def test_changed_simulation_seed_rejected(self):
        self.plan["splits"]["validation"][0]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "Simulation seed"):
            validate_conditions(self.plan)
