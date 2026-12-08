import copy
import json
import tempfile
import unittest
from pathlib import Path

from scripts.plot_final_results import SUMMARY, checked_summary, load_report


class FinalResultTests(unittest.TestCase):
    def setUp(self):
        self.summary = json.loads(SUMMARY.read_text(encoding='utf-8'))

    def test_report_aggregates(self):
        models, motions, experts = checked_summary(self.summary)
        self.assertEqual(len(models), 30)
        self.assertEqual(sum(x['episodes'] for x in motions.values()), 480)
        self.assertEqual(sum(x['episodes'] for x in experts.values()), 32)
        self.assertEqual(sum(x['expert_calls'] for (m,a),x in motions.items() if a=='dagger_selective'), 52857)

    def test_changed_duration_rejected(self):
        report = copy.deepcopy(self.summary)
        report['motion_summary'][0]['mean_duration_s'] += .5
        with self.assertRaises(ValueError):
            checked_summary(report)

    def test_duplicate_model_rejected(self):
        report = copy.deepcopy(self.summary)
        report['models'].append(report['models'][0])
        with self.assertRaises(ValueError):
            checked_summary(report)

    def test_inconsistent_budget_rejected(self):
        report = copy.deepcopy(self.summary)
        report['expert_calls']['dagger_random'] += 1
        with self.assertRaises(ValueError):
            checked_summary(report)

    def test_detailed_report_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'report.json'
            report=copy.deepcopy(self.summary); report['manifest_sha256']='other'
            p.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                load_report(SUMMARY,p)

    def test_incomplete_details_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'report.json'
            p.write_text(json.dumps({**self.summary,'episodes':[],'expert_episodes':[],'strata':[]}))
            with self.assertRaises(ValueError):
                load_report(SUMMARY,p)


if __name__=='__main__':
    unittest.main()
