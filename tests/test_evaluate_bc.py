"""Validation-only evaluation scheduling, identity checks and matched metrics."""
from dataclasses import replace, asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from scripts.evaluate_bc import checked_models, matched_metrics, run_student, summarize_seed, validation_jobs
from scripts.collect_bc import sha256
from src.conditions import load_conditions
from src.metrics import load_episode
from src.policies import BCPolicy
from src.rollout import run_rollout, save_rollout
from src.training import TrainingConfig, checkpoint_for
from test_rollout import FakeSession, expert


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = Path(__file__).resolve().parents[1] / 'configs/initial_conditions_v1.json'
        self.plan = load_conditions(self.config)
        self.condition = self.plan['splits']['validation'][0]
        self.identity = {'policy':'student', 'motion_sha256':'a'*64, 'checkpoint_sha256':'b'*64,
                         'device':'cpu','torch_version':'test'}

    def episode(self, name, *, steps=None, shift=0., condition=None):
        condition = self.condition if condition is None else condition
        result = run_rollout(FakeSession(done_step=steps, terms=('anchor_pos',) if steps else ()), expert(),
                             seed=condition['seed'], offsets=condition['offsets_rad'])
        result = replace(result, q_actual=result.q_actual + shift)
        path = self.root / (name + '.npz')
        save_rollout(result, path, provenance={**self.identity, 'ls_iterations':60})
        path.with_suffix('.log').write_text('ROLLOUT_OK\n')
        return path, load_episode(path)

    def test_only_24_validation_jobs(self):
        jobs = list(validation_jobs(self.plan))
        self.assertEqual(len(jobs), 24)
        self.assertEqual(len({(m,c['id'],s) for m,c,s in jobs}),24)
        for motion, cond, seed in jobs:
            self.assertIn(cond, self.plan['splits']['validation'])
            self.assertIn(seed, self.plan['training_seeds'])

    def test_common_prefix_includes_early_failure(self):
        _, exp = self.episode('expert')
        _, a = self.episode('a', steps=1, shift=-1.)
        _, b = self.episode('b', shift=.5)
        n, window, rows = matched_metrics(exp, [a,b])
        self.assertEqual(n,1)
        self.assertEqual(window,.02)
        self.assertEqual(rows[1]['stop_reason'],'failure')
        self.assertAlmostEqual(rows[1]['rmse_rad'],2.)
        self.assertAlmostEqual(rows[2]['rmse_rad'],.5)
        self.assertAlmostEqual(rows[2]['duration_s'],.06)

    def test_mismatched_start_rejected(self):
        _, exp = self.episode('expert')
        _, a = self.episode('a',condition=self.plan['splits']['validation'][1])
        with self.assertRaisesRegex(ValueError,'matched initial'):
            matched_metrics(exp,[a])

    def test_resume_preserves_valid_failure_and_rejects_wrong_identity(self):
        path, _ = self.episode('student',steps=1)
        ep, record = run_student(path,'not-used',Path('not-used'),self.condition,self.identity)
        self.assertFalse(ep.metadata['success'])
        self.assertEqual(record['fired_terms'],['anchor_pos'])
        with self.assertRaisesRegex(ValueError,'unexpected input'):
            run_student(path,'not-used',Path('not-used'),self.condition,{**self.identity,'checkpoint_sha256':'c'*64})
        path.with_suffix('.log').write_text('interrupted\n')
        with self.assertRaisesRegex(RuntimeError,'Incomplete'):
            run_student(path,'not-used',Path('not-used'),self.condition,self.identity)

    def test_summary_counts_failures_and_equal_start_weights(self):
        rows = [{'condition':{'id':str(i)}, 'success':i==0,'stop_reason':'reference_complete' if i==0 else 'failure',
                 'duration_s':d,'matched_rmse_rad':e,'matched_expert_rmse_rad':.1,
                 'common_window_s':w,'reported_ls_warnings':i} for i,(d,e,w) in enumerate([(10.,.1,1.),(1.,.3,.5)])]
        summary = summarize_seed(rows)
        self.assertEqual(summary['success_rate_pct'],50.)
        self.assertEqual(summary['mean_duration_s'],5.5)
        self.assertAlmostEqual(summary['mean_matched_rmse_rad'],.2)
        self.assertEqual(summary['min_common_window_s'],.5)
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            summarize_seed([rows[0],rows[0]])

    def mock_training(self):
        datasets, rows = {}, []
        manifest = {'schema':'g1.coursework.bc_training.v1','collection_report_sha256':'abc',
                    'config_sha256':sha256(self.config),'device':'cpu','torch_version':str(torch.__version__)}
        (self.root/'manifest.json').write_text(json.dumps(manifest))
        for motion in ('karate','dance'):
            for role in ('train','validation'):
                datasets[motion,role] = SimpleNamespace(samples=4,metadata={'motion_sha256':'a'*64,
                    'expert_sha256':'b'*64,'dataset_sha256':role})
            for seed in self.plan['training_seeds']:
                path=self.root/motion/f'seed_{seed}'/'best.pt'
                path.parent.mkdir(parents=True)
                cfg=asdict(TrainingConfig(seed=seed))
                policy=BCPolicy(torch.zeros(160),torch.ones(160))
                ckpt=checkpoint_for(policy,{'motion':motion,'training_seed':seed,'motion_sha256':'a'*64,
                     'expert_sha256':'b'*64,'train_sha256':'train','validation_sha256':'validation',
                     'ls_iterations':60,'training_config':cfg,'best_epoch':50,'best_updates':50})
                torch.save(ckpt,path)
                hist=[{'epoch':i,'updates':i,'train_mse':1/i,'validation_mse':1/i} for i in range(1,51)]
                row={'motion':motion,'seed':seed,'config':cfg,'checkpoint_sha256':sha256(path),
                     'train_samples':4,'validation_samples':4,'best_epoch':50,'best_updates':50,
                     'best_validation_mse':.02,'restored_validation_mse':.02,'total_updates':50}
                path.with_name('history.json').write_text(json.dumps({**row,'history':hist}))
                rows.append(row)
        (self.root/'report.json').write_text(json.dumps({'schema':'g1.coursework.bc_training_report.v1',
            'manifest_sha256':sha256(self.root/'manifest.json'),'models':rows}))
        return datasets

    def test_model_manifest_and_history_gate(self):
        datasets = self.mock_training()
        models=checked_models(self.root,self.plan,datasets,'abc',self.config)
        self.assertEqual(len(models),6)
        path=self.root/'karate/seed_101/history.json'
        h=json.loads(path.read_text())
        h['history'][0]['validation_mse']=.001
        path.write_text(json.dumps(h))
        with self.assertRaisesRegex(ValueError,'Best checkpoint'):
            checked_models(self.root,self.plan,datasets,'abc',self.config)

    def test_checkpoint_hash_gate(self):
        datasets=self.mock_training()
        path=self.root/'dance/seed_101/best.pt'
        path.write_bytes(path.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'Checkpoint hash'):
            checked_models(self.root,self.plan,datasets,'abc',self.config)


if __name__=='__main__':
    unittest.main()
