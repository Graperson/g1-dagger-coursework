"""Regression tests for cumulative round-two training and archived labels."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.collect_bc import sha256, write_json
from scripts.run_dagger_pilot import collect_one
from scripts.run_dagger_round2 import (branch_additions, read_round1_labels, second_config,
                                      train_second_branch, verify_validation)
from src.dagger import collect_full_episode, label_paths, save_full_episode
from src.finetuning import RoundConfig
from src.training import evaluate_mse
from src.policies import load_bc_policy
from test_dagger import student, teacher
from test_rollout import FakeSession
import test_finetuning


class Round2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_branch_data_are_cumulative_only_for_dagger(self):
        first, second = [object()], [object(), object()]
        self.assertEqual(branch_additions('bc_control', first, second), [])
        self.assertEqual(branch_additions('dagger_full', first, second), first+second)
        with self.assertRaises(ValueError):
            branch_additions('other', first, second)

    def test_budget_and_fresh_sampler(self):
        self.assertEqual(second_config(36777,101).updates,1440)
        self.assertEqual(second_config(37869,101).updates,1480)
        self.assertEqual(second_config(36777,101).seed,11101)
        self.assertEqual(second_config(36777,101).batch_size,256)

    def test_historical_labels_are_reused_not_queried(self):
        with TemporaryDirectory() as d:
            root=Path(d); config=Path('configs/initial_conditions_v1.json')
            c={'id':'train_00','seed':42,'offsets_rad':{}}
            plan={'splits':{'train':[c]},'training_seeds':[101]}
            model={'hash':'c'*64,'path':root/'not_needed.pt'}
            identity={'policy':'expert','motion_sha256':'a'*64,'checkpoint_sha256':'b'*64,'device':'cpu','torch_version':'test'}
            path=root/'rollouts/karate/seed_101/train_00.npz'; path.parent.mkdir(parents=True)
            rollout,labels=collect_full_episode(FakeSession(),student,teacher,seed=42,offsets={})
            prov={**identity,'policy':'student','checkpoint_sha256':model['hash'],'expert_sha256':identity['checkpoint_sha256'],
                  'purpose':'dagger_full','beta':0,'condition_id':c['id'],'config_sha256':sha256(config),'ls_iterations':60}
            save_full_episode(rollout,labels,path,prov)
            path.with_suffix('.log').write_text('DAGGER_EPISODE_OK\n')
            ep, record=collect_one(path,model,'karate',c,config,identity)
            write_json(root/'collection.json',{'episodes':[{'motion':'karate','seed':101,'condition':c,'steps':ep.steps,**record}]})
            args=(root,plan,{('karate',101):model},{'karate':identity},config)
            with patch('scripts.run_dagger_round2.round_jobs',return_value=[('karate',101,c)]), \
                 patch('scripts.run_dagger_pilot.subprocess.run',side_effect=AssertionError('must not query')):
                result=read_round1_labels(*args)
                np.testing.assert_array_equal(result['karate',101][0][1],labels)
                label_paths(path)[0].unlink()
                with self.assertRaisesRegex(ValueError,'Missing historical'):
                    read_round1_labels(*args)

    def test_round2_checkpoint_inherits_own_parent_and_cumulative_counts(self):
        # Reuse the synthetic disjoint train/validation fixture without running its tests.
        fixture=test_finetuning.FinetuningTests('test_concat_keeps_original_data_and_expert_targets')
        self.addCleanup(fixture.doCleanups); fixture.setUp()
        cfg=RoundConfig(seed=11101,updates=2,batch_size=2,report_every=1)
        parent=fixture.parent
        policy=load_bc_policy(parent,'cpu')
        mse=evaluate_mse(policy,torch.as_tensor(fixture.val.observations),torch.as_tensor(fixture.val.expert_actions),2)
        model={'path':parent,'hash':sha256(parent),'validation_mse':mse}
        first=[fixture.added]; second=[(fixture.added[0]+.1,fixture.added[1]+.5)]
        rows={}
        for method in ('bc_control','dagger_full'):
            rows[method]=train_second_branch(fixture.root/method,method,model,fixture.train,fixture.val,first,second,cfg,{})
        a,b=rows['bc_control'],rows['dagger_full']
        self.assertEqual(a['new_samples'],0)
        self.assertEqual(b['new_samples'],2*fixture.train.samples)
        self.assertEqual(b['round1_expert_calls'],fixture.train.samples)
        self.assertEqual(b['round2_expert_calls'],fixture.train.samples)
        self.assertEqual(a['sample_draws'],b['sample_draws'])
        self.assertEqual(a['initial']['validation_mse'],b['initial']['validation_mse'])
        self.assertEqual(sha256(parent),model['hash'])
        meta=torch.load(b['checkpoint'],weights_only=True)['metadata']
        self.assertEqual(meta['round'],2)
        self.assertEqual(meta['parent_sha256'],model['hash'])
        self.assertEqual(meta['expert_calls'],b['new_samples'])

    def test_validation_report_must_match_round1(self):
        with TemporaryDirectory() as d:
            root=Path(d); cfg=Path('configs/initial_conditions_v1.json')
            manifest={'schema':'g1.coursework.dagger_round1_validation.v1','role':'validation','ls_iterations':60,
                'round_report_sha256':'r','config_sha256':sha256(cfg),'collection_report_sha256':'c',
                'training_report_sha256':'t','inputs':{},'models':{}}
            write_json(root/'manifest.json',manifest)
            write_json(root/'report.json',{'schema':'g1.coursework.dagger_round1_validation_report.v1',
                'manifest_sha256':sha256(root/'manifest.json'),'role':'validation','ls_iterations':60})
            self.assertEqual(verify_validation(root,'r',cfg,'c','t',{},{}),sha256(root/'report.json'))
            with self.assertRaisesRegex(ValueError,'manifest mismatch'):
                verify_validation(root,'wrong',cfg,'c','t',{}, {})


if __name__=='__main__':
    unittest.main()
