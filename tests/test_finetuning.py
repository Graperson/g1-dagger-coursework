"""Matched-budget round training and train-only scheduling regression tests."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from scripts.run_dagger_round import round_config, round_jobs, train_branch
from src.conditions import load_conditions
from src.dataset import build_expert_dataset, normalization_stats, _pairs_hash
from src.finetuning import RoundConfig, combine_pairs, fit_round
from src.policies import BCPolicy
from src.rollout import run_rollout, save_rollout
from src.training import checkpoint_for
from test_rollout import FakeSession, expert


class FinetuningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        def make(role, offsets, shift):
            path=self.root/f'{role}.npz'
            rollout=run_rollout(FakeSession(),expert(),offsets=offsets)
            rollout=replace(rollout,observations=rollout.observations+shift)
            save_rollout(rollout,path,provenance={'policy':'expert','motion_sha256':'a'*64,
                'checkpoint_sha256':'b'*64,'device':'cpu','torch_version':'test'})
            return build_expert_dataset([path],role=role)
        self.train=make('train',{},0.)
        self.val=make('validation',{'left_knee':.03},.01)
        mean,std=normalization_stats(self.train)
        torch.manual_seed(9)
        model=BCPolicy(mean,std,hidden_dims=(8,))
        self.parent=self.root/'parent.pt'
        torch.save(checkpoint_for(model,{'best_epoch':1,'best_updates':2}),self.parent)
        self.cfg=RoundConfig(seed=101,updates=4,batch_size=2,report_every=2)
        self.added=(self.train.observations.copy()+.2,self.train.expert_actions.copy()+2.)

    def test_concat_keeps_original_data_and_expert_targets(self):
        x,y=combine_pairs(self.train,[self.added])
        n=self.train.samples
        np.testing.assert_array_equal(x[:n],self.train.observations)
        np.testing.assert_array_equal(y[:n],self.train.expert_actions)
        np.testing.assert_array_equal(x[n:],self.added[0])
        np.testing.assert_array_equal(y[n:],self.added[1])
        self.assertFalse(np.shares_memory(x,self.train.observations))

    def test_reject_invalid_labels(self):
        for y in (np.zeros((3,28),dtype=np.float32),np.full((3,29),np.nan,dtype=np.float32),np.zeros((3,29),dtype=int)):
            with self.assertRaises(ValueError):
                combine_pairs(self.train,[(self.added[0],y)])

    def test_both_branches_same_budget_and_normalization(self):
        old=self.parent.read_bytes()
        a,sa=fit_round(self.parent,self.train,self.val,[],self.cfg)
        b,sb=fit_round(self.parent,self.train,self.val,[self.added],self.cfg)
        self.assertEqual(self.parent.read_bytes(),old)
        self.assertEqual(sa['updates'],sb['updates'])
        self.assertEqual(sa['sample_draws'],sb['sample_draws'])
        self.assertEqual(sa['initial']['validation_mse'],sb['initial']['validation_mse'])
        self.assertEqual(sa['new_samples'],0)
        self.assertEqual(sb['new_samples'],self.train.samples)
        self.assertEqual(a['metadata']['mean'],b['metadata']['mean'])
        self.assertEqual(a['metadata']['std'],b['metadata']['std'])
        self.assertNotIn('best_epoch',b['metadata'])
        self.assertEqual(b['metadata']['checkpoint_selection'],'final_fixed_updates')
        self.assertTrue(any(not torch.equal(a['state_dict'][k],b['state_dict'][k]) for k in a['state_dict']))

    def test_validation_not_used_to_select_weights(self):
        y=self.val.expert_actions+1.
        meta={**self.val.metadata,'episodes':[{**self.val.metadata['episodes'][0],
              'pairs_sha256':_pairs_hash(self.val.observations,y)}]}
        other=replace(self.val,expert_actions=y,metadata=meta)
        a,sa=fit_round(self.parent,self.train,self.val,[self.added],self.cfg)
        b,sb=fit_round(self.parent,self.train,other,[self.added],self.cfg)
        for k in a['state_dict']:
            torch.testing.assert_close(a['state_dict'][k],b['state_dict'][k],atol=0,rtol=0)
        self.assertNotEqual(sa['final']['validation_mse'],sb['final']['validation_mse'])

    def test_repeated_training_and_restored_checkpoint(self):
        from scripts.collect_bc import sha256
        model={'path':self.parent,'hash':sha256(self.parent)}
        a=train_branch(self.root/'a','dagger_full',model,self.train,self.val,[self.added],self.cfg,{})
        b=train_branch(self.root/'b','dagger_full',model,self.train,self.val,[self.added],self.cfg,{})
        self.assertEqual(a['final'],b['final'])
        self.assertEqual(a['restored_validation_mse'],a['final']['validation_mse'])
        with self.assertRaises(FileExistsError):
            train_branch(self.root/'a','dagger_full',model,self.train,self.val,[self.added],self.cfg,{})

    def test_schedule_and_budget(self):
        plan=load_conditions('configs/initial_conditions_v1.json')
        jobs=list(round_jobs(plan))
        self.assertEqual(len(jobs),78)
        self.assertEqual(len({(m,s,c['id']) for m,s,c in jobs}),78)
        self.assertEqual({c['id'] for _,_,c in jobs},{r['id'] for r in plan['splits']['train']})
        self.assertEqual(round_config(36777,101).updates,1440)
        self.assertEqual(round_config(37869,101).updates,1480)
        with self.assertRaises(ValueError):
            RoundConfig(seed=1,updates=0)
