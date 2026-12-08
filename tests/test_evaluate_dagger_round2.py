"""Checks for cumulative round-two validation and reuse of archived episodes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.collect_bc import sha256, write_json
from scripts.evaluate_dagger_round import evaluation_jobs, matched_rows
from scripts.evaluate_dagger_round2 import (ALL_METHODS, COMPARISONS, archived_round1,
    check_second_branch, comparison_summary)
from scripts.run_dagger_round2 import second_config, train_second_branch
from scripts.run_solver_pilot import MOTIONS
from src.conditions import load_conditions
from src.metrics import load_episode
from src.policies import load_bc_policy
from src.rollout import run_rollout, save_rollout
from src.training import checkpoint_for, evaluate_mse
from test_rollout import FakeSession, expert
import test_finetuning


class Round2EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        t=TemporaryDirectory(); self.addCleanup(t.cleanup); self.root=Path(t.name)
        self.plan=load_conditions('configs/initial_conditions_v1.json')
        self.identities={m:{'policy':'expert','motion_sha256':'a'*64,'checkpoint_sha256':'b'*64,
                           'device':'cpu','torch_version':'test'} for m in MOTIONS}

    def test_schedule_only_new_round(self):
        jobs=list(evaluation_jobs(self.plan))
        self.assertEqual(len(jobs),48)
        self.assertEqual(len({(m,s,c['id'],method) for m,c,s,method in jobs}),48)
        self.assertEqual({c['id'] for _,c,_,_ in jobs},{c['id'] for c in self.plan['splits']['validation']})
        self.assertEqual({method for *_,method in jobs},{'bc_control','dagger_full'})

    def episode(self,path,c,steps=None,provenance=None):
        path.parent.mkdir(parents=True,exist_ok=True)
        result=run_rollout(FakeSession(done_step=steps,terms=('anchor_pos',) if steps else ()),expert(),
                           seed=c['seed'],offsets=c['offsets_rad'])
        save_rollout(result,path,provenance=provenance or {**self.identities['karate'],'ls_iterations':60})
        path.with_suffix('.log').write_text('ROLLOUT_OK\n')
        return load_episode(path)

    def test_all_rounds_matched_on_same_prefix(self):
        c=self.plan['splits']['validation'][0]
        ref=self.episode(self.root/'expert.npz',c)
        group=[(self.episode(self.root/f'{method}.npz',c,steps),{'method':method})
               for method,steps in zip(ALL_METHODS,(2,2,None,None,1))]
        rows,w=matched_rows('karate',c,ref,group)
        self.assertEqual(w['common_steps'],1)
        self.assertTrue(all(r['common_steps']==1 for r in rows))
        self.assertEqual([r['steps'] for r in rows],[2,2,3,3,1])

    def test_summary_and_paired_deltas(self):
        rows=[]
        for m in MOTIONS:
            for i,s in enumerate(self.plan['training_seeds']):
                for c in self.plan['splits']['validation']:
                    for method,t in zip(ALL_METHODS,(2.,3.,4.,5.,6. if i!=2 else 1.)):
                        rows.append({'motion':m,'training_seed':s,'condition':c,'method':method,
                                     'success':False,'stop_reason':'failure','duration_s':t,
                                     'matched_rmse_rad':.1,'matched_expert_rmse_rad':.1,
                                     'common_window_s':1.,'reported_ls_warnings':0})
        models,motions,pairs,comp=comparison_summary(rows,self.plan)
        self.assertEqual((len(models),len(motions),len(pairs),len(comp)),(30,10,24,2*len(COMPARISONS)))
        result=next(r for r in comp if r['motion']=='karate' and r['comparison']=='dagger_full_r2_minus_bc_control_r2')
        self.assertEqual((result['longer'],result['equal'],result['shorter']),(8,0,4))
        self.assertAlmostEqual(result['mean_delta_s'],-2/3)
        with self.assertRaises(ValueError):
            comparison_summary(rows[:-1],self.plan)
        with self.assertRaises(ValueError):
            comparison_summary(rows[:-1]+[rows[0]],self.plan)

    def test_second_branch_provenance_and_cumulative_budget(self):
        fixture=test_finetuning.FinetuningTests('test_concat_keeps_original_data_and_expert_targets')
        self.addCleanup(fixture.doCleanups); fixture.setUp()
        model=load_bc_policy(fixture.parent,'cpu')
        torch.save(checkpoint_for(model,{'motion':'karate','training_seed':101,'ls_iterations':60}),fixture.parent)
        cfg=second_config(fixture.train.samples,101)
        mse=evaluate_mse(model,torch.as_tensor(fixture.val.observations),torch.as_tensor(fixture.val.expert_actions),cfg.batch_size)
        parent={'path':fixture.parent,'hash':sha256(fixture.parent),'validation_mse':mse}
        first=[fixture.added]; second=[(fixture.added[0]+.1,fixture.added[1]+.5)]
        for method in ('bc_control','dagger_full'):
            folder=self.root/method
            row=train_second_branch(folder,method,parent,fixture.train,fixture.val,first,second,cfg,
                {'initial_bc_sha256':parent['hash'],'round1_collection_ledger_sha256':'prior',
                 'collection_ledger_sha256':'ledger','round_manifest_sha256':'manifest'})
            args=(folder/'final.pt',row,parent,parent,fixture.train,fixture.val,'karate',101,method,
                  fixture.train.samples,fixture.train.samples,'manifest','ledger','prior')
            result=check_second_branch(*args)
            self.assertEqual(result['expert_calls'],2*fixture.train.samples if method=='dagger_full' else 0)
            self.assertEqual(result['updates'],cfg.updates)
            with self.assertRaisesRegex(ValueError,'budget or lineage'):
                check_second_branch(args[0],{**row,'updates':cfg.updates+1},*args[2:])
            with self.assertRaisesRegex(ValueError,'metadata mismatch'):
                check_second_branch(*args[:-1],'wrong')

    def test_archived_round1_only_reads_existing_episodes(self):
        rows=[]; baseline={}; branches={}
        for m in MOTIONS:
            for s in self.plan['training_seeds']:
                for method in ('bc_control','dagger_full'):
                    branches[m,s,method]={'hash':'c'*64,'path':self.root/'not_needed.pt'}
        def make_row(m,s,c,method,path):
            ep=self.episode(path,c,1,{**self.identities[m],'policy':'student','checkpoint_sha256':'c'*64,'ls_iterations':60})
            record={'rollout_sha256':sha256(path),'summary_sha256':sha256(path.with_suffix('.json')),
                    'reported_ls_warnings':0,'fired_terms':ep.metadata['fired_terms']}
            rows.append({'motion':m,'training_seed':s,'condition':c,'method':method,**record})
            return ep,record
        for m in MOTIONS:
            for s in self.plan['training_seeds']:
                for c in self.plan['splits']['validation']:
                    cid=c['id']; baseline[m,s,cid]=make_row(m,s,c,'bc_initial',self.root/'baseline'/m/f'seed_{s}'/f'{cid}.npz')
        for m,c,s,method in evaluation_jobs(self.plan):
            path=self.root/'rollouts'/m/f'seed_{s}'/method/f'{c["id"]}.npz'
            make_row(m,s,c,method,path)
        write_json(self.root/'manifest.json',{'baseline_validation_report_sha256':'baseline'})
        write_json(self.root/'report.json',{'episodes':rows})
        args=(self.root,self.plan,branches,self.identities,baseline,'baseline')
        with patch('scripts.evaluate_bc.subprocess.run',side_effect=AssertionError('must not simulate')):
            self.assertEqual(len(archived_round1(*args)),48)
            path.unlink()
            with self.assertRaisesRegex(ValueError,'Missing or mismatched'):
                archived_round1(*args)


if __name__=='__main__':
    unittest.main()
