"""Round-one comparison: schedule, lineage, archived baseline and paired metrics."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.collect_bc import sha256, write_json
from scripts.evaluate_dagger_round import (ALL_METHODS, check_branch, checked_baseline,
    evaluation_jobs, index_exact, matched_rows, paired_summary)
from scripts.run_dagger_round import round_config, train_branch
from scripts.run_solver_pilot import MOTIONS
from src.conditions import load_conditions
from src.dataset import build_expert_dataset, normalization_stats
from src.metrics import load_episode
from src.policies import BCPolicy
from src.rollout import run_rollout, save_rollout
from src.training import checkpoint_for, evaluate_mse
from test_rollout import FakeSession, expert


class RoundEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        t=TemporaryDirectory(); self.addCleanup(t.cleanup); self.root=Path(t.name)
        self.config=Path('configs/initial_conditions_v1.json')
        self.plan=load_conditions(self.config)
        self.identities={m:{'policy':'expert','motion_sha256':'a'*64,'checkpoint_sha256':'b'*64,
                           'device':'cpu','torch_version':'test'} for m in MOTIONS}

    def test_schedule(self):
        jobs=list(evaluation_jobs(self.plan))
        self.assertEqual(len(jobs),48)
        self.assertEqual(len({(m,c['id'],s,method) for m,c,s,method in jobs}),48)
        for m,c,s,method in jobs:
            self.assertIn(c,self.plan['splits']['validation'])
            self.assertNotEqual(method,'bc_initial')

    def test_duplicate_or_missing_records(self):
        with self.assertRaises(ValueError):
            index_exact([{'id':1},{'id':1}],lambda r:r['id'],{1,2})
        with self.assertRaises(ValueError):
            index_exact([{'id':1}],lambda r:r['id'],{1,2})

    def episode(self,path,c,steps=None,provenance=None):
        path.parent.mkdir(parents=True,exist_ok=True)
        r=run_rollout(FakeSession(done_step=steps,terms=('anchor_pos',) if steps else ()),expert(),
                      seed=c['seed'],offsets=c['offsets_rad'])
        save_rollout(r,path,provenance=provenance or {**self.identities['karate'],'ls_iterations':60})
        path.with_suffix('.log').write_text('ROLLOUT_OK\n')
        return load_episode(path)

    def test_matched_prefix_and_full_duration(self):
        c=self.plan['splits']['validation'][0]
        ep=self.episode(self.root/'expert.npz',c)
        a=self.episode(self.root/'initial.npz',c,1)
        b=self.episode(self.root/'control.npz',c,2)
        d=self.episode(self.root/'dagger.npz',c)
        rows,w=matched_rows('karate',c,ep,[(e,{'method':m}) for e,m in zip((a,b,d),ALL_METHODS)])
        self.assertEqual(w['common_steps'],1)
        self.assertEqual([r['steps'] for r in rows],[1,2,3])
        self.assertEqual([r['success'] for r in rows],[False,False,True])
        self.assertTrue(all(r['common_steps']==1 for r in rows))
        self.assertAlmostEqual(rows[-1]['duration_s'],.06)

    def test_paired_summary_and_seed_aggregation(self):
        rows=[]
        for m in MOTIONS:
            for i,s in enumerate(self.plan['training_seeds']):
                for c in self.plan['splits']['validation']:
                    for method,t in zip(ALL_METHODS,(2.,3.,4. if i!=2 else 1.)):
                        rows.append({'motion':m,'training_seed':s,'condition':c,'method':method,
                            'success':False,'stop_reason':'failure','duration_s':t,
                            'matched_rmse_rad':.1,'matched_expert_rmse_rad':.1,'common_window_s':1.,'reported_ls_warnings':0})
        models,motions,pairs,comp=paired_summary(rows,self.plan)
        self.assertEqual((len(models),len(motions),len(pairs),len(comp)),(18,6,24,4))
        r=next(x for x in motions if x['motion']=='karate' and x['method']=='dagger_full')
        self.assertAlmostEqual(r['mean_duration_s'],3.)
        self.assertAlmostEqual(r['seed_mean_std_s'],np.sqrt(3.))
        p=next(x for x in comp if x['motion']=='karate' and x['comparison'].endswith('control'))
        self.assertEqual((p['longer'],p['equal'],p['shorter']),(8,0,4))
        self.assertAlmostEqual(p['mean_delta_s'],0.)
        with self.assertRaises(ValueError):
            paired_summary(rows[:-1],self.plan)

    def test_branch_lineage_and_equal_budget(self):
        c=self.plan['splits']['validation'][0]
        trainpath=self.root/'train.npz'; valpath=self.root/'validation.npz'
        self.episode(trainpath,self.plan['splits']['train'][0])
        # Different observations and initial conditions prevent duplicate-pair detection.
        r=run_rollout(FakeSession(),expert(),seed=c['seed'],offsets=c['offsets_rad'])
        save_rollout(replace(r,observations=r.observations+.1),valpath,
                     provenance={**self.identities['karate'],'ls_iterations':60})
        train=build_expert_dataset([trainpath],role='train'); val=build_expert_dataset([valpath],role='validation')
        mean,std=normalization_stats(train)
        policy=BCPolicy(mean,std,hidden_dims=(8,)); parentpath=self.root/'parent.pt'
        torch.save(checkpoint_for(policy,{'motion':'karate','training_seed':101,'ls_iterations':60,
            'motion_sha256':train.metadata['motion_sha256'],'expert_sha256':train.metadata['expert_sha256'],
            'train_sha256':'train','validation_sha256':'val'}),parentpath)
        cfg=round_config(train.samples,101)
        parent={'path':parentpath,'hash':sha256(parentpath),'validation_mse':evaluate_mse(policy,torch.as_tensor(val.observations),torch.as_tensor(val.expert_actions),256)}
        additions=[(train.observations.copy()+.2,train.expert_actions.copy()+.1)]
        for method in ('bc_control','dagger_full'):
            folder=self.root/method; n=train.samples if method=='dagger_full' else 0
            row=train_branch(folder,method,parent,train,val,additions if n else [],cfg,
                {'collection_ledger_sha256':'ledger','round_manifest_sha256':'manifest','expert_calls':n})
            args=(folder/'final.pt',row,parent,train,val,'karate',101,method,train.samples,'manifest','ledger')
            checked=check_branch(*args)
            self.assertEqual(checked['expert_calls'],n)
            self.assertEqual(checked['updates'],10)
            with self.assertRaisesRegex(ValueError,'budget'):
                check_branch(args[0],{**row,'updates':11},*args[2:])
            with self.assertRaisesRegex(ValueError,'metadata'):
                check_branch(*args[:-1],'wrong')

    def test_saved_baseline_hashes_and_no_new_simulation(self):
        parents={(m,s):{'path':self.root/'unused.pt','hash':'c'*64} for m in MOTIONS for s in self.plan['training_seeds']}
        manifest={'schema':'g1.coursework.bc_validation.v1','config_sha256':sha256(self.config),
            'collection_report_sha256':'collection','training_report_sha256':'training','role':'validation',
            'ls_iterations':60,'device':'cpu','expert_inputs':self.identities,
            'models':{f'{m}/{s}':{'hash':v['hash']} for (m,s),v in parents.items()}}
        write_json(self.root/'manifest.json',manifest); rows=[]
        for m,s in parents:
            for c in self.plan['splits']['validation']:
                path=self.root/'rollouts'/m/f'seed_{s}'/f'{c["id"]}.npz'
                ep=self.episode(path,c,1,{**self.identities[m],'checkpoint_sha256':'c'*64,'policy':'student','ls_iterations':60})
                rows.append({'motion':m,'training_seed':s,'condition':c,'rollout_sha256':sha256(path),
                    'summary_sha256':sha256(path.with_suffix('.json')),'reported_ls_warnings':0,'fired_terms':ep.metadata['fired_terms']})
        write_json(self.root/'report.json',{'schema':'g1.coursework.bc_validation_report.v1','manifest_sha256':sha256(self.root/'manifest.json'),
            'role':'validation','ls_iterations':60,'episodes':rows})
        args=(self.root,self.plan,parents,self.identities,self.config,'collection','training')
        with patch('scripts.evaluate_bc.subprocess.run',side_effect=AssertionError('must not run')):
            saved,_=checked_baseline(*args); self.assertEqual(len(saved),24)
            path.unlink()
            with self.assertRaisesRegex(ValueError,'Missing saved'):
                checked_baseline(*args)


if __name__=='__main__':
    unittest.main()
