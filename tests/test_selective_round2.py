"""Sparse round-two regression tests with recorded synthetic trajectories."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.collect_bc import sha256, write_json
from scripts.run_dagger_round import round_config, round_jobs, train_branch
from scripts.run_dagger_round2 import second_config
from scripts.run_selective_round import METHOD, accounting, collect_checked, relative_path, require_saved_episode
from scripts.run_selective_round2 import checked_round1, checked_selective_parent, collect_current, cumulative_stats, train_second
from scripts.run_dagger_pilot import ATOL
from src.dagger import collect_full_episode, save_full_episode, label_paths
from src.conditions import load_conditions
from src.finetuning import RoundConfig
from src.policies import load_bc_policy
from src.selective_dagger import collect_selective_episode, save_selective_episode
from src.training import evaluate_mse
from test_selective_dagger import VaryingSession, student, expert
import test_finetuning


class SelectiveRound2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_schedule_and_matched_budget(self):
        plan=load_conditions('configs/initial_conditions_v1.json')
        jobs=list(round_jobs(plan))
        self.assertEqual(len(jobs),78)
        self.assertEqual(len({(m,s,c['id']) for m,s,c in jobs}),78)
        self.assertEqual({c['id'] for _,_,c in jobs},{c['id'] for c in plan['splits']['train']})
        for n in (36777,37869):
            one,two=round_config(n,101),second_config(n,101)
            self.assertEqual(two.updates,one.updates)
            self.assertEqual(two.batch_size,one.batch_size)
            self.assertEqual(two.seed,11101)

    def test_actual_sparse_accounting_and_zero_query(self):
        x,y=np.ones((2,160)),np.ones((2,29))
        zero=(x[:0],y[:0])
        row=dict(steps=5,expert_calls=2,labels=2,success=False,selection_ok=True,reported_ls_warnings=0)
        empty=dict(steps=3,expert_calls=0,labels=0,success=True,selection_ok=True,reported_ls_warnings=0)
        report=cumulative_stats([(x,y),zero],[(x,y),zero],[row,empty])
        self.assertEqual(report['cumulative_expert_calls'],4)
        self.assertEqual(report['round2_expert_calls'],2)
        self.assertEqual(report['skipped_queries'],6)
        self.assertEqual(report['zero_label_episodes'],1)
        self.assertTrue(report['all_selection_ok'])
        self.assertNotIn('all_pairs_selection_ok',report)
        with self.assertRaisesRegex(ValueError,'count mismatch'):
            cumulative_stats([(x,y)],[zero],[row])

    def test_new_collection_reads_own_parent_and_mask(self):
        with TemporaryDirectory() as d:
            root=Path(d); config=Path('configs/initial_conditions_v1.json')
            cal=root/'calibration.json'; write_json(cal,{'test':True})
            c={'id':'train_00','seed':42,'offsets_rad':{}}
            identity={'policy':'expert','motion_sha256':'a'*64,'checkpoint_sha256':'b'*64,'device':'cpu','torch_version':'test'}
            model={'path':root/'own_parent.pt','hash':'c'*64}
            path=root/'run.npz'
            roll,idx,labels=collect_selective_episode(VaryingSession(),student,expert,threshold_rad=.5,seed=42,offsets={})
            save_selective_episode(roll,idx,labels,path,{**identity,'policy':'student','purpose':'dagger_selective',
                'checkpoint_sha256':model['hash'],'expert_sha256':identity['checkpoint_sha256'],'beta':0,
                'condition_id':c['id'],'config_sha256':sha256(config),'ls_iterations':60,
                'threshold_rad':.5,'calibration_report_sha256':sha256(cal)})
            path.with_suffix('.log').write_text('SELECTIVE_EPISODE_OK\n')
            with patch('scripts.run_selective_pilot.subprocess.run',side_effect=AssertionError('unexpected query')):
                row,(x,y)=collect_current(path,model,'karate',101,c,config,identity,.5,cal)
                self.assertEqual(row['expert_calls'],2)
                self.assertEqual(row['steps'],3)
                np.testing.assert_array_equal(x,roll.observations[idx])
                np.testing.assert_array_equal(y,labels)
                with self.assertRaises(ValueError):
                    collect_current(path,{**model,'hash':'d'*64},'karate',101,c,config,identity,.5,cal)
                require_saved_episode(path)
                path.with_suffix('.log').unlink()
                with self.assertRaisesRegex(ValueError,'Missing saved pilot'):
                    require_saved_episode(path)

    def test_round_one_ledger_reopens_pilot_and_fresh_without_queries(self):
        with TemporaryDirectory() as d:
            base=Path(d); root,pilot,full,cal=(base/n for n in ('r1','pilot','full','cal'))
            for path in (root,pilot,full,cal):
                path.mkdir()
            config=Path('configs/initial_conditions_v1.json')
            write_json(cal/'report.json',{'test':True}); cal_hash=sha256(cal/'report.json')
            write_json(full/'report.json',{'test':True}); full_hash=sha256(full/'report.json')
            starts=[{'id':f'train_{i:02d}','seed':42,'offsets_rad':{}} for i in (0,1)]
            plan={'splits':{'train':starts},'training_seeds':[101]}
            identities={m:{'policy':'expert','motion_sha256':'a'*64,'checkpoint_sha256':'b'*64,
                           'device':'cpu','torch_version':'test'} for m in ('karate','dance')}
            initial={(m,101):{'path':base/'unused.pt','hash':'c'*64} for m in identities}
            datasets={(m,r):SimpleNamespace(samples=10) for m in identities for r in ('train','validation')}
            thresholds={m:.5 for m in identities}
            rows=[]; pilot_rows={}
            for m,seed,c in round_jobs(plan):
                rel=relative_path(m,seed,c); key=(m,seed,c['id']); is_pilot=c['id']=='train_00'
                baseline,selected=full/rel,(pilot if is_pilot else root)/rel
                baseline.parent.mkdir(parents=True,exist_ok=True); selected.parent.mkdir(parents=True,exist_ok=True)
                prov={**identities[m],'policy':'student','checkpoint_sha256':initial[m,seed]['hash'],
                      'expert_sha256':'b'*64,'beta':0,'condition_id':c['id'],'config_sha256':sha256(config),'ls_iterations':60}
                rollout,labels=collect_full_episode(VaryingSession(),student,expert,seed=42,offsets={})
                save_full_episode(rollout,labels,baseline,{**prov,'purpose':'dagger_full'})
                rollout,idx,labels=collect_selective_episode(VaryingSession(),student,expert,threshold_rad=.5,seed=42,offsets={})
                save_selective_episode(rollout,idx,labels,selected,{**prov,'purpose':'dagger_selective',
                    'threshold_rad':.5,'calibration_report_sha256':cal_hash})
                selected.with_suffix('.log').write_text('SELECTIVE_EPISODE_OK\n')
                row,_=collect_checked(selected,baseline,initial[m,seed],m,seed,c,config,identities[m],.5,cal/'report.json')
                if is_pilot:
                    pilot_rows[key]={k:v for k,v in row.items() if k!='source'}; row['source']='pilot'
                rows.append(row)
            code=('src/environment.py','src/policies.py','src/rollout.py','src/metrics.py','src/selection.py',
                  'src/selective_dagger.py','src/finetuning.py','src/training.py','src/dataset.py')
            manifest={'schema':'g1.coursework.selective_round1.v1','round':1,'role':'train','beta':0,
                'ls_iterations':60,'noninterference_atol':ATOL,'config_sha256':sha256(config),
                'collection_report_sha256':'c','training_report_sha256':'t','pilot_report_sha256':'p',
                'full_round1_report_sha256':full_hash,'calibration_report_sha256':cal_hash,'inputs':identities,
                'models':{f'{m}/{s}':r['hash'] for (m,s),r in initial.items()},'method':METHOD,'thresholds_rad':thresholds,
                'batch_size':256,'sampler_seed_offset':10000,'updates':{m:10 for m in identities},
                'code_sha256':{p:sha256(Path(p)) for p in code}}
            write_json(root/'manifest.json',manifest); mh=sha256(root/'manifest.json')
            ledger={'schema':'g1.coursework.selective_round1_collection.v1','manifest_sha256':mh,'episodes':rows}
            write_json(root/'collection.json',ledger)
            report={'schema':'g1.coursework.selective_round1_report.v1','manifest_sha256':mh,
                'collection_ledger_sha256':sha256(root/'collection.json'),'role':'train','beta':0,'ls_iterations':60,
                'thresholds_rad':thresholds,'calibration_report_sha256':cal_hash,'pilot_report_sha256':'p',
                **accounting(rows),'models':[{'motion':m,'seed':s,**accounting([r for r in rows if r['motion']==m]),
                    'branches':[{'method':METHOD}]} for m,s in initial]}
            write_json(root/'report.json',report)
            args=(root,pilot,full,cal,plan,initial,datasets,identities,config,'c','t',thresholds,cal_hash)
            with patch('scripts.run_selective_round2.checked_pilot',return_value=(pilot_rows,'p')), \
                 patch('scripts.run_selective_round2.checked_selective_parent',return_value={'expert_calls':4}) as gate, \
                 patch('scripts.run_selective_pilot.subprocess.run',side_effect=AssertionError('unexpected query')):
                parents,previous,rh=checked_round1(*args)
                self.assertEqual(len(parents),2); self.assertEqual(gate.call_count,2)
                self.assertEqual(sum(len(x) for ps in previous.values() for x,_ in ps),8)
                self.assertEqual(rh,sha256(root/'report.json'))
                # Missing pilot data is rejected, not recollected or replaced by full labels.
                label_paths(pilot/relative_path('karate',101,starts[0]))[0].unlink()
                with self.assertRaisesRegex(ValueError,'Missing saved pilot'):
                    checked_round1(*args)

    def make_parent(self):
        f=test_finetuning.FinetuningTests('test_concat_keeps_original_data_and_expert_targets')
        self.addCleanup(f.doCleanups); f.setUp()
        original=torch.load(f.parent,weights_only=True)
        original['metadata'].update({'motion':'karate','training_seed':101,'ls_iterations':60})
        torch.save(original,f.parent)
        p=load_bc_policy(f.parent,'cpu')
        mse=evaluate_mse(p,torch.as_tensor(f.val.observations),torch.as_tensor(f.val.expert_actions),2)
        initial={'path':f.parent,'hash':sha256(f.parent),'validation_mse':mse}
        cfg=RoundConfig(seed=10101,updates=2,batch_size=2,report_every=1)
        prev=[(f.added[0][:1],f.added[1][:1])]
        row=train_branch(f.root/'r1',METHOD,initial,f.train,f.val,prev,cfg,
            {'round_manifest_sha256':'m','collection_ledger_sha256':'l','calibration_report_sha256':'cal',
             'threshold_rad':.5,'expert_calls':1})
        return f,initial,cfg,prev,row

    def test_parent_verification_and_reject_wrong_method_or_count(self):
        f,initial,cfg,prev,row=self.make_parent()
        args=(Path(row['checkpoint']),row,initial,f.train,f.val,'karate',101,1,'m','l','cal',.5)
        with patch('scripts.run_selective_round2.round_config',return_value=cfg):
            model=checked_selective_parent(*args)
            self.assertEqual(model['expert_calls'],1)
            with self.assertRaisesRegex(ValueError,'lineage or budget'):
                checked_selective_parent(args[0],{**row,'method':'dagger_full'},*args[2:])
            with self.assertRaisesRegex(ValueError,'lineage or budget'):
                checked_selective_parent(*args[:7],2,*args[8:])
            with self.assertRaisesRegex(ValueError,'metadata'):
                checked_selective_parent(*args[:-1],.6)

    def test_cumulative_training_from_own_final_weights(self):
        f,initial,cfg,prev,row=self.make_parent()
        with patch('scripts.run_selective_round2.round_config',return_value=cfg):
            model=checked_selective_parent(Path(row['checkpoint']),row,initial,f.train,f.val,'karate',101,1,'m','l','cal',.5)
        current=[(f.added[0][1:],f.added[1][1:])]
        cfg2=RoundConfig(seed=11101,updates=2,batch_size=2,report_every=1)
        before=model['path'].read_bytes()
        r=train_second(f.root/'r2',model,f.train,f.val,prev,current,cfg2,{'threshold_rad':.5})
        self.assertEqual(r['parent_sha256'],model['hash'])
        self.assertEqual(r['new_samples'],len(f.added[0]))
        self.assertEqual(r['round1_expert_calls'],1)
        self.assertEqual(r['round2_expert_calls'],len(current[0][0]))
        self.assertEqual(r['initial']['validation_mse'],row['restored_validation_mse'])
        self.assertEqual(r['sample_draws'],4)
        self.assertEqual(model['path'].read_bytes(),before)
        meta=torch.load(r['checkpoint'],weights_only=True)['metadata']
        self.assertEqual(meta['round'],2)
        self.assertEqual(meta['method'],METHOD)
        self.assertEqual(meta['mean'],torch.load(initial['path'],weights_only=True)['metadata']['mean'])
        self.assertEqual(meta['expert_calls'],r['new_samples'])
        with self.assertRaisesRegex(ValueError,'Wrong sparse parent'):
            train_second(f.root/'bad',model,f.train,f.val,[],current,cfg2,{})


if __name__=='__main__':
    unittest.main()
