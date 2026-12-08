"""Regression checks for the final five-method validation, without MJLab."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import torch
import numpy as np

from scripts.collect_bc import sha256, write_json
from scripts.evaluate_methods import (METHODS, NEW_METHODS, COMPARISONS, evaluation_jobs,
    summarize_comparison, check_sparse_final, archived_round2, verify_random_r2, engineering_screen)
from scripts.evaluate_dagger_round import matched_rows
from scripts.run_dagger_round import round_config
from scripts.run_dagger_round2 import second_config
from scripts.run_selective_round2 import train_second
from scripts.run_random_round import train_random
from scripts.run_solver_pilot import MOTIONS
from src.conditions import load_conditions
from src.policies import load_bc_policy
from src.training import checkpoint_for, evaluate_mse
from src.rollout import run_rollout, save_rollout
from src.metrics import load_episode
from test_rollout import FakeSession, expert
import test_finetuning


class MethodsEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        tmp=TemporaryDirectory(); self.addCleanup(tmp.cleanup); self.root=Path(tmp.name)
        self.plan=load_conditions('configs/initial_conditions_v1.json')

    def test_only_final_sparse_validation_jobs(self):
        jobs=list(evaluation_jobs(self.plan))
        self.assertEqual(len(jobs),48)
        self.assertEqual(len({(m,c['id'],s,a) for m,c,s,a in jobs}),48)
        self.assertEqual({a for *_,a in jobs},set(NEW_METHODS))
        self.assertEqual({c['id'] for _,c,_,_ in jobs},{c['id'] for c in self.plan['splits']['validation']})

    def test_paired_metrics_and_one_time_label_cost(self):
        rows=[]; costs={}
        for m in MOTIONS:
            for i,s in enumerate(self.plan['training_seeds']):
                for method,n in zip(METHODS,(0,0,10,4,4)):
                    costs[m,s,method]=n
                for c in self.plan['splits']['validation']:
                    for method,t in zip(METHODS,(2,3,10,9 if i!=2 else 5,6)):
                        rows.append({'motion':m,'training_seed':s,'condition':c,'method':method,
                            'duration_s':t,'success':False,'stop_reason':'failure','matched_rmse_rad':.1,
                            'matched_expert_rmse_rad':.09,'common_window_s':1.,'reported_ls_warnings':0})
        models,motions,pairs,comp=summarize_comparison(rows,self.plan,costs)
        self.assertEqual((len(models),len(motions),len(pairs),len(comp)),(30,10,24,2*len(COMPARISONS)))
        result=next(r for r in comp if r['motion']=='dance' and r['comparison']=='dagger_selective_minus_dagger_random')
        self.assertEqual((result['longer'],result['shorter'],result['equal']),(8,4,0))
        self.assertAlmostEqual(result['mean_delta_s'],5/3)
        self.assertAlmostEqual(result['duration_ratio'],(23/3)/6)
        self.assertEqual(next(r for r in motions if r['motion']=='dance' and r['method']=='dagger_selective')['expert_calls'],12)
        for invalid in (rows[:-1],rows[:-1]+[rows[0]]):
            with self.assertRaises(ValueError): summarize_comparison(invalid,self.plan,costs)

    def test_engineering_screen_checks_each_motion(self):
        rows=[]
        for m in MOTIONS:
            for a,n,t,success in zip(METHODS,(0,0,10,5,5),(1,2,10,9 if m=='karate' else 8,7),(0,0,50,40,30)):
                rows.append({'motion':m,'method':a,'expert_calls':n,'mean_duration_s':t,'success_rate_pct':success})
        result=engineering_screen(rows)
        self.assertTrue(all(r['label_target_met'] and r['success_target_met'] and r['matched_label_count'] for r in result))
        self.assertTrue(next(r for r in result if r['motion']=='karate')['duration_target_met'])
        self.assertFalse(next(r for r in result if r['motion']=='dance')['duration_target_met'])

    def test_matched_prefix_not_entire_trajectory(self):
        c=self.plan['splits']['validation'][0]
        def ep(name,steps=None):
            path=self.root/f'{name}.npz'; roll=run_rollout(FakeSession(done_step=steps,terms=('anchor_pos',) if steps else ()),
                expert(),seed=c['seed'],offsets=c['offsets_rad'])
            save_rollout(roll,path,provenance={'policy':'expert','motion_sha256':'a'*64,'checkpoint_sha256':'b'*64,'device':'cpu','torch_version':'test'})
            return load_episode(path)
        rows,w=matched_rows('karate',c,ep('expert'),[(ep(a,k),{'method':a}) for a,k in zip(METHODS,(2,None,None,1,None))])
        self.assertEqual(w['common_steps'],1)
        self.assertEqual([r['steps'] for r in rows],[2,3,3,1,3])
        self.assertTrue(all(r['common_steps']==1 for r in rows))

    def test_sparse_checkpoints_use_own_parent_and_exact_updates(self):
        fix=test_finetuning.FinetuningTests('test_concat_keeps_original_data_and_expert_targets')
        fix.setUp(); self.addCleanup(fix.doCleanups)
        model=load_bc_policy(fix.parent,'cpu')
        torch.save(checkpoint_for(model,{'motion':'karate','training_seed':101,'ls_iterations':60}),fix.parent)
        mse=evaluate_mse(model,torch.as_tensor(fix.val.observations),torch.as_tensor(fix.val.expert_actions),256)
        origin={'path':fix.parent,'hash':sha256(fix.parent),'validation_mse':mse}
        cfg1=round_config(fix.train.samples,101); cfg2=second_config(fix.train.samples,101)
        from scripts.run_dagger_round import train_branch
        previous=[fix.added]; current=[(fix.added[0]+.1,fix.added[1]+1)]
        for method in NEW_METHODS:
            folder=self.root/method
            r1=train_branch(folder/'r1',method,origin,fix.train,fix.val,previous,cfg1,{})
            parent={'path':Path(r1['checkpoint']),'hash':r1['checkpoint_sha256'],'validation_mse':r1['restored_validation_mse'],
                'expert_calls':len(fix.added[0])}
            extra={'round_manifest_sha256':'mh','collection_ledger_sha256':'lh'}
            if method=='dagger_selective':
                more={'round1_report_sha256':'r1','calibration_report_sha256':'cal','threshold_rad':.5}
                row=train_second(folder/'r2',parent,fix.train,fix.val,previous,current,cfg2,{**extra,**more})
            else:
                more={'selective_budget_report_sha256':'s2','requested_budget':len(current[0][0])}
                row=train_random(folder/'r2',parent,fix.train,fix.val,previous,current,cfg2,2,{**extra,**more})
            args=(folder/'r2'/'final.pt',row,parent,origin,fix.train,fix.val,'karate',101,method,len(current[0][0]),'mh','lh',more)
            result=check_sparse_final(*args)
            self.assertEqual(result['expert_calls'],6); self.assertEqual(result['updates'],cfg2.updates)
            with self.assertRaisesRegex(ValueError,'budget or lineage'):
                check_sparse_final(args[0],{**row,'parent_sha256':'wrong'},*args[2:])
            with self.assertRaisesRegex(ValueError,'metadata mismatch'):
                check_sparse_final(*args[:-1],{**more,'collection_ledger_sha256':'wrong'})

    def test_archived_final_episodes_never_rerun(self):
        config=Path('configs/initial_conditions_v1.json'); identities={m:{'policy':'expert','motion_sha256':'a'*64,
            'checkpoint_sha256':'b'*64,'device':'cpu','torch_version':'test'} for m in MOTIONS}
        branches={(m,s,a):{'hash':'c'*64,'path':self.root/'unused.pt'} for m in MOTIONS for s in self.plan['training_seeds'] for a in METHODS[1:3]}
        rows=[]
        for (m,s,a),model in branches.items():
            for c in self.plan['splits']['validation']:
                cid=c['id']; path=self.root/'rollouts'/m/f'seed_{s}'/a/f'{cid}.npz'; path.parent.mkdir(parents=True,exist_ok=True)
                roll=run_rollout(FakeSession(done_step=1,terms=('anchor_pos',)),expert(),seed=c['seed'],offsets=c['offsets_rad'])
                save_rollout(roll,path,provenance={**identities[m],'policy':'student','checkpoint_sha256':model['hash'],'ls_iterations':60})
                path.with_suffix('.log').write_text('ROLLOUT_OK\n')
                rows.append({'motion':m,'training_seed':s,'condition':c,'method':a+'_r2','rollout_sha256':sha256(path),
                    'summary_sha256':sha256(path.with_suffix('.json')),'reported_ls_warnings':0,'fired_terms':load_episode(path).metadata['fired_terms']})
        mp=self.root/'manifest.json'; write_json(mp,{'schema':'g1.coursework.dagger_round2_validation.v1','role':'validation','ls_iterations':60,
            'config_sha256':sha256(config),'collection_report_sha256':'ch','training_report_sha256':'th','baseline_validation_report_sha256':'bh',
            'round1_report_sha256':'fh1','round1_validation_report_sha256':'vh1','round2_report_sha256':'fh2','inputs':identities,
            'models':{f'{m}/{s}/{a}':v['hash'] for (m,s,a),v in branches.items()}})
        write_json(self.root/'report.json',{'schema':'g1.coursework.dagger_round2_validation_report.v1','role':'validation','ls_iterations':60,
            'manifest_sha256':sha256(mp),'episodes':rows})
        args=(self.root,self.plan,branches,identities,'bh','fh1','fh2','vh1',config,'ch','th')
        with patch('scripts.evaluate_bc.subprocess.run',side_effect=AssertionError('must not simulate')):
            self.assertEqual(len(archived_round2(*args)[0]),48)
            path.unlink()
            with self.assertRaisesRegex(ValueError,'Missing archived'):
                archived_round2(*args)


    def test_random_second_round_records_checked_without_queries(self):
        from scripts.run_random_round import make_plan, collect_one, group_stats
        from scripts.run_selective_round import relative_path
        from src.dagger import label_paths
        from src.random_dagger import collect_random_episode
        from test_random_dagger import reference, student
        config=Path('configs/initial_conditions_v1.json')
        plan={'training_seeds':[101],'splits':{'train':[self.plan['splits']['train'][0]]}}
        c=plan['splits']['train'][0]; root=self.root/'r2'; prev=self.root/'r1'; full=self.root/'full'
        for d in (root,prev,full): d.mkdir()
        for d in (prev,full): write_json(d/'report.json',{'test':True})
        identities={m:{'policy':'expert','motion_sha256':'a'*64,'checkpoint_sha256':'b'*64,'device':'cpu','torch_version':'test'} for m in MOTIONS}
        parents={(m,101):{'hash':'c'*64,'path':self.root/'unused.pt','expert_calls':2} for m in MOTIONS}
        budgets={k:2 for k in parents}; rows=[]; models=[]
        manifest={'schema':'g1.coursework.random_round.v1','round':2,'role':'train','beta':0,'ls_iterations':60,
            'config_sha256':sha256(config),'collection_report_sha256':'ch','training_report_sha256':'th',
            'selective_budget_report_sha256':'sh2','full_round1_report_sha256':sha256(full/'report.json'),
            'prior_random_report_sha256':sha256(prev/'report.json'),'inputs':identities,
            'parents':{f'{m}/{s}':v['hash'] for (m,s),v in parents.items()},'budgets':{f'{m}/{s}':n for (m,s),n in budgets.items()},
            'selection':'uniform_without_replacement_over_visited_rows','shortfall_rule':'all_available_unique_rows_no_extra_starts',
            'numpy_version':np.__version__,'code_sha256':{'src/random_dagger.py':sha256(Path('src/random_dagger.py'))}}
        write_json(root/'manifest.json',manifest)
        for (m,s),parent in parents.items():
            path=root/'unlabeled'/relative_path(m,s,c); path.parent.mkdir(parents=True)
            roll=run_rollout(FakeSession(),student,seed=c['seed'],offsets=c['offsets_rad'])
            prov={**identities[m],'policy':'student','checkpoint_sha256':parent['hash'],'ls_iterations':60}
            save_rollout(roll,path,provenance=prov); path.with_suffix('.log').write_text('ROLLOUT_OK\n')
            q=make_plan(2,m,s,parent,2,[(c['id'],path,roll.steps)]); qp=root/'query_plans'/m/f'seed_{s}.json'; qp.parent.mkdir(parents=True); write_json(qp,q)
            idx=np.asarray(q['episodes'][0]['indices'],dtype=np.int64)
            replay,labels=collect_random_episode(FakeSession(),student,expert(),idx,reference(roll),seed=c['seed'],offsets=c['offsets_rad'])
            out=root/relative_path(m,s,c); out.parent.mkdir(parents=True)
            save_rollout(replay,out,provenance={**prov,'purpose':'dagger_random','beta':0,'expert_sha256':identities[m]['checkpoint_sha256'],
                'condition_id':c['id'],'config_sha256':sha256(config),'query_plan_sha256':sha256(qp),'baseline_sha256':sha256(path)})
            lp,lm=label_paths(out); np.savez_compressed(lp,row_idx=idx,frame_idx=replay.frame_idx[idx],observations=replay.observations[idx],expert_actions=labels)
            write_json(lm,{'schema':'g1.coursework.random_labels.v1','beta':0,'expert_calls':len(idx),'labels':len(idx),'visited_states':replay.steps,
                'rollout_sha256':sha256(out),'rollout_summary_sha256':sha256(out.with_suffix('.json')),'labels_sha256':sha256(lp),
                'query_plan_sha256':sha256(qp),'baseline_sha256':sha256(path),'expert_sha256':identities[m]['checkpoint_sha256']})
            out.with_suffix('.log').write_text('RANDOM_EPISODE_OK\n')
            row,_=collect_one(out,path,qp,parent,m,s,c,config,identities[m],existing_only=True); rows.append(row)
            models.append({'motion':m,'seed':s,**group_stats([row],2),'round1_expert_calls':2,'round2_expert_calls':2,'cumulative_expert_calls':4})
        write_json(root/'collection.json',{'schema':'g1.coursework.random_collection.v1','manifest_sha256':sha256(root/'manifest.json'),'episodes':rows})
        report={'schema':'g1.coursework.random_round_report.v1','round':2,'role':'train','beta':0,'ls_iterations':60,
            'manifest_sha256':sha256(root/'manifest.json'),'collection_ledger_sha256':sha256(root/'collection.json'),
            'selective_budget_report_sha256':'sh2','all_replays_ok':True,'reported_ls_warnings':0,'all_budgets_matched':True,'models':models}
        for k in ('episodes','visited_states','expert_calls','labels','requested_budget','budget_shortfall','round1_expert_calls','round2_expert_calls','cumulative_expert_calls'):
            report[k]=sum(r[k] for r in models)
        write_json(root/'report.json',report)
        args=(root,prev,full,plan,parents,budgets,config,identities,'sh2','ch','th')
        with patch('scripts.evaluate_bc.subprocess.run',side_effect=AssertionError('must not simulate')):
            with patch('scripts.run_random_round.subprocess.run',side_effect=AssertionError('must not query')):
                self.assertEqual(len(verify_random_r2(*args)[0]),2)
                path.unlink()
                with self.assertRaisesRegex(ValueError,'Missing random unlabeled'):
                    verify_random_r2(*args)

if __name__=='__main__': unittest.main()
