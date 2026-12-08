"""Held-out protocol regressions with synthetic trajectories, not MJLab runs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import copy
import json
import unittest
from unittest.mock import patch

from scripts.collect_bc import sha256, write_json
from scripts.evaluate_final import (METHODS, SOURCES, PROTOCOL, CONFIG, VALIDATION_SUMMARY,
    test_groups, student_jobs, verify_report_identity, checked_inputs, aggregate_test,
    stratum_summaries, run_group, model_path)
from scripts.evaluate_methods import engineering_screen
from src.conditions import load_conditions
from src.rollout import run_rollout, save_rollout
from src.metrics import load_episode
from test_rollout import FakeSession, expert


class FinalTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory(); self.addCleanup(tmp.cleanup); self.root=Path(tmp.name)
        self.plan=load_conditions(CONFIG); self.protocol=json.loads(PROTOCOL.read_text())
        self.summary=json.loads(VALIDATION_SUMMARY.read_text())
        self.identities={m:{'policy':'expert','motion_sha256':'a'*64,'checkpoint_sha256':'b'*64,
                           'device':'cpu','torch_version':'test'} for m in ('karate','dance')}
        self.manifest={'schema':'g1.coursework.methods_validation.v1','role':'validation','ls_iterations':60,
            'config_sha256':sha256(CONFIG),'inputs':self.identities,'methods':list(METHODS),'all_budgets_matched':True}
        self.report={**self.summary,'episodes':[],'pairs':[]}

    def test_schedule_test_only(self):
        groups=list(test_groups(self.plan)); jobs=list(student_jobs(self.plan))
        self.assertEqual(len(groups),32); self.assertEqual(len(jobs),480)
        self.assertEqual(len({(m,c['id'],s,a) for m,c,s,a in jobs}),480)
        self.assertEqual({c['id'] for _,c in groups},{c['id'] for c in self.plan['splits']['test']})
        self.assertTrue(all(a in METHODS for *_,a in jobs))

    def test_frozen_protocol_rejects_changed_inputs(self):
        args=(self.manifest,self.report,self.summary,self.protocol['validation_manifest_sha256'],sha256(CONFIG),self.protocol,self.identities)
        verify_report_identity(*args)
        for i,value in [(3,'other'),(4,'other'),(1,{**self.report,'role':'test'}),(2,{**self.summary,'all_budgets_matched':False}),
                        (5,{**self.protocol,'targets':{}})]:
            changed=list(args); changed[i]=value
            with self.assertRaises(ValueError): verify_report_identity(*changed)

    def test_checkpoint_paths_are_final_not_round1(self):
        self.assertEqual(model_path('karate',101,'bc_initial'),Path('outputs/bc/training_v1/karate/seed_101/best.pt'))
        for a in METHODS[1:]:
            p=model_path('dance',103,a)
            self.assertIn('round2_v1',str(p)); self.assertEqual(p.name,'final.pt'); self.assertEqual(p.parent.name,a)

    def test_frozen_checkpoint_and_cost_verification(self):
        # Simulate a validated manifest with 30 small stand-in checkpoint files.
        root=self.root/'val'; root.mkdir(); sources={k:str(self.root/k) for k in SOURCES}
        for v in sources.values():
            p=Path(v); p.mkdir(); write_json(p/'report.json',{'source':v})
        paths={}; models={}; costs={}
        for r in self.summary['models']:
            key=(r['motion'],r['seed'],r['method']); name='/'.join(map(str,key)); p=self.root/(name.replace('/','_')+'.pt')
            p.write_text(name); paths[key]=p; models[name]=sha256(p); costs[name]=r['expert_calls']
        self.manifest.update(models=models,expert_calls=costs,source_report_sha256={k:sha256(Path(v)/'report.json') for k,v in sources.items()},code_sha256={})
        write_json(root/'manifest.json',self.manifest); mh=sha256(root/'manifest.json')
        # Bind the synthetic report to this test manifest without touching the real protocol.
        sm={**self.summary,'manifest_sha256':mh}; sp=self.root/'summary.json'; write_json(sp,sm)
        write_json(root/'report.json',{**sm,'episodes':[],'pairs':[]})
        protocol={**self.protocol,'validation_manifest_sha256':mh,'validation_summary_sha256':sha256(sp)}
        with patch('scripts.evaluate_final.SOURCES',sources),patch('scripts.evaluate_final.VALIDATION_SUMMARY',sp),\
             patch('scripts.evaluate_final.model_path',side_effect=lambda *k:paths[k]),\
             patch('scripts.evaluate_final.input_identity',side_effect=lambda stem:self.identities['karate' if 'Karate' in stem else 'dance']),\
             patch('scripts.evaluate_final.load_bc_policy') as load:
            result=checked_inputs(self.plan,protocol,root)
            self.assertEqual(len(result[0]),30); self.assertEqual(load.call_count,30)
            next(iter(paths.values())).write_text('changed')
            with self.assertRaisesRegex(ValueError,'checkpoint changed'): checked_inputs(self.plan,protocol,root)

    def test_aggregate_test_pairing_and_strata(self):
        rows=[]; costs={}
        for m,c,s,a in student_jobs(self.plan):
            costs[m,s,a]={'bc_initial':0,'bc_control':0,'dagger_full':10,'dagger_selective':4,'dagger_random':4}[a]
            t={'bc_initial':2,'bc_control':3,'dagger_full':10,'dagger_selective':9,'dagger_random':8}[a]
            rows.append({'motion':m,'training_seed':s,'condition':c,'method':a,'duration_s':t,'success':False,
                         'stop_reason':'failure','matched_rmse_rad':.1,'matched_expert_rmse_rad':.09,
                         'common_window_s':1.,'reported_ls_warnings':0})
        original=copy.deepcopy(self.plan); models,motions,pairs,comparisons=aggregate_test(rows,self.plan,costs)
        self.assertEqual(self.plan,original); self.assertEqual((len(models),len(motions),len(pairs)),(30,10,96))
        self.assertTrue(all(r['episodes']==48 for r in motions)); self.assertTrue(all(r['pairs']==48 for r in comparisons))
        self.assertTrue(all(r['duration_target_met'] and r['label_target_met'] for r in engineering_screen(motions)))
        strata=stratum_summaries(rows); self.assertEqual(len(strata),40); self.assertTrue(all(r['episodes']==12 for r in strata))
        with self.assertRaises(ValueError): aggregate_test(rows[:-1],self.plan,costs)
        with self.assertRaises(ValueError): aggregate_test(rows[:-1]+[rows[0]],self.plan,costs)

    def test_group_resume_retains_failures_and_rejects_missing_bytes(self):
        m='karate'; c=self.plan['splits']['test'][0]; identity=self.identities[m]
        models={(m,s,a):{'path':str(self.root/'student.pt'),'sha256':'c'*64} for s in self.plan['training_seeds'] for a in METHODS}
        directory=self.root/'rollouts'/m/c['id']; directory.mkdir(parents=True)
        def save(path,prov,fail):
            path.parent.mkdir(parents=True,exist_ok=True)
            save_rollout(run_rollout(FakeSession(done_step=1 if fail else None,terms=('anchor_pos',) if fail else ()),expert(),
                                     seed=c['seed'],offsets=c['offsets_rad']),path,provenance={**prov,'ls_iterations':60})
            path.with_suffix('.log').write_text('ROLLOUT_OK\n')
        save(directory/'expert.npz',identity,False)
        for (m,s,a),model in models.items():
            save(directory/f'seed_{s}'/f'{a}.npz',{**identity,'policy':'student','checkpoint_sha256':model['sha256']},True)
        with patch('scripts.collect_bc.subprocess.run',side_effect=AssertionError('must not run')),patch('scripts.evaluate_bc.subprocess.run',side_effect=AssertionError('must not run')):
            first=run_group(self.root,m,c,self.plan,models,identity)
            second=run_group(self.root,m,c,self.plan,models,identity)
            self.assertEqual(first[2:],second[2:]); self.assertEqual(len(first[2]),15)
            self.assertTrue(all(not r['success'] and r['common_steps']==1 for r in first[2]))
            (directory/'expert.npz').unlink()
            with self.assertRaisesRegex(ValueError,'Missing completed'): run_group(self.root,m,c,self.plan,models,identity)


if __name__=='__main__': unittest.main()
