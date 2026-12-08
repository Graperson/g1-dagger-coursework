"""Selection score, deterministic calibration and historical data boundaries."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.calibrate_selection import calibrate, read_round
from scripts.collect_bc import sha256, write_json
from scripts.run_dagger_round import round_jobs
from scripts.run_solver_pilot import MOTIONS
from src.environment import ACTION_DIM
from src.rollout import run_rollout, save_rollout
from src.selection import score, query_mask, empirical_threshold
from test_dagger import student
from test_rollout import FakeSession


class SelectionTests(unittest.TestCase):
    def test_score_uses_same_state_and_all_joints(self):
        q=np.zeros((2,ACTION_DIM))
        ref=q.copy(); ref[0,0]=.29; ref[1,:]=.1
        np.testing.assert_allclose(score(ref,q),[.29/np.sqrt(ACTION_DIM),.1])

    def test_threshold_strictly_greater(self):
        np.testing.assert_array_equal(query_mask([.1,.2,.3],.2),[False,False,True])
        self.assertEqual(empirical_threshold([4,1,2,3,5],.6),3.)

    def test_quantile_ties_do_not_exceed_target(self):
        data=[0.,1.,1.,1.,2.]
        tau=empirical_threshold(data,.6)
        self.assertEqual(tau,1.)
        self.assertEqual(query_mask(data,tau).sum(),1)

    def test_invalid_errors_and_threshold_rejected(self):
        for data in ([],[-.1],[float('nan')],[[.1]]):
            with self.subTest(data=data), self.assertRaises(ValueError):
                empirical_threshold(data,.6)
        for tau in (-1.,float('inf'),float('nan')):
            with self.assertRaises(ValueError):
                query_mask([.1],tau)
        for q in (0.,1.,float('nan')):
            with self.assertRaises(ValueError):
                empirical_threshold([.1],q)

    def test_calibration_pools_frames_and_tracks_zero_label_episodes(self):
        rows=[]
        for motion,scale in [('karate',1),('dance',2)]:
            for round_number,seed,values in [(1,101,[0,1]),(1,102,[1]),(2,101,[2,3,4,5,6]),(2,102,[7,8])]:
                rows.append({'motion':motion,'round':round_number,'seed':seed,'condition_id':'train_00',
                             'errors':np.array(values)*scale})
        summaries=calibrate(rows)
        self.assertEqual([x['motion'] for x in summaries],list(MOTIONS))
        for m,scale in zip(summaries,[1,2]):
            self.assertEqual(m['chosen_threshold_rad'],4*scale)
            chosen=next(x for x in m['candidates'] if x['quantile']==.6)
            self.assertEqual(chosen['visited_states'],10)
            self.assertEqual(chosen['would_query'],4)
            self.assertEqual(chosen['zero_label_episodes'],2)
            self.assertEqual(sum(r['would_query'] for r in m['chosen_by_round_seed']),4)

    def make_round(self,root,number,plan,config,identities,previous=None):
        root.mkdir()
        prefix=f'g1.coursework.dagger_round{number}'
        manifest={'schema':prefix+'.v1','round':number,'role':'train','beta':0,'ls_iterations':60,
                  'config_sha256':sha256(config),'inputs':identities}
        if number==1:
            manifest['models']={f'{m}/{s}':'c'*64 for m,s,c in round_jobs(plan)}
        else:
            manifest.update({'parents':previous['final_hashes'],
                'round1_report_sha256':previous['hashes']['report_sha256'],
                'round1_collection_sha256':previous['hashes']['collection_ledger_sha256']})
        mp=root/'manifest.json'; write_json(mp,manifest)
        rows=[]; models=[]
        for m,s,c in round_jobs(plan):
            identity=identities[m]
            parent='c'*64 if number==1 else previous['final_hashes'][f'{m}/{s}/dagger_full']
            path=root/'rollouts'/m/f'seed_{s}'/f'{c["id"]}.npz'
            path.parent.mkdir(parents=True,exist_ok=True)
            ep=run_rollout(FakeSession(),student,seed=c['seed'],offsets=c['offsets_rad'])
            save_rollout(ep,path,provenance={**identity,'policy':'student','purpose':'dagger_full',
                'checkpoint_sha256':parent,'expert_sha256':identity['checkpoint_sha256'],
                'condition_id':c['id'],'config_sha256':sha256(config),'beta':0,'ls_iterations':60})
            # Deliberately never write any .labels.npz or .labels.json files.
            rows.append({'motion':m,'seed':s,'condition':c,'steps':ep.steps,'labels':ep.steps,'expert_calls':ep.steps,
                'stop_reason':ep.stop_reason,'success':ep.success,'rollout_sha256':sha256(path),
                'rollout_summary_sha256':sha256(path.with_suffix('.json'))})
            branches=[{'method':method,'parent_sha256':'c'*64 if number==1 else previous['final_hashes'][f'{m}/{s}/{method}'],
                       'checkpoint_sha256':('d' if method=='dagger_full' else 'e')*64} for method in ('bc_control','dagger_full')]
            model={'motion':m,'seed':s,'collection_episodes':1,'branches':branches}
            if number==1: model['expert_calls']=ep.steps
            else:
                model.update({'round1_expert_calls':previous['totals'][m,s],'round2_expert_calls':ep.steps,
                              'cumulative_expert_calls':previous['totals'][m,s]+ep.steps})
            models.append(model)
        lp=root/'collection.json'
        write_json(lp,{'schema':prefix+'_collection.v1','manifest_sha256':sha256(mp),'episodes':rows})
        report={'schema':prefix+'_report.v1','manifest_sha256':sha256(mp),'collection_ledger_sha256':sha256(lp),
                'role':'train','beta':0,'ls_iterations':60,'models':models}
        count=sum(r['steps'] for r in rows)
        if number==1: report['total_expert_calls']=count
        else:
            prior=sum(previous['totals'].values())
            report.update({'round1_report_sha256':previous['hashes']['report_sha256'],'round1_expert_calls':prior,
                           'round2_expert_calls':count,'cumulative_expert_calls':prior+count})
        write_json(root/'report.json',report)

    def test_verified_history_without_labels_and_tamper_rejected(self):
        with TemporaryDirectory() as d:
            root=Path(d); config=root/'conditions.json'; config.write_text('{}')
            plan={'splits':{'train':[{'id':'train_00','seed':42,'offsets_rad':{}}]},'training_seeds':[101]}
            identities={m:{'motion_sha256':'a'*64,'checkpoint_sha256':'b'*64,'device':'cpu','torch_version':'test','policy':'expert'} for m in MOTIONS}
            self.make_round(root/'r1',1,plan,config,identities)
            first=read_round(root/'r1',1,plan,config,identities)
            self.make_round(root/'r2',2,plan,config,identities,first)
            second=read_round(root/'r2',2,plan,config,identities,previous=first)
            self.assertEqual(sum(first['totals'].values()),6)
            self.assertEqual(sum(second['totals'].values()),6)
            self.assertEqual(len(calibrate(first['rows']+second['rows'])),2)
            path=root/'r2/rollouts/karate/seed_101/train_00.npz'
            with path.open('ab') as stream: stream.write(b'changed')
            with self.assertRaisesRegex(ValueError,'Historical rollout changed'):
                read_round(root/'r2',2,plan,config,identities,previous=first)

    def test_unexpected_split_rejected(self):
        with TemporaryDirectory() as d:
            root=Path(d); config=root/'conditions.json'; config.write_text('{}')
            plan={'splits':{'train':[{'id':'train_00','seed':42,'offsets_rad':{}}]},'training_seeds':[101]}
            identities={m:{'motion_sha256':'a'*64,'checkpoint_sha256':'b'*64,'device':'cpu','torch_version':'test','policy':'expert'} for m in MOTIONS}
            self.make_round(root/'r1',1,plan,config,identities)
            import json
            path=root/'r1/manifest.json'; data=json.loads(path.read_text()); data['role']='validation'; path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'Unexpected source round manifest'):
                read_round(root/'r1',1,plan,config,identities)


if __name__=='__main__':
    unittest.main()
