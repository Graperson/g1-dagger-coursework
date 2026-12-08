"""First-round sparse training: pilot reuse, exact accounting and common parent."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.collect_bc import sha256, write_json
from scripts.run_dagger_pilot import ATOL, pilot_jobs
from scripts.run_dagger_round import round_config, round_jobs, train_branch
from scripts.run_selective_round import (METHOD, accounting, checked_pilot, collect_checked,
                                         nonempty_pairs, relative_path)
from scripts.run_selective_pilot import summarize
from src.conditions import load_conditions
from src.dagger import collect_full_episode, save_full_episode, label_paths
from src.finetuning import RoundConfig
from src.selective_dagger import collect_selective_episode, save_selective_episode
from test_selective_dagger import VaryingSession, student, expert
import test_finetuning


class SelectiveRoundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_schedule_and_pilot_subset(self):
        plan = load_conditions('configs/initial_conditions_v1.json')
        key = lambda job: (job[0], job[1], job[2]['id'])
        all_jobs = {key(j) for j in round_jobs(plan)}
        pilot = {key(j) for j in pilot_jobs(plan)}
        self.assertEqual(len(all_jobs), 78)
        self.assertEqual(len(pilot), 12)
        self.assertEqual(len(all_jobs-pilot), 66)
        self.assertTrue(pilot < all_jobs)
        self.assertEqual(round_config(36777,101).updates,1440)
        self.assertEqual(round_config(37869,101).updates,1480)

    def test_accounting_pilot_not_charged_twice(self):
        rows = [dict(steps=5,expert_calls=2,labels=2,success=False,selection_ok=True,reported_ls_warnings=0,source='pilot'),
                dict(steps=10,expert_calls=4,labels=4,success=False,selection_ok=True,reported_ls_warnings=0,source='round1')]
        a = accounting(rows)
        self.assertEqual(a['expert_calls'],6)
        self.assertEqual(a['reused_pilot_expert_calls'],2)
        self.assertEqual(a['new_expert_calls'],4)
        self.assertEqual(a['skipped_queries'],9)
        self.assertAlmostEqual(a['reduction_fraction'],.6)
        with self.assertRaises(ValueError):
            accounting([{**rows[0],'source':'unknown'}])

    def test_zero_label_episode_contributes_no_pairs(self):
        zero = (np.empty((0,160)),np.empty((0,29)))
        one = (np.ones((1,160)),np.ones((1,29)))
        result = nonempty_pairs([zero,one])
        self.assertEqual(len(result),1)
        self.assertIs(result[0][0],one[0])
        self.assertEqual(nonempty_pairs([zero]),[])
        with self.assertRaises(ValueError):
            nonempty_pairs([(zero[0],one[1])])

    def test_reuse_actual_sparse_files_without_new_queries(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            config = Path('configs/initial_conditions_v1.json')
            cal = root/'calibration.json'; write_json(cal, {'test':True})
            c = {'id':'train_00','seed':42,'offsets_rad':{}}
            m,s='karate',101
            rel=relative_path(m,s,c)
            baseline,selected=root/'full'/rel,root/'pilot'/rel
            baseline.parent.mkdir(parents=True); selected.parent.mkdir(parents=True)
            model={'path':root/'not_needed.pt','hash':'c'*64}
            identity={'policy':'expert','motion_sha256':'a'*64,'checkpoint_sha256':'b'*64,'device':'cpu','torch_version':'test'}
            prov={**identity,'policy':'student','checkpoint_sha256':model['hash'],'expert_sha256':identity['checkpoint_sha256'],
                  'beta':0,'condition_id':c['id'],'config_sha256':sha256(config),'ls_iterations':60}
            rollout,labels=collect_full_episode(VaryingSession(),student,expert,seed=42,offsets={})
            save_full_episode(rollout,labels,baseline,{**prov,'purpose':'dagger_full'})
            rollout,indices,sparse=collect_selective_episode(VaryingSession(),student,expert,threshold_rad=.5,seed=42,offsets={})
            save_selective_episode(rollout,indices,sparse,selected,{**prov,'purpose':'dagger_selective',
                'threshold_rad':.5,'calibration_report_sha256':sha256(cal)})
            selected.with_suffix('.log').write_text('SELECTIVE_EPISODE_OK\n')
            args=(selected,baseline,model,m,s,c,config,identity,.5,cal)
            with patch('scripts.run_selective_pilot.subprocess.run',side_effect=AssertionError('unexpected query')):
                row,pairs=collect_checked(*args)
                prior={k:v for k,v in row.items() if k!='source'}
                reused,data=collect_checked(*args,pilot_row=prior)
                self.assertEqual(reused['source'],'pilot')
                self.assertEqual(reused['expert_calls'],2)
                np.testing.assert_array_equal(data[0],rollout.observations[indices])
                np.testing.assert_array_equal(data[1],sparse)
                with self.assertRaisesRegex(ValueError,'differs from report'):
                    collect_checked(*args,pilot_row={**prior,'expert_calls':999})
                label_paths(selected)[0].unlink()
                with self.assertRaisesRegex(ValueError,'Missing saved pilot'):
                    collect_checked(*args,pilot_row=prior)

    def test_pilot_report_gate(self):
        with TemporaryDirectory() as d:
            root=Path(d); config=Path('configs/initial_conditions_v1.json')
            plan=load_conditions(config)
            models={(m,s):{'hash':f'{m}{s}'} for m,s,_ in round_jobs(plan)}
            identities={'karate':{},'dance':{}}
            thresholds={'karate':.1,'dance':.2}
            manifest={'schema':'g1.coursework.selective_pilot.v1','role':'train','beta':0,'ls_iterations':60,
                'noninterference_atol':ATOL,'config_sha256':sha256(config),'collection_report_sha256':'c',
                'training_report_sha256':'t','calibration_report_sha256':'cal','full_round1_report_sha256':'f',
                'thresholds_rad':thresholds,'models':{f'{m}/{s}':r['hash'] for (m,s),r in models.items()},'inputs':identities}
            write_json(root/'manifest.json',manifest)
            rows=[dict(motion=m,seed=s,condition=c,steps=3,expert_calls=2,labels=2,success=False,
                       selection_ok=True,reported_ls_warnings=0) for m,s,c in pilot_jobs(plan)]
            report={'schema':'g1.coursework.selective_pilot_report.v1','manifest_sha256':sha256(root/'manifest.json'),
                    'role':'train','beta':0,'ls_iterations':60,'calibration_report_sha256':'cal','thresholds_rad':thresholds,
                    **summarize(rows),'episodes_detail':rows}
            write_json(root/'report.json',report)
            args=(root,plan,models,identities,config,'c','t','f','cal',thresholds)
            index,_=checked_pilot(*args)
            self.assertEqual(len(index),12)
            with self.assertRaisesRegex(ValueError,'manifest mismatch'):
                checked_pilot(*args[:-1],{'karate':.2,'dance':.2})
            (root/'report.json').unlink(); write_json(root/'report.json',{**report,'expert_calls':999})
            with self.assertRaisesRegex(ValueError,'totals mismatch'):
                checked_pilot(*args)

    def test_sparse_training_uses_same_base_and_update_budget(self):
        fixture=test_finetuning.FinetuningTests('test_concat_keeps_original_data_and_expert_targets')
        self.addCleanup(fixture.doCleanups); fixture.setUp()
        parent=fixture.parent; model={'path':parent,'hash':sha256(parent)}
        cfg=RoundConfig(seed=10101,updates=2,batch_size=2,report_every=1)
        selected=(fixture.added[0][:1],fixture.added[1][:1])
        additions=nonempty_pairs([(fixture.added[0][:0],fixture.added[1][:0]),selected])
        a=train_branch(fixture.root/'selective',METHOD,model,fixture.train,fixture.val,additions,cfg,{'expert_calls':1})
        b=train_branch(fixture.root/'full','dagger_full',model,fixture.train,fixture.val,[fixture.added],cfg,{})
        self.assertEqual(a['new_samples'],1)
        self.assertEqual(a['updates'],b['updates'])
        self.assertEqual(a['sample_draws'],b['sample_draws'])
        self.assertEqual(a['parent_sha256'],b['parent_sha256'])
        self.assertEqual(a['initial']['validation_mse'],b['initial']['validation_mse'])
        meta=torch.load(a['checkpoint'],weights_only=True)['metadata']
        self.assertEqual(meta['method'],METHOD)
        self.assertEqual(meta['expert_calls'],1)
        self.assertEqual(meta['round'],1)
        self.assertEqual(sha256(parent),model['hash'])


if __name__=='__main__':
    unittest.main()
