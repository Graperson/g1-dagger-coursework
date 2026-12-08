"""Sparse querying, real call counts, and row alignment on a synthetic environment."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from scripts.run_dagger_pilot import pilot_jobs
from scripts.run_selective_pilot import compare_selection, summarize
from src.conditions import load_conditions
from src.dagger import _hash, label_paths
from src.environment import ACTION_DIM, OBS_DIM
from src.metrics import load_episode
from src.policies import ExpertPolicy
from src.rollout import run_rollout, save_rollout
from src.selective_dagger import collect_selective_episode, save_selective_episode, load_selective_labels
from test_rollout import FakeSession


class VaryingSession(FakeSession):
    """Three sampled states with errors 1, 0, and 2 rad."""
    def step(self, action):
        obs = super().step(action)
        if self.calls == 1:
            self.robot.data.joint_pos.copy_(self.motion.joint_pos)
        elif self.calls == 2:
            self.robot.data.joint_pos.copy_(self.motion.joint_pos + 2)
        return obs


def student(obs):
    return torch.full((1,ACTION_DIM),-.5)


def expert(obs):
    return torch.full((1,ACTION_DIM),2.5) + obs['actor'][:,:1]


def provenance(tau):
    return {'policy':'student','purpose':'dagger_selective','beta':0,
            'expert_sha256':'b'*64,'calibration_report_sha256':'c'*64,'threshold_rad':tau}


def collect(tau, session=None, teacher=expert):
    return collect_selective_episode(session or VaryingSession(),student,teacher,
                                     threshold_rad=tau,seed=42,offsets={})


class SelectiveDaggerTests(unittest.TestCase):
    def test_only_selected_calls_and_no_steering(self):
        seen=[]
        def teacher(obs):
            seen.append(float(obs['actor'][0,0]))
            return expert(obs)
        rollout,indices,labels = collect(.5,teacher=ExpertPolicy(teacher,None))
        self.assertEqual(seen,[0.,2.])
        np.testing.assert_array_equal(indices,[0,2])
        np.testing.assert_array_equal(labels[:,0],[2.5,4.5])
        np.testing.assert_array_equal(rollout.actions,np.full((3,ACTION_DIM),-.5))
        np.testing.assert_array_equal(rollout.observations[:,0],[0,1,2])

    def test_strict_boundary_and_last_failure_label(self):
        rollout,indices,labels = collect(1.,VaryingSession(done_step=3,terms=('ee_body_pos',)))
        self.assertEqual(rollout.stop_reason,'failure')
        np.testing.assert_array_equal(indices,[2])
        np.testing.assert_array_equal(labels[:,0],[4.5])
        self.assertEqual(rollout.steps,3)

    def test_zero_queries_does_not_call_teacher(self):
        def forbidden(obs):
            raise AssertionError('Expert called for an unselected state')
        rollout,indices,labels=collect(2.,teacher=forbidden)
        self.assertTrue(rollout.success)
        self.assertEqual(indices.shape,(0,))
        self.assertEqual(labels.shape,(0,ACTION_DIM))
        with TemporaryDirectory() as d:
            path=Path(d)/'run.npz'
            save_selective_episode(rollout,indices,labels,path,provenance(2.))
            ep,obs,targets,meta=load_selective_labels(path)
            self.assertEqual(obs.shape,(0,OBS_DIM))
            self.assertEqual(targets.shape,(0,ACTION_DIM))
            self.assertEqual(meta['expert_calls'],0)

    def test_sparse_file_roundtrip(self):
        rollout,indices,labels=collect(.5)
        with TemporaryDirectory() as d:
            path=Path(d)/'run.npz'
            save_selective_episode(rollout,indices,labels,path,provenance(.5))
            ep,obs,targets,meta=load_selective_labels(path)
            np.testing.assert_array_equal(obs,rollout.observations[indices])
            np.testing.assert_array_equal(targets,labels)
            self.assertEqual(meta['expert_calls'],2)
            with self.assertRaises(FileExistsError):
                save_selective_episode(rollout,indices,labels,path,provenance(.5))

    def test_reject_wrong_mask_even_after_rehash(self):
        rollout,indices,labels=collect(.5)
        with TemporaryDirectory() as d:
            path=Path(d)/'run.npz'
            save_selective_episode(rollout,indices,labels,path,provenance(.5))
            lp,lm=label_paths(path)
            bad=np.array([0,1])
            np.savez_compressed(lp,row_idx=bad,frame_idx=rollout.frame_idx[bad],
                                observations=rollout.observations[bad],expert_actions=labels)
            meta=json.loads(lm.read_text()); meta['labels_sha256']=_hash(lp); lm.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'query mask'):
                load_selective_labels(path)

    def test_reject_misaligned_observations(self):
        rollout,indices,labels=collect(.5)
        with TemporaryDirectory() as d:
            path=Path(d)/'run.npz'
            save_selective_episode(rollout,indices,labels,path,provenance(.5))
            lp,lm=label_paths(path)
            np.savez_compressed(lp,row_idx=indices,frame_idx=rollout.frame_idx[indices],
                                observations=rollout.observations[indices]+1,expert_actions=labels)
            meta=json.loads(lm.read_text()); meta['labels_sha256']=_hash(lp); lm.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'misaligned'):
                load_selective_labels(path)

    def test_paired_trajectory_and_call_count(self):
        baseline=run_rollout(VaryingSession(),student)
        selected,indices,labels=collect(.5)
        with TemporaryDirectory() as d:
            a,b=Path(d)/'a.npz',Path(d)/'b.npz'
            save_rollout(baseline,a)
            save_selective_episode(selected,indices,labels,b,provenance(.5))
            x,y=load_episode(a),load_episode(b)
            cmp=compare_selection(x,y,a,b,.5,2)
            self.assertTrue(cmp['selection_ok'])
            self.assertFalse(compare_selection(x,y,a,b,.5,3)['selection_ok'])

    def test_schedule_and_pooled_accounting(self):
        plan=load_conditions(Path('configs/initial_conditions_v1.json'))
        jobs=list(pilot_jobs(plan))
        self.assertEqual(len(jobs),12)
        self.assertEqual({c['id'] for _,_,c in jobs},{'train_00','train_12'})
        rows=[{'steps':3,'expert_calls':2,'labels':2,'success':False,'selection_ok':True,'reported_ls_warnings':0},
              {'steps':7,'expert_calls':0,'labels':0,'success':True,'selection_ok':True,'reported_ls_warnings':0}]
        result=summarize(rows)
        self.assertEqual(result['expert_calls'],2)
        self.assertEqual(result['skipped_queries'],8)
        self.assertAlmostEqual(result['query_fraction'],.2)
        self.assertEqual(result['zero_label_episodes'],1)


if __name__=='__main__':
    unittest.main()
