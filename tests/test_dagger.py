"""Check full labeling and non-interference without an installed MJLab runtime."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from scripts.run_dagger_pilot import compare_noninterference, pilot_jobs
from src.conditions import load_conditions
from src.dagger import collect_full_episode, label_paths, load_full_labels, save_full_episode
from src.environment import ACTION_DIM
from src.metrics import load_episode
from src.policies import ExpertPolicy
from src.rollout import run_rollout, save_rollout
from test_rollout import FakeSession


def student(obs):
    return torch.full((1, ACTION_DIM), -0.5)


def teacher(obs):
    return torch.full((1, ACTION_DIM), 2.5) + obs['actor'][:, :1]


PROVENANCE = {'policy':'student','purpose':'dagger_full','beta':0,'expert_sha256':'b'*64}


class DaggerTests(unittest.TestCase):
    def test_query_every_state_execute_only_learner(self):
        seen = []
        def query(obs):
            seen.append(float(obs['actor'][0,0]))
            return teacher(obs)
        session = FakeSession(done_step=2, terms=('ee_body_pos',))
        rollout, labels = collect_full_episode(session, student, ExpertPolicy(query,None), seed=42, offsets={})
        self.assertEqual(seen, [0., 1.])
        self.assertEqual((session.calls, session.resets), (2,1))
        self.assertEqual(rollout.stop_reason,'failure')
        np.testing.assert_array_equal(rollout.actions, np.full((2,ACTION_DIM), -.5))
        np.testing.assert_array_equal(labels[:,0],[2.5,3.5])
        np.testing.assert_array_equal(rollout.observations[:,0],[0.,1.])

    def test_full_completion_and_no_wrap(self):
        rollout, labels = collect_full_episode(FakeSession(), student, teacher, seed=42, offsets={})
        self.assertTrue(rollout.success)
        self.assertEqual(labels.shape,(3,ACTION_DIM))
        np.testing.assert_array_equal(labels[:,0],[2.5,3.5,4.5])

    def test_invalid_expert_action_does_not_step(self):
        session = FakeSession()
        with self.assertRaises(ValueError):
            collect_full_episode(session, student, lambda obs: torch.full((1,ACTION_DIM),float('nan')),seed=42,offsets={})
        self.assertEqual(session.calls,0)

    def test_mutated_observation_rejected(self):
        def mutating(obs):
            obs['actor'].add_(1.)
            return teacher(obs)
        session=FakeSession()
        with self.assertRaisesRegex(RuntimeError,'Expert mutated'):
            collect_full_episode(session,student,mutating,seed=42,offsets={})
        self.assertEqual(session.calls,0)

    def test_save_roundtrip_and_no_overwrite(self):
        rollout, labels = collect_full_episode(FakeSession(),student,teacher,seed=42,offsets={})
        with TemporaryDirectory() as directory:
            path=Path(directory)/'labeled.npz'
            save_full_episode(rollout,labels,path,PROVENANCE)
            ep,x,y,meta=load_full_labels(path)
            self.assertEqual(meta['expert_calls'],ep.steps)
            np.testing.assert_array_equal(x,rollout.observations)
            np.testing.assert_array_equal(y,labels)
            with self.assertRaises(FileExistsError):
                save_full_episode(rollout,labels,path,PROVENANCE)

    def test_label_tampering_rejected(self):
        rollout, labels = collect_full_episode(FakeSession(),student,teacher,seed=42,offsets={})
        with TemporaryDirectory() as directory:
            path=Path(directory)/'labeled.npz'
            save_full_episode(rollout,labels,path,PROVENANCE)
            lp,lm=label_paths(path)
            # Even if the hash is recomputed, a shifted observation is rejected.
            import hashlib
            np.savez_compressed(lp,frame_idx=rollout.frame_idx,observations=rollout.observations+1.,expert_actions=labels)
            meta=json.loads(lm.read_text()); meta['labels_sha256']=hashlib.sha256(lp.read_bytes()).hexdigest()
            lm.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'misaligned'):
                load_full_labels(path)

    def test_pair_gate_checks_commands_even_with_same_duration(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            base=root/'base.npz'; labeled=root/'labeled.npz'; different=root/'different.npz'
            save_rollout(run_rollout(FakeSession(),student),base)
            r,y=collect_full_episode(FakeSession(),student,teacher,seed=42,offsets={})
            save_full_episode(r,y,labeled,PROVENANCE)
            save_rollout(run_rollout(FakeSession(),teacher),different)
            self.assertTrue(compare_noninterference(load_episode(base),load_episode(labeled),base,labeled)['noninterference_ok'])
            self.assertFalse(compare_noninterference(load_episode(base),load_episode(different),base,different)['noninterference_ok'])

    def test_pilot_is_train_only(self):
        plan=load_conditions(Path('configs/initial_conditions_v1.json'))
        jobs=list(pilot_jobs(plan))
        self.assertEqual(len(jobs),12)
        self.assertEqual({c['id'] for _,_,c in jobs},{'train_00','train_12'})
        self.assertEqual(len({(m,s,c['id']) for m,s,c in jobs}),12)


if __name__=='__main__':
    unittest.main()
