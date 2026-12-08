"""Random query budget, replay, and independent cumulative training."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from dataclasses import replace

import numpy as np
import torch
from scripts.collect_bc import sha256, write_json
from scripts.collect_random_episode import load_random_labels, read_selection
from scripts.run_random_round import make_plan, group_stats, selection_seed, train_random
from src.dagger import label_paths
from src.environment import ACTION_DIM, OBS_DIM
from src.random_dagger import random_indices, check_indices, collect_random_episode
from src.rollout import run_rollout, save_rollout
from src.dataset import build_expert_dataset, normalization_stats
from src.policies import BCPolicy
from src.training import checkpoint_for, evaluate_mse
from src.finetuning import RoundConfig
from test_rollout import FakeSession


def student(obs):
    return torch.full((1,ACTION_DIM),-.5)


def reference(rollout):
    return {k:getattr(rollout,k) for k in ('observations','actions','q_ref','q_actual','frame_idx','done_after_action')}


class RandomDaggerTests(unittest.TestCase):
    def test_exact_uniform_sample_reproducible(self):
        lengths=[3,9,5]; seed=12345
        result=random_indices(lengths,8,seed)
        flat=np.concatenate([x+a for x,a in zip(result,[0,3,12])])
        independent=np.sort(np.random.Generator(np.random.PCG64(seed)).choice(17,8,replace=False))
        np.testing.assert_array_equal(flat,independent)
        self.assertEqual(len(np.unique(flat)),8)
        self.assertTrue(all(np.array_equal(a,b) for a,b in zip(result,random_indices(lengths,8,seed))))
        self.assertNotEqual(selection_seed(1,'karate',101),selection_seed(2,'karate',101))

    def test_shortfall_and_zero_budget(self):
        all_rows=random_indices([2,3],20,42)
        np.testing.assert_array_equal(all_rows[0],[0,1]); np.testing.assert_array_equal(all_rows[1],[0,1,2])
        self.assertEqual(sum(map(len,random_indices([2,3],0,42))),0)
        rows=[{'steps':2,'expert_calls':2,'labels':2,'success':False,'noninterference_ok':True,'reported_ls_warnings':0}]
        stats=group_stats(rows,3)
        self.assertEqual(stats['budget_shortfall'],1); self.assertFalse(stats['budget_matched'])
        with self.assertRaises(ValueError): group_stats(rows,1)

    def test_bad_indices(self):
        for idx in ([-1],[3],[1,1],[2,1],np.array([2,1],dtype=np.uint64),[.5]):
            with self.assertRaises(ValueError): check_indices(idx,3)
        with self.assertRaises(ValueError): random_indices([0],1,1)

    def test_calls_only_on_selected_rows_last_failure(self):
        def session(): return FakeSession(done_step=3,terms=('ee_body_pos',))
        base=run_rollout(session(),student); seen=[]
        def teacher(obs):
            seen.append(float(obs['actor'][0,0])); return torch.ones((1,ACTION_DIM))*2+obs['actor'][:,:1]
        ep,labels=collect_random_episode(session(),student,teacher,np.array([0,2]),reference(base),seed=42,offsets={})
        self.assertEqual(seen,[0,2]); np.testing.assert_array_equal(labels[:,0],[2,4]); self.assertEqual(ep.stop_reason,'failure')
        np.testing.assert_array_equal(ep.actions,base.actions)

    def test_replay_rejects_mismatch_before_query_and_zero_calls(self):
        base=run_rollout(FakeSession(),student); ref=reference(base)
        def forbidden(obs): raise AssertionError('Unexpected expert call')
        _,labels=collect_random_episode(FakeSession(),student,forbidden,np.array([],dtype=int),ref,seed=42,offsets={})
        self.assertEqual(labels.shape,(0,ACTION_DIM))
        ref={**ref,'observations':ref['observations']+1}
        with self.assertRaisesRegex(RuntimeError,'diverged before expert'):
            collect_random_episode(FakeSession(),student,forbidden,np.array([0]),ref,seed=42,offsets={})

    def test_saved_plan_sparse_labels_and_corruption(self):
        base=run_rollout(FakeSession(),student)
        with TemporaryDirectory() as d:
            root=Path(d); a=root/'base.npz'; b=root/'replay.npz'; qp=root/'plan.json'
            save_rollout(base,a); plan=make_plan(1,'karate',101,{'hash':'a'*64},2,[('train_00',a,base.steps)])
            write_json(qp,plan); idx,_,_=read_selection(qp,'train_00',a)
            ep,labels=collect_random_episode(FakeSession(),student,lambda obs: torch.ones((1,ACTION_DIM)),idx,reference(base),seed=42,offsets={})
            prov={'policy':'student','purpose':'dagger_random','beta':0,'expert_sha256':'b'*64,'condition_id':'train_00',
                'query_plan_sha256':sha256(qp),'baseline_sha256':sha256(a)}
            save_rollout(ep,b,provenance=prov); lp,lm=label_paths(b)
            np.savez_compressed(lp,row_idx=idx,frame_idx=ep.frame_idx[idx],observations=ep.observations[idx],expert_actions=labels)
            meta={'schema':'g1.coursework.random_labels.v1','beta':0,'expert_calls':len(idx),'labels':len(idx),'visited_states':ep.steps,
                'rollout_sha256':sha256(b),'rollout_summary_sha256':sha256(b.with_suffix('.json')),'labels_sha256':sha256(lp),
                'query_plan_sha256':sha256(qp),'baseline_sha256':sha256(a),'expert_sha256':'b'*64}
            write_json(lm,meta); _,x,y,_=load_random_labels(b,a,qp,'train_00')
            np.testing.assert_array_equal(x,ep.observations[idx]); np.testing.assert_array_equal(y,labels)
            np.savez_compressed(lp,row_idx=idx,frame_idx=ep.frame_idx[idx],observations=x+1,expert_actions=y)
            meta['labels_sha256']=sha256(lp); lm.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'alignment'): load_random_labels(b,a,qp,'train_00')

    def test_train_both_rounds_cumulative(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as d:
            root=Path(d)
            def dataset(role,offset,shift):
                path=root/f'{role}.npz'; ep=run_rollout(FakeSession(),student,offsets=offset)
                ep=replace(ep,observations=ep.observations+shift)
                save_rollout(ep,path,provenance={'policy':'expert','motion_sha256':'a'*64,'checkpoint_sha256':'b'*64,'device':'cpu','torch_version':'test'})
                return build_expert_dataset([path],role=role)
            train=dataset('train',{},0); val=dataset('validation',{'left_knee':.03},.01)
            mean,std=normalization_stats(train); policy=BCPolicy(mean,std,hidden_dims=(8,)); p=root/'initial.pt'; torch.save(checkpoint_for(policy,{}),p)
            cfg=RoundConfig(seed=1,updates=4,batch_size=2,report_every=2)
            mse=evaluate_mse(policy,torch.as_tensor(val.observations),torch.as_tensor(val.expert_actions),2)
            model={'path':p,'hash':sha256(p),'validation_mse':mse}; pairs=[(train.observations+.2,train.expert_actions+1)]
            r1=train_random(root/'r1',model,train,val,[],pairs,cfg,1,{})
            parent={'path':Path(r1['checkpoint']),'hash':r1['checkpoint_sha256'],'validation_mse':r1['restored_validation_mse'],'expert_calls':3}
            r2=train_random(root/'r2',parent,train,val,pairs,pairs,cfg,2,{})
            self.assertEqual(r1['new_samples'],3); self.assertEqual(r2['new_samples'],6); self.assertEqual(r1['updates'],r2['updates'])
            meta=torch.load(r2['checkpoint'],weights_only=True)['metadata']
            self.assertEqual(meta['round'],2); self.assertEqual(meta['parent_sha256'],parent['hash']); self.assertEqual(meta['expert_calls'],6)
            self.assertEqual(meta['mean'],mean.tolist()); self.assertEqual(sha256(p),model['hash'])

if __name__=='__main__': unittest.main()
