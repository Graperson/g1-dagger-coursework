"""Replay a verified train episode, calling the expert only on random planned rows."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scripts.collect_bc import SOLVER_LIMIT, input_paths, sha256, validate_episode, write_json
from scripts.run_solver_pilot import MOTIONS
from src.conditions import load_conditions
from src.dagger import label_paths
from src.environment import EnvironmentConfig, open_environment, verify_ls_iterations, ACTION_DIM, OBS_DIM
from src.policies import load_bc_policy, load_expert_policy
from src.random_dagger import check_indices, collect_random_episode
from src.rollout import save_rollout
from src.metrics import load_episode


def read_selection(plan_path, condition, baseline):
    plan=json.loads(plan_path.read_text(encoding='utf-8'))
    if plan['schema']!='g1.coursework.random_query_plan.v1' or plan['role']!='train':
        raise ValueError('Invalid random query plan')
    rows=[r for r in plan['episodes'] if r['condition_id']==condition]
    if len(rows)!=1:
        raise ValueError('Missing or duplicate planned episode')
    row=rows[0]
    if row['baseline_sha256']!=sha256(baseline) or row['baseline_summary_sha256']!=sha256(baseline.with_suffix('.json')):
        raise ValueError('Planned baseline changed')
    ep=load_episode(baseline)
    if ep.steps!=row['steps']:
        raise ValueError('Planned length mismatch')
    if not isinstance(row['indices'],list) or any(type(i) is not int for i in row['indices']):
        raise ValueError('Expected integer query indices')
    return check_indices(np.asarray(row['indices'],dtype=np.int64),ep.steps),row,plan


def load_random_labels(path,baseline,plan_path,condition):
    """Check all hashes, planned sparse indices and exact alignment on the replay."""
    ep=load_episode(path); lp,lm=label_paths(path)
    meta=json.loads(lm.read_text(encoding='utf-8')); p=ep.metadata['provenance']
    indices,row,_=read_selection(plan_path,condition,baseline)
    expected={'schema':'g1.coursework.random_labels.v1','beta':0,'expert_calls':len(indices),
        'labels':len(indices),'visited_states':ep.steps,'rollout_sha256':sha256(path),
        'rollout_summary_sha256':sha256(path.with_suffix('.json')),'labels_sha256':sha256(lp),
        'query_plan_sha256':sha256(plan_path),'baseline_sha256':row['baseline_sha256'],
        'expert_sha256':p['expert_sha256']}
    if (meta!=expected or p.get('purpose')!='dagger_random' or p.get('policy')!='student'
            or p.get('beta')!=0 or p.get('query_plan_sha256')!=expected['query_plan_sha256']
            or p.get('baseline_sha256')!=row['baseline_sha256'] or p.get('condition_id')!=condition):
        raise ValueError('Invalid random label provenance')
    with np.load(path,allow_pickle=False) as raw,np.load(lp,allow_pickle=False) as labels:
        x,y=labels['observations'],labels['expert_actions']
        if (not np.array_equal(labels['row_idx'],indices) or labels['row_idx'].dtype.kind not in 'iu'
            or not np.array_equal(labels['frame_idx'],raw['frame_idx'][indices])
            or not np.array_equal(x,raw['observations'][indices]) or x.shape!=(len(indices),OBS_DIM)
            or y.shape!=(len(indices),ACTION_DIM) or y.dtype.kind!='f' or not np.isfinite(y).all()):
            raise ValueError('Random label alignment mismatch')
    return ep,x,y,meta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for f in ('config','student','baseline','query-plan','output'):
        p.add_argument('--'+f,type=Path,required=True)
    p.add_argument('--motion',choices=tuple(MOTIONS),required=True)
    p.add_argument('--condition',required=True)
    a=p.parse_args(); plan=load_conditions(a.config)
    starts={c['id']:c for c in plan['splits']['train']}
    if a.condition not in starts:
        p.error('Only train starts may be labeled')
    if a.output.suffix!='.npz' or any(f.exists() for f in (a.output,a.output.with_suffix('.json'),*label_paths(a.output))):
        p.error('Use a new output path')
    condition=starts[a.condition]; motion,expert=input_paths(MOTIONS[a.motion]); torch.set_num_threads(4)
    identity={'motion_sha256':sha256(motion),'checkpoint_sha256':sha256(a.student),'device':'cpu',
              'torch_version':str(torch.__version__),'policy':'student'}
    base=validate_episode(a.baseline,condition,identity,SOLVER_LIMIT)
    idx,row,selection=read_selection(a.query_plan,a.condition,a.baseline)
    if selection['motion']!=a.motion or selection['parent_sha256']!=identity['checkpoint_sha256']:
        raise ValueError('Random query plan belongs to another learner')
    prov={**identity,'motion':str(motion),'checkpoint':str(a.student),'expert_checkpoint':str(expert),
          'expert_sha256':sha256(expert),'purpose':'dagger_random','beta':0,'condition_id':a.condition,
          'config_sha256':sha256(a.config),'query_plan_sha256':sha256(a.query_plan),'baseline_sha256':row['baseline_sha256']}
    with np.load(a.baseline,allow_pickle=False) as data:
        reference={k:data[k] for k in ('observations','actions','q_ref','q_actual','frame_idx','done_after_action')}
    with open_environment(EnvironmentConfig(motion,condition['seed'],'cpu',SOLVER_LIMIT)) as session:
        prov['ls_iterations']=verify_ls_iterations(session.raw.sim,SOLVER_LIMIT)
        student=load_bc_policy(a.student,'cpu'); teacher=load_expert_policy(session,expert)
        rollout,labels=collect_random_episode(session,student,teacher,idx,reference,seed=condition['seed'],offsets=condition['offsets_rad'])
    if (rollout.stop_reason!=base.metadata['stop_reason'] or set(rollout.fired_terms)!=set(base.metadata['fired_terms'])):
        raise RuntimeError('Replay termination mismatch')
    save_rollout(rollout,a.output,provenance=prov)
    lp,lm=label_paths(a.output)
    np.savez_compressed(lp,row_idx=idx,frame_idx=rollout.frame_idx[idx],observations=rollout.observations[idx],expert_actions=labels)
    meta={'schema':'g1.coursework.random_labels.v1','beta':0,'expert_calls':len(idx),'labels':len(idx),
          'visited_states':rollout.steps,'rollout_sha256':sha256(a.output),'rollout_summary_sha256':sha256(a.output.with_suffix('.json')),
          'labels_sha256':sha256(lp),'query_plan_sha256':sha256(a.query_plan),'baseline_sha256':row['baseline_sha256'],
          'expert_sha256':prov['expert_sha256']}
    write_json(lm,meta); load_random_labels(a.output,a.baseline,a.query_plan,a.condition)
    print('RANDOM_EPISODE_RESULT '+json.dumps(meta,allow_nan=False),flush=True)
    print('RANDOM_EPISODE_OK',flush=True)

if __name__=='__main__': main()
