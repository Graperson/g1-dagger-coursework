"""Random DAgger ablation: same label budget per model and round as Selective.

Round 1 replays the already verified initial-BC train trajectories. Round 2
records its own learner trajectories without expert calls, then replays them.
The random draw is uniform over visited rows, not over joint errors.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from scripts.collect_bc import SOLVER_LIMIT, WARNING, input_identity, sha256, validate_episode, write_json
from scripts.collect_random_episode import load_random_labels
from scripts.evaluate_bc import checked_models, run_student
from scripts.evaluate_dagger_round import index_exact, read_json, require
from scripts.run_dagger_pilot import ATOL, compare_noninterference
from scripts.run_dagger_round import round_config, round_jobs, train_branch
from scripts.run_dagger_round2 import second_config
from scripts.run_selective_pilot import checked_calibration
from scripts.run_selective_round import relative_path, nonempty_pairs, require_saved_episode, job_key
from scripts.run_selective_round2 import checked_round1, collect_current
from scripts.run_solver_pilot import MOTIONS
from scripts.train_bc import load_collection
from src.dagger import label_paths
from src.metrics import episode_metrics
from src.policies import load_bc_policy
from src.random_dagger import random_indices
from src.training import evaluate_mse
from src.finetuning import fit_round
import time

METHOD='dagger_random'


def selection_seed(round_number,motion,seed):
    # Independent deterministic PRNG streams, unrelated to minibatch seeds.
    return 20261207 + 100000*round_number + 1000*list(MOTIONS).index(motion) + seed


def make_plan(round_number,motion,seed,parent,budget,baselines):
    """baselines: ordered list (condition_id, path, steps) for one model."""
    lengths=[n for _,_,n in baselines]
    rng_seed=selection_seed(round_number,motion,seed)
    indices=random_indices(lengths,budget,rng_seed)
    n=sum(lengths); actual=min(n,budget)
    return {'schema':'g1.coursework.random_query_plan.v1','role':'train','round':round_number,
        'motion':motion,'seed':seed,'parent_sha256':parent['hash'],'selection_seed':rng_seed,
        'requested_budget':budget,'visited_states':n,'planned_queries':actual,'budget_shortfall':budget-actual,
        'episodes':[{'condition_id':c,'baseline':str(p),'steps':k,'baseline_sha256':sha256(p),
            'baseline_summary_sha256':sha256(p.with_suffix('.json')),'indices':i.tolist()}
            for (c,p,k),i in zip(baselines,indices)]}


def collect_one(path,baseline,query_plan,model,motion,seed,condition,config,identity,*,existing_only=False):
    """Fresh process for replay; never query when checking historical records."""
    base=validate_episode(baseline,condition,{**identity,'policy':'student','checkpoint_sha256':model['hash']},SOLVER_LIMIT)
    log=path.with_suffix('.log'); files=(path,path.with_suffix('.json'),*label_paths(path),log)
    if existing_only or any(p.exists() for p in files):
        require(all(p.is_file() for p in files) and 'RANDOM_EPISODE_OK' in log.read_text(encoding='utf-8',errors='replace').splitlines(),
            f'Incomplete random episode: {path}; preserve files before retry')
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,'-m','scripts.collect_random_episode','--config',str(config),'--motion',motion,
            '--condition',condition['id'],'--student',str(model['path']),'--baseline',str(baseline),
            '--query-plan',str(query_plan),'--output',str(path)]
        with log.open('x',encoding='utf-8') as stream:
            subprocess.run(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONUNBUFFERED':'1'},
                           stdout=stream,stderr=subprocess.STDOUT,check=True)
    ep,x,y,meta=load_random_labels(path,baseline,query_plan,condition['id'])
    validate_episode(path,condition,{**identity,'policy':'student','checkpoint_sha256':model['hash'],
        'expert_sha256':identity['checkpoint_sha256'],'purpose':'dagger_random','beta':0,
        'condition_id':condition['id'],'config_sha256':sha256(config),'query_plan_sha256':sha256(query_plan),
        'baseline_sha256':sha256(baseline)},SOLVER_LIMIT)
    comparison=compare_noninterference(base,ep,baseline,path)
    warnings=log.read_text(encoding='utf-8',errors='replace').lower().count(WARNING)
    require(comparison['noninterference_ok'] and warnings==0, f'Random replay requires review: {path}')
    metrics=episode_metrics(ep)
    row={'motion':motion,'seed':seed,'condition':condition,'rollout':str(path),'baseline':str(baseline),
        'query_plan':str(query_plan),'expert_calls':len(x),'labels':len(y),'rollout_sha256':meta['rollout_sha256'],
        'rollout_summary_sha256':meta['rollout_summary_sha256'],'label_sha256':meta['labels_sha256'],
        'query_plan_sha256':meta['query_plan_sha256'],'baseline_sha256':meta['baseline_sha256'],
        'reported_ls_warnings':warnings,**comparison,
        **{k:metrics[k] for k in ('steps','duration_s','success','stop_reason','rmse_rad')}}
    return row,(x,y)


def group_stats(rows,budget):
    n=sum(r['steps'] for r in rows); calls=sum(r['expert_calls'] for r in rows)
    require(n>0 and calls==min(budget,n) and sum(r['labels'] for r in rows)==calls,'Random query budget mismatch')
    return {'episodes':len(rows),'visited_states':n,'expert_calls':calls,'labels':calls,
        'requested_budget':budget,'budget_shortfall':budget-calls,'budget_matched':calls==budget,
        'query_fraction':calls/n,'zero_label_episodes':sum(r['labels']==0 for r in rows),
        'successes':sum(r['success'] for r in rows),'all_replays_ok':all(r['noninterference_ok'] for r in rows),
        'reported_ls_warnings':sum(r['reported_ls_warnings'] for r in rows)}


def check_selective_r2(root,previous_root,parents,plan,config,identities,thresholds,calibration,cal_hash):
    """Recover the actual round-two budgets from verified sparse episode files."""
    mp,lp,rp=(root/n for n in ('manifest.json','collection.json','report.json'))
    manifest,ledger,report=map(read_json,(mp,lp,rp)); mh,lh=sha256(mp),sha256(lp)
    prior_hash=sha256(previous_root/'report.json')
    expected={'schema':'g1.coursework.selective_round2.v1','round':2,'role':'train','beta':0,
        'ls_iterations':SOLVER_LIMIT,'config_sha256':sha256(config),'round1_report_sha256':prior_hash,
        'round1_collection_sha256':sha256(previous_root/'collection.json'),'calibration_report_sha256':cal_hash,
        'thresholds_rad':thresholds,'inputs':identities,'method':'dagger_selective',
        'parents':{f'{m}/{s}':r['hash'] for (m,s),r in parents.items()}}
    require(all(manifest.get(k)==v for k,v in expected.items()),'Selective round-two manifest mismatch')
    require(ledger.get('schema')=='g1.coursework.selective_round2_collection.v1' and ledger.get('manifest_sha256')==mh,
        'Selective round-two ledger mismatch')
    expected={'schema':'g1.coursework.selective_round2_report.v1','manifest_sha256':mh,'collection_ledger_sha256':lh,
        'role':'train','beta':0,'ls_iterations':SOLVER_LIMIT,'round1_report_sha256':prior_hash,
        'thresholds_rad':thresholds,'calibration_report_sha256':cal_hash,'all_selection_ok':True,'reported_ls_warnings':0}
    require(all(report.get(k)==v for k,v in expected.items()),'Selective round-two report mismatch')
    jobs=list(round_jobs(plan)); indexed=index_exact(ledger['episodes'],job_key,{(m,s,c['id']) for m,s,c in jobs})
    budgets={key:0 for key in parents}; visited={key:0 for key in parents}
    for m,s,c in jobs:
        path=root/relative_path(m,s,c); require_saved_episode(path)
        row,pair=collect_current(path,parents[m,s],m,s,c,config,identities[m],thresholds[m],calibration/'report.json')
        require(row==indexed[m,s,c['id']], 'Selective round-two saved row mismatch')
        budgets[m,s]+=len(pair[0]); visited[m,s]+=row['steps']
    models=index_exact(report['models'],lambda r:(r['motion'],r['seed']),parents)
    for key,n in budgets.items():
        r=models[key]
        require(r['expert_calls']==r['round2_expert_calls']==r['labels']==n and r['visited_states']==visited[key]
            and r['round1_expert_calls']==parents[key]['expert_calls'] and r['cumulative_expert_calls']==n+parents[key]['expert_calls'],
            'Selective round-two model count mismatch')
    require(sum(budgets.values())==report['round2_expert_calls']==report['expert_calls']==report['labels']
        and sum(visited.values())==report['visited_states'] and report['round1_expert_calls']+sum(budgets.values())==report['cumulative_expert_calls'],
        'Selective round-two total count mismatch')
    return budgets,sha256(rp)


def verify_random_r1(root,plan,initial,datasets,budgets,full1,config,identities,selective_hash):
    """Reload the first random branch, without rerunning any historical queries."""
    mp,lp,rp=(root/n for n in ('manifest.json','collection.json','report.json'))
    manifest,ledger,report=map(read_json,(mp,lp,rp)); mh,lh=sha256(mp),sha256(lp)
    expected={'schema':'g1.coursework.random_round.v1','round':1,'role':'train','beta':0,'ls_iterations':SOLVER_LIMIT,
        'config_sha256':sha256(config),'selective_budget_report_sha256':selective_hash,
        'full_round1_report_sha256':sha256(full1/'report.json'),'inputs':identities,
        'parents':{f'{m}/{s}':r['hash'] for (m,s),r in initial.items()},
        'budgets':{f'{m}/{s}':n for (m,s),n in budgets.items()}}
    require(all(manifest.get(k)==v for k,v in expected.items()),'Random round-one manifest mismatch')
    require(all(sha256(Path(p))==h for p,h in manifest['code_sha256'].items()),'Random round-one code changed')
    require(ledger.get('schema')=='g1.coursework.random_collection.v1' and ledger.get('manifest_sha256')==mh,
        'Random round-one ledger mismatch')
    require(report.get('schema')=='g1.coursework.random_round_report.v1' and report.get('round')==1
        and report.get('manifest_sha256')==mh and report.get('collection_ledger_sha256')==lh,'Random round-one report mismatch')
    jobs=list(round_jobs(plan)); indexed=index_exact(ledger['episodes'],job_key,{(m,s,c['id']) for m,s,c in jobs})
    models=index_exact(report['models'],lambda r:(r['motion'],r['seed']),initial)
    parents={}; previous={}
    for (m,s),parent in initial.items():
        rows=[]; pairs=[]; bases=[]; conditions=plan['splits']['train']
        for c in conditions:
            base=full1/relative_path(m,s,c)
            ep=validate_episode(base,c,{**identities[m],'policy':'student','checkpoint_sha256':parent['hash']},SOLVER_LIMIT)
            bases.append((c['id'],base,ep.steps))
        query=root/'query_plans'/m/f'seed_{s}.json'
        require(read_json(query)==make_plan(1,m,s,parent,budgets[m,s],bases),'Historical random query plan mismatch')
        for c,(_,base,_) in zip(conditions,bases):
            row,pair=collect_one(root/relative_path(m,s,c),base,query,parent,m,s,c,config,identities[m],existing_only=True)
            require(row==indexed[m,s,c['id']],'Historical random ledger row mismatch')
            rows.append(row); pairs.append(pair)
        stats=group_stats(rows,budgets[m,s]); n=stats['expert_calls']
        require(all(models[m,s].get(k)==v for k,v in stats.items()),'Historical random counts mismatch')
        b=index_exact(models[m,s]['branches'],lambda r:r['method'],{METHOD})[METHOD]
        path=root/'models'/m/f'seed_{s}'/METHOD/'final.pt'; train,val=datasets[m,'train'],datasets[m,'validation']; cfg=round_config(train.samples,s)
        expected={'parent_sha256':parent['hash'],'new_samples':n,'base_samples':train.samples,'train_samples':train.samples+n,
            'validation_samples':val.samples,'updates':cfg.updates,'batch_size':cfg.batch_size,'sample_draws':cfg.updates*cfg.batch_size}
        require(all(b.get(k)==v for k,v in expected.items()) and sha256(path)==b['checkpoint_sha256'],'Random parent count/hash mismatch')
        meta=torch.load(path,map_location='cpu',weights_only=True)['metadata']; origin=torch.load(parent['path'],map_location='cpu',weights_only=True)['metadata']
        inherited=('motion','training_seed','motion_sha256','expert_sha256','train_sha256','validation_sha256','ls_iterations','hidden_dims','mean','std','normalization_eps')
        require(all(meta.get(k)==origin.get(k) for k in inherited),'Random parent normalization/identity mismatch')
        expected={'method':METHOD,'round':1,'parent_sha256':parent['hash'],'round_config':vars(cfg),'round_updates':cfg.updates,
            'round_manifest_sha256':mh,'collection_ledger_sha256':lh,'expert_calls':n,'requested_budget':budgets[m,s],
            'checkpoint_selection':'final_fixed_updates','optimizer_reset':True,'sampling':'uniform_with_replacement'}
        require(all(meta.get(k)==v for k,v in expected.items()),'Random parent metadata mismatch')
        history=read_json(path.with_name('history.json'))
        require(all(history.get(k)==v for k,v in b.items()) and history['history'][0]==b['initial'] and history['history'][-1]==b['final'],
            'Random parent history mismatch')
        policy=load_bc_policy(path,'cpu'); mse=evaluate_mse(policy,torch.as_tensor(val.observations),torch.as_tensor(val.expert_actions),cfg.batch_size)
        require(abs(mse-b['restored_validation_mse'])<=1e-9 and abs(mse-b['final']['validation_mse'])<=1e-9
            and abs(b['initial']['validation_mse']-parent['validation_mse'])<=1e-9,'Random parent validation mismatch')
        parents[m,s]={'path':path,'hash':b['checkpoint_sha256'],'validation_mse':mse,'expert_calls':n}
        previous[m,s]=pairs
    require(report['expert_calls']==sum(p['expert_calls'] for p in parents.values()),'Random prior report count mismatch')
    return parents,previous,sha256(rp)


def train_random(folder,model,train,val,previous,current,cfg,round_number,provenance):
    """Use exactly the same fixed-update training as the full/selective branches."""
    previous,current=nonempty_pairs(previous),nonempty_pairs(current)
    old=sum(len(x) for x,_ in previous); new=sum(len(x) for x,_ in current)
    require(sha256(model['path'])==model['hash'] and old==model.get('expert_calls',0),'Random training parent mismatch')
    extra={**provenance,'expert_calls':old+new,'round1_expert_calls':new if round_number==1 else old,
        'round2_expert_calls':new if round_number==2 else 0}
    # Reuse the existing round-one trainer verbatim; round two differs only in metadata.
    if round_number==1:
        row=train_branch(folder,METHOD,model,train,val,current,cfg,extra)
    else:
        folder.mkdir(parents=True,exist_ok=False); started=time.perf_counter()
        def progress(r):
            if r['updates'] in (0,cfg.updates) or r['updates']%(5*cfg.report_every)==0:
                print(f'UPDATE {r["updates"]}/{cfg.updates} train_mse={r["train_mse"]:.8f} validation_mse={r["validation_mse"]:.8f}',flush=True)
        ck,info=fit_round(model['path'],train,val,[*previous,*current],cfg,extra_metadata={**extra,
            'method':METHOD,'round':2,'parent_sha256':model['hash']},on_progress=progress)
        path=folder/'final.pt'
        with path.open('xb') as f: torch.save(ck,f)
        policy=load_bc_policy(path,'cpu'); mse=evaluate_mse(policy,torch.as_tensor(val.observations),torch.as_tensor(val.expert_actions),cfg.batch_size)
        row={'method':METHOD,'checkpoint':str(path),'checkpoint_sha256':sha256(path),'parent_sha256':model['hash'],
            'restored_validation_mse':mse,'wall_s':time.perf_counter()-started,**{k:v for k,v in info.items() if k!='history'}}
        write_json(folder/'history.json',{**row,'history':info['history']})
    require(row['new_samples']==old+new and row['updates']==cfg.updates and sha256(model['path'])==model['hash']
        and abs(row['initial']['validation_mse']-model['validation_mse'])<=1e-9
        and abs(row['restored_validation_mse']-row['final']['validation_mse'])<=1e-9,'Random training verification failed')
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    defaults={'config':'configs/initial_conditions_v1.json','collection':'outputs/bc/collection_v1','training':'outputs/bc/training_v1',
        'full-round1':'outputs/dagger/round1_v1','full-round2':'outputs/dagger/round2_v1','calibration':'outputs/selective/calibration_v1',
        'pilot':'outputs/pilot/selective_v1','selective-round1':'outputs/selective/round1_v1','selective-round2':'outputs/selective/round2_v1',
        'random-round1':'outputs/random/round1_v1'}
    for k,v in defaults.items(): p.add_argument('--'+k,type=Path,default=Path(v))
    p.add_argument('--round',type=int,choices=(1,2),required=True); p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--resume-collection',action='store_true'); a=p.parse_args(); r=a.round
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    plan,datasets,ch=load_collection(a.collection,a.config); initial=checked_models(a.training,plan,datasets,ch,a.config)
    th=sha256(a.training/'report.json'); identities={m:input_identity(stem) for m,stem in MOTIONS.items()}
    thresholds,cal_hash=checked_calibration(a.calibration,a.full_round1,a.full_round2,plan,a.config,identities)
    selective_parents,_,s1h=checked_round1(a.selective_round1,a.pilot,a.full_round1,a.calibration,plan,initial,datasets,identities,
        a.config,ch,th,thresholds,cal_hash)
    b1={key:v['expert_calls'] for key,v in selective_parents.items()}
    if r==1:
        parents=initial; previous={k:[] for k in parents}; budgets=b1; budget_hash=s1h; prior_hash=None
    else:
        budgets,budget_hash=check_selective_r2(a.selective_round2,a.selective_round1,selective_parents,plan,a.config,identities,
            thresholds,a.calibration,cal_hash)
        parents,previous,prior_hash=verify_random_r1(a.random_round1,plan,initial,datasets,b1,a.full_round1,a.config,identities,s1h)
    cfg_for=round_config if r==1 else second_config
    root=a.output_dir
    manifest={'schema':'g1.coursework.random_round.v1','round':r,'role':'train','beta':0,'ls_iterations':SOLVER_LIMIT,
        'config_sha256':sha256(a.config),'collection_report_sha256':ch,'training_report_sha256':th,
        'selective_budget_report_sha256':budget_hash,'full_round1_report_sha256':sha256(a.full_round1/'report.json'),
        'prior_random_report_sha256':prior_hash,'inputs':identities,'parents':{f'{m}/{s}':v['hash'] for (m,s),v in parents.items()},
        'budgets':{f'{m}/{s}':v for (m,s),v in budgets.items()},'selection':'uniform_without_replacement_over_visited_rows',
        'shortfall_rule':'all_available_unique_rows_no_extra_starts','numpy_version':np.__version__,
        'noninterference_atol':ATOL,'updates':{m:cfg_for(datasets[m,'train'].samples,plan['training_seeds'][0]).updates for m in MOTIONS},
        'code_sha256':{p:sha256(Path(p)) for p in ('scripts/run_random_round.py','scripts/collect_random_episode.py','src/random_dagger.py',
            'src/environment.py','src/rollout.py','src/policies.py','src/metrics.py','src/finetuning.py','src/training.py','src/dataset.py')}}
    mp=root/'manifest.json'
    if a.resume_collection:
        require(read_json(mp)==manifest and not (root/'models').exists() and not (root/'report.json').exists(),'Resume only unchanged collection before training')
    else:
        root.mkdir(parents=True,exist_ok=False); write_json(mp,manifest)
    rows=[]; groups={}; current={}
    # Select indices only after all 13 trajectories of this learner are known.
    for m in MOTIONS:
        for s in plan['training_seeds']:
            model=parents[m,s]; require(sha256(model['path'])==model['hash'],'Random parent changed')
            conditions=plan['splits']['train']; baselines=[]
            for c in conditions:
                rel=relative_path(m,s,c)
                identity={**identities[m],'policy':'student','checkpoint_sha256':model['hash']}
                if r==1:
                    base=a.full_round1/rel
                    ep=validate_episode(base,c,{**identity,'purpose':'dagger_full','beta':0,'expert_sha256':identities[m]['checkpoint_sha256'],
                        'condition_id':c['id'],'config_sha256':sha256(a.config)},SOLVER_LIMIT)
                else:
                    base=root/'unlabeled'/rel
                    print(f'RANDOM_R{r}_TRACE {m} seed={s} {c["id"]}',flush=True)
                    ep,info=run_student(base,MOTIONS[m],model['path'],c,identity)
                    require(info['reported_ls_warnings']==0,f'Solver warnings require review: {base}')
                baselines.append((c['id'],base,ep.steps))
            q=make_plan(r,m,s,model,budgets[m,s],baselines); qp=root/'query_plans'/m/f'seed_{s}.json'; qp.parent.mkdir(parents=True,exist_ok=True)
            if qp.exists(): require(read_json(qp)==q,'Random query plan changed')
            else: write_json(qp,q)
            if r==1: require(q['budget_shortfall']==0,'First-round matched budget impossible on common trajectories')
            subset=[]; pairs=[]
            for c,(_,base,_) in zip(conditions,baselines):
                print(f'RANDOM_R{r}_COLLECT {m} seed={s} {c["id"]}',flush=True)
                row,pair=collect_one(root/relative_path(m,s,c),base,qp,model,m,s,c,a.config,identities[m])
                rows.append(row); subset.append(row); pairs.append(pair)
                print(f'RANDOM_R{r}_COLLECT_DONE steps={row["steps"]} labels={row["labels"]} success={row["success"]}',flush=True)
            groups[m,s]=group_stats(subset,budgets[m,s]); current[m,s]=pairs
    lp=root/'collection.json'; ledger={'schema':'g1.coursework.random_collection.v1','manifest_sha256':sha256(mp),'episodes':rows}
    if lp.exists(): require(read_json(lp)==ledger,'Existing random ledger differs')
    else: write_json(lp,ledger)
    models=[]
    for m in MOTIONS:
        for s in plan['training_seeds']:
            group=groups[m,s]; old=sum(len(x) for x,_ in previous[m,s]); cfg=cfg_for(datasets[m,'train'].samples,s)
            print(f'RANDOM_R{r}_TRAIN {m} seed={s} updates={cfg.updates}',flush=True)
            b=train_random(root/'models'/m/f'seed_{s}'/METHOD,parents[m,s],datasets[m,'train'],datasets[m,'validation'],
                previous[m,s],current[m,s],cfg,r,{'round_manifest_sha256':sha256(mp),'collection_ledger_sha256':sha256(lp),
                    'selective_budget_report_sha256':budget_hash,'requested_budget':budgets[m,s]})
            row={'motion':m,'seed':s,**group,'round1_expert_calls':group['expert_calls'] if r==1 else old,
                'round2_expert_calls':group['expert_calls'] if r==2 else 0,'cumulative_expert_calls':old+group['expert_calls'],'branches':[b]}
            models.append(row); print(f'RANDOM_R{r}_MODEL_RESULT '+json.dumps(row,allow_nan=False),flush=True)
    total=sum(x['expert_calls'] for x in models); visited=sum(x['visited_states'] for x in models); target=sum(budgets.values())
    report={'schema':'g1.coursework.random_round_report.v1','round':r,'role':'train','beta':0,'ls_iterations':SOLVER_LIMIT,
        'manifest_sha256':sha256(mp),'collection_ledger_sha256':sha256(lp),'selective_budget_report_sha256':budget_hash,
        'episodes':len(rows),'visited_states':visited,'expert_calls':total,'labels':total,'requested_budget':target,
        'budget_shortfall':target-total,'all_budgets_matched':all(x['budget_matched'] for x in models),
        'query_fraction':total/visited,'round1_expert_calls':sum(x['round1_expert_calls'] for x in models),
        'round2_expert_calls':sum(x['round2_expert_calls'] for x in models),'cumulative_expert_calls':sum(x['cumulative_expert_calls'] for x in models),
        'all_replays_ok':all(x['all_replays_ok'] for x in models),'reported_ls_warnings':sum(x['reported_ls_warnings'] for x in models),'models':models}
    write_json(root/'report.json',report); print(f'RANDOM_R{r}_RESULT '+json.dumps(report,allow_nan=False),flush=True)
    print(f'RANDOM_R{r}_OK',flush=True)

if __name__=='__main__': main()
