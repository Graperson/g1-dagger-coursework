"""Paired validation of both full-DAgger rounds and independent BC controls."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from scripts.collect_bc import SOLVER_LIMIT, input_identity, sha256, validate_episode, write_json
from scripts.evaluate_bc import checked_models, run_student, summarize_seed
from scripts.evaluate_dagger_round import (checked_round, checked_baseline, evaluation_jobs,
    index_exact, matched_rows, read_json, require)
from scripts.run_dagger_round import METHODS, round_jobs
from scripts.run_dagger_round2 import second_config, verify_validation
from scripts.run_solver_pilot import MOTIONS
from scripts.train_bc import load_collection
from src.metrics import summarize_episodes
from src.policies import load_bc_policy
from src.training import evaluate_mse

ALL_METHODS = ('bc_initial', 'bc_control_r1', 'dagger_full_r1', 'bc_control_r2', 'dagger_full_r2')
COMPARISONS = (('dagger_full_r2', 'bc_initial'), ('dagger_full_r2', 'bc_control_r2'),
               ('dagger_full_r2', 'dagger_full_r1'), ('bc_control_r2', 'bc_control_r1'),
               ('dagger_full_r1', 'bc_control_r1'))


def check_second_branch(path, row, parent, initial, train, val, motion, seed, method,
                        n1, n2, manifest_hash, ledger_hash, prior_ledger_hash):
    """Verify cumulative label counts, weight lineage and fixed optimization budget."""
    cfg = second_config(train.samples, seed)
    if method == 'bc_control':
        n1 = n2 = 0
    elif method != 'dagger_full':
        raise ValueError('Unknown method')
    additions = n1+n2
    expected = {'method':method, 'parent_sha256':parent['hash'], 'base_samples':train.samples,
                'new_samples':additions, 'train_samples':train.samples+additions,
                'validation_samples':val.samples, 'round1_expert_calls':n1, 'round2_expert_calls':n2,
                'cumulative_expert_calls':additions, 'updates':cfg.updates,
                'batch_size':cfg.batch_size, 'sample_draws':cfg.updates*cfg.batch_size}
    require(all(row.get(k)==v for k,v in expected.items()),'Round-two branch budget or lineage mismatch')
    require(sha256(path)==row['checkpoint_sha256'],'Round-two checkpoint hash mismatch')
    meta=torch.load(path,map_location='cpu',weights_only=True)['metadata']
    original=torch.load(initial['path'],map_location='cpu',weights_only=True)['metadata']
    inherited=('motion','training_seed','motion_sha256','expert_sha256','train_sha256',
               'validation_sha256','ls_iterations','hidden_dims','mean','std','normalization_eps')
    require(all(meta.get(k)==original.get(k) for k in inherited),'Initial BC metadata changed')
    expected_meta={'motion':motion,'training_seed':seed,'method':method,'round':2,
                   'initial_bc_sha256':initial['hash'],'parent_sha256':parent['hash'],
                   'round1_collection_ledger_sha256':prior_ledger_hash,
                   'collection_ledger_sha256':ledger_hash,'round_manifest_sha256':manifest_hash,
                   'round_config':vars(cfg),'round_updates':cfg.updates,'round1_expert_calls':n1,
                   'round2_expert_calls':n2,'expert_calls':additions,'ls_iterations':SOLVER_LIMIT,
                   'checkpoint_selection':'final_fixed_updates','optimizer_reset':True,
                   'sampling':'uniform_with_replacement'}
    require(all(meta.get(k)==v for k,v in expected_meta.items()),'Round-two checkpoint metadata mismatch')
    # Verify the full optimization history and recalculate the final offline loss.
    history=read_json(path.with_name('history.json'))
    require(all(history.get(k)==v for k,v in row.items()),'Round-two history/report mismatch')
    h=history['history']; updates=[0,*range(cfg.report_every,cfg.updates,cfg.report_every),cfg.updates]
    require([r['updates'] for r in h]==updates and h[0]==row['initial'] and h[-1]==row['final'],
            'Incomplete round-two history')
    require(all(math.isfinite(r[k]) and r[k]>=0 for r in h for k in ('base_train_mse','train_mse','validation_mse')),
            'Invalid round-two loss')
    require(abs(h[0]['validation_mse']-parent['validation_mse'])<=1e-9,'Round-two parent loss mismatch')
    policy=load_bc_policy(path,'cpu')
    mse=evaluate_mse(policy,torch.as_tensor(val.observations),torch.as_tensor(val.expert_actions),cfg.batch_size)
    require(abs(mse-row['restored_validation_mse'])<=1e-9 and abs(mse-h[-1]['validation_mse'])<=1e-9,
            'Round-two restored loss mismatch')
    return {'path':path,'hash':row['checkpoint_sha256'],'validation_mse':mse,
            'expert_calls':additions,'round2_expert_calls':n2,'updates':cfg.updates}


def checked_second_round(root, plan, initial, previous, datasets, identities, config, ch, th, rh, lh, vh):
    """Check the exact saved round-two report and collection ledger before simulation."""
    mp,lp,rp=(root/name for name in ('manifest.json','collection.json','report.json'))
    manifest,ledger,report=map(read_json,(mp,lp,rp)); mh,lh2=sha256(mp),sha256(lp)
    expected={'schema':'g1.coursework.dagger_round2.v1','round':2,'role':'train','beta':0,
              'ls_iterations':SOLVER_LIMIT,'config_sha256':sha256(config),'collection_report_sha256':ch,
              'training_report_sha256':th,'round1_report_sha256':rh,'round1_collection_sha256':lh,
              'round1_validation_report_sha256':vh,'inputs':identities,'methods':list(METHODS),
              'parents':{f'{m}/{s}/{method}':v['hash'] for (m,s,method),v in previous.items()},
              'updates':{m:second_config(datasets[m,'train'].samples,plan['training_seeds'][0]).updates for m in MOTIONS},
              'batch_size':256,'equivalent_epochs':10,'sampler_seed_offset':11000}
    require(all(manifest.get(k)==v for k,v in expected.items()),'Round-two manifest mismatch')
    for p in ('src/environment.py','src/policies.py','src/rollout.py','src/metrics.py','src/finetuning.py'):
        require(manifest['code_sha256'].get(p)==sha256(Path(p)),f'Code changed since round two: {p}')
    require(ledger.get('schema')=='g1.coursework.dagger_round2_collection.v1' and ledger.get('manifest_sha256')==mh,
            'Round-two ledger mismatch')
    expected_report={'schema':'g1.coursework.dagger_round2_report.v1','manifest_sha256':mh,
                     'collection_ledger_sha256':lh2,'round1_report_sha256':rh,'beta':0,
                     'role':'train','ls_iterations':SOLVER_LIMIT}
    require(all(report.get(k)==v for k,v in expected_report.items()),'Round-two report mismatch')
    jobs=list(round_jobs(plan)); records=index_exact(ledger['episodes'],lambda r:(r['motion'],r['seed'],r['condition']['id']),
                                                   {(m,s,c['id']) for m,s,c in jobs})
    totals={k:{'calls':0,'successes':0,'warnings':0} for k in initial}
    for m,s,c in jobs:
        r=records[m,s,c['id']]
        require(r['condition']==c and r['steps']==r['labels']==r['expert_calls']>0
                and r['stop_reason'] in ('failure','reference_complete')
                and r['success']==(r['stop_reason']=='reference_complete'),'Invalid round-two ledger row')
        for key,field in [('calls','expert_calls'),('successes','success'),('warnings','reported_ls_warnings')]:
            totals[m,s][key]+=r[field]
    rows=index_exact(report['models'],lambda r:(r['motion'],r['seed']),initial)
    result={}
    for (m,s),parent in initial.items():
        row=rows[m,s]; total=totals[m,s]; n1=previous[m,s,'dagger_full']['expert_calls']; n2=total['calls']
        expected_counts={'collection_episodes':len(plan['splits']['train']),'collection_successes':total['successes'],
                         'reported_ls_warnings':total['warnings'],'round1_expert_calls':n1,
                         'round2_expert_calls':n2,'cumulative_expert_calls':n1+n2}
        require(all(row.get(k)==v for k,v in expected_counts.items()),'Round-two collection totals mismatch')
        for method,b in index_exact(row['branches'],lambda r:r['method'],METHODS).items():
            path=root/'models'/m/f'seed_{s}'/method/'final.pt'
            result[m,s,method]=check_second_branch(path,b,previous[m,s,method],parent,datasets[m,'train'],
                datasets[m,'validation'],m,s,method,n1,n2,mh,lh2,lh)
    for k in ('round1_expert_calls','round2_expert_calls','cumulative_expert_calls'):
        require(report[k]==sum(r[k] for r in rows.values()),'Global expert query count mismatch')
    return result,sha256(rp),{k:report[k] for k in ('round1_expert_calls','round2_expert_calls','cumulative_expert_calls')}


def archived_round1(root, plan, branches, identities, baseline, baseline_hash):
    """Read saved round-one validation trials without triggering new simulation."""
    manifest=read_json(root/'manifest.json'); report=read_json(root/'report.json')
    require(manifest['baseline_validation_report_sha256']==baseline_hash,'Round-one baseline report changed')
    jobs=list(evaluation_jobs(plan))
    expected={(m,s,c['id'],method) for m,c,s,method in jobs}|{(*key,'bc_initial') for key in baseline}
    rows=index_exact(report['episodes'],lambda r:(r['motion'],r['training_seed'],r['condition']['id'],r['method']),expected)
    for (m,s,cid),(ep,record) in baseline.items():
        r=rows[m,s,cid,'bc_initial']
        require(all(r[k]==record[k] for k in ('rollout_sha256','summary_sha256','reported_ls_warnings','fired_terms')),
                'Round-one baseline bytes or logs changed')
    out={}
    for m,c,s,method in jobs:
        cid=c['id']; model=branches[m,s,method]; r=rows[m,s,cid,method]
        path=root/'rollouts'/m/f'seed_{s}'/method/f'{cid}.npz'
        require(r['condition']==c and all(p.is_file() for p in (path,path.with_suffix('.json'),path.with_suffix('.log'))),
                'Missing or mismatched archived round-one episode')
        ep,record=run_student(path,MOTIONS[m],model['path'],c,{**identities[m],'policy':'student','checkpoint_sha256':model['hash']})
        require(all(r[k]==record[k] for k in ('rollout_sha256','summary_sha256','reported_ls_warnings','fired_terms')),
                'Archived round-one episode changed')
        out[m,s,cid,method]=(ep,record)
    return out


def comparison_summary(rows,plan):
    """Descriptive summaries at seed and motion level; pair only identical starts/seeds."""
    expected={(m,s,c['id'],method) for m in MOTIONS for s in plan['training_seeds']
              for c in plan['splits']['validation'] for method in ALL_METHODS}
    indexed=index_exact(rows,lambda r:(r['motion'],r['training_seed'],r['condition']['id'],r['method']),expected)
    models=[]; motions=[]; pairs=[]; comparisons=[]
    for m in MOTIONS:
        for s in plan['training_seeds']:
            for method in ALL_METHODS:
                sub=[indexed[m,s,c['id'],method] for c in plan['splits']['validation']]
                models.append({'motion':m,'seed':s,'method':method,**summarize_seed(sub)})
            for c in plan['splits']['validation']:
                cid=c['id']; durations={method:indexed[m,s,cid,method]['duration_s'] for method in ALL_METHODS}
                pairs.append({'motion':m,'seed':s,'condition_id':cid,'duration_s':durations,
                              'deltas_s':{f'{a}_minus_{b}':durations[a]-durations[b] for a,b in COMPARISONS}})
        for method in ALL_METHODS:
            sub=[r for r in rows if r['motion']==m and r['method']==method]
            means=[r['mean_duration_s'] for r in models if r['motion']==m and r['method']==method]
            successes=sum(r['success'] for r in sub)
            motions.append({'motion':m,'method':method,'episodes':len(sub),'successes':successes,
                'success_rate_pct':100*successes/len(sub),'mean_duration_s':float(np.mean(means)),
                'seed_mean_std_s':float(np.std(means,ddof=1)) if len(means)>1 else None,
                'mean_matched_rmse_rad':float(np.mean([r['matched_rmse_rad'] for r in sub])),
                'reported_ls_warnings':sum(r['reported_ls_warnings'] for r in sub)})
        for a,b in COMPARISONS:
            key=f'{a}_minus_{b}'; ds=[p['deltas_s'][key] for p in pairs if p['motion']==m]
            comparisons.append({'motion':m,'comparison':key,'pairs':len(ds),'mean_delta_s':float(np.mean(ds)),
                                'longer':sum(d>1e-9 for d in ds),'equal':sum(abs(d)<=1e-9 for d in ds),
                                'shorter':sum(d< -1e-9 for d in ds)})
    return models,motions,pairs,comparisons


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('configs/initial_conditions_v1.json'))
    parser.add_argument('--collection',type=Path,default=Path('outputs/bc/collection_v1'))
    parser.add_argument('--training',type=Path,default=Path('outputs/bc/training_v1'))
    parser.add_argument('--baseline-validation',type=Path,default=Path('outputs/bc/validation_v1'))
    parser.add_argument('--round1',type=Path,default=Path('outputs/dagger/round1_v1'))
    parser.add_argument('--round1-validation',type=Path,default=Path('outputs/dagger/round1_validation_v1'))
    parser.add_argument('--round2',type=Path,default=Path('outputs/dagger/round2_v1'))
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(); torch.set_num_threads(4)
    plan,datasets,ch=load_collection(args.collection,args.config)
    initial=checked_models(args.training,plan,datasets,ch,args.config); th=sha256(args.training/'report.json')
    identities={m:input_identity(stem) for m,stem in MOTIONS.items()}
    previous,rh=checked_round(args.round1,plan,initial,datasets,identities,args.config,ch,th)
    vh=verify_validation(args.round1_validation,rh,args.config,ch,th,previous,identities)
    current,r2h,costs=checked_second_round(args.round2,plan,initial,previous,datasets,identities,args.config,ch,th,rh,
                                        sha256(args.round1/'collection.json'),vh)
    baseline,bh=checked_baseline(args.baseline_validation,plan,initial,identities,args.config,ch,th)
    archived=archived_round1(args.round1_validation,plan,previous,identities,baseline,bh)
    experts={}
    for m in MOTIONS:
        for c,r in zip(plan['splits']['validation'],datasets[m,'validation'].metadata['episodes']):
            path=args.collection/'rollouts'/m/'validation'/f'{c["id"]}.npz'
            require(sha256(path)==r['rollout_sha256'] and sha256(path.with_suffix('.json'))==r['summary_sha256'],
                    'Expert validation episode changed')
            experts[m,c['id']]=validate_episode(path,c,identities[m],SOLVER_LIMIT)
    # Freeze input and checkpoint identities for this evaluation.
    root=args.output_dir; mp=root/'manifest.json'
    manifest={'schema':'g1.coursework.dagger_round2_validation.v1','role':'validation','ls_iterations':SOLVER_LIMIT,
              'config_sha256':sha256(args.config),'collection_report_sha256':ch,'training_report_sha256':th,
              'baseline_validation_report_sha256':bh,'round1_report_sha256':rh,'round1_validation_report_sha256':vh,
              'round2_report_sha256':r2h,'inputs':identities,'methods':list(ALL_METHODS),
              'models':{f'{m}/{s}/{method}':r['hash'] for (m,s,method),r in current.items()},
              'code_sha256':{str(p):sha256(p) for p in [Path(__file__),Path('scripts/evaluate_dagger_round.py'),
                  Path('scripts/evaluate_bc.py'),Path('scripts/run_rollout.py'),*[Path(f'src/{n}.py') for n in ('environment','policies','rollout','metrics')]]}}
    if args.resume:
        require(read_json(mp)==manifest and not (root/'report.json').exists(),'Resume requires unchanged unfinished evaluation')
    else:
        root.mkdir(parents=True,exist_ok=False); write_json(mp,manifest)
    groups={k:[] for k in experts}
    for (m,s,cid),(ep,record) in baseline.items():
        groups[m,cid].append((ep,{'training_seed':s,'method':'bc_initial',**record}))
    for (m,s,cid,method),(ep,record) in archived.items():
        groups[m,cid].append((ep,{'training_seed':s,'method':method+'_r1',**record}))
    jobs=list(evaluation_jobs(plan))
    # Only round-two policies require new simulator runs.
    for i,(m,c,s,method) in enumerate(jobs,1):
        model=current[m,s,method]; cid=c['id']; path=root/'rollouts'/m/f'seed_{s}'/method/f'{cid}.npz'
        print(f'DAGGER_R2_EVAL {i}/{len(jobs)} {m} seed={s} {method} {cid}',flush=True)
        ep,record=run_student(path,MOTIONS[m],model['path'],c,{**identities[m],'policy':'student','checkpoint_sha256':model['hash']})
        groups[m,cid].append((ep,{'training_seed':s,'method':method+'_r2',**record}))
        print(f'DAGGER_R2_EVAL_DONE steps={ep.steps} success={ep.metadata["success"]} reason={ep.metadata["stop_reason"]} warnings={record["reported_ls_warnings"]}',flush=True)
    rows=[]; windows=[]
    for m in MOTIONS:
        for c in plan['splits']['validation']:
            key=m,c['id']; group=groups[key]
            require(len(group)==len(ALL_METHODS)*len(plan['training_seeds']),'Incomplete comparison group')
            r,w=matched_rows(m,c,experts[key],group); rows.extend(r); windows.append(w)
    models,motions,pairs,comparisons=comparison_summary(rows,plan)
    report={'schema':'g1.coursework.dagger_round2_validation_report.v1','manifest_sha256':sha256(mp),
            'role':'validation','ls_iterations':SOLVER_LIMIT,'models':models,'motion_summary':motions,
            'paired_comparisons':comparisons,'expert':[{'motion':m,**summarize_episodes([experts[m,c['id']] for c in plan['splits']['validation']])} for m in MOTIONS],
            **costs,'common_windows':windows,'episodes':rows,'pairs':pairs}
    write_json(root/'report.json',report)
    print('DAGGER_R2_EVAL_RESULT '+json.dumps({k:v for k,v in report.items() if k not in ('episodes','pairs')},allow_nan=False),flush=True)
    print('DAGGER_R2_EVAL_OK',flush=True)


if __name__=='__main__':
    main()
