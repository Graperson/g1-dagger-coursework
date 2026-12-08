"""Paired validation of the five final policies, with matched label budgets."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from scripts.collect_bc import SOLVER_LIMIT, input_identity, sha256, validate_episode, write_json
from scripts.evaluate_bc import checked_models, run_student, summarize_seed
from scripts.evaluate_dagger_round import checked_baseline, checked_round, index_exact, matched_rows, read_json, require
from scripts.evaluate_dagger_round2 import checked_second_round
from scripts.run_dagger_round import round_jobs
from scripts.run_dagger_round2 import second_config, verify_validation
from scripts.run_random_round import (check_selective_r2, verify_random_r1, make_plan,
    collect_one as read_random_episode, group_stats)
from scripts.run_selective_pilot import checked_calibration
from scripts.run_selective_round import relative_path, job_key
from scripts.run_selective_round2 import checked_round1
from scripts.run_solver_pilot import MOTIONS
from scripts.train_bc import load_collection
from src.metrics import summarize_episodes
from src.policies import load_bc_policy
from src.training import evaluate_mse

METHODS = ('bc_initial', 'bc_control', 'dagger_full', 'dagger_selective', 'dagger_random')
NEW_METHODS = METHODS[3:]
COMPARISONS = (('dagger_full','bc_control'), ('dagger_full','bc_initial'),
    ('dagger_selective','dagger_full'), ('dagger_selective','dagger_random'),
    ('dagger_selective','bc_control'), ('dagger_random','bc_control'))


def evaluation_jobs(plan):
    for m in MOTIONS:
        for c in plan['splits']['validation']:
            for s in plan['training_seeds']:
                for method in NEW_METHODS:
                    yield m, c, s, method


def check_sparse_final(path, row, parent, initial, train, val, motion, seed, method,
                       n2, mh, lh, extra):
    """Read final weights and verify that both sparse branches obey the same protocol."""
    require(method in NEW_METHODS, 'Unknown sparse method')
    cfg = second_config(train.samples, seed)
    n1 = parent['expert_calls']; n = n1+n2
    expected = {'method':method, 'parent_sha256':parent['hash'], 'base_samples':train.samples,
        'new_samples':n, 'train_samples':train.samples+n, 'validation_samples':val.samples,
        'updates':cfg.updates, 'batch_size':cfg.batch_size, 'sample_draws':cfg.updates*cfg.batch_size}
    if method == 'dagger_selective':
        expected.update(round1_expert_calls=n1, round2_expert_calls=n2, cumulative_expert_calls=n)
    require(all(row.get(k)==v for k,v in expected.items()), 'Sparse final branch budget or lineage mismatch')
    require(sha256(path)==row['checkpoint_sha256'], 'Sparse final checkpoint hash mismatch')
    meta=torch.load(path,map_location='cpu',weights_only=True)['metadata']
    original=torch.load(initial['path'],map_location='cpu',weights_only=True)['metadata']
    inherited=('motion','training_seed','motion_sha256','expert_sha256','train_sha256',
        'validation_sha256','ls_iterations','hidden_dims','mean','std','normalization_eps')
    require(all(meta.get(k)==original.get(k) for k in inherited), 'Sparse normalization or source identity changed')
    expected_meta={'motion':motion,'training_seed':seed,'method':method,'round':2,
        'parent_sha256':parent['hash'],'round_config':vars(cfg),'round_updates':cfg.updates,
        'round_manifest_sha256':mh,'collection_ledger_sha256':lh,'round1_expert_calls':n1,
        'round2_expert_calls':n2,'expert_calls':n,'ls_iterations':SOLVER_LIMIT,
        'checkpoint_selection':'final_fixed_updates','optimizer_reset':True,
        'sampling':'uniform_with_replacement',**extra}
    require(all(meta.get(k)==v for k,v in expected_meta.items()), 'Sparse final checkpoint metadata mismatch')
    history=read_json(path.with_name('history.json'))
    require(all(history.get(k)==v for k,v in row.items()), 'Sparse history/report mismatch')
    h=history['history']
    require([r['updates'] for r in h]==[0,*range(cfg.report_every,cfg.updates,cfg.report_every),cfg.updates]
        and h[0]==row['initial'] and h[-1]==row['final'], 'Incomplete sparse optimization history')
    require(all(math.isfinite(r[k]) and r[k]>=0 for r in h for k in ('base_train_mse','train_mse','validation_mse')),
        'Invalid loss in sparse history')
    require(abs(h[0]['validation_mse']-parent['validation_mse'])<=1e-9, 'Sparse parent loss mismatch')
    policy=load_bc_policy(path,'cpu')
    mse=evaluate_mse(policy,torch.as_tensor(val.observations),torch.as_tensor(val.expert_actions),cfg.batch_size)
    require(abs(mse-row['restored_validation_mse'])<=1e-9 and abs(mse-h[-1]['validation_mse'])<=1e-9,
        'Sparse final restored loss mismatch')
    return {'path':path,'hash':row['checkpoint_sha256'],'validation_mse':mse,'expert_calls':n,
        'round1_expert_calls':n1,'round2_expert_calls':n2,'updates':cfg.updates}


def verify_random_r2(root, previous_root, full1, plan, parents, budgets, config, identities,
                     selective_hash, collection_hash, training_hash):
    """Verify saved plans and replays only; no expert calls or new simulation."""
    mp,lp,rp=(root/n for n in ('manifest.json','collection.json','report.json'))
    manifest,ledger,report=map(read_json,(mp,lp,rp)); mh,lh=sha256(mp),sha256(lp)
    expected={'schema':'g1.coursework.random_round.v1','round':2,'role':'train','beta':0,
        'ls_iterations':SOLVER_LIMIT,'config_sha256':sha256(config),'collection_report_sha256':collection_hash,
        'training_report_sha256':training_hash,'selective_budget_report_sha256':selective_hash,
        'full_round1_report_sha256':sha256(full1/'report.json'),
        'prior_random_report_sha256':sha256(previous_root/'report.json'),'inputs':identities,
        'parents':{f'{m}/{s}':v['hash'] for (m,s),v in parents.items()},
        'budgets':{f'{m}/{s}':n for (m,s),n in budgets.items()},
        'selection':'uniform_without_replacement_over_visited_rows',
        'shortfall_rule':'all_available_unique_rows_no_extra_starts','numpy_version':np.__version__}
    require(all(manifest.get(k)==v for k,v in expected.items()), 'Random round-two manifest mismatch')
    require(all(sha256(Path(p))==h for p,h in manifest['code_sha256'].items()), 'Random round-two code changed')
    require(ledger.get('schema')=='g1.coursework.random_collection.v1' and ledger.get('manifest_sha256')==mh,
        'Random round-two ledger mismatch')
    require(all(report.get(k)==v for k,v in {'schema':'g1.coursework.random_round_report.v1','round':2,
        'role':'train','beta':0,'ls_iterations':SOLVER_LIMIT,'manifest_sha256':mh,'collection_ledger_sha256':lh,
        'selective_budget_report_sha256':selective_hash,'all_replays_ok':True,'reported_ls_warnings':0}.items()),
        'Random round-two report mismatch')
    jobs=list(round_jobs(plan)); indexed=index_exact(ledger['episodes'],job_key,{(m,s,c['id']) for m,s,c in jobs})
    models=index_exact(report['models'],lambda r:(r['motion'],r['seed']),parents)
    for (m,s),parent in parents.items():
        starts=plan['splits']['train']; bases=[]; rows=[]
        identity={**identities[m],'policy':'student','checkpoint_sha256':parent['hash']}
        for c in starts:
            path=root/'unlabeled'/relative_path(m,s,c)
            require(all(p.is_file() for p in (path,path.with_suffix('.json'),path.with_suffix('.log'))),
                'Missing random unlabeled trajectory')
            ep,record=run_student(path,MOTIONS[m],parent['path'],c,identity)
            require(record['reported_ls_warnings']==0,'Random unlabeled solver warnings')
            bases.append((c['id'],path,ep.steps))
        query=root/'query_plans'/m/f'seed_{s}.json'
        require(read_json(query)==make_plan(2,m,s,parent,budgets[m,s],bases), 'Random round-two query plan mismatch')
        for c,(_,base,_) in zip(starts,bases):
            row,_=read_random_episode(root/relative_path(m,s,c),base,query,parent,m,s,c,config,identities[m],existing_only=True)
            require(row==indexed[m,s,c['id']], 'Random round-two saved row mismatch')
            rows.append(row)
        stats=group_stats(rows,budgets[m,s]); saved=models[m,s]
        require(all(saved.get(k)==v for k,v in stats.items()), 'Random round-two model totals mismatch')
        require(saved['round1_expert_calls']==parent['expert_calls'] and saved['round2_expert_calls']==stats['expert_calls']
            and saved['cumulative_expert_calls']==parent['expert_calls']+stats['expert_calls'], 'Random cumulative count mismatch')
    for k in ('episodes','visited_states','expert_calls','labels','requested_budget','budget_shortfall',
              'round1_expert_calls','round2_expert_calls','cumulative_expert_calls'):
        require(report[k]==sum(r[k] for r in models.values()), 'Random global count mismatch: '+k)
    require(report['all_budgets_matched']==all(r['budget_matched'] for r in models.values()), 'Random global budget flag mismatch')
    return models,sha256(rp)


def archived_round2(root, plan, branches, identities, baseline_hash, first_hash, second_hash,
                    first_validation_hash, config, ch, th):
    """Reuse only already completed round-two validation; verify immutable bytes."""
    mp=root/'manifest.json'; rp=root/'report.json'; manifest,report=map(read_json,(mp,rp))
    expected={'schema':'g1.coursework.dagger_round2_validation.v1','role':'validation',
        'ls_iterations':SOLVER_LIMIT,'config_sha256':sha256(config),'collection_report_sha256':ch,
        'training_report_sha256':th,'baseline_validation_report_sha256':baseline_hash,
        'round1_report_sha256':first_hash,'round1_validation_report_sha256':first_validation_hash,
        'round2_report_sha256':second_hash,'inputs':identities,
        'models':{f'{m}/{s}/{method}':v['hash'] for (m,s,method),v in branches.items()}}
    require(all(manifest.get(k)==v for k,v in expected.items()), 'Archived round-two validation manifest mismatch')
    require(all(report.get(k)==v for k,v in {'schema':'g1.coursework.dagger_round2_validation_report.v1',
        'manifest_sha256':sha256(mp),'role':'validation','ls_iterations':SOLVER_LIMIT}.items()), 'Archived round-two report mismatch')
    starts=plan['splits']['validation']
    keys={(m,s,c['id'],method+'_r2') for m,s,method in branches for c in starts}
    rows=index_exact([r for r in report['episodes'] if r['method'] in ('bc_control_r2','dagger_full_r2')],
        lambda r:(r['motion'],r['training_seed'],r['condition']['id'],r['method']),keys)
    out={}
    for (m,s,method),model in branches.items():
        for c in starts:
            cid=c['id']; r=rows[m,s,cid,method+'_r2']; path=root/'rollouts'/m/f'seed_{s}'/method/f'{cid}.npz'
            require(r['condition']==c and all(p.is_file() for p in (path,path.with_suffix('.json'),path.with_suffix('.log'))),
                'Missing archived round-two episode')
            ep,record=run_student(path,MOTIONS[m],model['path'],c,{**identities[m],'policy':'student','checkpoint_sha256':model['hash']})
            require(all(r[k]==record[k] for k in ('rollout_sha256','summary_sha256','reported_ls_warnings','fired_terms')),
                'Archived round-two episode bytes changed')
            out[m,s,cid,method]=(ep,record)
    return out,sha256(rp)


def summarize_comparison(rows, plan, costs):
    """Descriptive paired comparisons; episodes within each trained seed are dependent."""
    starts=plan['splits']['validation']; seeds=plan['training_seeds']
    expected={(m,s,c['id'],method) for m in MOTIONS for s in seeds for c in starts for method in METHODS}
    idx=index_exact(rows,lambda r:(r['motion'],r['training_seed'],r['condition']['id'],r['method']),expected)
    models=[]; motions=[]; pairs=[]; comparisons=[]
    for m in MOTIONS:
        for s in seeds:
            for method in METHODS:
                subset=[idx[m,s,c['id'],method] for c in starts]
                models.append({'motion':m,'seed':s,'method':method,'expert_calls':costs[m,s,method],**summarize_seed(subset)})
            for c in starts:
                cid=c['id']; durations={a:idx[m,s,cid,a]['duration_s'] for a in METHODS}
                pairs.append({'motion':m,'seed':s,'condition_id':cid,'duration_s':durations,
                    'deltas_s':{f'{a}_minus_{b}':durations[a]-durations[b] for a,b in COMPARISONS}})
        for method in METHODS:
            sub=[r for r in models if r['motion']==m and r['method']==method]
            mean=[r['mean_duration_s'] for r in sub]; n=sum(r['episodes'] for r in sub); success=sum(r['successes'] for r in sub)
            motions.append({'motion':m,'method':method,'episodes':n,'successes':success,'success_rate_pct':100*success/n,
                'mean_duration_s':float(np.mean(mean)),'seed_mean_std_s':float(np.std(mean,ddof=1)) if len(mean)>1 else None,
                'mean_matched_rmse_rad':float(np.mean([r['mean_matched_rmse_rad'] for r in sub])),
                'expert_calls':sum(r['expert_calls'] for r in sub), 'reported_ls_warnings':sum(r['reported_ls_warnings'] for r in sub)})
        for a,b in COMPARISONS:
            key=f'{a}_minus_{b}'; ds=[p['deltas_s'][key] for p in pairs if p['motion']==m]
            am=next(r for r in motions if r['motion']==m and r['method']==a)
            bm=next(r for r in motions if r['motion']==m and r['method']==b)
            comparisons.append({'motion':m,'comparison':key,'pairs':len(ds),'mean_delta_s':float(np.mean(ds)),
                'duration_ratio':am['mean_duration_s']/bm['mean_duration_s'] if bm['mean_duration_s']>0 else None,
                'success_rate_delta_pp':am['success_rate_pct']-bm['success_rate_pct'],
                'longer':sum(d>1e-9 for d in ds),'equal':sum(abs(d)<=1e-9 for d in ds),'shorter':sum(d< -1e-9 for d in ds)})
    return models,motions,pairs,comparisons



def engineering_screen(motions):
    """Predeclared descriptive engineering targets, not a statistical equivalence test."""
    idx=index_exact(motions,lambda r:(r['motion'],r['method']),{(m,a) for m in MOTIONS for a in METHODS})
    rows=[]
    for m in MOTIONS:
        full,selected,random=(idx[m,a] for a in ('dagger_full','dagger_selective','dagger_random'))
        reduction=1-selected['expert_calls']/full['expert_calls']
        ratio=selected['mean_duration_s']/full['mean_duration_s']
        delta=selected['success_rate_pct']-full['success_rate_pct']
        rows.append({'motion':m,'label_reduction_fraction':reduction,'duration_ratio_vs_full':ratio,
            'success_rate_delta_pp_vs_full':delta,'label_target_met':reduction>=.5-1e-12,
            'duration_target_met':ratio>=.9-1e-12,'success_target_met':delta>=-10-1e-12,
            'selective_minus_random_mean_duration_s':selected['mean_duration_s']-random['mean_duration_s'],
            'matched_label_count':selected['expert_calls']==random['expert_calls']})
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    defaults={'config':'configs/initial_conditions_v1.json','collection':'outputs/bc/collection_v1','training':'outputs/bc/training_v1',
        'baseline-validation':'outputs/bc/validation_v1','full-round1':'outputs/dagger/round1_v1','full-round2':'outputs/dagger/round2_v1',
        'full-validation1':'outputs/dagger/round1_validation_v1','full-validation2':'outputs/dagger/round2_validation_v1',
        'calibration':'outputs/selective/calibration_v1','pilot':'outputs/pilot/selective_v1',
        'selective-round1':'outputs/selective/round1_v1','selective-round2':'outputs/selective/round2_v1',
        'random-round1':'outputs/random/round1_v1','random-round2':'outputs/random/round2_v1'}
    for k,v in defaults.items(): p.add_argument('--'+k,type=Path,default=Path(v))
    p.add_argument('--output-dir',type=Path,required=True); p.add_argument('--resume',action='store_true'); a=p.parse_args()
    torch.set_num_threads(4)
    plan,datasets,ch=load_collection(a.collection,a.config); initial=checked_models(a.training,plan,datasets,ch,a.config)
    th=sha256(a.training/'report.json'); identities={m:input_identity(stem) for m,stem in MOTIONS.items()}
    print('METHODS_EVAL_CHECK full and BC',flush=True)
    full1,fh1=checked_round(a.full_round1,plan,initial,datasets,identities,a.config,ch,th)
    vh1=verify_validation(a.full_validation1,fh1,a.config,ch,th,full1,identities)
    full2,fh2,_=checked_second_round(a.full_round2,plan,initial,full1,datasets,identities,a.config,ch,th,fh1,
        sha256(a.full_round1/'collection.json'),vh1)
    baseline,bh=checked_baseline(a.baseline_validation,plan,initial,identities,a.config,ch,th)
    archive,vh2=archived_round2(a.full_validation2,plan,full2,identities,bh,fh1,fh2,vh1,a.config,ch,th)
    print('METHODS_EVAL_CHECK selective',flush=True)
    thresholds,cal_hash=checked_calibration(a.calibration,a.full_round1,a.full_round2,plan,a.config,identities)
    sel1,_,sh1=checked_round1(a.selective_round1,a.pilot,a.full_round1,a.calibration,plan,initial,datasets,
        identities,a.config,ch,th,thresholds,cal_hash)
    b1={key:v['expert_calls'] for key,v in sel1.items()}
    b2,sh2=check_selective_r2(a.selective_round2,a.selective_round1,sel1,plan,a.config,identities,thresholds,a.calibration,cal_hash)
    sm=read_json(a.selective_round2/'manifest.json')
    require(all(sm.get(k)==v for k,v in {'collection_report_sha256':ch,'training_report_sha256':th,
        'full_round2_report_sha256':fh2}.items()),'Selective round-two source report mismatch')
    require(all(sha256(Path(p))==h for p,h in sm['code_sha256'].items()),'Selective round-two code changed')
    print('METHODS_EVAL_CHECK random',flush=True)
    rand1,_,rh1=verify_random_r1(a.random_round1,plan,initial,datasets,b1,a.full_round1,a.config,identities,sh1)
    require(all(rand1[k]['expert_calls']==b1[k] for k in b1),'Round-one budgets not matched')
    randrows,rh2=verify_random_r2(a.random_round2,a.random_round1,a.full_round1,plan,rand1,b2,a.config,identities,sh2,ch,th)
    selrows=index_exact(read_json(a.selective_round2/'report.json')['models'],lambda r:(r['motion'],r['seed']),initial)
    sparse={}; costs={}
    for (m,s),origin in initial.items():
        train,val=datasets[m,'train'],datasets[m,'validation']
        costs[m,s,'bc_initial']=0
        for method in ('bc_control','dagger_full'): costs[m,s,method]=full2[m,s,method]['expert_calls']
        for method,root,rows,parents,n2,extra in (
            ('dagger_selective',a.selective_round2,selrows,sel1,b2[m,s],
                {'round1_report_sha256':sh1,'calibration_report_sha256':cal_hash,'threshold_rad':thresholds[m]}),
            ('dagger_random',a.random_round2,randrows,rand1,randrows[m,s]['round2_expert_calls'],
                {'selective_budget_report_sha256':sh2,'requested_budget':b2[m,s]})):
            row=index_exact(rows[m,s]['branches'],lambda r:r['method'],{method})[method]
            model=check_sparse_final(root/'models'/m/f'seed_{s}'/method/'final.pt',row,parents[m,s],origin,train,val,m,s,method,n2,
                sha256(root/'manifest.json'),sha256(root/'collection.json'),extra)
            sparse[m,s,method]=model; costs[m,s,method]=model['expert_calls']
    matched=all(costs[m,s,'dagger_selective']==costs[m,s,'dagger_random'] and randrows[m,s]['budget_matched'] for m,s in initial)
    experts={}
    for m in MOTIONS:
        for c,r in zip(plan['splits']['validation'],datasets[m,'validation'].metadata['episodes']):
            path=a.collection/'rollouts'/m/'validation'/f'{c["id"]}.npz'
            require(sha256(path)==r['rollout_sha256'] and sha256(path.with_suffix('.json'))==r['summary_sha256'], 'Expert validation bytes changed')
            experts[m,c['id']]=validate_episode(path,c,identities[m],SOLVER_LIMIT)
    # Freeze all sources and weight identities before any new rollout.
    root=a.output_dir; mp=root/'manifest.json'
    hashes={'collection':ch,'training':th,'baseline_validation':bh,'full_r1':fh1,'full_r2':fh2,'full_validation_r1':vh1,
        'full_validation_r2':vh2,'calibration':cal_hash,'selective_r1':sh1,'selective_r2':sh2,'random_r1':rh1,'random_r2':rh2}
    manifest={'schema':'g1.coursework.methods_validation.v1','role':'validation','ls_iterations':SOLVER_LIMIT,
        'config_sha256':sha256(a.config),'source_report_sha256':hashes,'inputs':identities,'methods':list(METHODS),
        'models':{**{f'{m}/{s}/bc_initial':r['hash'] for (m,s),r in initial.items()},
            **{f'{m}/{s}/{method}':r['hash'] for (m,s,method),r in {**full2,**sparse}.items()}},
        'expert_calls':{f'{m}/{s}/{method}':n for (m,s,method),n in costs.items()},'all_budgets_matched':matched,
        'code_sha256':{str(p):sha256(p) for p in [Path(__file__),Path('scripts/evaluate_bc.py'),
            Path('scripts/evaluate_dagger_round.py'),Path('scripts/evaluate_dagger_round2.py'),Path('scripts/run_rollout.py'),
            *[Path(f'src/{n}.py') for n in ('environment','policies','rollout','metrics')]]}}
    if a.resume:
        require(read_json(mp)==manifest and not (root/'report.json').exists(), 'Resume only unchanged unfinished validation')
    else:
        root.mkdir(parents=True,exist_ok=False); write_json(mp,manifest)
    groups={k:[] for k in experts}
    for (m,s,cid),(ep,record) in baseline.items():
        groups[m,cid].append((ep,{'training_seed':s,'method':'bc_initial',**record}))
    for (m,s,cid,method),(ep,record) in archive.items():
        groups[m,cid].append((ep,{'training_seed':s,'method':method,**record}))
    jobs=list(evaluation_jobs(plan))
    for i,(m,c,s,method) in enumerate(jobs,1):
        model=sparse[m,s,method]; cid=c['id']; path=root/'rollouts'/m/f'seed_{s}'/method/f'{cid}.npz'
        print(f'METHODS_EVAL {i}/{len(jobs)} {m} seed={s} {method} {cid}',flush=True)
        ep,record=run_student(path,MOTIONS[m],model['path'],c,{**identities[m],'policy':'student','checkpoint_sha256':model['hash']})
        groups[m,cid].append((ep,{'training_seed':s,'method':method,**record}))
        print(f'METHODS_EVAL_DONE steps={ep.steps} success={ep.metadata["success"]} reason={ep.metadata["stop_reason"]} warnings={record["reported_ls_warnings"]}',flush=True)
    rows=[]; windows=[]
    for (m,cid),ep in experts.items():
        c=next(c for c in plan['splits']['validation'] if c['id']==cid)
        require(len(groups[m,cid])==len(METHODS)*len(plan['training_seeds']),'Incomplete group')
        r,w=matched_rows(m,c,ep,groups[m,cid]); rows.extend(r); windows.append(w)
    models,motions,pairs,comparisons=summarize_comparison(rows,plan,costs)
    totals={method:sum(n for (m,s,a),n in costs.items() if a==method) for method in METHODS}
    report={'schema':'g1.coursework.methods_validation_report.v1','manifest_sha256':sha256(mp),'role':'validation',
        'ls_iterations':SOLVER_LIMIT,'all_budgets_matched':matched,'expert_calls':totals,
        'selective_reduction_vs_full':1-totals['dagger_selective']/totals['dagger_full'],
        'models':models,'motion_summary':motions,'paired_comparisons':comparisons,
        'engineering_screen':engineering_screen(motions),
        'cost_scope':'additional expert labels after shared initial BC; calibration and development costs separate',
        'expert':[{'motion':m,**summarize_episodes([experts[m,c['id']] for c in plan['splits']['validation']])} for m in MOTIONS],
        'common_windows':windows,'episodes':rows,'pairs':pairs}
    write_json(root/'report.json',report)
    print('METHODS_EVAL_RESULT '+json.dumps({k:v for k,v in report.items() if k not in ('episodes','pairs')},allow_nan=False),flush=True)
    print('METHODS_EVAL_OK',flush=True)


if __name__=='__main__':
    main()
