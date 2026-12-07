"""Paired validation of initial BC, BC-control and full DAgger after round one."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from scripts.collect_bc import SOLVER_LIMIT, input_identity, sha256, validate_episode, write_json
from scripts.evaluate_bc import checked_models, matched_metrics, run_student, summarize_seed
from scripts.run_dagger_round import METHODS, round_config, round_jobs
from scripts.run_solver_pilot import MOTIONS
from scripts.train_bc import load_collection
from src.metrics import episode_metrics, summarize_episodes
from src.policies import load_bc_policy
from src.training import evaluate_mse

ALL_METHODS = ('bc_initial', *METHODS)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def index_exact(rows, key, expected):
    result = {key(row): row for row in rows}
    require(len(rows) == len(expected) and set(result) == set(expected),
            'Missing, unexpected or duplicate records')
    return result


def evaluation_jobs(plan):
    """Run only the two new branches; reuse validated initial BC episodes."""
    for motion in MOTIONS:
        for condition in plan['splits']['validation']:
            for seed in plan['training_seeds']:
                for method in METHODS:
                    yield motion, condition, seed, method


def check_branch(path, row, parent, train, val, motion, seed, method, calls, manifest_hash, ledger_hash):
    """Verify weight lineage, equal update budget and inherited normalization."""
    cfg = round_config(train.samples, seed)
    additions = calls if method == 'dagger_full' else 0
    expected = {'method': method, 'parent_sha256': parent['hash'],
                'base_samples': train.samples, 'new_samples': additions,
                'train_samples': train.samples + additions, 'validation_samples': val.samples,
                'updates': cfg.updates, 'batch_size': cfg.batch_size,
                'sample_draws': cfg.updates * cfg.batch_size}
    require(all(row.get(k) == v for k, v in expected.items()), 'Incorrect branch budget or lineage')
    require(sha256(path) == row['checkpoint_sha256'], f'Checkpoint hash mismatch: {path}')
    meta = torch.load(path, map_location='cpu', weights_only=True)['metadata']
    original = torch.load(parent['path'], map_location='cpu', weights_only=True)['metadata']
    inherited = ('motion', 'training_seed', 'motion_sha256', 'expert_sha256', 'train_sha256',
                 'validation_sha256', 'ls_iterations', 'hidden_dims', 'mean', 'std', 'normalization_eps')
    require(all(meta.get(k) == original.get(k) for k in inherited), 'Parent metadata changed')
    expected_meta = {'motion': motion, 'training_seed': seed, 'method': method, 'round': 1,
                     'parent_sha256': parent['hash'], 'round_config': vars(cfg), 'round_updates': cfg.updates,
                     'round_manifest_sha256': manifest_hash, 'collection_ledger_sha256': ledger_hash,
                     'expert_calls': additions, 'checkpoint_selection': 'final_fixed_updates',
                     'optimizer_reset': True, 'sampling': 'uniform_with_replacement', 'ls_iterations': SOLVER_LIMIT}
    require(all(meta.get(k) == v for k,v in expected_meta.items()), 'Unexpected round checkpoint metadata')
    history = read_json(path.with_name('history.json'))
    require(all(history.get(k) == v for k,v in row.items()), 'Branch history/report mismatch')
    h = history['history']
    updates = [0, *range(cfg.report_every, cfg.updates, cfg.report_every), cfg.updates]
    require([r['updates'] for r in h] == updates and h[0] == row['initial'] and h[-1] == row['final'],
            'Incomplete fixed-update history')
    require(all(math.isfinite(r[k]) and r[k] >= 0 for r in h for k in ('base_train_mse','train_mse','validation_mse')),
            'Invalid loss history')
    require(abs(h[0]['validation_mse'] - parent['validation_mse']) <= 1e-9, 'Initial validation loss mismatch')
    policy = load_bc_policy(path, 'cpu')
    mse = evaluate_mse(policy, torch.as_tensor(val.observations), torch.as_tensor(val.expert_actions), cfg.batch_size)
    require(abs(mse - row['restored_validation_mse']) <= 1e-9 and abs(mse-h[-1]['validation_mse']) <= 1e-9,
            'Restored round model loss mismatch')
    return {'path': path, 'hash': row['checkpoint_sha256'], 'validation_mse': mse,
            'expert_calls': additions, 'updates': cfg.updates}


def checked_round(root, plan, parents, datasets, identities, config, collection_hash, training_hash):
    manifest = read_json(root/'manifest.json')
    report = read_json(root/'report.json')
    ledger = read_json(root/'collection.json')
    mh, lh = sha256(root/'manifest.json'), sha256(root/'collection.json')
    expected = {'schema':'g1.coursework.dagger_round1.v1', 'round':1, 'role':'train', 'beta':0,
                'ls_iterations':SOLVER_LIMIT, 'config_sha256':sha256(config), 'collection_report_sha256':collection_hash,
                'training_report_sha256':training_hash, 'inputs':identities,
                'models':{f'{m}/{s}':v['hash'] for (m,s),v in parents.items()}, 'methods':list(METHODS),
                'updates':{m:round_config(datasets[m,'train'].samples, plan['training_seeds'][0]).updates for m in MOTIONS},
                'batch_size':256, 'equivalent_epochs':10}
    require(all(manifest.get(k)==v for k,v in expected.items()), 'Round manifest mismatch')
    # Same simulator and policy implementation used in collection and evaluation.
    for p in ('src/environment.py','src/policies.py','src/rollout.py','src/metrics.py'):
        require(manifest['code_sha256'].get(p)==sha256(Path(p)), f'Code changed since round: {p}')
    require(report.get('schema')=='g1.coursework.dagger_round1_report.v1' and report.get('manifest_sha256')==mh
            and report.get('collection_ledger_sha256')==lh and report.get('beta')==0 and report.get('role')=='train'
            and report.get('ls_iterations')==SOLVER_LIMIT and ledger.get('schema')=='g1.coursework.dagger_round1_collection.v1'
            and ledger.get('manifest_sha256')==mh, 'Round report or ledger mismatch')
    jobs = list(round_jobs(plan))
    records = index_exact(ledger['episodes'], lambda r:(r['motion'],r['seed'],r['condition']['id']),
                          {(m,s,c['id']) for m,s,c in jobs})
    totals = {k:{'calls':0,'successes':0,'warnings':0} for k in parents}
    for m,s,c in jobs:
        r = records[m,s,c['id']]
        require(r['condition']==c and r['steps']==r['labels']==r['expert_calls']>0
                and r['stop_reason'] in ('failure','reference_complete')
                and r['success']==(r['stop_reason']=='reference_complete'), 'Invalid full-label ledger row')
        for key,field in [('calls','expert_calls'),('successes','success'),('warnings','reported_ls_warnings')]:
            totals[m,s][key] += r[field]
    require(sum(v['calls'] for v in totals.values())==report['total_expert_calls'], 'Expert query count mismatch')
    rows = index_exact(report['models'],lambda r:(r['motion'],r['seed']),parents)
    out = {}
    for (m,s),parent in parents.items():
        row=rows[m,s]; total=totals[m,s]
        require(row['collection_episodes']==len(plan['splits']['train']) and row['collection_successes']==total['successes']
                and row['expert_calls']==total['calls'] and row['reported_ls_warnings']==total['warnings'], 'Collection totals mismatch')
        branches=index_exact(row['branches'],lambda r:r['method'],METHODS)
        for method,b in branches.items():
            path=root/'models'/m/f'seed_{s}'/method/'final.pt'
            out[m,s,method]=check_branch(path,b,parent,datasets[m,'train'],datasets[m,'validation'],m,s,method,total['calls'],mh,lh)
    return out,sha256(root/'report.json')


def checked_baseline(root, plan, parents, identities, config, collection_hash, training_hash):
    """Reuse old validation trials only if their bytes and run identity match."""
    manifest=read_json(root/'manifest.json'); report=read_json(root/'report.json')
    expected={'schema':'g1.coursework.bc_validation.v1','config_sha256':sha256(config),
              'collection_report_sha256':collection_hash,'training_report_sha256':training_hash,
              'role':'validation','ls_iterations':SOLVER_LIMIT,'device':'cpu','expert_inputs':identities}
    require(all(manifest.get(k)==v for k,v in expected.items()),'Initial BC validation manifest mismatch')
    require(report.get('schema')=='g1.coursework.bc_validation_report.v1'
            and report.get('manifest_sha256')==sha256(root/'manifest.json')
            and report.get('role')=='validation' and report.get('ls_iterations')==SOLVER_LIMIT,'Initial BC validation report mismatch')
    jobs={(m,s,c['id']):c for m in MOTIONS for s in plan['training_seeds'] for c in plan['splits']['validation']}
    rows=index_exact(report['episodes'],lambda r:(r['motion'],r['training_seed'],r['condition']['id']),jobs)
    out={}
    for (m,s,cid),c in jobs.items():
        parent=parents[m,s]; r=rows[m,s,cid]
        require(manifest['models'][f'{m}/{s}']['hash']==parent['hash'] and r['condition']==c,'Initial model/condition mismatch')
        path=root/'rollouts'/m/f'seed_{s}'/f'{cid}.npz'
        require(all(p.is_file() for p in (path,path.with_suffix('.json'),path.with_suffix('.log'))),'Missing saved baseline episode')
        ep,record=run_student(path,MOTIONS[m],parent['path'],c,{**identities[m],'policy':'student','checkpoint_sha256':parent['hash']})
        require(all(record[k]==r[k] for k in ('rollout_sha256','summary_sha256','reported_ls_warnings','fired_terms')),
                'Saved baseline episode differs from report')
        out[m,s,cid]=(ep,record)
    return out,sha256(root/'report.json')


def matched_rows(motion, condition, expert, group):
    """Compare all seeds and methods on a common reference prefix per start."""
    n,window,metrics=matched_metrics(expert,[ep for ep,_ in group])
    rows=[]
    for (ep,row),matched in zip(group,metrics[1:]):
        full=episode_metrics(ep)
        rows.append({'motion':motion,'condition':condition,**row,
                     **{k:full[k] for k in ('steps','duration_s','completion_fraction','success','stop_reason','rmse_rad')},
                     'common_steps':n,'common_window_s':window,'matched_rmse_rad':matched['rmse_rad'],
                     'matched_expert_rmse_rad':metrics[0]['rmse_rad']})
    return rows,{'motion':motion,'condition_id':condition['id'],'common_steps':n,'common_window_s':window}


def paired_summary(rows,plan):
    """Keep each seed/start paired; differences are descriptive, not significance tests."""
    expected={(m,s,c['id'],method) for m in MOTIONS for s in plan['training_seeds']
              for c in plan['splits']['validation'] for method in ALL_METHODS}
    indexed=index_exact(rows,lambda r:(r['motion'],r['training_seed'],r['condition']['id'],r['method']),expected)
    models=[]; pairs=[]; motion_summary=[]
    for m in MOTIONS:
        for s in plan['training_seeds']:
            for method in ALL_METHODS:
                subset=[indexed[m,s,c['id'],method] for c in plan['splits']['validation']]
                models.append({'motion':m,'seed':s,'method':method,**summarize_seed(subset)})
            for c in plan['splits']['validation']:
                cid=c['id']; a,b,d=[indexed[m,s,cid,method] for method in ALL_METHODS]
                pairs.append({'motion':m,'seed':s,'condition_id':cid,
                              'bc_initial_duration_s':a['duration_s'],'bc_control_duration_s':b['duration_s'],
                              'dagger_full_duration_s':d['duration_s'],
                              'dagger_minus_initial_s':d['duration_s']-a['duration_s'],
                              'dagger_minus_control_s':d['duration_s']-b['duration_s']})
        p=[r for r in pairs if r['motion']==m]
        for method in ALL_METHODS:
            sub=[r for r in rows if r['motion']==m and r['method']==method]
            seed_means=[r['mean_duration_s'] for r in models if r['motion']==m and r['method']==method]
            motion_summary.append({'motion':m,'method':method,'episodes':len(sub),
                'successes':sum(r['success'] for r in sub),'success_rate_pct':100*sum(r['success'] for r in sub)/len(sub),
                'mean_duration_s':float(np.mean(seed_means)),
                'seed_mean_std_s':float(np.std(seed_means,ddof=1)) if len(seed_means)>1 else None,
                'mean_matched_rmse_rad':float(np.mean([r['matched_rmse_rad'] for r in sub])),
                'reported_ls_warnings':sum(r['reported_ls_warnings'] for r in sub)})
    comparisons=[]
    for m in MOTIONS:
        p=[r for r in pairs if r['motion']==m]
        for base in ('initial','control'):
            differences=[r[f'dagger_minus_{base}_s'] for r in p]
            comparisons.append({'motion':m,'comparison':f'dagger_full_minus_bc_{base}', 'pairs':len(p),
                'mean_delta_s':float(np.mean(differences)), 'longer':sum(d>1e-9 for d in differences),
                'equal':sum(abs(d)<=1e-9 for d in differences),'shorter':sum(d< -1e-9 for d in differences)})
    return models,motion_summary,pairs,comparisons


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('configs/initial_conditions_v1.json'))
    parser.add_argument('--collection',type=Path,default=Path('outputs/bc/collection_v1'))
    parser.add_argument('--training',type=Path,default=Path('outputs/bc/training_v1'))
    parser.add_argument('--baseline-validation',type=Path,default=Path('outputs/bc/validation_v1'))
    parser.add_argument('--round',type=Path,default=Path('outputs/dagger/round1_v1'))
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(4)
    plan,datasets,ch=load_collection(args.collection,args.config)
    parents=checked_models(args.training,plan,datasets,ch,args.config)
    th=sha256(args.training/'report.json')
    identities={m:input_identity(stem) for m,stem in MOTIONS.items()}
    branches,rh=checked_round(args.round,plan,parents,datasets,identities,args.config,ch,th)
    baseline,bh=checked_baseline(args.baseline_validation,plan,parents,identities,args.config,ch,th)
    experts={}
    for m in MOTIONS:
        for c,r in zip(plan['splits']['validation'],datasets[m,'validation'].metadata['episodes']):
            path=args.collection/'rollouts'/m/'validation'/f'{c["id"]}.npz'
            require(sha256(path)==r['rollout_sha256'] and sha256(path.with_suffix('.json'))==r['summary_sha256'], 'Expert validation episode changed')
            experts[m,c['id']]=validate_episode(path,c,identities[m],SOLVER_LIMIT)
    root=args.output_dir
    manifest={'schema':'g1.coursework.dagger_round1_validation.v1','role':'validation','ls_iterations':SOLVER_LIMIT,
              'config_sha256':sha256(args.config),'collection_report_sha256':ch,'training_report_sha256':th,
              'round_report_sha256':rh,'baseline_validation_report_sha256':bh,'inputs':identities,
              'models':{f'{m}/{s}/{method}':r['hash'] for (m,s,method),r in branches.items()},
              'code_sha256':{str(p):sha256(p) for p in [Path(__file__),Path('scripts/evaluate_bc.py'),Path('scripts/run_rollout.py'),*[Path(f'src/{n}.py') for n in ('environment','policies','rollout','metrics')]]}}
    mp=root/'manifest.json'
    if args.resume:
        require(read_json(mp)==manifest and not (root/'report.json').exists(),'Resume requires unchanged unfinished evaluation')
    else:
        root.mkdir(parents=True,exist_ok=False); write_json(mp,manifest)
    groups={k:[] for k in experts}
    for (m,s,cid),(ep,record) in baseline.items():
        groups[m,cid].append((ep,{'training_seed':s,'method':'bc_initial',**record}))
    jobs=list(evaluation_jobs(plan))
    for i,(m,c,s,method) in enumerate(jobs,1):
        model=branches[m,s,method]; cid=c['id']
        path=root/'rollouts'/m/f'seed_{s}'/method/f'{cid}.npz'
        print(f'DAGGER_EVAL {i}/{len(jobs)} {m} seed={s} {method} {cid}',flush=True)
        ep,record=run_student(path,MOTIONS[m],model['path'],c,{**identities[m],'policy':'student','checkpoint_sha256':model['hash']})
        groups[m,cid].append((ep,{'training_seed':s,'method':method,**record}))
        print(f'DAGGER_EVAL_DONE steps={ep.steps} success={ep.metadata["success"]} reason={ep.metadata["stop_reason"]} warnings={record["reported_ls_warnings"]}',flush=True)
    rows=[]; windows=[]
    for m in MOTIONS:
        for c in plan['splits']['validation']:
            key=m,c['id']; group=groups[key]
            require(len(group)==len(ALL_METHODS)*len(plan['training_seeds']),'Incomplete comparison group')
            r,w=matched_rows(m,c,experts[key],group); rows.extend(r); windows.append(w)
    models,motions,pairs,comparisons=paired_summary(rows,plan)
    report={'schema':'g1.coursework.dagger_round1_validation_report.v1','manifest_sha256':sha256(mp),
            'role':'validation','ls_iterations':SOLVER_LIMIT,'models':models,'motion_summary':motions,
            'paired_comparisons':comparisons,'expert':[{'motion':m,**summarize_episodes([experts[m,c['id']] for c in plan['splits']['validation']])} for m in MOTIONS],
            'expert_calls_round1':sum(r['expert_calls'] for r in branches.values()),
            'common_windows':windows,'episodes':rows,'pairs':pairs}
    write_json(root/'report.json',report)
    print('DAGGER_EVAL_RESULT '+json.dumps({k:v for k,v in report.items() if k not in ('episodes','pairs')},allow_nan=False),flush=True)
    print('DAGGER_EVAL_OK',flush=True)


if __name__=='__main__':
    main()
