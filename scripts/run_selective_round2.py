"""Second selective DAgger round: collect from its own learner and accumulate only sparse labels."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import torch

from scripts.collect_bc import SOLVER_LIMIT, input_identity, sha256, write_json
from scripts.evaluate_bc import checked_models
from scripts.evaluate_dagger_round import index_exact, read_json, require
from scripts.run_dagger_pilot import ATOL, pilot_jobs
from scripts.run_dagger_round import round_config, round_jobs
from scripts.run_dagger_round2 import second_config
from scripts.run_selective_pilot import checked_calibration, collect_one, summarize
from scripts.run_selective_round import (METHOD, accounting, checked_pilot, collect_checked,
    job_key, nonempty_pairs, relative_path, require_saved_episode)
from scripts.run_solver_pilot import MOTIONS
from scripts.train_bc import load_collection
from src.finetuning import fit_round
from src.metrics import episode_metrics
from src.policies import load_bc_policy
from src.selective_dagger import load_selective_labels
from src.training import evaluate_mse


def checked_selective_parent(path, row, initial, train, val, motion, seed, calls, mh, lh, cal_hash, tau):
    """Check the exact sparse parent, fixed budget, loss history and normalization."""
    cfg = round_config(train.samples, seed)
    expected = {'method': METHOD, 'parent_sha256': initial['hash'], 'base_samples': train.samples,
        'new_samples': calls, 'train_samples': train.samples+calls, 'validation_samples': val.samples,
        'updates': cfg.updates, 'batch_size': cfg.batch_size, 'sample_draws': cfg.updates*cfg.batch_size}
    require(all(row.get(k)==v for k,v in expected.items()), 'Invalid selective parent lineage or budget')
    require(sha256(path)==row['checkpoint_sha256'], 'Selective parent hash mismatch')
    meta = torch.load(path, map_location='cpu', weights_only=True)['metadata']
    origin = torch.load(initial['path'], map_location='cpu', weights_only=True)['metadata']
    inherited = ('motion','training_seed','motion_sha256','expert_sha256','train_sha256',
        'validation_sha256','ls_iterations','hidden_dims','mean','std','normalization_eps')
    require(all(meta.get(k)==origin.get(k) for k in inherited), 'Selective parent normalization or identity changed')
    expected_meta = {'motion':motion,'training_seed':seed,'method':METHOD,'round':1,
        'parent_sha256':initial['hash'],'round_config':vars(cfg),'round_updates':cfg.updates,
        'round_manifest_sha256':mh,'collection_ledger_sha256':lh,'calibration_report_sha256':cal_hash,
        'threshold_rad':tau,'expert_calls':calls,'checkpoint_selection':'final_fixed_updates',
        'optimizer_reset':True,'sampling':'uniform_with_replacement','ls_iterations':SOLVER_LIMIT}
    require(all(meta.get(k)==v for k,v in expected_meta.items()), 'Unexpected selective parent metadata')
    history = read_json(path.with_name('history.json'))
    require(all(history.get(k)==v for k,v in row.items()), 'Selective parent history/report mismatch')
    h = history['history']
    require([r['updates'] for r in h]==[0,*range(cfg.report_every,cfg.updates,cfg.report_every),cfg.updates]
        and h[0]==row['initial'] and h[-1]==row['final'], 'Invalid selective parent history')
    require(all(math.isfinite(r[k]) and r[k]>=0 for r in h for k in ('base_train_mse','train_mse','validation_mse')),
        'Nonfinite selective parent loss')
    require(abs(h[0]['validation_mse']-initial['validation_mse'])<=1e-9, 'Initial validation loss mismatch')
    policy = load_bc_policy(path,'cpu')
    mse = evaluate_mse(policy,torch.as_tensor(val.observations),torch.as_tensor(val.expert_actions),cfg.batch_size)
    require(abs(mse-row['restored_validation_mse'])<=1e-9 and abs(mse-h[-1]['validation_mse'])<=1e-9,
        'Restored selective parent loss mismatch')
    return {'path':path,'hash':row['checkpoint_sha256'],'validation_mse':mse,'expert_calls':calls}


def checked_round1(root, pilot, full1, calibration, plan, initial, datasets, identities, config,
                   collection_hash, training_hash, thresholds, cal_hash):
    """Reopen all historical records; a missing file must never trigger a new query."""
    mp, lp, rp = (root/name for name in ('manifest.json','collection.json','report.json'))
    manifest, ledger, report = map(read_json,(mp,lp,rp))
    mh, lh = sha256(mp), sha256(lp)
    full_hash = sha256(full1/'report.json')
    pilot_rows, ph = checked_pilot(pilot,plan,initial,identities,config,collection_hash,
        training_hash,full_hash,cal_hash,thresholds)
    expected = {'schema':'g1.coursework.selective_round1.v1','round':1,'role':'train','beta':0,
        'ls_iterations':SOLVER_LIMIT,'noninterference_atol':ATOL,'config_sha256':sha256(config),
        'collection_report_sha256':collection_hash,'training_report_sha256':training_hash,
        'pilot_report_sha256':ph,'full_round1_report_sha256':full_hash,'calibration_report_sha256':cal_hash,
        'inputs':identities,'models':{f'{m}/{s}':r['hash'] for (m,s),r in initial.items()},
        'method':METHOD,'thresholds_rad':thresholds,'batch_size':256,'sampler_seed_offset':10000,
        'updates':{m:round_config(datasets[m,'train'].samples,plan['training_seeds'][0]).updates for m in MOTIONS}}
    require(all(manifest.get(k)==v for k,v in expected.items()), 'Selective round-one manifest mismatch')
    for p in ('src/environment.py','src/policies.py','src/rollout.py','src/metrics.py','src/selection.py',
              'src/selective_dagger.py','src/finetuning.py','src/training.py','src/dataset.py'):
        require(manifest['code_sha256'].get(p)==sha256(Path(p)), f'Code changed since selective round one: {p}')
    require(ledger.get('schema')=='g1.coursework.selective_round1_collection.v1'
        and ledger.get('manifest_sha256')==mh, 'Selective round-one ledger mismatch')
    expected_report = {'schema':'g1.coursework.selective_round1_report.v1','manifest_sha256':mh,
        'collection_ledger_sha256':lh,'role':'train','beta':0,'ls_iterations':SOLVER_LIMIT,
        'thresholds_rad':thresholds,'calibration_report_sha256':cal_hash,'pilot_report_sha256':ph,
        'all_pairs_selection_ok':True,'reported_ls_warnings':0}
    require(all(report.get(k)==v for k,v in expected_report.items()), 'Selective round-one report mismatch')
    jobs = list(round_jobs(plan))
    indexed = index_exact(ledger['episodes'],job_key,{(m,s,c['id']) for m,s,c in jobs})
    previous = {key:[] for key in initial}
    rows = []
    for m,s,c in jobs:
        key = (m,s,c['id']); rel = relative_path(m,s,c)
        is_pilot = key in pilot_rows
        saved = (pilot if is_pilot else root)/rel
        require_saved_episode(saved)
        row,pair = collect_checked(saved,full1/rel,initial[m,s],m,s,c,config,identities[m],
            thresholds[m],calibration/'report.json',pilot_rows.get(key))
        require(row==indexed[key], f'Selective round-one ledger row mismatch: {saved}')
        rows.append(row); previous[m,s].append(pair)
    totals = accounting(rows)
    require(all(report.get(k)==v for k,v in totals.items()), 'Selective round-one totals mismatch')
    models = index_exact(report['models'],lambda r:(r['motion'],r['seed']),initial)
    parents = {}
    for (m,s),model in initial.items():
        group = accounting([r for r in rows if (r['motion'],r['seed'])==(m,s)])
        require(all(models[m,s].get(k)==v for k,v in group.items()), 'Selective model totals mismatch')
        b = index_exact(models[m,s]['branches'],lambda r:r['method'],{METHOD})[METHOD]
        path = root/'models'/m/f'seed_{s}'/METHOD/'final.pt'
        parents[m,s] = checked_selective_parent(path,b,model,datasets[m,'train'],datasets[m,'validation'],
            m,s,group['expert_calls'],mh,lh,cal_hash,thresholds[m])
    return parents,previous,sha256(rp)


def collect_current(path, model, motion, seed, condition, config, identity, tau, cal_report):
    """No comparison to Full DAgger: the second-round learner is different."""
    ep,record = collect_one(path,model,motion,condition,config,identity,tau,cal_report)
    _,x,y,meta = load_selective_labels(path)
    require(len(x)==len(y)==record['labels']==record['expert_calls']==meta['expert_calls']<=ep.steps,
        'Second-round sparse count mismatch')
    require(record['reported_ls_warnings']==0, f'Solver warnings require review: {path}')
    metrics = episode_metrics(ep)
    row = {'motion':motion,'seed':seed,'condition':condition,'threshold_rad':tau,**record,
        **{k:metrics[k] for k in ('steps','duration_s','success','stop_reason','rmse_rad')},'selection_ok':True}
    return row,(x,y)


def cumulative_stats(previous,current,rows):
    """Count both actual calls and visited states without double charging round one."""
    old = sum(len(x) for x,_ in nonempty_pairs(previous))
    new = sum(len(x) for x,_ in nonempty_pairs(current))
    stats = summarize(rows)
    require(new==stats['expert_calls']==stats['labels'], 'Current sparse count mismatch')
    stats['all_selection_ok'] = stats.pop('all_pairs_selection_ok')
    return {**stats,'round1_expert_calls':old,'round2_expert_calls':new,'cumulative_expert_calls':old+new}


def train_second(folder,model,train,val,previous,current,cfg,provenance):
    """Keep the same optimizer reset, sampler seed and fixed updates as full round two."""
    previous,current = nonempty_pairs(previous),nonempty_pairs(current)
    old,new = (sum(len(x) for x,_ in pairs) for pairs in (previous,current))
    require(old==model['expert_calls'] and sha256(model['path'])==model['hash'], 'Wrong sparse parent or prior count')
    folder.mkdir(parents=True,exist_ok=False)
    def progress(r):
        if r['updates'] in (0,cfg.updates) or r['updates']%(5*cfg.report_every)==0:
            print(f'UPDATE {r["updates"]}/{cfg.updates} train_mse={r["train_mse"]:.8f} validation_mse={r["validation_mse"]:.8f}',flush=True)
    started=time.perf_counter()
    extra={**provenance,'method':METHOD,'round':2,'parent_sha256':model['hash'],
        'round1_expert_calls':old,'round2_expert_calls':new,'expert_calls':old+new}
    checkpoint,info=fit_round(model['path'],train,val,[*previous,*current],cfg,extra_metadata=extra,on_progress=progress)
    require(abs(info['initial']['validation_mse']-model['validation_mse'])<=1e-9,'Incorrect selective parent loss')
    path=folder/'final.pt'
    with path.open('xb') as f:
        torch.save(checkpoint,f)
    policy=load_bc_policy(path,'cpu')
    mse=evaluate_mse(policy,torch.as_tensor(val.observations),torch.as_tensor(val.expert_actions),cfg.batch_size)
    require(abs(mse-info['final']['validation_mse'])<=1e-9,'Restored checkpoint loss mismatch')
    require(info['new_samples']==old+new and sha256(model['path'])==model['hash'],'Sparse cumulative count or parent changed')
    row={'method':METHOD,'checkpoint':str(path),'checkpoint_sha256':sha256(path),'parent_sha256':model['hash'],
        'round1_expert_calls':old,'round2_expert_calls':new,'cumulative_expert_calls':old+new,
        'restored_validation_mse':mse,'wall_s':time.perf_counter()-started,**{k:v for k,v in info.items() if k!='history'}}
    write_json(folder/'history.json',{**row,'history':info['history']})
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for flag,default in [('config','configs/initial_conditions_v1.json'),('collection','outputs/bc/collection_v1'),
        ('training','outputs/bc/training_v1'),('full-round1','outputs/dagger/round1_v1'),
        ('full-round2','outputs/dagger/round2_v1'),('calibration','outputs/selective/calibration_v1'),
        ('pilot','outputs/pilot/selective_v1'),('round1','outputs/selective/round1_v1')]:
        parser.add_argument('--'+flag,type=Path,default=Path(default))
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--resume-collection',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    plan,datasets,ch=load_collection(args.collection,args.config)
    initial=checked_models(args.training,plan,datasets,ch,args.config)
    th=sha256(args.training/'report.json')
    identities={m:input_identity(stem) for m,stem in MOTIONS.items()}
    thresholds,cal_hash=checked_calibration(args.calibration,args.full_round1,args.full_round2,plan,args.config,identities)
    parents,previous,rh=checked_round1(args.round1,args.pilot,args.full_round1,args.calibration,plan,initial,datasets,
        identities,args.config,ch,th,thresholds,cal_hash)
    root=args.output_dir
    manifest={'schema':'g1.coursework.selective_round2.v1','round':2,'role':'train','beta':0,'ls_iterations':SOLVER_LIMIT,
        'config_sha256':sha256(args.config),'collection_report_sha256':ch,'training_report_sha256':th,
        'round1_report_sha256':rh,'round1_collection_sha256':sha256(args.round1/'collection.json'),
        'calibration_report_sha256':cal_hash,'full_round2_report_sha256':sha256(args.full_round2/'report.json'),
        'thresholds_rad':thresholds,'inputs':identities,'method':METHOD,
        'parents':{f'{m}/{s}':r['hash'] for (m,s),r in parents.items()},'batch_size':256,'sampler_seed_offset':11000,
        'updates':{m:second_config(datasets[m,'train'].samples,plan['training_seeds'][0]).updates for m in MOTIONS},
        'code_sha256':{p:sha256(Path(p)) for p in ('scripts/run_selective_round2.py','scripts/run_selective_round.py',
            'scripts/run_selective_pilot.py','scripts/collect_selective_episode.py','scripts/run_dagger_round2.py',
            'src/selective_dagger.py','src/selection.py','src/finetuning.py','src/training.py','src/dataset.py',
            'src/environment.py','src/policies.py','src/rollout.py','src/metrics.py')}}
    mp=root/'manifest.json'
    if args.resume_collection:
        require(read_json(mp)==manifest and not (root/'models').exists() and not (root/'report.json').exists(),
            'Resume only unchanged unfinished collection before training')
    else:
        root.mkdir(parents=True,exist_ok=False); write_json(mp,manifest)
    rows=[]; current={key:[] for key in parents}; jobs=list(round_jobs(plan))
    for i,(m,s,c) in enumerate(jobs,1):
        print(f'SELECTIVE_R2_COLLECT {i}/{len(jobs)} {m} seed={s} {c["id"]}',flush=True)
        model=parents[m,s]
        require(sha256(model['path'])==model['hash'],'Selective parent changed before collection')
        row,pair=collect_current(root/relative_path(m,s,c),model,m,s,c,args.config,identities[m],thresholds[m],args.calibration/'report.json')
        rows.append(row); current[m,s].append(pair)
        print(f'SELECTIVE_R2_COLLECT_DONE steps={row["steps"]} labels={row["labels"]} success={row["success"]}',flush=True)
    lp=root/'collection.json'
    ledger={'schema':'g1.coursework.selective_round2_collection.v1','manifest_sha256':sha256(mp),'episodes':rows}
    if lp.exists():
        require(read_json(lp)==ledger,'Existing collection ledger differs')
    else:
        write_json(lp,ledger)
    summaries=[]
    for m in MOTIONS:
        train,val=datasets[m,'train'],datasets[m,'validation']
        for s in plan['training_seeds']:
            group=cumulative_stats(previous[m,s],current[m,s],[r for r in rows if (r['motion'],r['seed'])==(m,s)])
            cfg=second_config(train.samples,s)
            print(f'SELECTIVE_R2_TRAIN {m} seed={s} updates={cfg.updates}',flush=True)
            branch=train_second(root/'models'/m/f'seed_{s}'/METHOD,parents[m,s],train,val,previous[m,s],current[m,s],cfg,
                {'collection_ledger_sha256':sha256(lp),'round_manifest_sha256':sha256(mp),
                 'round1_report_sha256':rh,'calibration_report_sha256':cal_hash,'threshold_rad':thresholds[m]})
            require(branch['new_samples']==group['cumulative_expert_calls'],'Sparse training count mismatch')
            row={'motion':m,'seed':s,**group,'branches':[branch]}; summaries.append(row)
            print('SELECTIVE_R2_MODEL_RESULT '+json.dumps(row,allow_nan=False),flush=True)
    totals=cumulative_stats([p for ps in previous.values() for p in ps],[p for ps in current.values() for p in ps],rows)
    require(sha256(args.full_round2/'report.json')==manifest['full_round2_report_sha256'],
        'Full round-two report changed during collection')
    full_report=read_json(args.full_round2/'report.json')
    full_calls=full_report['cumulative_expert_calls']
    report={'schema':'g1.coursework.selective_round2_report.v1','manifest_sha256':sha256(mp),
        'collection_ledger_sha256':sha256(lp),'round1_report_sha256':rh,'role':'train','beta':0,
        'ls_iterations':SOLVER_LIMIT,'thresholds_rad':thresholds,'calibration_report_sha256':cal_hash,**totals,
        'full_cumulative_expert_calls':full_calls,'cumulative_reduction_vs_full':1-totals['cumulative_expert_calls']/full_calls,
        'models':summaries}
    write_json(root/'report.json',report)
    print('SELECTIVE_R2_RESULT '+json.dumps(report,allow_nan=False),flush=True)
    print('SELECTIVE_R2_OK',flush=True)


if __name__=='__main__':
    main()
