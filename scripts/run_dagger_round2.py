"""Second full-DAgger round with cumulative labels and independent continued BC."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import torch

from scripts.collect_bc import SOLVER_LIMIT, input_identity, sha256, write_json
from scripts.evaluate_bc import checked_models
from scripts.evaluate_dagger_round import checked_round, index_exact, read_json, require
from scripts.run_dagger_pilot import collect_one
from scripts.run_dagger_round import METHODS, round_config, round_jobs
from scripts.run_solver_pilot import MOTIONS
from scripts.train_bc import load_collection
from src.dagger import label_paths, load_full_labels
from src.finetuning import fit_round
from src.metrics import episode_metrics
from src.policies import load_bc_policy
from src.training import evaluate_mse


def second_config(base_samples, seed):
    # A fresh but paired minibatch stream for round two; the budget is unchanged.
    return replace(round_config(base_samples, seed), seed=11000 + seed)


def branch_additions(method, previous, current):
    if method == 'bc_control':
        return []
    if method == 'dagger_full':
        return [*previous, *current]
    raise ValueError('Unknown branch')


def read_round1_labels(root, plan, parents, identities, config):
    """Read existing round-one labels only; never rerun historical queries."""
    ledger = read_json(root / 'collection.json')
    jobs = list(round_jobs(plan))
    rows = index_exact(ledger['episodes'], lambda r: (r['motion'], r['seed'], r['condition']['id']),
                       {(m,s,c['id']) for m,s,c in jobs})
    result = {key: [] for key in parents}
    for m,s,c in jobs:
        path = root/'rollouts'/m/f'seed_{s}'/f'{c["id"]}.npz'
        require(all(p.is_file() for p in (path,path.with_suffix('.json'),*label_paths(path),path.with_suffix('.log'))),
                f'Missing historical labeled episode: {path}')
        ep, record = collect_one(path, parents[m,s], m, c, config, identities[m])
        _, x, y, meta = load_full_labels(path)
        row = rows[m,s,c['id']]
        for key in ('rollout_sha256','rollout_summary_sha256','label_sha256','labels','expert_calls','reported_ls_warnings'):
            require(row[key] == record[key], f'Historical ledger mismatch: {path}, {key}')
        require(row['condition']==c and row['steps']==ep.steps==len(x)==len(y)==meta['expert_calls'],
                'Historical label alignment/count mismatch')
        result[m,s].append((x,y))
    return result


def verify_validation(root, round_hash, config, collection_hash, training_hash, branches, identities):
    """Require the round-one validation report tied to the actual trained models."""
    mp = root/'manifest.json'
    manifest, report = read_json(mp), read_json(root/'report.json')
    expected = {'schema':'g1.coursework.dagger_round1_validation.v1','role':'validation','ls_iterations':SOLVER_LIMIT,
        'round_report_sha256':round_hash,'config_sha256':sha256(config),'collection_report_sha256':collection_hash,
        'training_report_sha256':training_hash,'inputs':identities,
        'models':{f'{m}/{s}/{method}':r['hash'] for (m,s,method),r in branches.items()}}
    require(all(manifest.get(k)==v for k,v in expected.items()),'Round-one validation manifest mismatch')
    require(report.get('schema')=='g1.coursework.dagger_round1_validation_report.v1'
            and report.get('manifest_sha256')==sha256(mp) and report.get('role')=='validation'
            and report.get('ls_iterations')==SOLVER_LIMIT,'Round-one validation report mismatch')
    return sha256(root/'report.json')


def train_second_branch(folder, method, model, train, val, previous, current, cfg, provenance):
    additions = branch_additions(method, previous, current)
    prior_calls = sum(len(x) for x,_ in previous) if method=='dagger_full' else 0
    current_calls = sum(len(x) for x,_ in current) if method=='dagger_full' else 0
    require(sha256(model['path'])==model['hash'],'Parent checkpoint changed')
    folder.mkdir(parents=True,exist_ok=False)
    def progress(row):
        if row['updates'] in (0,cfg.updates) or row['updates'] % (5*cfg.report_every)==0:
            print(f'UPDATE {row["updates"]}/{cfg.updates} train_mse={row["train_mse"]:.8f} validation_mse={row["validation_mse"]:.8f}',flush=True)
    started = time.perf_counter()
    metadata = {**provenance,'method':method,'round':2,'parent_sha256':model['hash'],
        'round1_expert_calls':prior_calls,'round2_expert_calls':current_calls,'expert_calls':prior_calls+current_calls}
    checkpoint, info = fit_round(model['path'],train,val,additions,cfg,extra_metadata=metadata,on_progress=progress)
    require(abs(info['initial']['validation_mse']-model['validation_mse'])<=1e-9,'Incorrect parent loss')
    path = folder/'final.pt'
    with path.open('xb') as stream:
        torch.save(checkpoint,stream)
    restored = load_bc_policy(path,'cpu')
    mse = evaluate_mse(restored,torch.as_tensor(val.observations),torch.as_tensor(val.expert_actions),cfg.batch_size)
    require(abs(mse-info['final']['validation_mse'])<=1e-9,'Restored checkpoint loss mismatch')
    require(info['new_samples']==prior_calls+current_calls,'Cumulative label count mismatch')
    require(sha256(model['path'])==model['hash'],'Parent checkpoint changed during training')
    row = {'method':method,'checkpoint':str(path),'checkpoint_sha256':sha256(path),'parent_sha256':model['hash'],
           'round1_expert_calls':prior_calls,'round2_expert_calls':current_calls,'cumulative_expert_calls':prior_calls+current_calls,
           'restored_validation_mse':mse,'wall_s':time.perf_counter()-started,**{k:v for k,v in info.items() if k!='history'}}
    write_json(folder/'history.json',{**row,'history':info['history']})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('configs/initial_conditions_v1.json'))
    parser.add_argument('--collection',type=Path,default=Path('outputs/bc/collection_v1'))
    parser.add_argument('--training',type=Path,default=Path('outputs/bc/training_v1'))
    parser.add_argument('--round1',type=Path,default=Path('outputs/dagger/round1_v1'))
    parser.add_argument('--round1-validation',type=Path,default=Path('outputs/dagger/round1_validation_v1'))
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--resume-collection',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    plan,datasets,ch=load_collection(args.collection,args.config)
    initial=checked_models(args.training,plan,datasets,ch,args.config)
    th=sha256(args.training/'report.json')
    identities={m:input_identity(stem) for m,stem in MOTIONS.items()}
    branches,rh=checked_round(args.round1,plan,initial,datasets,identities,args.config,ch,th)
    vh=verify_validation(args.round1_validation,rh,args.config,ch,th,branches,identities)
    previous=read_round1_labels(args.round1,plan,initial,identities,args.config)
    for (m,s),pairs in previous.items():
        require(sum(len(x) for x,_ in pairs)==branches[m,s,'dagger_full']['expert_calls'],'Round-one labels do not match parent report')
    root=args.output_dir
    manifest={'schema':'g1.coursework.dagger_round2.v1','round':2,'role':'train','beta':0,'ls_iterations':SOLVER_LIMIT,
              'config_sha256':sha256(args.config),'collection_report_sha256':ch,'training_report_sha256':th,
              'round1_report_sha256':rh,'round1_collection_sha256':sha256(args.round1/'collection.json'),
              'round1_validation_report_sha256':vh,'inputs':identities,
              'parents':{f'{m}/{s}/{method}':r['hash'] for (m,s,method),r in branches.items()},'methods':list(METHODS),
              'updates':{m:second_config(datasets[m,'train'].samples,plan['training_seeds'][0]).updates for m in MOTIONS},
              'batch_size':256,'equivalent_epochs':10,'sampler_seed_offset':11000,
              'code_sha256':{p:sha256(Path(p)) for p in ('scripts/run_dagger_round2.py','scripts/run_dagger_round.py',
              'scripts/evaluate_dagger_round.py','scripts/run_dagger_pilot.py','scripts/collect_dagger_episode.py',
              'src/finetuning.py','src/training.py','src/dagger.py','src/rollout.py','src/policies.py','src/environment.py','src/metrics.py','src/dataset.py')}}
    mp=root/'manifest.json'
    if args.resume_collection:
        require(read_json(mp)==manifest and not (root/'models').exists() and not (root/'report.json').exists(),
                'Resume requires unchanged unfinished collection before training')
    else:
        root.mkdir(parents=True,exist_ok=False)
        write_json(mp,manifest)
    current={key:[] for key in initial}
    rows=[]; jobs=list(round_jobs(plan))
    # Only the round-one full DAgger policy acts during new collection.
    for i,(m,s,c) in enumerate(jobs,1):
        path=root/'rollouts'/m/f'seed_{s}'/f'{c["id"]}.npz'
        print(f'DAGGER_R2_COLLECT {i}/{len(jobs)} {m} seed={s} {c["id"]}',flush=True)
        ep,record=collect_one(path,branches[m,s,'dagger_full'],m,c,args.config,identities[m])
        _,x,y,meta=load_full_labels(path)
        require(ep.steps==len(x)==len(y)==record['expert_calls']==meta['labels'],'Round-two labels misaligned')
        current[m,s].append((x,y))
        metrics=episode_metrics(ep)
        row={'motion':m,'seed':s,'condition':c,**record,**{k:metrics[k] for k in ('steps','duration_s','success','stop_reason','rmse_rad')}}
        rows.append(row)
        print(f'DAGGER_R2_COLLECT_DONE steps={ep.steps} labels={len(x)} success={row["success"]} warnings={row["reported_ls_warnings"]}',flush=True)
    lp=root/'collection.json'
    ledger={'schema':'g1.coursework.dagger_round2_collection.v1','manifest_sha256':sha256(mp),'episodes':rows}
    if lp.exists():
        require(read_json(lp)==ledger,'Round-two existing ledger mismatch')
    else:
        write_json(lp,ledger)
    summaries=[]
    for m,s in initial:
        train,val=datasets[m,'train'],datasets[m,'validation']
        group=[r for r in rows if (r['motion'],r['seed'])==(m,s)]
        n1=sum(len(x) for x,_ in previous[m,s]); n2=sum(len(x) for x,_ in current[m,s])
        require(len(group)==len(plan['splits']['train']) and n2==sum(r['expert_calls'] for r in group),'Incomplete round-two collection')
        cfg=second_config(train.samples,s)
        trained=[]
        for method in METHODS:
            print(f'DAGGER_R2_TRAIN {m} seed={s} method={method} updates={cfg.updates}',flush=True)
            row=train_second_branch(root/'models'/m/f'seed_{s}'/method,method,branches[m,s,method],train,val,
                    previous[m,s],current[m,s],cfg,{'initial_bc_sha256':initial[m,s]['hash'],
                    'round1_collection_ledger_sha256':manifest['round1_collection_sha256'],
                    'collection_ledger_sha256':sha256(lp),'round_manifest_sha256':sha256(mp)})
            trained.append(row)
        summary={'motion':m,'seed':s,'collection_episodes':len(group),'collection_successes':sum(r['success'] for r in group),
                 'round1_expert_calls':n1,'round2_expert_calls':n2,'cumulative_expert_calls':n1+n2,
                 'reported_ls_warnings':sum(r['reported_ls_warnings'] for r in group),'branches':trained}
        summaries.append(summary)
        print('DAGGER_R2_MODEL_RESULT '+json.dumps(summary,allow_nan=False),flush=True)
    report={'schema':'g1.coursework.dagger_round2_report.v1','manifest_sha256':sha256(mp),
            'collection_ledger_sha256':sha256(lp),'round1_report_sha256':rh,'beta':0,'role':'train','ls_iterations':SOLVER_LIMIT,
            **{key:sum(r[key] for r in summaries) for key in ('round1_expert_calls','round2_expert_calls','cumulative_expert_calls')},
            'models':summaries}
    write_json(root/'report.json',report)
    print('DAGGER_R2_RESULT '+json.dumps(report,allow_nan=False),flush=True)
    print('DAGGER_R2_OK',flush=True)


if __name__=='__main__':
    main()
