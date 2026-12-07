"""Round 1: full DAgger vs continued BC, equal starts and optimizer budgets."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from scripts.collect_bc import SOLVER_LIMIT, WARNING, input_identity, sha256, validate_episode, write_json
from scripts.evaluate_bc import checked_models
from scripts.run_dagger_pilot import ATOL, collect_one, compare_noninterference, pilot_jobs
from scripts.run_solver_pilot import MOTIONS
from scripts.train_bc import load_collection
from src.dagger import label_paths, load_full_labels
from src.finetuning import RoundConfig, fit_round
from src.metrics import episode_metrics
from src.policies import load_bc_policy
from src.training import evaluate_mse

EQUIVALENT_EPOCHS = 10
BATCH_SIZE = 256
METHODS = ('bc_control', 'dagger_full')


def round_jobs(plan):
    for motion in MOTIONS:
        for seed in plan['training_seeds']:
            for condition in plan['splits']['train']:
                yield motion, seed, condition


def round_config(base_samples, seed):
    steps = math.ceil(base_samples / BATCH_SIZE)
    return RoundConfig(seed=10000 + seed, updates=EQUIVALENT_EPOCHS * steps,
                       batch_size=BATCH_SIZE, report_every=steps)


def verify_dagger_pilot(root, plan, models, identities, config, collection_hash, training_hash):
    """Require a matching, successful pilot and recheck its saved pairs."""
    manifest_path = root/'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    report = json.loads((root/'report.json').read_text(encoding='utf-8'))
    required = {'schema':'g1.coursework.dagger_pilot.v1','role':'train','beta':0,
                'ls_iterations':SOLVER_LIMIT,'noninterference_atol':ATOL,'config_sha256':sha256(config),
                'collection_report_sha256':collection_hash,'training_report_sha256':training_hash,
                'inputs':identities,'models':{f'{m}/{s}': r['hash'] for (m,s),r in models.items()}}
    if any(manifest.get(k) != v for k,v in required.items()):
        raise ValueError('Pilot manifest does not match current baseline and environment')
    if (report.get('schema') != 'g1.coursework.dagger_pilot_report.v1'
            or report.get('manifest_sha256') != sha256(manifest_path)
            or report.get('all_pairs_noninterference_ok') is not True):
        raise ValueError('Pilot did not pass the noninterference gate')
    rows = report['episodes']
    indexed = {(r['motion'],r['seed'],r['condition']['id']):r for r in rows}
    jobs = list(pilot_jobs(plan))
    if len(rows) != len(jobs) or set(indexed) != {(m,s,c['id']) for m,s,c in jobs}:
        raise ValueError('Missing or duplicate pilot pairs')
    calls = 0
    for motion, seed, condition in jobs:
        row = indexed[motion,seed,condition['id']]
        folder = root/motion/f'seed_{seed}'/condition['id']
        base, labeled = folder/'student.npz', folder/'labeled.npz'
        model, identity = models[motion,seed], identities[motion]
        b = validate_episode(base, condition, {**identity,'policy':'student','checkpoint_sha256':model['hash']},SOLVER_LIMIT)
        ep, _, _, meta = load_full_labels(labeled)
        validate_episode(labeled, condition, {**identity,'expert_sha256':identity['checkpoint_sha256'],
            'checkpoint_sha256':model['hash'],'policy':'student','purpose':'dagger_full',
            'condition_id':condition['id'],'config_sha256':sha256(config),'beta':0},SOLVER_LIMIT)
        if (row['condition'] != condition or row['rollout_sha256'] != sha256(labeled)
                or row['label_sha256'] != sha256(label_paths(labeled)[0])
                or row['baseline']['rollout_sha256'] != sha256(base)
                or not compare_noninterference(b,ep,base,labeled)['noninterference_ok']
                or row['expert_calls'] != meta['expert_calls']):
            raise ValueError('Saved pilot pair failed verification')
        calls += meta['expert_calls']
    if report['total_expert_calls'] != calls:
        raise ValueError('Pilot count mismatch')
    return sha256(root/'report.json')


def train_branch(folder, method, model, train, val, additions, cfg, provenance):
    """Train from the unchanged common checkpoint; verify saved model loss."""
    folder.mkdir(parents=True, exist_ok=False)
    def progress(row):
        if row['updates'] in (0, cfg.updates) or row['updates'] % (5*cfg.report_every)==0:
            print(f'UPDATE {row["updates"]}/{cfg.updates} train_mse={row["train_mse"]:.8f} validation_mse={row["validation_mse"]:.8f}',flush=True)
    start = time.perf_counter()
    checkpoint, info = fit_round(model['path'], train, val, additions, cfg,
        extra_metadata={**provenance,'method':method,'round':1,'parent_sha256':model['hash']},on_progress=progress)
    path = folder/'final.pt'
    with path.open('xb') as f:
        torch.save(checkpoint, f)
    restored = load_bc_policy(path,'cpu')
    mse = evaluate_mse(restored,torch.as_tensor(val.observations),torch.as_tensor(val.expert_actions),cfg.batch_size)
    if abs(mse-info['final']['validation_mse']) > 1e-9:
        raise RuntimeError('Restored checkpoint validation loss mismatch')
    row = {'method':method, 'checkpoint':str(path),'checkpoint_sha256':sha256(path),
           'parent_sha256':model['hash'],'restored_validation_mse':mse,'wall_s':time.perf_counter()-start,
           **{k:v for k,v in info.items() if k!='history'}}
    write_json(folder/'history.json',{**row,'history':info['history']})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('configs/initial_conditions_v1.json'))
    parser.add_argument('--collection',type=Path,default=Path('outputs/bc/collection_v1'))
    parser.add_argument('--training',type=Path,default=Path('outputs/bc/training_v1'))
    parser.add_argument('--pilot',type=Path,default=Path('outputs/pilot/dagger_v1'))
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--resume-collection',action='store_true',help='Reuse verified collection files in an unfinished run before training starts')
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    plan,datasets,collection_hash=load_collection(args.collection,args.config)
    models=checked_models(args.training,plan,datasets,collection_hash,args.config)
    identities={m:input_identity(stem) for m,stem in MOTIONS.items()}
    for motion,identity in identities.items():
        meta=datasets[motion,'train'].metadata
        if any(identity[k]!=meta[v] for k,v in [('motion_sha256','motion_sha256'),('checkpoint_sha256','expert_sha256'),('torch_version','torch_version'),('device','device')]):
            raise ValueError('Current motion/expert/environment differs from BC collection')
    training_hash=sha256(args.training/'report.json')
    pilot_hash=verify_dagger_pilot(args.pilot,plan,models,identities,args.config,collection_hash,training_hash)
    root=args.output_dir
    cfgs={m:math.ceil(datasets[m,'train'].samples/BATCH_SIZE)*EQUIVALENT_EPOCHS for m in MOTIONS}
    manifest={'schema':'g1.coursework.dagger_round1.v1','round':1,'role':'train','beta':0,'ls_iterations':SOLVER_LIMIT,
              'config_sha256':sha256(args.config),'collection_report_sha256':collection_hash,
              'training_report_sha256':training_hash,'pilot_report_sha256':pilot_hash,'inputs':identities,
              'models':{f'{m}/{s}':v['hash'] for (m,s),v in models.items()},'methods':list(METHODS),
              'equivalent_epochs':EQUIVALENT_EPOCHS,'updates':cfgs,'batch_size':BATCH_SIZE,
              'code_sha256':{p:sha256(Path(p)) for p in ('src/finetuning.py','src/training.py','src/dagger.py','src/rollout.py',
                  'src/policies.py','src/environment.py','src/metrics.py','src/dataset.py','scripts/run_dagger_round.py',
                  'scripts/run_dagger_pilot.py','scripts/collect_dagger_episode.py')}}
    manifest_path=root/'manifest.json'
    if args.resume_collection:
        if json.loads(manifest_path.read_text(encoding='utf-8'))!=manifest or (root/'models').exists() or (root/'report.json').exists():
            parser.error('Resume only an unchanged unfinished collection, before training begins')
    else:
        root.mkdir(parents=True,exist_ok=False)
        write_json(manifest_path,manifest)
    rows=[]; collected={key:[] for key in models}
    jobs=list(round_jobs(plan))
    # Collect before training any branch. Every episode uses its initial BC parent.
    for i,(motion,seed,condition) in enumerate(jobs,1):
        model,identity=models[motion,seed],identities[motion]
        path=root/'rollouts'/motion/f'seed_{seed}'/f'{condition["id"]}.npz'
        print(f'DAGGER_COLLECT {i}/{len(jobs)} {motion} seed={seed} {condition["id"]}',flush=True)
        ep,record=collect_one(path,model,motion,condition,args.config,identity)
        _,x,y,meta=load_full_labels(path)
        if record['labels']!=len(x) or len(x)!=len(y) or meta['expert_calls']!=ep.steps:
            raise RuntimeError('Label count mismatch')
        collected[motion,seed].append((x,y))
        metrics=episode_metrics(ep)
        row={'motion':motion,'seed':seed,'condition':condition,**record,
             **{k:metrics[k] for k in ('steps','duration_s','success','stop_reason','rmse_rad')}}
        rows.append(row)
        print(f'DAGGER_COLLECT_DONE steps={ep.steps} labels={len(x)} success={row["success"]} warnings={row["reported_ls_warnings"]}',flush=True)
    # Persist the exact episode ledger, including failures, before training.
    ledger_path=root/'collection.json'
    ledger={'schema':'g1.coursework.dagger_round1_collection.v1','manifest_sha256':sha256(manifest_path),'episodes':rows}
    if ledger_path.exists():
        if json.loads(ledger_path.read_text(encoding='utf-8'))!=ledger:
            raise ValueError('Existing collection ledger mismatch')
    else:
        write_json(ledger_path,ledger)
    summaries=[]
    for motion in MOTIONS:
        train,val=datasets[motion,'train'],datasets[motion,'validation']
        for seed in plan['training_seeds']:
            model=models[motion,seed]
            group=[r for r in rows if (r['motion'],r['seed'])==(motion,seed)]
            additions=collected[motion,seed]
            if len(group)!=len(plan['splits']['train']) or len(group)!=len(additions):
                raise RuntimeError('Incomplete training conditions')
            calls=sum(r['expert_calls'] for r in group)
            if calls!=sum(len(x) for x,_ in additions):
                raise RuntimeError('Collection count mismatch')
            cfg=round_config(train.samples,seed)
            branches=[]
            for method in METHODS:
                print(f'DAGGER_TRAIN {motion} seed={seed} method={method} updates={cfg.updates}',flush=True)
                use=additions if method=='dagger_full' else []
                row=train_branch(root/'models'/motion/f'seed_{seed}'/method,method,model,train,val,use,cfg,
                                 {'collection_ledger_sha256':sha256(ledger_path),'round_manifest_sha256':sha256(manifest_path),
                                  'expert_calls':calls if method=='dagger_full' else 0})
                branches.append(row)
                if sha256(model['path'])!=model['hash']:
                    raise RuntimeError('Initial BC checkpoint changed')
            summary={'motion':motion,'seed':seed,'collection_episodes':len(group),'collection_successes':sum(r['success'] for r in group),
                     'expert_calls':calls,'reported_ls_warnings':sum(r['reported_ls_warnings'] for r in group),'branches':branches}
            summaries.append(summary)
            print('DAGGER_ROUND_MODEL_RESULT '+json.dumps(summary,allow_nan=False),flush=True)
    report={'schema':'g1.coursework.dagger_round1_report.v1','manifest_sha256':sha256(manifest_path),
            'collection_ledger_sha256':sha256(ledger_path),'beta':0,'role':'train','ls_iterations':SOLVER_LIMIT,
            'total_expert_calls':sum(r['expert_calls'] for r in summaries),'models':summaries}
    write_json(root/'report.json',report)
    print('DAGGER_ROUND_RESULT '+json.dumps(report,allow_nan=False),flush=True)
    print('DAGGER_ROUND_OK',flush=True)


if __name__=='__main__':
    main()
