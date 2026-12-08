"""Verify true sparse querying against fixed first-round Full DAgger trajectories."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from scripts.calibrate_selection import (CANDIDATE_QUANTILES, PROPOSED_QUANTILE,
                                         calibrate, read_round)
from scripts.collect_bc import SOLVER_LIMIT, WARNING, input_identity, sha256, validate_episode, write_json
from scripts.evaluate_bc import checked_models
from scripts.evaluate_dagger_round import require
from scripts.run_dagger_pilot import ATOL, compare_noninterference, pilot_jobs
from scripts.run_solver_pilot import MOTIONS
from scripts.train_bc import load_collection
from src.dagger import label_paths
from src.metrics import episode_metrics
from src.selection import score, query_mask
from src.selective_dagger import load_selective_labels


def checked_calibration(root, first_root, second_root, plan, config, identities):
    """Recheck source hashes and fit; do not load historical expert targets."""
    mp, rp = root/'manifest.json', root/'report.json'
    manifest, report = (json.loads(p.read_text(encoding='utf-8')) for p in (mp,rp))
    expected = {'schema':'g1.coursework.selective_calibration.v1','role':'train',
                'source':'historical_full_dagger','config_sha256':sha256(config),
                'inputs':identities,'ls_iterations':SOLVER_LIMIT,'beta':0,
                'quantiles':list(CANDIDATE_QUANTILES),'proposed_quantile':PROPOSED_QUANTILE,
                'quantile_rule':'nearest_rank','query_rule':'joint_rms_rad > threshold_rad',
                'weighting':'one_weight_per_visited_state','new_expert_calls':0}
    require(all(manifest.get(k)==v for k,v in expected.items()),'Calibration manifest mismatch')
    first = read_round(first_root,1,plan,config,identities)
    second = read_round(second_root,2,plan,config,identities,previous=first)
    require(manifest['rounds']=={'1':first['hashes'],'2':second['hashes']},'Calibration source hashes mismatch')
    rows = first['rows']+second['rows']
    expected_report = {'schema':'g1.coursework.selective_calibration_report.v1',
                       'manifest_sha256':sha256(mp),'role':'train','new_expert_calls':0,
                       'historical_episodes':len(rows),'historical_states':sum(len(r['errors']) for r in rows),
                       'interpretation':'counterfactual query counts on fixed Full DAgger trajectories, not trained Selective DAgger',
                       'motions':calibrate(rows)}
    require(report==expected_report,'Calibration report does not match historical trajectories')
    return {r['motion']:r['chosen_threshold_rad'] for r in report['motions']}, sha256(rp)


def collect_one(path, model, motion, condition, config, identity, threshold, calibration_report):
    """Run in a separate process and validate the saved sparse records."""
    log = path.with_suffix('.log')
    files = (path,path.with_suffix('.json'),*label_paths(path),log)
    if any(p.exists() for p in files):
        if not all(p.is_file() for p in files) or 'SELECTIVE_EPISODE_OK' not in log.read_text(encoding='utf-8',errors='replace').splitlines():
            raise RuntimeError(f'Incomplete selective episode: {path}; preserve before retry')
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        command = [sys.executable,'-m','scripts.collect_selective_episode','--config',str(config),
                   '--motion',motion,'--condition',condition['id'],'--student',str(model['path']),
                   '--threshold-rad',repr(threshold),'--calibration-report',str(calibration_report),'--output',str(path)]
        with log.open('x',encoding='utf-8') as stream:
            subprocess.run(command,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONUNBUFFERED':'1'},
                           stdout=stream,stderr=subprocess.STDOUT,check=True)
    ep, obs, labels, meta = load_selective_labels(path)
    validate_episode(path,condition,{**identity,'expert_sha256':identity['checkpoint_sha256'],
                     'checkpoint_sha256':model['hash'],'policy':'student','purpose':'dagger_selective',
                     'condition_id':condition['id'],'config_sha256':sha256(config),'beta':0,
                     'threshold_rad':threshold,'calibration_report_sha256':sha256(calibration_report)},SOLVER_LIMIT)
    warnings = log.read_text(encoding='utf-8',errors='replace').lower().count(WARNING)
    return ep, {'expert_calls':meta['expert_calls'],'labels':meta['labels'],
                'label_sha256':meta['labels_sha256'],'rollout_sha256':meta['rollout_sha256'],
                'rollout_summary_sha256':meta['rollout_summary_sha256'],'rollout':str(path),
                'reported_ls_warnings':warnings}


def compare_selection(baseline, selected, baseline_path, selected_path, threshold, calls):
    """Check both the physical trajectory and query decisions against history."""
    comparison = compare_noninterference(baseline,selected,baseline_path,selected_path)
    expected_mask = query_mask(score(baseline.q_ref,baseline.q_actual),threshold)
    actual_mask = query_mask(score(selected.q_ref,selected.q_actual),threshold)
    same_mask = bool(np.array_equal(expected_mask,actual_mask))
    return {**comparison,'historical_would_query':int(np.count_nonzero(expected_mask)),
            'same_query_mask':same_mask,'selection_ok':bool(comparison['noninterference_ok'] and same_mask
                                            and calls==int(np.count_nonzero(actual_mask)))}


def summarize(rows):
    steps = sum(r['steps'] for r in rows)
    calls = sum(r['expert_calls'] for r in rows)
    return {'episodes':len(rows),'visited_states':steps,'expert_calls':calls,'labels':sum(r['labels'] for r in rows),
            'skipped_queries':steps-calls,'query_fraction':calls/steps,'reduction_fraction':1-calls/steps,
            'zero_label_episodes':sum(r['labels']==0 for r in rows),'successes':sum(r['success'] for r in rows),
            'all_pairs_selection_ok':all(r['selection_ok'] for r in rows),
            'reported_ls_warnings':sum(r['reported_ls_warnings'] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('configs/initial_conditions_v1.json'))
    parser.add_argument('--collection',type=Path,default=Path('outputs/bc/collection_v1'))
    parser.add_argument('--training',type=Path,default=Path('outputs/bc/training_v1'))
    parser.add_argument('--round1',type=Path,default=Path('outputs/dagger/round1_v1'))
    parser.add_argument('--round2',type=Path,default=Path('outputs/dagger/round2_v1'))
    parser.add_argument('--calibration',type=Path,default=Path('outputs/selective/calibration_v1'))
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    plan,datasets,collection_hash = load_collection(args.collection,args.config)
    models = checked_models(args.training,plan,datasets,collection_hash,args.config)
    identities = {m:input_identity(stem) for m,stem in MOTIONS.items()}
    thresholds,calibration_hash = checked_calibration(args.calibration,args.round1,args.round2,plan,args.config,identities)
    # The historical source has already been checked by checked_calibration.
    # Verify it used exactly the same initial BC checkpoint identities.
    source_manifest = json.loads((args.round1/'manifest.json').read_text(encoding='utf-8'))
    model_hashes = {f'{m}/{s}':r['hash'] for (m,s),r in models.items()}
    require(source_manifest['models']==model_hashes,'Historical first-round initial weights mismatch')
    root = args.output_dir
    manifest = {'schema':'g1.coursework.selective_pilot.v1','role':'train','beta':0,
                'ls_iterations':SOLVER_LIMIT,'noninterference_atol':ATOL,'config_sha256':sha256(args.config),
                'collection_report_sha256':collection_hash,'training_report_sha256':sha256(args.training/'report.json'),
                'calibration_report_sha256':calibration_hash,'full_round1_report_sha256':sha256(args.round1/'report.json'),
                'thresholds_rad':thresholds,'models':model_hashes,'inputs':identities,
                'code_sha256':{p:sha256(Path(p)) for p in ('scripts/run_selective_pilot.py','scripts/collect_selective_episode.py',
                  'src/selective_dagger.py','src/selection.py','src/rollout.py','src/environment.py','src/policies.py','src/metrics.py')}}
    mp = root/'manifest.json'
    if args.resume:
        if json.loads(mp.read_text(encoding='utf-8'))!=manifest or (root/'report.json').exists():
            parser.error('Resume requires an unchanged unfinished pilot')
    else:
        root.mkdir(parents=True,exist_ok=False)
        write_json(mp,manifest)
    rows=[]
    jobs=list(pilot_jobs(plan))
    for i,(motion,seed,condition) in enumerate(jobs,1):
        identity,model = identities[motion],models[motion,seed]
        tau = thresholds[motion]
        rel = Path('rollouts')/motion/f'seed_{seed}'/f'{condition["id"]}.npz'
        baseline_path,path = args.round1/rel,root/rel
        baseline = validate_episode(baseline_path,condition,{**identity,'policy':'student','purpose':'dagger_full',
            'expert_sha256':identity['checkpoint_sha256'],'checkpoint_sha256':model['hash'],'beta':0,
            'condition_id':condition['id'],'config_sha256':sha256(args.config)},SOLVER_LIMIT)
        print(f'SELECTIVE_PILOT {i}/{len(jobs)} {motion} seed={seed} {condition["id"]}',flush=True)
        ep,info = collect_one(path,model,motion,condition,args.config,identity,tau,args.calibration/'report.json')
        cmp = compare_selection(baseline,ep,baseline_path,path,tau,info['expert_calls'])
        metrics=episode_metrics(ep)
        row={'motion':motion,'seed':seed,'condition':condition,'threshold_rad':tau,
             'historical_rollout_sha256':sha256(baseline_path),'historical_summary_sha256':sha256(baseline_path.with_suffix('.json')),
             **info,**cmp,**{k:metrics[k] for k in ('steps','duration_s','success','stop_reason','rmse_rad')}}
        rows.append(row)
        print(f'SELECTIVE_PILOT_DONE steps={ep.steps} labels={info["labels"]} noninterference={cmp["noninterference_ok"]} mask={cmp["same_query_mask"]} warnings={info["reported_ls_warnings"]}',flush=True)
    summary=summarize(rows)
    report={'schema':'g1.coursework.selective_pilot_report.v1','manifest_sha256':sha256(mp),'role':'train','beta':0,
            'ls_iterations':SOLVER_LIMIT,'calibration_report_sha256':calibration_hash,'thresholds_rad':thresholds,
            **summary,'models':[{'motion':m,'seed':s,**summarize([r for r in rows if r['motion']==m and r['seed']==s])}
                          for m in MOTIONS for s in plan['training_seeds']],'episodes_detail':rows}
    write_json(root/'report.json',report)
    print('SELECTIVE_PILOT_RESULT '+json.dumps({k:v for k,v in report.items() if k!='episodes_detail'},allow_nan=False),flush=True)
    ok=summary['all_pairs_selection_ok'] and summary['reported_ls_warnings']==0
    print('SELECTIVE_PILOT_OK' if ok else 'SELECTIVE_PILOT_REVIEW',flush=True)
    if not ok:
        raise SystemExit(2)


if __name__=='__main__':
    main()
