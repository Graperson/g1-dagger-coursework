"""Calibrate selective DAgger from saved Full DAgger train states, without new queries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.collect_bc import SOLVER_LIMIT, input_identity, sha256, validate_episode, write_json
from scripts.evaluate_dagger_round import index_exact, read_json, require
from scripts.run_dagger_round import round_jobs
from scripts.run_solver_pilot import MOTIONS
from src.conditions import load_conditions
from src.selection import score, query_mask, empirical_threshold

CANDIDATE_QUANTILES = (0.50, 0.60, 0.70, 0.80)
PROPOSED_QUANTILE = 0.60


def read_round(root, number, plan, config, identities, *, previous=None):
    """Verify historical collection records without loading the expert targets or rerunning a state."""
    mp, lp, rp = (root / name for name in ('manifest.json','collection.json','report.json'))
    manifest, ledger, report = map(read_json, (mp, lp, rp))
    hashes = {'manifest_sha256':sha256(mp),'collection_ledger_sha256':sha256(lp),'report_sha256':sha256(rp)}
    prefix = f'g1.coursework.dagger_round{number}'
    expected = {'schema':prefix+'.v1','round':number,'role':'train','beta':0,
                'ls_iterations':SOLVER_LIMIT,'config_sha256':sha256(config),'inputs':identities}
    require(number in (1,2) and all(manifest.get(k)==v for k,v in expected.items()),'Unexpected source round manifest')
    require(ledger.get('schema')==prefix+'_collection.v1' and ledger.get('manifest_sha256')==hashes['manifest_sha256'],
            'Historical collection manifest mismatch')
    require(report.get('schema')==prefix+'_report.v1' and report.get('role')=='train' and report.get('beta')==0
            and report.get('ls_iterations')==SOLVER_LIMIT and all(report.get(k)==hashes[k] for k in ('manifest_sha256','collection_ledger_sha256')),
            'Historical report/ledger mismatch')
    if number==1:
        require(previous is None,'Round one cannot have a predecessor')
        parents = manifest['models']
    else:
        require(previous is not None,'Missing first-round source')
        require(manifest.get('round1_report_sha256')==previous['hashes']['report_sha256']
                and report.get('round1_report_sha256')==previous['hashes']['report_sha256']
                and manifest.get('round1_collection_sha256')==previous['hashes']['collection_ledger_sha256'],
                'Round-two ancestry mismatch')
        require(manifest['parents']==previous['final_hashes'],'Round-two parent checkpoints mismatch')
        parents = {f'{m}/{s}':manifest['parents'][f'{m}/{s}/dagger_full'] for m in MOTIONS for s in plan['training_seeds']}
    jobs = list(round_jobs(plan))
    keys = {(m,s,c['id']) for m,s,c in jobs}
    records = index_exact(ledger['episodes'],lambda row:(row['motion'],row['seed'],row['condition']['id']),keys)
    model_keys = {(m,s) for m,s,c in jobs}
    require(set(parents)=={f'{m}/{s}' for m,s in model_keys},'Source parent index mismatch')
    models = index_exact(report['models'],lambda row:(row['motion'],row['seed']),model_keys)
    totals = dict.fromkeys(model_keys,0)
    rows = []
    # Only training-start rollouts are opened. No expert label NPZ, no simulator.
    for m,s,c in jobs:
        row=records[m,s,c['id']]
        path=root/'rollouts'/m/f'seed_{s}'/f'{c["id"]}.npz'
        require(row['condition']==c and row['steps']==row['labels']==row['expert_calls']>0,
                'Historical train record mismatch')
        require(sha256(path)==row['rollout_sha256'] and sha256(path.with_suffix('.json'))==row['rollout_summary_sha256'],
                f'Historical rollout changed: {path}')
        identity = identities[m]
        ep = validate_episode(path,c,{**identity,'policy':'student','purpose':'dagger_full',
            'checkpoint_sha256':parents[f'{m}/{s}'],'expert_sha256':identity['checkpoint_sha256'],
            'condition_id':c['id'],'config_sha256':sha256(config),'beta':0},SOLVER_LIMIT)
        require(ep.steps==row['steps'] and ep.metadata['stop_reason']==row['stop_reason']
                and ep.metadata['success']==row['success'],'Historical episode mismatch')
        rows.append({'motion':m,'seed':s,'round':number,'condition_id':c['id'],
                     'errors':score(ep.q_ref,ep.q_actual)})
        totals[m,s]+=ep.steps
    final_hashes = {}
    for (m,s),model in models.items():
        require(model['collection_episodes']==len(plan['splits']['train']),'Incomplete model collection')
        k='expert_calls' if number==1 else 'round2_expert_calls'
        require(model[k]==totals[m,s],'Historical query count mismatch')
        if number==2:
            require(model['round1_expert_calls']==previous['totals'][m,s]
                    and model['cumulative_expert_calls']==previous['totals'][m,s]+totals[m,s],
                    'Historical cumulative count mismatch')
        branches=index_exact(model['branches'],lambda row:row['method'],{'bc_control','dagger_full'})
        for method,b in branches.items():
            expected_parent = parents[f'{m}/{s}'] if number==1 else manifest['parents'][f'{m}/{s}/{method}']
            require(b['parent_sha256']==expected_parent,'Historical checkpoint lineage mismatch')
            final_hashes[f'{m}/{s}/{method}']=b['checkpoint_sha256']
    total=sum(totals.values())
    if number==1:
        require(report['total_expert_calls']==total,'Global first-round count mismatch')
    else:
        require(report['round2_expert_calls']==total and report['round1_expert_calls']==sum(previous['totals'].values())
                and report['cumulative_expert_calls']==total+sum(previous['totals'].values()),'Global cumulative count mismatch')
    return {'hashes':hashes,'rows':rows,'totals':totals,'final_hashes':final_hashes}


def stats(rows, threshold):
    """Every visited state has equal weight; also report zero-label episodes."""
    if not rows:
        raise ValueError('Empty calibration group')
    counts=[int(np.count_nonzero(query_mask(r['errors'],threshold))) for r in rows]
    visited=sum(len(r['errors']) for r in rows)
    queried=sum(counts)
    return {'episodes':len(rows),'visited_states':visited,'would_query':queried,
            'query_fraction':queried/visited,'reduction_fraction':1-queried/visited,
            'zero_label_episodes':sum(n==0 for n in counts),'min_labels_per_episode':min(counts),
            'max_labels_per_episode':max(counts)}


def calibrate(rows):
    """Fit one fixed threshold per motion across both historical rounds and all seeds."""
    output=[]
    for m in MOTIONS:
        group=[r for r in rows if r['motion']==m]
        if not group:
            raise ValueError(f'No training states for {m}')
        pooled=np.concatenate([r['errors'] for r in group])
        candidates=[]
        for q in CANDIDATE_QUANTILES:
            tau=empirical_threshold(pooled,q)
            candidates.append({'quantile':q,'threshold_rad':tau,**stats(group,tau),
                'by_round':[{'round':n,**stats([r for r in group if r['round']==n],tau)} for n in (1,2)]})
        chosen=next(c for c in candidates if c['quantile']==PROPOSED_QUANTILE)
        tau=chosen['threshold_rad']
        breakdown=[]
        for n in (1,2):
            for s in sorted({r['seed'] for r in group}):
                subgroup=[r for r in group if r['round']==n and r['seed']==s]
                breakdown.append({'round':n,'seed':s,**stats(subgroup,tau)})
        output.append({'motion':m,'chosen_threshold_rad':tau,'chosen_quantile':PROPOSED_QUANTILE,
                       'candidates':candidates,'chosen_by_round_seed':breakdown})
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('configs/initial_conditions_v1.json'))
    parser.add_argument('--round1',type=Path,default=Path('outputs/dagger/round1_v1'))
    parser.add_argument('--round2',type=Path,default=Path('outputs/dagger/round2_v1'))
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    plan=load_conditions(args.config)
    identities={m:input_identity(stem) for m,stem in MOTIONS.items()}
    first=read_round(args.round1,1,plan,args.config,identities)
    second=read_round(args.round2,2,plan,args.config,identities,previous=first)
    models=calibrate(first['rows']+second['rows'])
    root=args.output_dir
    root.mkdir(parents=True,exist_ok=False)
    manifest={'schema':'g1.coursework.selective_calibration.v1','role':'train','source':'historical_full_dagger',
              'config_sha256':sha256(args.config),'inputs':identities,'ls_iterations':SOLVER_LIMIT,'beta':0,
              'rounds':{'1':first['hashes'],'2':second['hashes']},'quantiles':list(CANDIDATE_QUANTILES),
              'proposed_quantile':PROPOSED_QUANTILE,'quantile_rule':'nearest_rank','query_rule':'joint_rms_rad > threshold_rad',
              'weighting':'one_weight_per_visited_state','new_expert_calls':0,
              'code_sha256':{p:sha256(Path(p)) for p in ('scripts/calibrate_selection.py','src/selection.py','src/metrics.py','scripts/collect_bc.py')}}
    write_json(root/'manifest.json',manifest)
    report={'schema':'g1.coursework.selective_calibration_report.v1','manifest_sha256':sha256(root/'manifest.json'),
            'role':'train','new_expert_calls':0,'historical_episodes':len(first['rows'])+len(second['rows']),
            'historical_states':sum(first['totals'].values())+sum(second['totals'].values()),
            'interpretation':'counterfactual query counts on fixed Full DAgger trajectories, not trained Selective DAgger',
            'motions':models}
    write_json(root/'report.json',report)
    print('SELECTIVE_CALIBRATION_RESULT '+json.dumps(report,allow_nan=False),flush=True)
    print('SELECTIVE_CALIBRATION_OK',flush=True)


if __name__=='__main__':
    main()
