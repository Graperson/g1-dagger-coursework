"""Run the frozen, held-out comparison; no training or expert labels for students."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.collect_bc import SOLVER_LIMIT, collect_one, input_identity, sha256, validate_episode, write_json
from scripts.evaluate_bc import run_student
from scripts.evaluate_dagger_round import index_exact, matched_rows, read_json, require
from scripts.evaluate_methods import METHODS, engineering_screen, summarize_comparison
from scripts.run_solver_pilot import MOTIONS
from src.conditions import STRATA, load_conditions
from src.metrics import summarize_episodes
from src.policies import load_bc_policy

CONFIG = Path('configs/initial_conditions_v1.json')
PROTOCOL = Path('configs/final_test_v1.json')
VALIDATION_SUMMARY = Path('results/checks/methods_validation_summary.json')
SOURCES = {
    'collection': 'outputs/bc/collection_v1', 'training': 'outputs/bc/training_v1',
    'baseline_validation': 'outputs/bc/validation_v1', 'full_r1': 'outputs/dagger/round1_v1',
    'full_r2': 'outputs/dagger/round2_v1', 'full_validation_r1': 'outputs/dagger/round1_validation_v1',
    'full_validation_r2': 'outputs/dagger/round2_validation_v1', 'calibration': 'outputs/selective/calibration_v1',
    'selective_r1': 'outputs/selective/round1_v1', 'selective_r2': 'outputs/selective/round2_v1',
    'random_r1': 'outputs/random/round1_v1', 'random_r2': 'outputs/random/round2_v1',
}
BRANCH_ROOTS = {'bc_control': SOURCES['full_r2'], 'dagger_full': SOURCES['full_r2'],
                'dagger_selective': SOURCES['selective_r2'], 'dagger_random': SOURCES['random_r2']}


def model_path(motion, seed, method):
    if method == 'bc_initial':
        return Path(SOURCES['training']) / motion / f'seed_{seed}' / 'best.pt'
    return Path(BRANCH_ROOTS[method]) / 'models' / motion / f'seed_{seed}' / method / 'final.pt'


def test_groups(plan):
    """All and only the frozen test conditions; do not sample new starts."""
    for motion in MOTIONS:
        for c in plan['splits']['test']:
            require(c['id'].startswith('test_'), 'Non-test start in final schedule')
            yield motion, c


def student_jobs(plan):
    for m, c in test_groups(plan):
        for s in plan['training_seeds']:
            for method in METHODS:
                yield m, c, s, method


def verify_report_identity(manifest, report, summary, manifest_hash, config_hash, protocol, identities):
    """Anchor this experiment to the completed, previously reported validation run."""
    require(protocol['schema'] == 'g1.coursework.final_test_protocol.v1', 'Unknown final protocol')
    require(config_hash == protocol['config_sha256'], 'Frozen condition plan changed')
    require(manifest_hash == protocol['validation_manifest_sha256'], 'Frozen validation manifest changed')
    expected = {'schema':'g1.coursework.methods_validation.v1', 'role':'validation',
                'ls_iterations':SOLVER_LIMIT, 'config_sha256':config_hash, 'inputs':identities,
                'methods':list(METHODS), 'all_budgets_matched':True}
    require(all(manifest.get(k)==v for k,v in expected.items()), 'Validation manifest incompatible')
    require(report.get('schema')=='g1.coursework.methods_validation_report.v1'
            and report.get('manifest_sha256')==manifest_hash and report.get('role')=='validation', 'Validation report incompatible')
    require({k:v for k,v in report.items() if k not in ('episodes','pairs')} == summary,
            'Validation report differs from reported results')
    require(protocol['targets']=={'minimum_label_reduction_fraction':.5,'minimum_duration_ratio':.9,
            'minimum_success_delta_pp':-10}, 'Engineering targets changed')
    require(protocol['rounds']==2 and protocol['methods']==list(METHODS) and protocol['role']=='test', 'Final protocol changed')


def checked_inputs(plan, protocol, validation_root):
    mp=validation_root/'manifest.json'; rp=validation_root/'report.json'
    manifest, report, summary = map(read_json,(mp,rp,VALIDATION_SUMMARY))
    require(sha256(VALIDATION_SUMMARY)==protocol['validation_summary_sha256'], 'Frozen validation summary changed')
    identities={m:input_identity(stem) for m,stem in MOTIONS.items()}
    verify_report_identity(manifest,report,summary,sha256(mp),sha256(CONFIG),protocol,identities)
    # The validation script already verified data lineage. Verify its frozen input bytes again.
    require(set(manifest['source_report_sha256'])==set(SOURCES), 'Unexpected validation source reports')
    for k,h in manifest['source_report_sha256'].items():
        require(sha256(Path(SOURCES[k])/'report.json')==h, 'Source report changed: '+k)
    for p,h in manifest['code_sha256'].items():
        require(sha256(Path(p))==h,'Validated code changed: '+p)
    expected={(m,s,a) for m in MOTIONS for s in plan['training_seeds'] for a in METHODS}
    keys={f'{m}/{s}/{a}' for m,s,a in expected}
    require(set(manifest['models'])==keys and set(manifest['expert_calls'])==keys, 'Wrong frozen model set')
    rows=index_exact(summary['models'],lambda r:(r['motion'],r['seed'],r['method']),expected)
    models={}; costs={}
    for m,s,a in sorted(expected):
        key=f'{m}/{s}/{a}'; path=model_path(m,s,a); h=manifest['models'][key]; n=manifest['expert_calls'][key]
        require(sha256(path)==h,'Frozen checkpoint changed: '+str(path))
        require(type(n) is int and n>=0 and n==rows[m,s,a]['expert_calls'],'Label cost mismatch: '+key)
        require(n==0 if a.startswith('bc_') else n>0,'Unexpected label budget: '+key)
        # The same loader used by the rollout must accept every checkpoint before testing.
        load_bc_policy(path,'cpu')
        models[m,s,a]={'path':str(path),'sha256':h}; costs[m,s,a]=n
    require(all(costs[m,s,'dagger_selective']==costs[m,s,'dagger_random'] for m,s,a in expected), 'Unmatched label budget')
    require({a:sum(v for (m,s,k),v in costs.items() if k==a) for a in METHODS}==summary['expert_calls'], 'Total label cost mismatch')
    return models,costs,identities,sha256(rp)


def aggregate_test(rows,plan,costs):
    """Reuse the exact validation aggregation arithmetic with the test starts only.

    The older helper names its input list 'validation'; this adapter supplies only
    the test list, does not change the frozen plan or load any validation episodes.
    """
    starts=plan['splits']['test']
    require(all(c['id'].startswith('test_') for c in starts),'Non-test condition')
    return summarize_comparison(rows,{'splits':{'validation':starts},'training_seeds':plan['training_seeds']},costs)


def stratum_summaries(rows):
    """Balanced descriptive breakdown; no duplication of training-label costs."""
    out=[]
    for m in MOTIONS:
        for stratum in STRATA:
            for a in METHODS:
                subset=[r for r in rows if r['motion']==m and r['method']==a and r['condition']['stratum']==stratum]
                require(len(subset)==12,'Incomplete stratum')
                out.append({'motion':m,'stratum':stratum,'method':a,'episodes':len(subset),
                    'mean_duration_s':float(np.mean([r['duration_s'] for r in subset])),
                    'success_rate_pct':100*sum(r['success'] for r in subset)/len(subset),
                    'mean_matched_rmse_rad':float(np.mean([r['matched_rmse_rad'] for r in subset]))})
    return out


def verify_or_write_group(path, record):
    """Completed groups cannot silently change on resume."""
    if path.exists():
        require(read_json(path)==record,'Completed test group changed: '+str(path))
    else:
        write_json(path,record)


def run_group(root,m,c,plan,models,identity):
    """One expert reference and 15 autonomous students; retain all failures."""
    directory=root/'rollouts'/m/c['id']; path=directory/'expert.npz'
    saved=directory/'group.json'
    # A completed group is immutable; never launch a missing archived episode again.
    if saved.exists():
        previous=read_json(saved)
        expected={(s,a) for s in plan['training_seeds'] for a in METHODS}
        indexed=index_exact(previous['students'],lambda r:(r['training_seed'],r['method']),expected)
        records=[(path,previous['expert']),*((directory/f'seed_{s}'/f'{a}.npz',r) for (s,a),r in indexed.items())]
        for artifact,r in records:
            require(all(p.is_file() for p in (artifact,artifact.with_suffix('.json'),artifact.with_suffix('.log'))), 'Missing completed test artifact')
            require(sha256(artifact)==r['rollout_sha256'] and sha256(artifact.with_suffix('.json'))==r['summary_sha256']
                    and sha256(artifact.with_suffix('.log'))==r['log_sha256'],'Completed test artifact changed')
    expert_record=collect_one(MOTIONS[m],c,identity,path)
    expert=validate_episode(path,c,identity,SOLVER_LIMIT)
    expert_record={'motion':m,'condition':c,**expert_record,'log_sha256':sha256(path.with_suffix('.log')),
                   'fired_terms':expert.metadata['fired_terms']}
    group=[]
    for s in plan['training_seeds']:
        for a in METHODS:
            model=models[m,s,a]; path=directory/f'seed_{s}'/f'{a}.npz'
            ep,record=run_student(path,MOTIONS[m],Path(model['path']),c,
                                  {**identity,'policy':'student','checkpoint_sha256':model['sha256']})
            group.append((ep,{'training_seed':s,'method':a,**record,'log_sha256':sha256(path.with_suffix('.log'))}))
            print(f'FINAL_EVAL_DONE {m} {c["id"]} seed={s} {a} steps={ep.steps} success={ep.metadata["success"]} warnings={record["reported_ls_warnings"]}',flush=True)
    rows,window=matched_rows(m,c,expert,group)
    verify_or_write_group(directory/'group.json',{'expert':expert_record,'students':rows,'window':window})
    return expert,expert_record,rows,window


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation',type=Path,default=Path('outputs/comparison/validation_v1'))
    p.add_argument('--output-dir',type=Path,required=True); p.add_argument('--resume',action='store_true')
    a=p.parse_args(); torch.set_num_threads(4)
    plan=load_conditions(CONFIG); protocol=read_json(PROTOCOL)
    print('FINAL_EVAL_CHECK frozen validation and checkpoints',flush=True)
    models,costs,identities,vh=checked_inputs(plan,protocol,a.validation)
    jobs=list(test_groups(plan)); nstudents=len(list(student_jobs(plan)))
    require(len(jobs)==protocol['expert_episodes']==32 and nstudents==protocol['student_episodes']==480,'Unexpected final evaluation size')
    root=a.output_dir; mp=root/'manifest.json'
    manifest={'schema':'g1.coursework.final_test.v1','role':'test','ls_iterations':SOLVER_LIMIT,
        'protocol_sha256':sha256(PROTOCOL),'config_sha256':sha256(CONFIG),'validation_report_sha256':vh,
        'validation_manifest_sha256':protocol['validation_manifest_sha256'],'inputs':identities,'methods':list(METHODS),
        'models':{f'{m}/{s}/{a}':v for (m,s,a),v in models.items()},
        'expert_calls':{f'{m}/{s}/{a}':v for (m,s,a),v in costs.items()},
        'expert_reference_episodes':len(jobs),'student_episodes':nstudents,
        'code_sha256':{str(p):sha256(p) for p in [Path(__file__),Path('scripts/collect_bc.py'),Path('scripts/evaluate_methods.py'),
          Path('scripts/evaluate_bc.py'),Path('scripts/evaluate_dagger_round.py'),Path('scripts/run_rollout.py'),
          *[Path(f'src/{n}.py') for n in ('environment','conditions','policies','rollout','metrics')]]}}
    if a.resume:
        require(read_json(mp)==manifest and not (root/'report.json').exists(),'Resume only unchanged unfinished test')
    else:
        root.mkdir(parents=True,exist_ok=False); write_json(mp,manifest)
    rows=[]; windows=[]; expert_records=[]; experts={m:[] for m in MOTIONS}
    for i,(m,c) in enumerate(jobs,1):
        print(f'FINAL_EVAL_GROUP {i}/{len(jobs)} {m} {c["id"]}',flush=True)
        ep,record,r,w=run_group(root,m,c,plan,models,identities[m])
        experts[m].append(ep); expert_records.append(record); rows.extend(r); windows.append(w)
    model_summary,motions,pairs,comparisons=aggregate_test(rows,plan,costs)
    totals={a:sum(v for (m,s,k),v in costs.items() if k==a) for a in METHODS}
    warnings=sum(r['reported_ls_warnings'] for r in rows+expert_records)
    report={'schema':'g1.coursework.final_test_report.v1','manifest_sha256':sha256(mp),'role':'test',
        'ls_iterations':SOLVER_LIMIT,'all_budgets_matched':True,'expert_calls':totals,
        'selective_reduction_vs_full':1-totals['dagger_selective']/totals['dagger_full'],
        'models':model_summary,'motion_summary':motions,'paired_comparisons':comparisons,
        'engineering_screen':engineering_screen(motions),'strata':stratum_summaries(rows),
        'expert':[{'motion':m,**summarize_episodes(experts[m])} for m in MOTIONS],
        'evaluation_expert_steps':sum(r['steps'] for r in expert_records),'reported_ls_warnings':warnings,
        'numerical_review_required':warnings>0,'cost_scope':'additional training labels after shared initial BC; calibration, development and expert evaluation separate',
        'common_windows':windows,'episodes':rows,'pairs':pairs,'expert_episodes':expert_records}
    write_json(root/'report.json',report)
    print('FINAL_EVAL_RESULT '+json.dumps({k:v for k,v in report.items() if k not in ('episodes','pairs','expert_episodes','strata')},allow_nan=False),flush=True)
    print('FINAL_EVAL_OK' if not warnings else 'FINAL_EVAL_NUMERICAL_REVIEW',flush=True)


if __name__=='__main__':
    main()
