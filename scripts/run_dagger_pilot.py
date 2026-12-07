"""Pilot full DAgger with beta=0 on train starts; verify labeling does not steer."""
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
from scripts.evaluate_bc import checked_models, run_student
from scripts.run_solver_pilot import MOTIONS, pilot_conditions
from scripts.train_bc import load_collection
from src.dagger import label_paths, load_full_labels
from src.metrics import episode_metrics, joint_error_per_step

# Conservative check of non-interference, not a physical robustness threshold.
ATOL = 1e-6


def pilot_jobs(plan):
    for motion in MOTIONS:
        for seed in plan['training_seeds']:
            for condition in pilot_conditions(plan):
                yield motion, seed, condition


def compare_noninterference(baseline, labeled, baseline_path, labeled_path):
    """Check full executed trajectories, actions and termination, not just duration."""
    same_stop = (baseline.metadata['stop_reason'] == labeled.metadata['stop_reason']
                 and set(baseline.metadata['fired_terms']) == set(labeled.metadata['fired_terms']))
    same_length = baseline.steps == labeled.steps
    diffs = {}
    with np.load(baseline_path, allow_pickle=False) as a, np.load(labeled_path, allow_pickle=False) as b:
        n = min(baseline.steps, labeled.steps)
        for key in ('observations', 'actions', 'q_actual', 'q_ref'):
            diffs[key] = float(np.max(np.abs(a[key][:n].astype(np.float64) - b[key][:n].astype(np.float64))))
        same_frames = np.array_equal(a['frame_idx'][:n], b['frame_idx'][:n])
        same_done = np.array_equal(a['done_after_action'], b['done_after_action'])
    return {'same_outcome': same_stop, 'same_length': same_length, 'same_frames': bool(same_frames),
            'same_done': bool(same_done), 'max_abs_difference': diffs,
            'noninterference_ok': bool(same_stop and same_length and same_frames and same_done and max(diffs.values()) <= ATOL)}


def collect_one(path, model, motion, condition, config, identity):
    log = path.with_suffix('.log')
    files = (path, path.with_suffix('.json'), *label_paths(path), log)
    if any(p.exists() for p in files):
        if not all(p.is_file() for p in files) or 'DAGGER_EPISODE_OK' not in log.read_text(encoding='utf-8', errors='replace').splitlines():
            raise RuntimeError(f'Incomplete labeled episode: {path}; preserve before retry')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-m', 'scripts.collect_dagger_episode', '--config', str(config),
                   '--motion', motion, '--condition', condition['id'], '--student', str(model['path']), '--output', str(path)]
        with log.open('x', encoding='utf-8') as stream:
            subprocess.run(command, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONUNBUFFERED': '1'},
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
    ep, obs, labels, meta = load_full_labels(path)
    validate_episode(path, condition, {**identity, 'expert_sha256': identity['checkpoint_sha256'],
                         'checkpoint_sha256': model['hash'], 'policy': 'student', 'purpose': 'dagger_full',
                         'condition_id': condition['id'], 'config_sha256': sha256(config), 'beta': 0}, SOLVER_LIMIT)
    warnings = log.read_text(encoding='utf-8', errors='replace').lower().count(WARNING)
    with np.load(path, allow_pickle=False) as data:
        # These errors describe where the learner actually went; no threshold
        # or selective-policy evaluation is chosen using the test split.
        action_rmse = float(np.sqrt(np.mean((data['actions'].astype(np.float64)-labels)**2)))
    errors = joint_error_per_step(ep.q_ref, ep.q_actual)
    return ep, {'expert_calls': meta['expert_calls'], 'labels': meta['labels'], 'label_sha256': meta['labels_sha256'],
                'rollout_sha256': meta['rollout_sha256'], 'rollout_summary_sha256': meta['rollout_summary_sha256'],
                'rollout': str(path), 'reported_ls_warnings': warnings, 'student_expert_action_rmse': action_rmse,
                'joint_error_quantiles_rad': dict(zip(('p25','p50','p75','p90','max'), np.quantile(errors,[.25,.5,.75,.9,1]).tolist()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/initial_conditions_v1.json'))
    parser.add_argument('--collection', type=Path, default=Path('outputs/bc/collection_v1'))
    parser.add_argument('--training', type=Path, default=Path('outputs/bc/training_v1'))
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    plan, datasets, collection_hash = load_collection(args.collection, args.config)
    models = checked_models(args.training, plan, datasets, collection_hash, args.config)
    identities = {m: input_identity(stem) for m, stem in MOTIONS.items()}
    for motion, identity in identities.items():
        meta = datasets[motion, 'train'].metadata
        if (identity['motion_sha256'] != meta['motion_sha256'] or identity['checkpoint_sha256'] != meta['expert_sha256']
                or identity['torch_version'] != meta['torch_version'] or identity['device'] != meta['device']):
            raise ValueError('Current motion/expert/environment differs from initial BC collection')
    root = args.output_dir
    manifest = {'schema': 'g1.coursework.dagger_pilot.v1', 'role': 'train', 'beta': 0, 'ls_iterations': SOLVER_LIMIT,
                'noninterference_atol': ATOL, 'config_sha256': sha256(args.config), 'collection_report_sha256': collection_hash,
                'training_report_sha256': sha256(args.training / 'report.json'), 'inputs': identities,
                'models': {f'{m}/{s}': r['hash'] for (m,s),r in models.items()},
                'code_sha256': {p: sha256(Path(p)) for p in ('src/dagger.py','src/rollout.py','src/environment.py','src/policies.py',
                                'src/metrics.py','scripts/collect_dagger_episode.py','scripts/run_rollout.py','scripts/run_dagger_pilot.py')}}
    manifest_path = root / 'manifest.json'
    if args.resume:
        if json.loads(manifest_path.read_text(encoding='utf-8')) != manifest or (root/'report.json').exists():
            parser.error('Resume requires an unchanged unfinished pilot')
    else:
        root.mkdir(parents=True, exist_ok=False)
        write_json(manifest_path, manifest)
    rows = []
    jobs = list(pilot_jobs(plan))
    for i, (motion, seed, condition) in enumerate(jobs, 1):
        model, identity = models[motion, seed], identities[motion]
        folder = root / motion / f'seed_{seed}' / condition['id']
        baseline_path, labeled_path = folder/'student.npz', folder/'labeled.npz'
        print(f'DAGGER_PILOT {i}/{len(jobs)} {motion} seed={seed} {condition["id"]}', flush=True)
        baseline, b = run_student(baseline_path, MOTIONS[motion], model['path'], condition,
                                  {**identity, 'policy': 'student', 'checkpoint_sha256': model['hash']})
        labeled, info = collect_one(labeled_path, model, motion, condition, args.config, identity)
        comparison = compare_noninterference(baseline, labeled, baseline_path, labeled_path)
        metrics = episode_metrics(labeled)
        row = {'motion': motion, 'seed': seed, 'condition': condition, 'baseline': b, **info, **comparison,
               **{k: metrics[k] for k in ('steps','duration_s','success','stop_reason','rmse_rad')}}
        rows.append(row)
        print(f'DAGGER_PILOT_DONE steps={row["steps"]} labels={row["labels"]} noninterference={row["noninterference_ok"]} warnings={row["reported_ls_warnings"]}', flush=True)
    summary = []
    for motion in MOTIONS:
        for seed in plan['training_seeds']:
            group = [r for r in rows if r['motion']==motion and r['seed']==seed]
            summary.append({'motion': motion, 'seed': seed, 'episodes':len(group),
                            'steps':sum(r['steps'] for r in group), 'expert_calls':sum(r['expert_calls'] for r in group),
                            'labels':sum(r['labels'] for r in group), 'successes':sum(r['success'] for r in group),
                            'min_duration_s':min(r['duration_s'] for r in group), 'max_duration_s':max(r['duration_s'] for r in group),
                            'noninterference_ok':all(r['noninterference_ok'] for r in group),
                            'reported_ls_warnings':sum(r['reported_ls_warnings']+r['baseline']['reported_ls_warnings'] for r in group)})
    ok = all(r['noninterference_ok'] for r in rows)
    report = {'schema':'g1.coursework.dagger_pilot_report.v1','manifest_sha256':sha256(manifest_path),
              'beta':0,'role':'train','ls_iterations':SOLVER_LIMIT,'all_pairs_noninterference_ok':ok,
              'total_expert_calls':sum(r['expert_calls'] for r in rows),'models':summary,'episodes':rows}
    write_json(root/'report.json', report)
    print('DAGGER_PILOT_RESULT '+json.dumps({k:v for k,v in report.items() if k!='episodes'}, allow_nan=False), flush=True)
    print('DAGGER_PILOT_OK' if ok else 'DAGGER_PILOT_REVIEW', flush=True)
    if not ok:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
