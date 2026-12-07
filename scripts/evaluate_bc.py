"""Evaluate all six initial BC checkpoints on frozen validation starts only."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from scripts.collect_bc import SOLVER_LIMIT, WARNING, input_identity, input_paths, sha256, validate_episode, write_json
from scripts.run_solver_pilot import MOTIONS
from scripts.train_bc import load_collection
from src.metrics import compare_episodes, episode_metrics, summarize_episodes
from src.policies import load_bc_policy
from src.training import TrainingConfig


def validation_jobs(plan):
    """All policies see the same four validation starts; no test starts."""
    for motion in MOTIONS:
        for condition in plan['splits']['validation']:
            for seed in plan['training_seeds']:
                yield motion, condition, seed


def checked_models(root, plan, datasets, collection_hash, config):
    manifest_path = root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    report = json.loads((root / 'report.json').read_text(encoding='utf-8'))
    if (manifest.get('schema') != 'g1.coursework.bc_training.v1'
            or manifest.get('collection_report_sha256') != collection_hash
            or manifest.get('config_sha256') != sha256(config)
            or manifest.get('device') != 'cpu'
            or manifest.get('torch_version') != str(torch.__version__)
            or report.get('schema') != 'g1.coursework.bc_training_report.v1'
            or report.get('manifest_sha256') != sha256(manifest_path)):
        raise ValueError('Training manifest does not match the collection or environment')
    expected = {(m, s) for m in MOTIONS for s in plan['training_seeds']}
    rows = report['models']
    indexed = {(r['motion'], r['seed']): r for r in rows}
    if len(rows) != len(expected) or set(indexed) != expected:
        raise ValueError('Expected exactly six baseline checkpoints')
    result = {}
    for motion, seed in sorted(expected):
        row = indexed[motion, seed]
        path = root / motion / f'seed_{seed}' / 'best.pt'
        if sha256(path) != row['checkpoint_sha256']:
            raise ValueError(f'Checkpoint hash mismatch: {path}')
        train, val = datasets[motion, 'train'], datasets[motion, 'validation']
        cfg = TrainingConfig(seed=seed)
        # Validate checkpoint identity rather than relying on the filename.
        meta = torch.load(path, map_location='cpu', weights_only=True)['metadata']
        if (meta.get('motion') != motion or meta.get('training_seed') != seed
                or meta.get('motion_sha256') != train.metadata['motion_sha256']
                or meta.get('expert_sha256') != train.metadata['expert_sha256']
                or meta.get('train_sha256') != train.metadata['dataset_sha256']
                or meta.get('validation_sha256') != val.metadata['dataset_sha256']
                or meta.get('ls_iterations') != SOLVER_LIMIT
                or meta.get('training_config') != vars(cfg)
                or row['config'] != vars(cfg)
                or row['train_samples'] != train.samples or row['validation_samples'] != val.samples
                or row['best_epoch'] != meta.get('best_epoch')
                or row['best_updates'] != meta.get('best_updates')):
            raise ValueError(f'Unexpected checkpoint provenance: {path}')
        # Read the complete per-epoch history and check checkpoint selection.
        history_path = path.with_name('history.json')
        h = json.loads(history_path.read_text(encoding='utf-8'))
        history = h['history']
        if len(history) != cfg.epochs or any(h.get(k) != v for k, v in row.items()):
            raise ValueError(f'History does not match training report: {path}')
        per_epoch = math.ceil(train.samples / cfg.batch_size)
        for i, epoch in enumerate(history, 1):
            if (epoch['epoch'] != i or epoch['updates'] != i * per_epoch
                    or any(not math.isfinite(epoch[k]) or epoch[k] < 0 for k in ('train_mse', 'validation_mse'))):
                raise ValueError(f'Invalid training history: {path}')
        best = min(history, key=lambda r: r['validation_mse'])
        if (best['epoch'] != row['best_epoch'] or best['updates'] != row['best_updates']
                or best['validation_mse'] != row['best_validation_mse']
                or row['total_updates'] != cfg.epochs * per_epoch
                or abs(row['restored_validation_mse'] - best['validation_mse']) > 1e-9):
            raise ValueError(f'Best checkpoint selection mismatch: {path}')
        # Check the real loader before launching any simulation.
        load_bc_policy(path, 'cpu')
        result[motion, seed] = {'path': path, 'hash': row['checkpoint_sha256'],
                                'history_sha256': sha256(history_path), 'best_epoch': best['epoch'],
                                'validation_mse': best['validation_mse']}
    return result


def run_student(path, stem, checkpoint, condition, identity):
    """One fresh process per trial. Preserve physical failures and logs."""
    log = path.with_suffix('.log')
    files = (path, path.with_suffix('.json'), log)
    if any(p.exists() for p in files):
        if not all(p.is_file() for p in files) or 'ROLLOUT_OK' not in log.read_text(encoding='utf-8', errors='replace').splitlines():
            raise RuntimeError(f'Incomplete trial {path}; preserve its files before retrying')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        reference, _ = input_paths(stem)
        command = [sys.executable, '-m', 'scripts.run_rollout', '--motion', str(reference),
                   '--student', str(checkpoint), '--output', str(path), '--device', 'cpu',
                   '--ls-iterations', str(SOLVER_LIMIT), '--seed', str(condition['seed'])]
        for joint, offset in condition['offsets_rad'].items():
            command += ['--offset', f'{joint}={offset}']
        with log.open('x', encoding='utf-8') as stream:
            subprocess.run(command, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONUNBUFFERED': '1'},
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
    episode = validate_episode(path, condition, identity, SOLVER_LIMIT)
    warnings = log.read_text(encoding='utf-8', errors='replace').lower().count(WARNING)
    return episode, {'rollout': str(path), 'rollout_sha256': sha256(path),
                     'summary_sha256': sha256(path.with_suffix('.json')),
                     'reported_ls_warnings': warnings, 'fired_terms': episode.metadata['fired_terms']}


def matched_metrics(expert, students):
    """Same reference prefix for expert and all three seeds within each start."""
    if not students:
        raise ValueError('No student episodes')
    comparison = compare_episodes([expert, *students])
    return comparison['common_rmse_steps'], comparison['common_rmse_window_s'], comparison['episodes']


def summarize_seed(rows):
    """Equal weight per start; RMSE refers to the matched prefix, not a full run."""
    if not rows or any(r['stop_reason'] not in ('failure', 'reference_complete') for r in rows):
        raise ValueError('Unclassified or missing episode')
    if len({r['condition']['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate condition in summary')
    n = len(rows)
    return {'episodes': n, 'successes': sum(r['success'] for r in rows),
            'success_rate_pct': 100 * sum(r['success'] for r in rows) / n,
            'mean_duration_s': float(np.mean([r['duration_s'] for r in rows])),
            'min_duration_s': min(r['duration_s'] for r in rows),
            'max_duration_s': max(r['duration_s'] for r in rows),
            'mean_matched_rmse_rad': float(np.mean([r['matched_rmse_rad'] for r in rows])),
            'mean_matched_expert_rmse_rad': float(np.mean([r['matched_expert_rmse_rad'] for r in rows])),
            'min_common_window_s': min(r['common_window_s'] for r in rows),
            'reported_ls_warnings': sum(r['reported_ls_warnings'] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/initial_conditions_v1.json'))
    parser.add_argument('--collection', type=Path, default=Path('outputs/bc/collection_v1'))
    parser.add_argument('--training', type=Path, default=Path('outputs/bc/training_v1'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    plan, datasets, collection_hash = load_collection(args.collection, args.config)
    models = checked_models(args.training, plan, datasets, collection_hash, args.config)
    identities = {m: input_identity(stem) for m, stem in MOTIONS.items()}
    # Verify expert trajectories from collection against the dataset provenance.
    experts = {}
    for motion, stem in MOTIONS.items():
        val = datasets[motion, 'validation']
        identity = identities[motion]
        for condition, record in zip(plan['splits']['validation'], val.metadata['episodes']):
            path = args.collection / 'rollouts' / motion / 'validation' / f"{condition['id']}.npz"
            if (sha256(path) != record['rollout_sha256'] or sha256(path.with_suffix('.json')) != record['summary_sha256']):
                raise ValueError(f'Expert rollout changed: {path}')
            experts[motion, condition['id']] = validate_episode(path, condition, identity, SOLVER_LIMIT)
    root = args.output_dir
    manifest = {'schema': 'g1.coursework.bc_validation.v1', 'config_sha256': sha256(args.config),
                'collection_report_sha256': collection_hash, 'training_report_sha256': sha256(args.training / 'report.json'),
                'role': 'validation', 'ls_iterations': SOLVER_LIMIT, 'device': 'cpu',
                'models': {f'{m}/{s}': {**row, 'path': str(row['path'])} for (m,s),row in models.items()},
                'expert_inputs': identities,
                'code_sha256': {str(p): sha256(p) for p in [Path(__file__), *[Path(f'src/{n}.py') for n in ('environment','policies','rollout','metrics')], Path('scripts/run_rollout.py')]}}
    manifest_path = root / 'manifest.json'
    if args.resume:
        if json.loads(manifest_path.read_text(encoding='utf-8')) != manifest or (root / 'report.json').exists():
            parser.error('Resume requires the same unfinished validation run')
    else:
        root.mkdir(parents=True, exist_ok=False)
        write_json(manifest_path, manifest)
    jobs = list(validation_jobs(plan))
    groups = {}
    for i, (motion, condition, seed) in enumerate(jobs, 1):
        model = models[motion, seed]
        identity = {**identities[motion], 'policy': 'student', 'checkpoint_sha256': model['hash']}
        path = root / 'rollouts' / motion / f'seed_{seed}' / f"{condition['id']}.npz"
        print(f'BC_EVAL {i}/{len(jobs)} {motion} seed={seed} {condition["id"]}', flush=True)
        ep, record = run_student(path, MOTIONS[motion], model['path'], condition, identity)
        metrics = episode_metrics(ep)
        row = {'motion': motion, 'training_seed': seed, 'condition': condition, **record,
               **{k:metrics[k] for k in ('steps','duration_s','completion_fraction','success','stop_reason','rmse_rad')}}
        groups.setdefault((motion, condition['id']), []).append((ep, row))
        print(f'BC_EVAL_DONE steps={ep.steps} success={row["success"]} reason={row["stop_reason"]} warnings={record["reported_ls_warnings"]}', flush=True)
    rows = []
    windows = []
    for (motion, cid), group in groups.items():
        expert = experts[motion, cid]
        n, window, metrics = matched_metrics(expert, [ep for ep, _ in group])
        windows.append({'motion': motion, 'condition_id': cid, 'common_steps': n, 'common_window_s': window})
        for (_, row), m in zip(group, metrics[1:]):
            rows.append({**row, 'common_steps': n, 'common_window_s': window,
                         'matched_rmse_rad': m['rmse_rad'], 'matched_expert_rmse_rad': metrics[0]['rmse_rad']})
    summaries = []
    for motion in MOTIONS:
        for seed in plan['training_seeds']:
            subset = [r for r in rows if r['motion'] == motion and r['training_seed'] == seed]
            summaries.append({'motion': motion, 'seed': seed, **summarize_seed(subset)})
    expert_summaries = [{'motion': m, **summarize_episodes([experts[m,c['id']] for c in plan['splits']['validation']])} for m in MOTIONS]
    report = {'schema': 'g1.coursework.bc_validation_report.v1', 'manifest_sha256': sha256(manifest_path),
              'role': 'validation', 'ls_iterations': SOLVER_LIMIT, 'models': summaries,
              'expert': expert_summaries, 'common_windows': windows, 'episodes': rows}
    write_json(root / 'report.json', report)
    print('BC_EVAL_RESULT ' + json.dumps({k:v for k,v in report.items() if k != 'episodes'}, allow_nan=False))
    print('BC_EVAL_OK')


if __name__ == '__main__':
    main()
