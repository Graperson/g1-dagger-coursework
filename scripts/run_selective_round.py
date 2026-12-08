"""First selective DAgger round: reuse audited pilot labels and query only selected states."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from scripts.collect_bc import SOLVER_LIMIT, input_identity, sha256, validate_episode, write_json
from scripts.evaluate_bc import checked_models
from scripts.evaluate_dagger_round import index_exact, read_json, require
from scripts.run_dagger_pilot import ATOL, pilot_jobs
from scripts.run_dagger_round import round_config, round_jobs, train_branch
from scripts.run_selective_pilot import checked_calibration, collect_one, compare_selection, summarize
from scripts.run_solver_pilot import MOTIONS
from scripts.train_bc import load_collection
from src.dagger import label_paths
from src.metrics import episode_metrics
from src.selective_dagger import load_selective_labels

METHOD = 'dagger_selective'


def job_key(row):
    return row['motion'], row['seed'], row['condition']['id']


def relative_path(motion, seed, condition):
    return Path('rollouts') / motion / f'seed_{seed}' / f'{condition["id"]}.npz'


def require_saved_episode(path):
    # Never allow a missing pilot episode to trigger an unaccounted new query.
    require(all(p.is_file() for p in (path, path.with_suffix('.json'), *label_paths(path),
                                     path.with_suffix('.log'))), f'Missing saved pilot episode: {path}')


def checked_pilot(root, plan, models, identities, config, collection_hash,
                  training_hash, full_round1_hash, calibration_hash, thresholds):
    """Verify report ancestry and exactly the predeclared twelve pilot jobs."""
    mp = root / 'manifest.json'
    manifest, report = read_json(mp), read_json(root / 'report.json')
    expected = {'schema': 'g1.coursework.selective_pilot.v1', 'role': 'train', 'beta': 0,
                'ls_iterations': SOLVER_LIMIT, 'noninterference_atol': ATOL,
                'config_sha256': sha256(config), 'collection_report_sha256': collection_hash,
                'training_report_sha256': training_hash, 'calibration_report_sha256': calibration_hash,
                'full_round1_report_sha256': full_round1_hash, 'thresholds_rad': thresholds,
                'models': {f'{m}/{s}': r['hash'] for (m, s), r in models.items()}, 'inputs': identities}
    require(all(manifest.get(k) == v for k, v in expected.items()), 'Selective pilot manifest mismatch')
    expected_report = {'schema': 'g1.coursework.selective_pilot_report.v1',
                       'manifest_sha256': sha256(mp), 'role': 'train', 'beta': 0,
                       'ls_iterations': SOLVER_LIMIT, 'calibration_report_sha256': calibration_hash,
                       'thresholds_rad': thresholds, 'all_pairs_selection_ok': True,
                       'reported_ls_warnings': 0}
    require(all(report.get(k) == v for k, v in expected_report.items()), 'Selective pilot report mismatch')
    jobs = list(pilot_jobs(plan))
    rows = report['episodes_detail']
    indexed = index_exact(rows, job_key, {(m, s, c['id']) for m, s, c in jobs})
    require(all(indexed[m, s, c['id']]['condition'] == c for m, s, c in jobs), 'Pilot conditions mismatch')
    require(all(report.get(k) == v for k, v in summarize(rows).items()), 'Pilot totals mismatch')
    return indexed, sha256(root / 'report.json')


def collect_checked(path, baseline_path, model, motion, seed, condition, config,
                    identity, threshold, calibration_report, pilot_row=None):
    """Use sparse labels only, checking the historical learner trajectory and mask."""
    if pilot_row is not None:
        require_saved_episode(path)
    baseline = validate_episode(baseline_path, condition, {**identity, 'policy': 'student',
        'purpose': 'dagger_full', 'expert_sha256': identity['checkpoint_sha256'],
        'checkpoint_sha256': model['hash'], 'beta': 0, 'condition_id': condition['id'],
        'config_sha256': sha256(config)}, SOLVER_LIMIT)
    ep, info = collect_one(path, model, motion, condition, config, identity, threshold, calibration_report)
    cmp = compare_selection(baseline, ep, baseline_path, path, threshold, info['expert_calls'])
    metrics = episode_metrics(ep)
    row = {'motion': motion, 'seed': seed, 'condition': condition, 'threshold_rad': threshold,
           'historical_rollout_sha256': sha256(baseline_path),
           'historical_summary_sha256': sha256(baseline_path.with_suffix('.json')),
           **info, **cmp, **{k: metrics[k] for k in ('steps', 'duration_s', 'success', 'stop_reason', 'rmse_rad')}}
    require(row['selection_ok'], f'Selection/noninterference check failed: {path}')
    require(row['reported_ls_warnings'] == 0, f'Solver warnings require review: {path}')
    if pilot_row is not None:
        require(row == pilot_row, f'Saved pilot record differs from report: {path}')
    _, x, y, meta = load_selective_labels(path)
    require(len(x) == len(y) == row['labels'] == meta['expert_calls'] == row['expert_calls'],
            'Sparse pair count mismatch')
    return {**row, 'source': 'pilot' if pilot_row is not None else 'round1'}, (x, y)


def nonempty_pairs(pairs):
    """A valid zero-query episode contributes no rows, not a fabricated label."""
    result = []
    for x, y in pairs:
        require(len(x) == len(y), 'Mismatched observation and label count')
        if len(x):
            result.append((x, y))
    return result


def accounting(rows):
    stats = summarize(rows)
    pilot = [r for r in rows if r['source'] == 'pilot']
    fresh = [r for r in rows if r['source'] == 'round1']
    require(len(pilot) + len(fresh) == len(rows), 'Unknown collection source')
    return {**stats, 'reused_pilot_episodes': len(pilot), 'new_episodes': len(fresh),
            'reused_pilot_expert_calls': sum(r['expert_calls'] for r in pilot),
            'new_expert_calls': sum(r['expert_calls'] for r in fresh)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, default in [('config', 'configs/initial_conditions_v1.json'),
                          ('collection', 'outputs/bc/collection_v1'),
                          ('training', 'outputs/bc/training_v1'),
                          ('full-round1', 'outputs/dagger/round1_v1'),
                          ('full-round2', 'outputs/dagger/round2_v1'),
                          ('calibration', 'outputs/selective/calibration_v1'),
                          ('pilot', 'outputs/pilot/selective_v1')]:
        parser.add_argument('--' + flag, type=Path, default=Path(default))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resume-collection', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    plan, datasets, ch = load_collection(args.collection, args.config)
    models = checked_models(args.training, plan, datasets, ch, args.config)
    th = sha256(args.training / 'report.json')
    identities = {m: input_identity(stem) for m, stem in MOTIONS.items()}
    thresholds, cal_hash = checked_calibration(args.calibration, args.full_round1, args.full_round2,
                                               plan, args.config, identities)
    full_hash = sha256(args.full_round1 / 'report.json')
    hashes = {f'{m}/{s}': r['hash'] for (m, s), r in models.items()}
    full_manifest = read_json(args.full_round1 / 'manifest.json')
    require(full_manifest['models'] == hashes, 'Historical initial BC weights mismatch')
    pilot_rows, ph = checked_pilot(args.pilot, plan, models, identities, args.config, ch, th,
                                   full_hash, cal_hash, thresholds)
    root = args.output_dir
    manifest = {'schema': 'g1.coursework.selective_round1.v1', 'round': 1, 'role': 'train',
                'beta': 0, 'ls_iterations': SOLVER_LIMIT, 'noninterference_atol': ATOL,
                'config_sha256': sha256(args.config), 'collection_report_sha256': ch,
                'training_report_sha256': th, 'pilot_report_sha256': ph,
                'full_round1_report_sha256': full_hash, 'calibration_report_sha256': cal_hash,
                'inputs': identities, 'models': hashes, 'method': METHOD, 'thresholds_rad': thresholds,
                'updates': {m: round_config(datasets[m, 'train'].samples, plan['training_seeds'][0]).updates
                            for m in MOTIONS}, 'batch_size': 256, 'sampler_seed_offset': 10000,
                'code_sha256': {p: sha256(Path(p)) for p in (
                    'scripts/run_selective_round.py', 'scripts/run_selective_pilot.py',
                    'scripts/collect_selective_episode.py', 'scripts/run_dagger_round.py',
                    'scripts/calibrate_selection.py', 'src/selective_dagger.py', 'src/selection.py',
                    'src/finetuning.py', 'src/training.py', 'src/dataset.py', 'src/environment.py',
                    'src/policies.py', 'src/rollout.py', 'src/metrics.py')}}
    mp = root / 'manifest.json'
    if args.resume_collection:
        require(read_json(mp) == manifest and not (root / 'models').exists()
                and not (root / 'report.json').exists(), 'Resume only unchanged unfinished collection before training')
    else:
        root.mkdir(parents=True, exist_ok=False)
        write_json(mp, manifest)
    jobs = list(round_jobs(plan))
    # Verify the pilot before spending new queries; keep the original training order.
    reused = {}
    for m, s, c in pilot_jobs(plan):
        rel = relative_path(m, s, c)
        key = (m, s, c['id'])
        reused[key] = collect_checked(args.pilot / rel, args.full_round1 / rel, models[m, s], m, s, c,
            args.config, identities[m], thresholds[m], args.calibration / 'report.json', pilot_rows[key])
    rows = []
    additions = {key: [] for key in models}
    for i, (m, s, c) in enumerate(jobs, 1):
        key = (m, s, c['id'])
        rel = relative_path(m, s, c)
        source = 'pilot' if key in reused else 'new'
        print(f'SELECTIVE_R1_COLLECT {i}/{len(jobs)} {m} seed={s} {c["id"]} source={source}', flush=True)
        row, pair = reused[key] if key in reused else collect_checked(root / rel, args.full_round1 / rel,
            models[m, s], m, s, c, args.config, identities[m], thresholds[m], args.calibration / 'report.json')
        rows.append(row)
        additions[m, s].append(pair)
        print(f'SELECTIVE_R1_COLLECT_DONE steps={row["steps"]} labels={row["labels"]} source={source}', flush=True)
    totals = accounting(rows)
    require(totals['reused_pilot_episodes'] == len(pilot_rows), 'Incomplete pilot reuse')
    # On matching first-round trajectories the per-seed counts must agree with the
    # calibration counterfactual. This check uses angles, not full expert labels.
    cal_report = read_json(args.calibration / 'report.json')
    for item in cal_report['motions']:
        for count in item['chosen_by_round_seed']:
            if count['round'] != 1:
                continue
            group = accounting([r for r in rows if (r['motion'], r['seed']) == (item['motion'], count['seed'])])
            require(group['visited_states'] == count['visited_states'] and group['expert_calls'] == count['would_query'],
                    'Actual first-round counts differ from fixed-trajectory calibration')
    lp = root / 'collection.json'
    ledger = {'schema': 'g1.coursework.selective_round1_collection.v1', 'manifest_sha256': sha256(mp), 'episodes': rows}
    if lp.exists():
        require(read_json(lp) == ledger, 'Existing collection ledger differs')
    else:
        write_json(lp, ledger)
    summaries = []
    for m in MOTIONS:
        train, val = datasets[m, 'train'], datasets[m, 'validation']
        for s in plan['training_seeds']:
            model = models[m, s]
            group = accounting([r for r in rows if (r['motion'], r['seed']) == (m, s)])
            pairs = nonempty_pairs(additions[m, s])
            require(sum(len(x) for x, _ in pairs) == group['expert_calls'], 'Training data count mismatch')
            cfg = round_config(train.samples, s)
            require(sha256(model['path']) == model['hash'], 'Parent checkpoint changed')
            print(f'SELECTIVE_R1_TRAIN {m} seed={s} updates={cfg.updates}', flush=True)
            branch = train_branch(root / 'models' / m / f'seed_{s}' / METHOD, METHOD, model,
                train, val, pairs, cfg, {'collection_ledger_sha256': sha256(lp), 'round_manifest_sha256': sha256(mp),
                'calibration_report_sha256': cal_hash, 'threshold_rad': thresholds[m], 'expert_calls': group['expert_calls']})
            require(branch['new_samples'] == group['expert_calls'] and sha256(model['path']) == model['hash'],
                    'Training count or parent identity mismatch')
            row = {'motion': m, 'seed': s, **group, 'branches': [branch]}
            summaries.append(row)
            print('SELECTIVE_R1_MODEL_RESULT ' + json.dumps(row, allow_nan=False), flush=True)
    report = {'schema': 'g1.coursework.selective_round1_report.v1', 'manifest_sha256': sha256(mp),
              'collection_ledger_sha256': sha256(lp), 'role': 'train', 'beta': 0, 'ls_iterations': SOLVER_LIMIT,
              'thresholds_rad': thresholds, 'calibration_report_sha256': cal_hash, 'pilot_report_sha256': ph,
              **totals, 'models': summaries}
    write_json(root / 'report.json', report)
    print('SELECTIVE_R1_RESULT ' + json.dumps(report, allow_nan=False), flush=True)
    print('SELECTIVE_R1_OK', flush=True)


if __name__ == '__main__':
    main()
