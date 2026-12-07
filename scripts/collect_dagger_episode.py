"""Collect one full DAgger episode on CPU, without expert intervention."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from scripts.collect_bc import SOLVER_LIMIT, sha256
from scripts.run_solver_pilot import MOTIONS
from scripts.collect_bc import input_paths
from src.conditions import load_conditions
from src.dagger import collect_full_episode, label_paths, load_full_labels, save_full_episode
from src.environment import EnvironmentConfig, open_environment, verify_ls_iterations
from src.policies import load_bc_policy, load_expert_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--motion', choices=tuple(MOTIONS), required=True)
    parser.add_argument('--condition', required=True)
    parser.add_argument('--student', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = load_conditions(args.config)
    starts = {row['id']: row for row in plan['splits']['train']}
    if args.condition not in starts:
        parser.error('Expert labeling is allowed only on training starts')
    if args.output.suffix != '.npz' or any(p.exists() for p in (args.output, args.output.with_suffix('.json'), *label_paths(args.output))):
        parser.error('Use a new .npz output path')
    condition = starts[args.condition]
    motion, expert = input_paths(MOTIONS[args.motion])
    torch.set_num_threads(4)
    provenance = {'motion': str(motion), 'motion_sha256': sha256(motion),
                  'checkpoint': str(args.student), 'checkpoint_sha256': sha256(args.student),
                  'expert_checkpoint': str(expert), 'expert_sha256': sha256(expert),
                  'policy': 'student', 'purpose': 'dagger_full', 'beta': 0,
                  'device': 'cpu', 'torch_version': str(torch.__version__),
                  'condition_id': condition['id'], 'config_sha256': sha256(args.config)}
    with open_environment(EnvironmentConfig(motion, condition['seed'], 'cpu', SOLVER_LIMIT)) as session:
        provenance['ls_iterations'] = verify_ls_iterations(session.raw.sim, SOLVER_LIMIT)
        student = load_bc_policy(args.student, 'cpu')
        teacher = load_expert_policy(session, expert)
        rollout, labels = collect_full_episode(session, student, teacher, seed=condition['seed'], offsets=condition['offsets_rad'])
    meta = save_full_episode(rollout, labels, args.output, provenance)
    load_full_labels(args.output)
    print('DAGGER_EPISODE_RESULT ' + json.dumps({**rollout.summary(), **meta}, allow_nan=False))
    print('DAGGER_EPISODE_OK')


if __name__ == '__main__':
    main()
