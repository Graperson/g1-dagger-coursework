"""Run one selective DAgger episode on a training start, beta=0."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from scripts.collect_bc import SOLVER_LIMIT, sha256, input_paths
from scripts.run_solver_pilot import MOTIONS
from src.conditions import load_conditions
from src.dagger import label_paths
from src.environment import EnvironmentConfig, open_environment, verify_ls_iterations
from src.policies import load_bc_policy, load_expert_policy
from src.selective_dagger import collect_selective_episode, save_selective_episode, load_selective_labels
from src.selection import query_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--motion', choices=tuple(MOTIONS), required=True)
    parser.add_argument('--condition', required=True)
    parser.add_argument('--student', type=Path, required=True)
    parser.add_argument('--threshold-rad', type=float, required=True)
    parser.add_argument('--calibration-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = load_conditions(args.config)
    starts = {r['id']:r for r in plan['splits']['train']}
    if args.condition not in starts:
        parser.error('Expert labeling is allowed only on training starts')
    query_mask([0.0], args.threshold_rad)
    report = json.loads(args.calibration_report.read_text(encoding='utf-8'))
    chosen = [r for r in report['motions'] if r['motion'] == args.motion]
    if (report.get('schema') != 'g1.coursework.selective_calibration_report.v1'
            or report.get('role') != 'train' or len(chosen) != 1
            or chosen[0]['chosen_threshold_rad'] != args.threshold_rad):
        parser.error('Threshold does not match the calibration report')
    if args.output.suffix != '.npz' or any(p.exists() for p in (args.output,args.output.with_suffix('.json'),*label_paths(args.output))):
        parser.error('Use a new .npz output path')
    condition = starts[args.condition]
    motion, expert = input_paths(MOTIONS[args.motion])
    torch.set_num_threads(4)
    provenance = {'motion':str(motion),'motion_sha256':sha256(motion),
                  'checkpoint':str(args.student),'checkpoint_sha256':sha256(args.student),
                  'expert_checkpoint':str(expert),'expert_sha256':sha256(expert),
                  'policy':'student','purpose':'dagger_selective','beta':0,
                  'threshold_rad':args.threshold_rad,'calibration_report_sha256':sha256(args.calibration_report),
                  'device':'cpu','torch_version':str(torch.__version__),
                  'condition_id':condition['id'],'config_sha256':sha256(args.config)}
    with open_environment(EnvironmentConfig(motion,condition['seed'],'cpu',SOLVER_LIMIT)) as session:
        provenance['ls_iterations'] = verify_ls_iterations(session.raw.sim,SOLVER_LIMIT)
        student = load_bc_policy(args.student,'cpu')
        teacher = load_expert_policy(session,expert)
        rollout, indices, labels = collect_selective_episode(session,student,teacher,
            threshold_rad=args.threshold_rad,seed=condition['seed'],offsets=condition['offsets_rad'])
    meta = save_selective_episode(rollout,indices,labels,args.output,provenance)
    load_selective_labels(args.output)
    print('SELECTIVE_EPISODE_RESULT '+json.dumps({**rollout.summary(),**meta},allow_nan=False),flush=True)
    print('SELECTIVE_EPISODE_OK',flush=True)


if __name__ == '__main__':
    main()
