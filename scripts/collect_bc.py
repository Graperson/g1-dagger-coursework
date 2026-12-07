"""Collect frozen train/validation expert episodes and build initial BC datasets."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

from scripts.run_solver_pilot import MOTIONS, LIMITS, WARNING, compare_pair, pilot_conditions
from src.conditions import load_conditions
from src.dataset import build_expert_dataset, check_train_validation, load_dataset, save_dataset
from src.metrics import load_episode, episode_metrics

ROLES = ("train", "validation")
SOLVER_LIMIT = 60


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def input_paths(stem: str) -> tuple[Path, Path]:
    return Path(f"data/motions/{stem}.npz"), Path(f"models/experts/{stem}_policy.pt")


def input_identity(stem: str) -> dict:
    motion, expert = input_paths(stem)
    return {"motion_sha256": sha256(motion), "checkpoint_sha256": sha256(expert),
            "device": "cpu", "torch_version": str(torch.__version__), "policy": "expert"}


def validate_episode(path: Path, condition: dict, identity: dict, limit: int, *, pilot=False):
    """Verify the observed episode against the requested run before reusing it."""
    ep = load_episode(path)
    meta = ep.metadata
    source = meta["provenance"]
    if any(source.get(k) != v for k, v in identity.items()) or source.get("ls_iterations") != limit:
        raise ValueError(f"{path}: unexpected input or environment identity")
    if (source.get("purpose") == "solver_pilot") != pilot:
        raise ValueError(f"{path}: incorrect episode purpose")
    if meta["seed"] != condition["seed"] or meta["initial_joint_offsets_rad"] != condition["offsets_rad"]:
        raise ValueError(f"{path}: initial condition mismatch")
    if meta["requested_steps"] != meta["planned_full_steps"] or meta["stop_reason"] not in {"reference_complete", "failure"}:
        raise ValueError(f"{path}: not a classified full-horizon attempt")
    return ep


def verify_pilot(report_path: Path, config: Path, plan: dict, identities: dict) -> dict:
    """Recalculate acceptance from saved pilot trajectories and logs, not just OK."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (report.get("schema") != "g1.coursework.solver_pilot.v1"
            or report.get("config_sha256") != sha256(config)
            or report.get("limits") != list(LIMITS)
            or report.get("all_pairs_stable") is not True
            or report.get("high_limit_no_reported_ls_warnings") is not True):
        raise ValueError("Solver pilot did not pass the agreed screen, or its configuration differs; inspect report.json")
    conditions = pilot_conditions(plan)
    expected = {(motion, condition["id"]): condition for motion in MOTIONS for condition in conditions}
    rows = report["pairs"]
    if len(rows) != len(expected) or {(r["motion"], r["condition"]["id"]) for r in rows} != set(expected):
        raise ValueError("Unexpected or missing pilot pairs")
    checked = []
    for row in rows:
        motion = row["motion"]
        condition = expected[motion, row["condition"]["id"]]
        if row["condition"] != condition:
            raise ValueError("Pilot condition does not match frozen plan")
        episodes, warnings = [], []
        for limit in LIMITS:
            path = report_path.parent / f"{MOTIONS[motion]}__{condition['id']}__ls{limit}.npz"
            episodes.append(validate_episode(path, condition, identities[motion], limit, pilot=True))
            warnings.append(path.with_suffix(".log").read_text(encoding="utf-8", errors="replace").lower().count(WARNING))
        pair = compare_pair(*episodes, LIMITS, tuple(warnings))
        if not pair["screen_stable"] or warnings[1] != 0:
            raise ValueError(f"Recalculated solver screen failed: {motion}, {condition['id']}")
        checked.append({"motion": motion, "condition": condition, **pair})
    return {"report_sha256": sha256(report_path), "ls_iterations": SOLVER_LIMIT, "pairs": checked}


def collection_jobs(plan: dict):
    """Never schedule test starts or load test trajectories."""
    for motion, stem in MOTIONS.items():
        for role in ROLES:
            for condition in plan["splits"][role]:
                yield motion, stem, role, condition


def collect_one(stem: str, condition: dict, identity: dict, path: Path):
    """Create one fresh CPU process per episode; retain logs and valid failures."""
    log = path.with_suffix(".log")
    files = (path, path.with_suffix(".json"), log)
    if any(p.exists() for p in files):
        if not all(p.is_file() for p in files) or "ROLLOUT_OK" not in log.read_text(encoding="utf-8", errors="replace").splitlines():
            raise RuntimeError(f"Incomplete episode {path}; preserve its files elsewhere before resuming")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        motion, expert = input_paths(stem)
        command = [sys.executable, "-m", "scripts.run_rollout", "--motion", str(motion),
                   "--expert", str(expert), "--output", str(path), "--device", "cpu",
                   "--ls-iterations", str(SOLVER_LIMIT), "--seed", str(condition["seed"])]
        for name, delta in condition["offsets_rad"].items():
            command.extend(["--offset", f"{name}={delta}"])
        with log.open("x", encoding="utf-8") as stream:
            subprocess.run(command, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"},
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
    ep = validate_episode(path, condition, identity, SOLVER_LIMIT)
    metrics = episode_metrics(ep)
    count = log.read_text(encoding="utf-8", errors="replace").lower().count(WARNING)
    return {"rollout": str(path), "rollout_sha256": sha256(path), "summary_sha256": sha256(path.with_suffix('.json')),
            "reported_ls_warnings": count, **{k: metrics[k] for k in ("steps", "duration_s", "success", "stop_reason", "rmse_rad")}}


def persist_dataset(paths: list[Path], role: str, output: Path):
    """Build from the exact scheduled trajectories and verify saved content on resume."""
    expected = build_expert_dataset(paths, role=role)
    if output.exists() or output.with_suffix(".json").exists():
        actual = load_dataset(output)
        # Hashes of all paired arrays and original trajectories are validated by loader.
        if {k: v for k, v in actual.metadata.items() if k != "dataset_sha256"} != expected.metadata:
            raise ValueError(f"Existing dataset does not match this collection: {output}")
    else:
        save_dataset(expected, output)
        actual = load_dataset(output)
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/initial_conditions_v1.json"))
    parser.add_argument("--pilot-report", type=Path, default=Path("outputs/pilot/solver_v1/report.json"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--resume", action="store_true", help="Reuse only complete verified episodes of the same collection")
    args = parser.parse_args()
    plan = load_conditions(args.config)
    identities = {motion: input_identity(stem) for motion, stem in MOTIONS.items()}
    try:
        pilot = verify_pilot(args.pilot_report, args.config, plan, identities)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    manifest = {"schema": "g1.coursework.bc_collection.v1", "config_sha256": sha256(args.config),
                "inputs": identities, "pilot": pilot,
                "code_sha256": {str(p): sha256(p) for root in (Path("src"), Path("scripts")) for p in sorted(root.glob("*.py"))}}
    root = args.output_dir
    manifest_path = root / "manifest.json"
    if args.resume:
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            parser.error("Existing collection manifest differs; use a new output directory")
        if (root / "report.json").exists():
            parser.error("Collection already finished; inspect its report.json")
    else:
        root.mkdir(parents=True, exist_ok=False)
        write_json(manifest_path, manifest)
    jobs = list(collection_jobs(plan))
    records = []
    paths = {(motion, role): [] for motion in MOTIONS for role in ROLES}
    for i, (motion, stem, role, condition) in enumerate(jobs, 1):
        print(f"COLLECT {i}/{len(jobs)} {motion} {condition['id']}", flush=True)
        path = root / "rollouts" / motion / role / f"{condition['id']}.npz"
        row = collect_one(stem, condition, identities[motion], path)
        records.append({"motion": motion, "role": role, "condition": condition, **row})
        paths[motion, role].append(path)
        print(f"COLLECT_DONE steps={row['steps']} success={row['success']} warnings={row['reported_ls_warnings']}", flush=True)
    datasets = []
    for motion in MOTIONS:
        built = {}
        for role in ROLES:
            output = root / "datasets" / motion / f"{role}.npz"
            ds = persist_dataset(paths[motion, role], role, output)
            built[role] = ds
            group = [r for r in records if r["motion"] == motion and r["role"] == role]
            datasets.append({"motion": motion, "role": role, "episodes": len(group), "samples": ds.samples,
                             "successful_episodes": sum(r["success"] for r in group),
                             "reported_ls_warnings": sum(r["reported_ls_warnings"] for r in group),
                             "dataset": str(output), "dataset_sha256": ds.metadata["dataset_sha256"]})
        check_train_validation(built["train"], built["validation"])
    report = {"schema": "g1.coursework.bc_collection_report.v1", "manifest_sha256": sha256(manifest_path),
              "ls_iterations": SOLVER_LIMIT, "datasets": datasets, "episodes": records}
    write_json(root / "report.json", report)
    print("BC_COLLECTION_RESULT " + json.dumps({k: v for k, v in report.items() if k != "episodes"}, ensure_ascii=False, allow_nan=False))
    print("BC_COLLECTION_OK")


if __name__ == "__main__":
    main()
