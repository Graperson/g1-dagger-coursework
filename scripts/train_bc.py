"""Train independent initial BC policies from the verified expert collection."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import torch

from scripts.collect_bc import sha256, write_json, SOLVER_LIMIT
from src.conditions import load_conditions
from src.dataset import load_dataset, check_train_validation
from src.policies import load_bc_policy
from src.training import TrainingConfig, fit_bc, evaluate_mse

MOTIONS = ("karate", "dance")
ROLES = ("train", "validation")


def load_collection(root: Path, config: Path):
    """Check collection provenance, dataset identities and exact planned starts."""
    plan = load_conditions(config)
    manifest_path = root / "manifest.json"
    report_path = root / "report.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (manifest.get("schema") != "g1.coursework.bc_collection.v1"
            or manifest.get("config_sha256") != sha256(config)
            or report.get("schema") != "g1.coursework.bc_collection_report.v1"
            or report.get("manifest_sha256") != sha256(manifest_path)
            or report.get("ls_iterations") != SOLVER_LIMIT):
        raise ValueError("Collection manifest or solver setting mismatch")
    rows = report["datasets"]
    indexed = {(r["motion"], r["role"]): r for r in rows}
    if len(rows) != 4 or set(indexed) != {(m, r) for m in MOTIONS for r in ROLES}:
        raise ValueError("Expected four distinct train/validation datasets")
    datasets = {}
    for motion in MOTIONS:
        identity = manifest["inputs"][motion]
        for role in ROLES:
            path = root / "datasets" / motion / f"{role}.npz"
            ds = load_dataset(path)
            meta, row = ds.metadata, indexed[motion, role]
            expected = [(r["seed"], r["offsets_rad"]) for r in plan["splits"][role]]
            observed = [(r["seed"], r["initial_joint_offsets_rad"]) for r in meta["episodes"]]
            if (meta["role"] != role or observed != expected
                    or meta["ls_iterations"] != SOLVER_LIMIT
                    or meta["motion_sha256"] != identity["motion_sha256"]
                    or meta["expert_sha256"] != identity["checkpoint_sha256"]
                    or meta["device"] != identity["device"]
                    or meta["torch_version"] != identity["torch_version"]
                    or meta["dataset_sha256"] != row["dataset_sha256"]
                    or ds.samples != row["samples"] or len(observed) != row["episodes"]
                    or sum(e["stop_reason"] == "reference_complete" for e in meta["episodes"]) != row["successful_episodes"]
                    or row["reported_ls_warnings"] != 0):
                raise ValueError(f"Dataset does not match verified collection: {motion}/{role}")
            datasets[motion, role] = ds
        check_train_validation(datasets[motion, "train"], datasets[motion, "validation"])
    return plan, datasets, sha256(report_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, default=Path("outputs/bc/collection_v1"))
    parser.add_argument("--config", type=Path, default=Path("configs/initial_conditions_v1.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--motion", choices=MOTIONS, help="Optional single-motion run")
    parser.add_argument("--seed", type=int, help="Optional single training seed from the frozen plan")
    args = parser.parse_args()
    plan, datasets, collection_hash = load_collection(args.collection, args.config)
    if args.seed is not None and args.seed not in plan["training_seeds"]:
        parser.error("Seed must be from the frozen plan")
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    torch.set_num_threads(4)
    # CPU by default; use the same device for all branches of a comparison.
    torch.use_deterministic_algorithms(True)
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=False)
    manifest = {"schema": "g1.coursework.bc_training.v1", "collection_report_sha256": collection_hash,
                "config_sha256": sha256(args.config), "torch_version": str(torch.__version__),
                "device": args.device, "threads": torch.get_num_threads(),
                "code_sha256": {str(p): sha256(p) for p in (Path("src/training.py"), Path("src/policies.py"), Path("src/dataset.py"), Path(__file__))}}
    write_json(root / "manifest.json", manifest)
    results = []
    for motion in ((args.motion,) if args.motion else MOTIONS):
        train, val = datasets[motion, "train"], datasets[motion, "validation"]
        for seed in ((args.seed,) if args.seed is not None else plan["training_seeds"]):
            config = TrainingConfig(seed=seed, device=args.device)
            output = root / motion / f"seed_{seed}"
            output.mkdir(parents=True, exist_ok=False)
            print(f"BC_TRAIN {motion} seed={seed}", flush=True)
            def progress(row):
                if row["epoch"] == 1 or row["epoch"] % 5 == 0:
                    print(f"EPOCH {row['epoch']:02d} train_mse={row['train_mse']:.8f} validation_mse={row['validation_mse']:.8f}", flush=True)
            start = time.perf_counter()
            checkpoint, info = fit_bc(train, val, config, on_epoch=progress)
            checkpoint["metadata"].update({"motion": motion, "motion_sha256": train.metadata["motion_sha256"],
                                           "expert_sha256": train.metadata["expert_sha256"],
                                           "train_sha256": train.metadata["dataset_sha256"],
                                           "validation_sha256": val.metadata["dataset_sha256"],
                                           "ls_iterations": SOLVER_LIMIT, "training_config": asdict(config)})
            path = output / "best.pt"
            with path.open("xb") as stream:
                torch.save(checkpoint, stream)
            # Load through the actual rollout interface and independently recompute loss.
            restored = load_bc_policy(path, args.device)
            x = torch.as_tensor(val.observations, device=args.device)
            y = torch.as_tensor(val.expert_actions, device=args.device)
            mse = evaluate_mse(restored, x, y, config.batch_size)
            if abs(mse - info["best_validation_mse"]) > 1e-9 * max(1., mse):
                raise RuntimeError("Restored checkpoint validation loss mismatch")
            row = {"motion": motion, "seed": seed, "config": asdict(config),
                   "train_samples": train.samples, "validation_samples": val.samples,
                   "checkpoint": str(path), "checkpoint_sha256": sha256(path),
                   "restored_validation_mse": mse, "wall_s": time.perf_counter()-start,
                   **{k:v for k,v in info.items() if k != "history"}}
            write_json(output / "history.json", {**row, "history": info["history"]})
            results.append(row)
            print("BC_MODEL_RESULT " + json.dumps(row, allow_nan=False), flush=True)
    report = {"schema": "g1.coursework.bc_training_report.v1", "manifest_sha256": sha256(root / "manifest.json"), "models": results}
    write_json(root / "report.json", report)
    print("BC_TRAIN_RESULT " + json.dumps(report, allow_nan=False), flush=True)
    print("BC_TRAIN_OK", flush=True)


if __name__ == "__main__":
    main()
