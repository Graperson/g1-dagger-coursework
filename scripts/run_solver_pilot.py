"""Compare line-search limits on frozen training starts, without using test starts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from src.conditions import load_conditions
from src.metrics import compare_episodes, load_episode, tracking_rmse

MOTIONS = {
    "karate": "B_AttackKarate",
    "dance": "J_Dance23_MidnightSun",
}
LIMITS = (20, 60)
# Engineering screening tolerances, not a proof of numerical convergence.
MAX_TRACKING_RMSE_DELTA_RAD = 0.01
MAX_TRAJECTORY_RMSE_RAD = 0.02
MAX_STEP_DIFFERENCE = 1
WARNING = "linesearch iterations limit reached"


def pilot_conditions(plan: dict) -> list[dict]:
    """Use the nominal and largest-norm double-high TRAIN offset only."""
    train = plan["splits"]["train"]
    nominal = next(row for row in train if row["stratum"] == "nominal")
    strong = max((row for row in train if row["stratum"] == "double_high"),
                 key=lambda row: sum(v * v for v in row["offsets_rad"].values()))
    return [nominal, strong]


def compare_pair(low, high, limits: tuple[int, int], warnings: tuple[int, int]) -> dict:
    """Screen paired runs with the same reference, seed and initial offsets."""
    for ep, limit in zip((low, high), limits):
        meta = ep.metadata
        source = meta["provenance"]
        if (source.get("ls_iterations") != limit or source.get("purpose") != "solver_pilot"
                or source.get("policy") != "expert"):
            raise ValueError("Expected a verified expert solver-pilot rollout")
        if meta["requested_steps"] != meta["planned_full_steps"] or meta["stop_reason"] not in {"reference_complete", "failure"}:
            raise ValueError("Pilot requires full-horizon attempts with classified outcomes")
    a, b = (ep.metadata["provenance"] for ep in (low, high))
    for key in ("checkpoint_sha256", "device", "torch_version"):
        if not a.get(key) or a[key] != b.get(key):
            raise ValueError(f"Mismatched pilot pair: {key}")
    comparison = compare_episodes([low, high])
    n = comparison["common_rmse_steps"]
    rows = comparison["episodes"]
    rmse_delta = abs(rows[0]["rmse_rad"] - rows[1]["rmse_rad"])
    trajectory_rmse = tracking_rmse(low.q_actual[:n], high.q_actual[:n])
    step_delta = abs(low.steps - high.steps)
    same_outcome = low.metadata["stop_reason"] == high.metadata["stop_reason"]
    same_terms = set(low.metadata["fired_terms"]) == set(high.metadata["fired_terms"])
    stable = (same_outcome and same_terms and step_delta <= MAX_STEP_DIFFERENCE
              and rmse_delta <= MAX_TRACKING_RMSE_DELTA_RAD
              and trajectory_rmse <= MAX_TRAJECTORY_RMSE_RAD)
    # A pair can be insensitive to this change even when both attempts fail.
    # Report success separately; do not select a solver by expert success alone.
    return {"common_rmse_steps": n, "common_rmse_window_s": comparison["common_rmse_window_s"],
            "tracking_rmse_delta_rad": rmse_delta, "trajectory_rmse_rad": trajectory_rmse,
            "step_difference": step_delta, "same_outcome": same_outcome,
            "same_termination_terms": same_terms, "screen_stable": stable,
            "runs": [{"ls_iterations": limit, "reported_ls_warnings": count,
                      **{key: row[key] for key in ("steps", "duration_s", "success", "stop_reason", "rmse_rad")}}
                     for limit, count, row in zip(limits, warnings, rows)]}


def run_one(stem: str, condition: dict, limit: int, root: Path):
    """Run a fresh CPU process and preserve both native logs and trajectory."""
    output = root / f"{stem}__{condition['id']}__ls{limit}.npz"
    log = output.with_suffix(".log")
    command = [sys.executable, "-m", "scripts.run_rollout",
               "--motion", f"data/motions/{stem}.npz",
               "--expert", f"models/experts/{stem}_policy.pt",
               "--output", str(output), "--device", "cpu", "--seed", str(condition["seed"]),
               "--ls-iterations", str(limit), "--solver-pilot"]
    for joint, delta in condition["offsets_rad"].items():
        command.extend(["--offset", f"{joint}={delta}"])
    # Explicitly hide CUDA for subprocesses, even when called from a GPU shell.
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"}
    print(f"PILOT_RUN {stem} {condition['id']} ls={limit}", flush=True)
    start = time.monotonic()
    with log.open("x", encoding="utf-8") as stream:
        subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    elapsed = time.monotonic() - start
    episode = load_episode(output)
    if episode.metadata["seed"] != condition["seed"] or episode.metadata["initial_joint_offsets_rad"] != condition["offsets_rad"]:
        raise RuntimeError("Saved rollout does not match the frozen condition")
    count = log.read_text(encoding="utf-8", errors="replace").lower().count(WARNING)
    print(f"PILOT_RUN_DONE steps={episode.steps} warnings={count} wall_s={elapsed:.1f}", flush=True)
    return episode, count, elapsed, str(output), str(log)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/initial_conditions_v1.json"))
    parser.add_argument("--output-dir", type=Path, required=True, help="A new directory; existing runs are never overwritten")
    parser.add_argument("--limits", nargs=2, type=int, default=LIMITS, metavar=("LOW", "HIGH"))
    args = parser.parse_args()
    limits = tuple(args.limits)
    if not 0 < limits[0] < limits[1]:
        parser.error("Expected two positive increasing limits")
    plan = load_conditions(args.config)
    conditions = pilot_conditions(plan)
    # Check files before creating the output directory.
    for stem in MOTIONS.values():
        for path in (Path(f"data/motions/{stem}.npz"), Path(f"models/experts/{stem}_policy.pt")):
            if not path.is_file():
                parser.error(f"Missing input: {path}")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    pairs = []
    for motion, stem in MOTIONS.items():
        for condition in conditions:
            results = [run_one(stem, condition, limit, args.output_dir) for limit in limits]
            pair = compare_pair(results[0][0], results[1][0], limits, (results[0][1], results[1][1]))
            for row, run in zip(pair["runs"], results):
                row.update(wall_s=run[2], rollout=run[3], log=run[4])
            pairs.append({"motion": motion, "condition": condition, **pair})
    report = {"schema": "g1.coursework.solver_pilot.v1", "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
              "limits": list(limits), "thresholds": {"tracking_rmse_delta_rad": MAX_TRACKING_RMSE_DELTA_RAD,
              "trajectory_rmse_rad": MAX_TRAJECTORY_RMSE_RAD, "step_difference": MAX_STEP_DIFFERENCE},
              "pairs": pairs, "all_pairs_stable": all(p["screen_stable"] for p in pairs),
              "high_limit_no_reported_ls_warnings": all(p["runs"][1]["reported_ls_warnings"] == 0 for p in pairs)}
    with (args.output_dir / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print("SOLVER_PILOT_RESULT " + json.dumps(report, ensure_ascii=False, allow_nan=False))
    # OK means completion of the diagnostic, not acceptance of the solver.
    print("SOLVER_PILOT_OK")


if __name__ == "__main__":
    main()
