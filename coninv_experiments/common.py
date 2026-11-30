"""Result I/O of the experiments: one `sample{N}` directory per Monte-Carlo batch of a job."""

import json
import os
import platform
import subprocess
import sys
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def _git(*args):
    """The output of a git command, or None where git is unavailable."""
    try:
        result = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.rstrip()


def provenance():
    """The commit, the modified tracked files and the environment a job runs in."""
    status = _git("status", "--porcelain", "--untracked-files=no")
    modified = None if status is None else [line[3:] for line in status.splitlines()]
    return {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": None if modified is None else bool(modified),
        "modified": modified,
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "torch": torch.__version__,
    }


def setup_output_directory(job_name, subdirectory=None):
    """Create the output directory of a job or of one of its units."""
    output_dir = REPO_ROOT / "results" / job_name
    if subdirectory is not None:
        output_dir = output_dir / subdirectory
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def process_iteration_list(iter_str: str) -> "list[int]":
    """Parse e.g. '100,500,1000' into a list of integers."""
    return [int(x.strip()) for x in iter_str.split(",")]


def to_json_serializable(obj):
    """Recursively convert numpy types to native Python types."""
    if isinstance(obj, dict):
        return {k: to_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [to_json_serializable(item) for item in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    else:
        return obj


def save_results(
    output_dir,
    sample_id,
    iteration,
    attack_type,
    eval_results,
    reconstructed_data,
):
    """Append one attack's metrics to its checkpoint CSV and save the reconstruction."""
    csv_path = output_dir / f"metrics_iter{iteration}.csv"
    csv_data = {
        "sample": sample_id,
        "iteration": iteration,
        "attack_type": attack_type,
        "reconstruction_loss": eval_results["reconstruction_loss"],
        "mean_loss_tableak": eval_results["mean_loss_tableak"],
        "mean_loss_cats": eval_results["mean_loss_cats"],
        "constraint_violations_json": json.dumps(
            to_json_serializable(eval_results["constraint_violations"])
        ),
        "cost_all_json": json.dumps(to_json_serializable(eval_results["cost_all"])),
        "cost_all_cats_json": json.dumps(
            to_json_serializable(eval_results["cost_all_cats"])
        ),
    }

    projected = eval_results.get("final_projection")
    if projected is not None:
        csv_data.update(
            {
                "mean_loss_tableak_projected": projected["mean_loss_tableak"],
                "mean_loss_cats_projected": projected["mean_loss_cats"],
                "constraint_violations_projected_json": json.dumps(
                    to_json_serializable(projected["constraint_violations"])
                ),
                "cost_all_projected_json": json.dumps(
                    to_json_serializable(projected["cost_all"])
                ),
                "cost_all_cats_projected_json": json.dumps(
                    to_json_serializable(projected["cost_all_cats"])
                ),
                "projection_displacement": projected["displacement"],
                "projection_sweeps": projected["sweeps"],
                "projection_converged": projected["converged"],
            }
        )

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df = pd.concat([df, pd.DataFrame([csv_data])], ignore_index=True)
    else:
        df = pd.DataFrame([csv_data])

    df.to_csv(csv_path, index=False)

    npy_path = output_dir / f"reconstructed_data_iter{iteration}_{attack_type}.npy"
    np.save(npy_path, reconstructed_data)
    if projected is not None:
        np.save(
            output_dir / f"reconstructed_data_iter{iteration}_{attack_type}_projected.npy",
            projected["reconstructed_data"],
        )


def save_trace(output_dir, sample_id, attack_type, records):
    """Write the trace records of one trajectory."""
    csv_path = output_dir / f"trace_{attack_type}.csv"
    rows = [
        {
            "sample": sample_id,
            "iteration": record["iteration"],
            "event": record["event"],
            "attack_type": attack_type,
            "rec_loss": record["rec_loss"],
            "penalty_loss": record["penalty_loss"],
            "rec_grad_norm": record["rec_grad_norm"],
            "penalty_grad_norm": record["penalty_grad_norm"],
            "penalty_dominant_frac": record["penalty_dominant_frac"],
            "step_size": record["step_size"],
            "learning_rate": record["learning_rate"],
            "sigmoid_saturated_frac": record["sigmoid_saturated_frac"],
            "constraints_json": (
                json.dumps(to_json_serializable(record["constraints"]))
                if record["constraints"] is not None
                else None
            ),
        }
        for record in records
    ]
    pd.DataFrame(rows).to_csv(csv_path, index=False)


def save_restart_scores(output_dir, iteration, arm, rows):
    """Write the scores of every restart of one arm at one checkpoint."""
    pd.DataFrame(rows).to_csv(output_dir / f"restarts_iter{iteration}_{arm}.csv", index=False)


def _restarts_path(output_dir, iteration, arm):
    return output_dir / f"restarts_iter{iteration}_{arm}.npz"


def save_restarts(output_dir, iteration, arm, restarts):
    """Write every restart of one arm at one checkpoint, for `load_restarts`."""
    np.savez(
        _restarts_path(output_dir, iteration, arm),
        members=torch.stack(restarts.members).cpu().numpy(),
        losses=np.array(restarts.losses),
        selection_losses=np.array(restarts.selection_losses),
        violations=np.array(restarts.violations),
    )


def load_restarts(output_dir, iteration, arm):
    """The restarts `save_restarts` wrote, as the keyword arguments of `experiment.aggregate_restarts`."""
    with np.load(_restarts_path(output_dir, iteration, arm)) as saved:
        return {
            "members": tuple(torch.from_numpy(member) for member in saved["members"]),
            "losses": tuple(saved["losses"].tolist()),
            "selection_losses": tuple(saved["selection_losses"].tolist()),
            "violations": tuple(saved["violations"].tolist()),
        }


UNIT_OUTPUT_PATTERNS = (
    "metrics_iter*.csv",
    "reconstructed_data_iter*.npy",
    "trace_*.csv",
    "restarts_iter*.csv",
    "restarts_iter*.npz",
)


def clear_unit_outputs(output_dir):
    """Delete everything an earlier run wrote for one unit."""
    for pattern in UNIT_OUTPUT_PATTERNS:
        for path in output_dir.glob(pattern):
            path.unlink()


def results_are_complete(output_dir, checkpoints, attack_types, restart_arms=()):
    """
    Whether a unit holds a row of every attack type at every checkpoint and the saved restarts of every
    restart arm. The rows are appended one by one, so the files existing is not enough.
    """
    if not all(_restarts_path(output_dir, max(checkpoints), arm).exists() for arm in restart_arms):
        return False
    for checkpoint in checkpoints:
        csv_path = output_dir / f"metrics_iter{checkpoint}.csv"
        if not csv_path.exists():
            return False
        try:
            present = set(pd.read_csv(csv_path)["attack_type"])
        except (pd.errors.EmptyDataError, KeyError):
            return False
        if not set(attack_types) <= present:
            return False
    return True


def report_progress(label, summary, checkpoints, done_count, total):
    """Print the final TabLeak scores of a finished unit."""
    final = max(checkpoints)
    naive = summary.get((final, "naive"), float("nan"))
    constrained = summary.get((final, "constrained"), float("nan"))
    print(
        f"[{done_count}/{total}] {label}: iter {final} "
        f"tableak score naive={naive:.4f} constrained={constrained:.4f}"
    )


def _is_pre_inversion(row):
    """Whether a metrics row stores the matching as a cost, as runs did before the TabLeak/CATS split."""
    return "mean_loss_tableak" not in row.index


def read_matching_scores(row):
    """The (TabLeak, CATS) scores of one metrics row; CATS is NaN for a pre-inversion row."""
    if _is_pre_inversion(row):
        return 1.0 - row["mean_loss"], np.nan
    return row["mean_loss_tableak"], row.get("mean_loss_cats", np.nan)


def read_fraction_perfect(row):
    """The fraction of perfectly reconstructed rows of one metrics row."""
    per_row = np.array(json.loads(row["cost_all_json"]))
    return float(np.mean(per_row == (0.0 if _is_pre_inversion(row) else 1.0)))


def load_metrics(results_dir):
    """Every checkpoint CSV of a job, one row per sample, checkpoint and attack type."""
    records = []
    for file_path in glob(os.path.join(results_dir, "sample*", "metrics_iter*.csv")):
        for _, row in pd.read_csv(file_path).iterrows():
            tableak, cats = read_matching_scores(row)
            record = {
                "sample": row["sample"],
                "iteration": row["iteration"],
                "attack_type": row["attack_type"],
                "mean_loss_tableak": tableak,
                "mean_loss_cats": cats,
                "rec_loss": row["reconstruction_loss"],
                "accuracy": 100.0 * tableak,
                "fraction_perfect": read_fraction_perfect(row),
            }
            record.update(json.loads(row["constraint_violations_json"]))
            records.append(record)
    return pd.DataFrame(records).sort_values(by="iteration")


PROJECTION_SCORES = {
    "mean_loss_tableak": "TabLeak",
    "mean_loss_tableak_projected": "TabLeak + projection",
    "mean_loss_cats_projected": "CATS + projection",
}


def load_final_projection_metrics(results_dir):
    """The scores before and after the final projection, one row per unit, checkpoint and arm."""
    records = []
    for file_path in glob(os.path.join(results_dir, "*", "metrics_iter*.csv")):
        df = pd.read_csv(file_path)
        if "mean_loss_tableak_projected" not in df.columns:
            raise ValueError(
                f"{file_path} predates the final projection; rerun the job to score it."
            )
        unit = os.path.basename(os.path.dirname(file_path))
        for _, row in df.iterrows():
            violations = json.loads(row["constraint_violations_projected_json"])
            records.append(
                {
                    "unit": unit,
                    "iteration": row["iteration"],
                    "attack_type": row["attack_type"],
                    **{column: row[column] for column in PROJECTION_SCORES},
                    "projection_displacement": row["projection_displacement"],
                    "projection_sweeps": row.get("projection_sweeps"),
                    "projection_converged": row.get("projection_converged"),
                    "max_projected_violation": max(violations.values(), default=0.0),
                }
            )
    return pd.DataFrame(records).sort_values(by="iteration")
