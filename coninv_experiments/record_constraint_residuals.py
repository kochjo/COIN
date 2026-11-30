#!/usr/bin/env python3
"""
Per-row constraint residuals in feature units, unnormalized, along both arms' attack trajectories on
the tuning batches: `residual` is `penalty_fn` (stored with its scale), `derived_gap` the identity's
derived feature minus its deriving function.

Usage:
    python -m coninv_experiments.record_constraint_residuals fin_data lcld --max-n-cpus=6
"""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch

from coninv_experiments import experiment
from coninv_experiments.common import provenance, setup_output_directory
from coninv_experiments.run_paper_experiments import DRIVERS, ITERATIONS, Job, a2_rho, build_config
from datasets.utils import _to_numpy
from models import training_criterion

CHECKPOINTS = sorted({1, 2, 5, 20, 200, *ITERATIONS})
JOB_NAME = "paper/normalization/{dataset}"


def residual_config(dataset_name, max_n_cpus):
    job = Job("tuning", dataset_name, "fc", "a2", a2_rho(dataset_name))
    return build_config(job, max_n_cpus)._replace(iterations_list=CHECKPOINTS, trace_period=0)


def continuous_features(dataset, encoded):
    return {
        name: encoded[:, indices[0]]
        for name, (kind, indices) in dataset.train_feature_index_map.items()
        if kind == "cont"
    }


def as_float64(values):
    return np.asarray(_to_numpy(values), dtype=np.float64)


def derived_gaps(dataset, encoded):
    features = continuous_features(dataset, encoded)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            name: as_float64(features[definition.derived_feature]) - as_float64(definition.deriving_fn(features))
            for name, definition in dataset.identities().items()
        }


def residual_rows(dataset, reconstruction, labels):
    encoded = reconstruction.detach() * dataset.std + dataset.mean
    residuals = dataset.constraint_residuals(encoded)
    gaps = derived_gaps(dataset, encoded)
    for name, residual in residuals.items():
        gap = gaps.get(name, np.full_like(residual, np.nan))
        for row, (value, derived_gap) in enumerate(zip(residual, gap)):
            yield {**labels, "row": row, "constraint": name, "residual": value, "derived_gap": derived_gap}


def record_sample(dataset_name, sample_id, config):
    torch.set_num_threads(1)
    driver, _ = DRIVERS[dataset_name]
    dataset = driver.build_dataset(config)
    seed = config.random_seed + sample_id
    network = experiment.create_model(dataset, config)
    X, y = experiment.sample_batch(dataset, config, seed)
    client_params = experiment.synthesize_client_update(network, X, y, training_criterion(config.model), config)

    rows = []
    for arm in experiment.ARMS:
        np.random.seed(seed)
        torch.manual_seed(seed)

        def record(iteration, reconstruction, loss, arm=arm):
            labels = {"sample": sample_id, "arm": arm.name, "iteration": iteration, "loss": loss}
            rows.extend(residual_rows(dataset, reconstruction, labels))

        experiment.run_attack(
            network,
            client_params,
            X,
            y,
            dataset,
            config,
            max(CHECKPOINTS),
            arm.use_constraints,
            sigmoid_trick=not arm.use_constraints,
            checkpoint_iterations=CHECKPOINTS,
            checkpoint_callback=record,
        )
    return pd.DataFrame(rows)


def violation(residual, kind):
    return np.clip(residual, 0.0, None) if kind == "ineq" else np.abs(residual)


def constraint_rows(dataset):
    encoded = dataset.get_Xtrain() * dataset.std + dataset.mean
    kinds = dataset.constraint_kinds()
    return pd.DataFrame(
        {
            "constraint": name,
            "scale": dataset.constraint_scales()[name],
            "kind": kinds[name],
            "identity": name in dataset.identities(),
            "ground_truth_max_violation": float(violation(residual, kinds[name]).max()),
        }
        for name, residual in dataset.constraint_residuals(encoded).items()
    )


def record_dataset(dataset_name, max_n_cpus):
    config = residual_config(dataset_name, max_n_cpus)
    output_dir = setup_output_directory(JOB_NAME.format(dataset=dataset_name))
    driver, _ = DRIVERS[dataset_name]
    constraint_rows(driver.build_dataset(config)).to_csv(output_dir / "constraints.csv", index=False)

    samples = range(1, config.n_samples + 1)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max_n_cpus, mp_context=context) as pool:
        frames = list(pool.map(record_sample, [dataset_name] * len(samples), samples, [config] * len(samples)))
    pd.concat(frames, ignore_index=True).to_csv(output_dir / "residuals.csv.gz", index=False)

    record = {"config": config._asdict(), "provenance": provenance()}
    (output_dir / "run_config.json").write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(f"{dataset_name}: {len(samples)} samples written to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="+", choices=sorted(DRIVERS))
    parser.add_argument("--max-n-cpus", type=int, default=6)
    args = parser.parse_args()
    for dataset_name in args.datasets:
        record_dataset(dataset_name, args.max_n_cpus)


if __name__ == "__main__":
    main()
