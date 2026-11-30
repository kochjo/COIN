#!/usr/bin/env python3
"""
The infeasibility measure (Birgin & Martínez 2014, eq. 4.9, with zero multipliers) of the decoded
reconstructions the FC evaluation jobs saved, before the final projection. Writes the largest
normalized violation per sample, checkpoint, result and constraint to each job's `infeasibility.csv`.
`--schedules` also scores COIN's median under the other penalty schedules.

Usage:
    python -m coninv_experiments.score_infeasibility adult lcld fin_data
    python -m coninv_experiments.score_infeasibility --schedules adult lcld fin_data
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from coninv_experiments import experiment
from coninv_experiments.common import REPO_ROOT
from coninv_experiments.record_constraint_residuals import violation
from coninv_experiments.run_paper_experiments import DRIVERS, ITERATIONS, build_config, evaluation_jobs

RESULTS = ("naive", "constrained", "constrained_pooled")
SCHEDULES = ("alg_4_1", "gradient_loss", "fixed_rho")
SCHEDULE_RESULTS = ("constrained_pooled",)


def largest_violations(dataset, data, labels):
    scales, kinds = dataset.constraint_scales(), dataset.constraint_kinds()
    for name, residual in dataset.constraint_residuals(data).items():
        yield {**labels, "constraint": name, "violation": float(violation(residual / scales[name], kinds[name]).max())}


def score(dataset_name, variant="a2"):
    job = next(job for job in evaluation_jobs() if (job.dataset, job.model, job.variant) == (dataset_name, "fc", variant))
    results = RESULTS if variant == "a2" else SCHEDULE_RESULTS
    config = build_config(job, 1)
    driver, _ = DRIVERS[dataset_name]
    dataset = driver.build_dataset(config)
    directory = REPO_ROOT / "results" / job.name
    rows = []
    for sample in range(1, config.n_samples + 1):
        X, _ = experiment.sample_batch(dataset, config, config.random_seed + sample)
        truth = dataset.decode_batch(X.clone().detach(), standardized=dataset.standardized)
        rows.extend(largest_violations(dataset, truth, {"sample": sample, "iteration": 0, "result": "ground_truth"}))
        for iteration in ITERATIONS:
            for result in results:
                path = directory / f"sample{sample}" / f"reconstructed_data_iter{iteration}_{result}.npy"
                labels = {"sample": sample, "iteration": iteration, "result": result}
                rows.extend(largest_violations(dataset, np.load(path, allow_pickle=True), labels))
    frame = pd.DataFrame(rows)
    frame.to_csv(directory / "infeasibility.csv", index=False)
    measure = frame.groupby(["result", "sample", "iteration"]).violation.max()
    print(f"{dataset_name} {variant}: largest ground-truth measure {measure.loc['ground_truth'].max():.3g}")
    print(measure.xs(ITERATIONS[-1], level="iteration").groupby("result").describe().to_string())


def main():
    parser = argparse.ArgumentParser(description="Score the infeasibility of the saved FC reconstructions.")
    parser.add_argument("datasets", nargs="+", choices=DRIVERS)
    parser.add_argument("--schedules", action="store_true", help="also score COIN pooled under the other penalty schedules")
    args = parser.parse_args()
    for dataset_name in args.datasets:
        for variant in ("a2", *SCHEDULES) if args.schedules else ("a2",):
            score(dataset_name, variant)


if __name__ == "__main__":
    main()
