#!/usr/bin/env python3
"""
Runs the protocol of `experiment.py` on LCLD.

Usage:
    python run_lcld_inversion_attacks.py --job-name=exp1 --iterations=100,1500 --n-samples=50
"""

import sys
from functools import lru_cache
from pathlib import Path

# Run either as a module or as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coninv_experiments import experiment
from coninv_experiments.custom_types import LcldExperimentConfig
from datasets import LCLD


@lru_cache(maxsize=1)
def _build_dataset(
    device, categorical_projection, rho_max, rho_init, max_samples, dataset_seed
):
    dataset = LCLD(
        device=device,
        categorical_projection=categorical_projection,
        rho_max=rho_max,
        rho_init=rho_init,
        max_samples=max_samples,
        random_state=dataset_seed,
    )
    dataset.standardize()
    return dataset


def build_dataset(config):
    """The standardized LCLD dataset, cached per worker process; `fed_avg_attack` resets its constraints."""
    return _build_dataset(
        config.device,
        config.categorical_projection,
        config.rho_max,
        config.rho_init,
        config.max_samples,
        config.dataset_seed,
    )


def run_experiment(job_name: str, config: LcldExperimentConfig):
    population = (
        f"Population: {config.max_samples or 'all'} rows of lcld_v2.csv.gz, "
        f"dataset_seed {config.dataset_seed}"
    )
    experiment.run_experiment(
        job_name, config, build_dataset, "LCLD", details=[population]
    )


if __name__ == "__main__":
    defaults = LcldExperimentConfig._field_defaults
    parser = experiment.build_parser("LCLD", LcldExperimentConfig)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=defaults["max_samples"],
        help=f"Rows loaded from lcld_v2.csv.gz; 0 loads all 1.22M. Default: {defaults['max_samples']}",
    )
    parser.add_argument(
        "--dataset-seed",
        type=int,
        default=defaults["dataset_seed"],
        help="Seed pinning the subsample and train/test split. "
        f"Default: {defaults['dataset_seed']}",
    )
    args = parser.parse_args()
    run_experiment(
        args.job_name,
        LcldExperimentConfig(
            **experiment.shared_config_arguments(args),
            max_samples=args.max_samples or None,
            dataset_seed=args.dataset_seed,
        ),
    )
