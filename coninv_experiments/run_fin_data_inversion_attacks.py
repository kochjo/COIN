#!/usr/bin/env python3
"""
Runs the protocol of `experiment.py` on FinData.

Usage:
    python run_fin_data_inversion_attacks.py --job-name=exp1 --iterations=100,1500 --n-samples=50
"""

import sys
from pathlib import Path

# Run either as a module or as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coninv_experiments import experiment
from coninv_experiments.custom_types import FinDataExperimentConfig
from datasets import FinData


def build_dataset(config):
    """The standardized FinData dataset."""
    dataset = FinData(
        device=config.device,
        categorical_projection=config.categorical_projection,
        rho_max=config.rho_max,
        rho_init=config.rho_init,
    )
    dataset.standardize()
    return dataset


def run_experiment(job_name: str, config: FinDataExperimentConfig):
    experiment.run_experiment(job_name, config, build_dataset, "FinData")


if __name__ == "__main__":
    args = experiment.build_parser("FinData", FinDataExperimentConfig).parse_args()
    run_experiment(
        args.job_name,
        FinDataExperimentConfig(**experiment.shared_config_arguments(args)),
    )
