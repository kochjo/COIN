#!/usr/bin/env python3
"""
Every job of the paper's tuning, calibration, evaluation and reproduction stages. A job is a
(dataset, model, variant), run by its dataset's driver into
`results/paper/<stage>/<dataset>/<model>/<variant>`; a variant states the config fields it changes.
The tuning stage picks `A2_RHO` and `FIXED_RHO`, which the later stages need.

Usage:
    python -m coninv_experiments.run_paper_experiments tuning --list
    python -m coninv_experiments.run_paper_experiments tuning --index=3
    python -m coninv_experiments.run_paper_experiments evaluation --select=lcld/fc/
"""

import argparse
import sys
from pathlib import Path
from typing import NamedTuple

# Run either as a module or as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coninv_experiments import (
    run_adult_inversion_attacks,
    run_fin_data_inversion_attacks,
    run_lcld_inversion_attacks,
)
from coninv_experiments.custom_types import (
    AdultExperimentConfig,
    FinDataExperimentConfig,
    LcldExperimentConfig,
)

DRIVERS = {
    "adult": (run_adult_inversion_attacks, AdultExperimentConfig),
    "lcld": (run_lcld_inversion_attacks, LcldExperimentConfig),
    "fin_data": (run_fin_data_inversion_attacks, FinDataExperimentConfig),
}
MODELS = ("fc", "tabm", "resnet")

ITERATIONS = [10, 50, 100, 250, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]
N_SAMPLES = 50
TRACE_PERIOD = 10
# Sample N attacks the batch drawn with seed + N; the seed also initializes the network.
SEEDS = {"tuning": 1000, "calibration": 1000, "evaluation": 42, "reproduction": 42}
# Restarts per attack.
RESTARTS = {"tuning": 1, "calibration": 30, "evaluation": 30, "reproduction": 30}

# The evaluation's ADULT FC job at TabLeak's budget of 1,500 iterations, against Table 1 of TabLeak.
REPRODUCTION_BATCH_SIZES = (32,)
REPRODUCTION_ITERATIONS = [iteration for iteration in ITERATIONS if iteration <= 1500]

# The per-constraint schedule's (rho_init, rho_max) per dataset, as the tuning stage picked them.
A2_RHO = {"adult": (0.2, 10), "lcld": (100, 1000), "fin_data": (0.2, 10_000)}
# The fixed rho of the ablation per dataset, as the tuning stage picked it.
FIXED_RHO = {"adult": 30, "lcld": 100, "fin_data": 3000}
# The per-constraint schedule's initial rho in the first tuning round.
BASE_RHO_INIT = 0.2


class Job(NamedTuple):
    stage: str
    dataset: str
    model: str
    variant: str
    overrides: dict

    @property
    def name(self):
        return f"paper/{self.stage}/{self.dataset}/{self.model}/{self.variant}"


def fixed_rho(rho):
    """A penalty parameter that stays at `rho`: every schedule caps its growth at `rho_max`."""
    return {"rho_init": rho, "rho_max": rho}


def a2_rho(dataset):
    """The per-constraint schedule's picked (rho_init, rho_max) for `dataset`, None before the tuning
    stage picked them."""
    rho_init, rho_max = A2_RHO.get(dataset, (None, None))
    return {"rho_init": rho_init, "rho_max": rho_max}


def a2_variant(rho_max, rho_init=BASE_RHO_INIT):
    """The per-constraint schedule between `rho_init` and `rho_max`, both pinned against changes of the
    config defaults."""
    overrides = {"rho_init": rho_init, "rho_max": rho_max}
    if rho_init == BASE_RHO_INIT:
        return f"a2_rho_max_{rho_max:g}", overrides
    return f"a2_rho_init_{rho_init:g}_rho_max_{rho_max:g}", overrides


def fixed_rho_variant(rho):
    return f"fixed_rho_{rho:g}", fixed_rho(rho)


# The tuning grid by round, each applied to every dataset; appending a round keeps the job indices.
TUNING_ROUNDS = (
    [
        *(a2_variant(rho_max) for rho_max in (10, 100, 1000, 10_000)),
        *(fixed_rho_variant(rho) for rho in (0.2, 1, 3, 10, 30, 100)),
    ],
    [
        *(a2_variant(rho_max) for rho_max in (1, 3, 100_000)),
        *(fixed_rho_variant(rho) for rho in (300, 1000)),
        *(a2_variant(rho_max, rho_init) for rho_init, rho_max in ((10, 100), (10, 1000), (100, 1000), (100, 10_000))),
    ],
    [
        *(fixed_rho_variant(rho) for rho in (3000, 10_000)),
    ],
)


def tuning_jobs():
    for variants in TUNING_ROUNDS:
        for dataset in DRIVERS:
            for variant, overrides in variants:
                yield Job("tuning", dataset, "fc", variant, overrides)


def calibration_jobs():
    """COIN under the per-constraint schedule on the tuning stage's batches, with every restart scored."""
    for dataset in DRIVERS:
        yield Job("calibration", dataset, "fc", "a2", {**a2_rho(dataset), "score_restarts": True})


def evaluation_jobs():
    """COIN under the per-constraint schedule on every architecture, and the schedule ablations on FC."""
    for dataset in DRIVERS:
        a2 = a2_rho(dataset)
        for model in MODELS:
            yield Job("evaluation", dataset, model, "a2", a2)
        yield Job("evaluation", dataset, "fc", "alg_4_1", {**a2, "rho_schedule": "relative_decrease"})
        yield Job("evaluation", dataset, "fc", "gradient_loss", {**a2, "rho_schedule": "gradient_loss"})
        yield Job("evaluation", dataset, "fc", "fixed_rho", {**a2, **fixed_rho(FIXED_RHO.get(dataset))})


def reproduction_jobs():
    """The evaluation's ADULT job on the FC network, stopped at TabLeak's 1,500 iterations."""
    for batch_size in REPRODUCTION_BATCH_SIZES:
        overrides = {**a2_rho("adult"), "batch_size": batch_size, "iterations_list": REPRODUCTION_ITERATIONS}
        yield Job("reproduction", "adult", "fc", f"batch_{batch_size}", overrides)


STAGES = {
    "tuning": tuning_jobs,
    "calibration": calibration_jobs,
    "evaluation": evaluation_jobs,
    "reproduction": reproduction_jobs,
}


def build_config(job, max_n_cpus):
    unpicked = [field for field, value in job.overrides.items() if value is None]
    if unpicked:
        raise ValueError(
            f"{job.name} needs {', '.join(unpicked)} for {job.dataset!r}: A2_RHO and FIXED_RHO hold "
            "the tuning stage's picks."
        )
    _, config_type = DRIVERS[job.dataset]
    stage = dict(
        iterations_list=ITERATIONS,
        device="cpu",
        random_seed=SEEDS[job.stage],
        post_selection=RESTARTS[job.stage],
        override=False,
        max_n_cpus=max_n_cpus,
        n_samples=N_SAMPLES,
        model=job.model,
        trace_period=TRACE_PERIOD,
    )
    return config_type(**{**stage, **job.overrides})


def run_job(job, max_n_cpus):
    driver, _ = DRIVERS[job.dataset]
    driver.run_experiment(job.name, build_config(job, max_n_cpus))


def select_jobs(jobs, args, parser):
    if args.index is not None:
        if not 0 <= args.index < len(jobs):
            parser.error(f"--index must lie in [0, {len(jobs) - 1}] for the {args.stage} stage")
        return [jobs[args.index]]
    selected = [job for job in jobs if args.select in job.name]
    if not selected:
        parser.error(f"no {args.stage} job name contains {args.select!r}")
    return selected


def build_parser():
    parser = argparse.ArgumentParser(description="Run the paper's constrained-inversion experiments.")
    parser.add_argument("stage", choices=STAGES)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="Print the stage's jobs with their indices")
    action.add_argument("--index", type=int, help="Run the job at this index, e.g. $SLURM_ARRAY_TASK_ID")
    action.add_argument("--select", help="Run every job whose name contains this string, one by one")
    parser.add_argument(
        "--max-n-cpus", type=int, default=10, help="Worker processes per job. Default: 10"
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    jobs = list(STAGES[args.stage]())
    if args.list:
        for index, job in enumerate(jobs):
            print(f"{index:3d}  {job.name}")
        return
    for job in select_jobs(jobs, args, parser):
        run_job(job, args.max_n_cpus)


if __name__ == "__main__":
    main()
