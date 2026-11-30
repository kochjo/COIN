#!/bin/bash

# Run from the repository root so data paths and subprocess calls resolve.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

TASKSET_FLAG=""
if [ "$6" == "--no-taskset" ]; then
    TASKSET_FLAG="--no-taskset"
fi

# Inverting Gradients baseline
echo 'Running 1/2 -- Inverting Gradients'
python tableak_experiments/run_fed_avg_attacks.py --dataset $1 --experiment 0 --n_samples $2 --random_seed $3 --max_n_cpus $4 --first_cpu $5 --force $TASKSET_FLAG

# TabLeak
echo 'Running 2/2 -- TabLeak'
python tableak_experiments/run_fed_avg_attacks.py --dataset $1 --experiment 52 --n_samples $2 --random_seed $3 --max_n_cpus $4 --first_cpu $5 --force $TASKSET_FLAG
