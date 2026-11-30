#!/bin/bash

# Run from the repository root so data paths and subprocess calls resolve.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

# Inverting Gradients
echo 'Running 1/3 -- Inverting Gradients -- 2 calls'
python tableak_experiments/run_network_size_variation.py --dataset $1 --experiment 0 --n_samples $2 --random_seed $3 --max_n_cpus $4 --first_cpu $5 --force
python tableak_experiments/run_network_type_variation.py --dataset $1 --experiment 0 --n_samples $2 --random_seed $3 --max_n_cpus $4 --first_cpu $5 --force

# GradInversion
echo 'Running 2/3 -- GradInversion -- 5 calls'
python tableak_experiments/run_attacks_with_priors.py --dataset $1 --experiment 3 --n_samples $2 --random_seed $3 --max_n_cpus $4 --first_cpu $5 --architecture 'linear' --force
python tableak_experiments/run_attacks_with_priors.py --dataset $1 --experiment 3 --n_samples $2 --random_seed $3 --max_n_cpus $4 --first_cpu $5 --architecture 'fc' --force
python tableak_experiments/run_attacks_with_priors.py --dataset $1 --experiment 3 --n_samples $2 --random_seed $3 --max_n_cpus $4 --first_cpu $5 --architecture 'fc_large' --force
python tableak_experiments/run_attacks_with_priors.py --dataset $1 --experiment 3 --n_samples $2 --random_seed $3 --max_n_cpus $4 --first_cpu $5 --architecture 'cnn' --force
python tableak_experiments/run_attacks_with_priors.py --dataset $1 --experiment 3 --n_samples $2 --random_seed $3 --max_n_cpus $4 --first_cpu $5 --architecture 'residual' --force

# TabLeak
echo 'Running 3/3 -- TabLeak -- 2 calls'
python tableak_experiments/run_network_size_variation.py --dataset $1 --experiment 46 --n_samples $2 --random_seed $3 --max_n_cpus $4 --first_cpu $5 --force
python tableak_experiments/run_network_type_variation.py --dataset $1 --experiment 46 --n_samples $2 --random_seed $3 --max_n_cpus $4 --first_cpu $5 --force
