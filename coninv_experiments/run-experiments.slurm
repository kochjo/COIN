#!/bin/bash
# One array task per job of a stage of run_paper_experiments.py (tuning: 63 jobs in three rounds,
# calibration: 3, evaluation: 18). Submit from the repository root, sizing the array to the jobs to
# run:
#
#   sbatch --array=0-29 coninv_experiments/run-experiments.slurm tuning     # tuning, round 1
#   sbatch --array=30-56 coninv_experiments/run-experiments.slurm tuning    # tuning, round 2
#   sbatch --array=57-62 coninv_experiments/run-experiments.slurm tuning    # tuning, round 3
#   sbatch --array=0-2 coninv_experiments/run-experiments.slurm calibration
#   sbatch --array=0-17 coninv_experiments/run-experiments.slurm evaluation
#
# `python -m coninv_experiments.run_paper_experiments <stage> --list` prints the jobs by index. A
# resubmitted task resumes its job: samples with complete results are skipped.

#SBATCH --job-name=coin_paper
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%A_%a.out

STAGE=${1:?usage: sbatch --array=0-<jobs - 1> coninv_experiments/run-experiments.slurm <tuning|calibration|evaluation>}

module purge
module load miniforge3/latest
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate const-tableak
# Slurm sets SLURM_CPUS_PER_TASK only for a --cpus-per-task allocation; otherwise use the CPUs the job holds.
N_CPUS=${SLURM_CPUS_PER_TASK:-$(nproc)}
echo "Running $STAGE job $SLURM_ARRAY_TASK_ID on $N_CPUS CPUs in env: $(which python)"

srun python -m coninv_experiments.run_paper_experiments "$STAGE" \
    --index="$SLURM_ARRAY_TASK_ID" --max-n-cpus="$N_CPUS"
