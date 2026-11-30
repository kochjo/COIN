# COIN Experiments

Runs the TabLeak baseline and COIN, the constrained gradient inversion attack, on ADULT, LCLD and
FinData. Each dataset has a driver; all three share the protocol in `experiment.py`.

| Dataset | Driver | Data |
|---|---|---|
| ADULT | `run_adult_inversion_attacks.py` | `datasets/ADULT/adult.{data,test}` |
| LCLD | `run_lcld_inversion_attacks.py` | `datasets/LCLD/lcld_v2.csv.gz` |
| FinData | `run_fin_data_inversion_attacks.py` | `datasets/FinData/fin_data.csv` |

## Setup

```bash
conda env create -f environment.yml    # the const-tableak environment, Python 3.14
conda activate const-tableak
pip install -e .
```

Run every command from the repository root.

## Reproducing the paper

### 1. Run the experiments

`run_paper_experiments.py` lists every job of the paper by stage. A job writes to
`results/paper/<stage>/<dataset>/<model>/<variant>`.

```bash
python -m coninv_experiments.run_paper_experiments evaluation --list          # jobs by index
python -m coninv_experiments.run_paper_experiments evaluation --index=3       # one job
python -m coninv_experiments.run_paper_experiments evaluation --select=lcld/  # matching jobs
```

| Stage | Jobs | Content |
|---|---|---|
| `tuning` | 63 | FC, the per-constraint schedule over (`rho_init`, `rho_max`) and fixed rho, 1 restart; picks `A2_RHO` and `FIXED_RHO` |
| `calibration` | 3 | FC, the per-constraint schedule with the picked rho, every restart scored; selection-tolerance appendix |
| `evaluation` | 18 | The per-constraint schedule on FC, ResNet and TabM; the shared schedule, the gradient-loss rule and fixed rho on FC |
| `reproduction` | 1 | The ADULT FC job stopped at 1,500 iterations, against TabLeak's Table 1 |

The picks of the tuning stage are already entered in the runner, so the evaluation can run directly.
Jobs attack 50 batches with 30 restarts to 10,000 iterations; the tuning stage attacks once, and the
reproduction stops at 1,500 iterations. A job resumes where it stopped: samples with complete results
are skipped.

On a SLURM cluster, `run-experiments.slurm` runs a stage as an array, one task per job:

```bash
mkdir -p logs
sbatch --array=0-62 coninv_experiments/run-experiments.slurm tuning
sbatch --array=0-2 coninv_experiments/run-experiments.slurm calibration
sbatch --array=0-17 coninv_experiments/run-experiments.slurm evaluation
sbatch --array=0 coninv_experiments/run-experiments.slurm reproduction
```

The TabM jobs of the evaluation (1, 7 and 13) take considerably longer than the others. Adjust
`--cpus-per-task` and the time limit of `run-experiments.slurm` to your cluster.

### 2. Post-process

```bash
python -m coninv_experiments.score_infeasibility --schedules adult lcld fin_data
python -m coninv_experiments.record_constraint_residuals lcld
```

`score_infeasibility` writes the infeasibility measure of the FC evaluation jobs to their
`infeasibility.csv`. `record_constraint_residuals` writes LCLD's unnormalized residuals to
`results/paper/normalization/`, for the normalization figure.

### 3. Tables and figures

```bash
python coninv_experiments/paper_figures.py    # every figure, into paper/figures/
```

`COIN_evaluation.ipynb` prints the paper's tables as LaTeX and shows its figures.

## Running a single experiment

```bash
python coninv_experiments/run_adult_inversion_attacks.py \
    --job-name=adult_exp1 --iterations=100,1500,10000 --n-samples=50
```

The defaults are the paper's main configuration, except for the iterations and the tuned rho of each
dataset. Results go to `results/<job-name>`.

| Option | Description | Default |
|---|---|---|
| `--job-name` | Output directory under `results/` | *required* |
| `--iterations` | Comma-separated checkpoints; the attack runs to the largest | `1500` |
| `--n-samples` | Number of attacked batches | `50` |
| `--batch-size` | Rows of the attacked client | `32` |
| `--local-batch-size`, `--n-local-epochs`, `--local-lr` | The client's local training | all rows, `1`, `0.05` |
| `--model` | `fc`, `resnet` or `tabm` | `fc` |
| `--device` | `cpu` or `cuda` | `cpu` |
| `--random-seed` | Base seed; sample N uses seed + N | `42` |
| `--categorical-projection` | How the penalty reads categorical blocks: `ste` or `softmax` | `ste` |
| `--rho-schedule` | `relative_decrease_per_constraint` (per-constraint schedule), `relative_decrease` (shared schedule) or `gradient_loss` | per-constraint |
| `--rho-init`, `--rho-max` | Initial and largest penalty parameter | `0.2`, `1e4` |
| `--lr-scheduler` / `--no-lr-scheduler` | Cosine-anneal the attack learning rate | on, ADULT off |
| `--post-selection` | Restarts per attack | `30` |
| `--pooling` | Pooling of the restarts, a scheme of `attacks.ensembling.pooled_ensemble` | `median` |
| `--selection-tolerance` | COIN's restart selection, see `experiment.select_restart`; `0` picks the lowest loss | `0` |
| `--score-restarts` | Also score every restart | off |
| `--trace-period` | Record optimization diagnostics every N steps; `0` disables | `0` |
| `--max-n-cpus` | Worker processes, one sample each | `10` |
| `--override` | Recompute samples that already have results | off |
| `--max-samples` | *(LCLD)* Rows loaded; `0` loads all | `200000` |
| `--dataset-seed` | *(LCLD)* Seed of the subsample and the train/test split | `42` |

## Output

```
results/<job-name>/
├── run_config.json                              # config, commit and environment
└── sample<N>/
    ├── metrics_iter<I>.csv                      # one row per attack type
    ├── reconstructed_data_iter<I>_<type>.npy    # matched, decoded reconstruction
    ├── restarts_iter<I>_<arm>.npz               # every restart at the last checkpoint
    ├── restarts_iter<I>_<arm>.csv               # with --score-restarts
    └── trace_<type>.csv                         # with --trace-period > 0
```

Attack types: `naive` (the TabLeak baseline, the median of its restarts), `constrained` (COIN's best
restart), `constrained_pooled` (COIN, the median of its restarts), and `naive_best`, `naive_single`,
`constrained_single`. `mean_loss_tableak` and `mean_loss_cats` are the TabLeak score and CATS (higher
is better); the `_projected` columns are scored after the final projection.

`common.load_restarts` and `experiment.aggregate_restarts` replay another selection or pooling on the
saved restarts without rerunning the attack.

## Checks

```bash
python datasets/ADULT/verify_constraints.py     # likewise for LCLD and FinData
python coninv_experiments/verify_adult_setup.py # the baseline arm against TabLeak's own attack
```

The constraint verifiers check that each constraint's penalty and test agree on fixtures, that the
penalty passes gradient, and that the real data satisfies every constraint. `verify_adult_setup.py` compares the driver's baseline arm with TabLeak's `invert_grad` on the same
network, batch and seed. Both exit non-zero on failure.

## Code

- **Attack:** `attacks/fed_avg_inversion_attack.py`
- **Constraints:** `datasets/constraint.py`, `datasets/constraint_dataset.py`,
  `datasets/{ADULT,LCLD}/dataset_constraints.py`, `datasets/fin_data.py`
- **Architectures:** `models/architectures.py`
- **Protocol and result I/O:** `coninv_experiments/experiment.py`, `coninv_experiments/common.py`
